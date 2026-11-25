"""Image classifier + sparse autoencoder (SAE) + differentiable rule learner.

The three parts are trained together but only talk through detached tensors:

    image --classifier--> features --head--> logits          (loss: labels)
                          features.detach() --SAE--> latents  (loss: reconstruction)
                          latents > 0 = binary concepts --rules--> rule logits
                                                              (loss: match classifier predictions)

So the SAE never sees labels, and the rule learner explains the classifier rather than the data.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class Classifier(nn.Module):
    """Any timm model, split into a feature extractor (penultimate layer) and a linear head."""

    def __init__(self, name, num_classes, img_size=224, pretrained=True):
        super().__init__()
        try:  # ViTs take the input size at construction (pretrained position embeddings are resized)
            self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, img_size=img_size)
        except TypeError:  # CNNs work with any input size
            self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
        self.num_features = self.net.num_features

    def features(self, x):
        return self.net.forward_head(self.net.forward_features(x), pre_logits=True)

    def head(self, f):
        return self.net.get_classifier()(f)


class TopKSAE(nn.Module):
    """Sparse autoencoder that keeps the k largest latents per input (Gao et al., 2024).

    TopK gives exactly k active latents, so "latent > 0" is a natural binary concept.
    """

    def __init__(self, d, n_latents, k):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d, n_latents)
        self.dec = nn.Linear(n_latents, d)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.enc.weight.T, dim=0))
            self.dec.bias.zero_()

    def encode(self, x):
        pre = self.enc(x - self.dec.bias)
        values, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, F.relu(values))

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z), z


class RuleLayer(nn.Module):
    """Differentiable DNF over binary concepts: class <- rule_1 OR ... OR rule_R,
    where each rule is a conjunction of concepts.

    Concept j is in rule r with soft weight w = sigmoid(theta[r, j]). The soft conjunction
    prod_j (1 - w_j * (1 - c_j)) has, for binary c, the log  -(1 - c) @ softplus(theta).
    OR over a class's rules is a logsumexp. After training, concept j is in rule r iff w > 0.5.
    """

    def __init__(self, n_concepts, n_classes, rules_per_class=1):
        super().__init__()
        self.n_classes, self.rules_per_class = n_classes, rules_per_class
        self.theta = nn.Parameter(torch.randn(n_classes * rules_per_class, n_concepts) * 0.5 - 2.0)

    def _per_class(self, scores):
        return scores.view(-1, self.n_classes, self.rules_per_class)

    def forward(self, c):
        log_and = -(1 - c) @ F.softplus(self.theta).T
        return self._per_class(log_and).logsumexp(-1)

    def rule_masks(self):
        return self.theta > 0

    @torch.no_grad()
    def predict(self, c):
        """Symbolic prediction with the extracted rules: the class whose rule has the fewest
        missing concepts wins, ties go to the longer (more specific) rule, empty rules never fire."""
        mask = self.rule_masks().float()
        length = mask.sum(-1)
        score = -((1 - c) @ mask.T) * (c.shape[1] + 1) + length
        score = score.masked_fill(length == 0, float("-inf"))
        return self._per_class(score).max(-1).values.argmax(-1)


class ConceptModel(nn.Module):
    def __init__(self, backbone, num_classes, img_size=224, n_concepts=1024, k=16,
                 rules_per_class=1, pretrained=True):
        super().__init__()
        self.classifier = Classifier(backbone, num_classes, img_size, pretrained)
        self.sae = TopKSAE(self.classifier.num_features, n_concepts, k)
        self.rules = RuleLayer(n_concepts, num_classes, rules_per_class)

    def forward(self, x, finetune=False):
        with torch.set_grad_enabled(finetune and self.training):
            f = self.classifier.features(x)
        logits = self.classifier.head(f)
        f = f.detach()
        recon, z = self.sae(f)
        concepts = (z > 0).float()  # z carries SAE gradients, the comparison does not
        return dict(features=f, logits=logits, recon=recon, z=z, concepts=concepts,
                    rule_logits=self.rules(concepts))


def losses(out, y):
    f = out["features"]
    return dict(
        cls=F.cross_entropy(out["logits"], y),
        sae=(out["recon"] - f).pow(2).sum() / f.pow(2).sum(),  # relative reconstruction error
        rules=F.cross_entropy(out["rule_logits"], out["logits"].argmax(-1).detach()),
    )


def format_rules(rules, class_names=None):
    """One Prolog-style line per non-empty rule, e.g. `laysan_albatross :- c12, c507.`"""
    lines = []
    for r, mask in enumerate(rules.rule_masks().cpu()):
        cls = r // rules.rules_per_class
        if not mask.any():
            continue
        name = class_names[cls] if class_names else f"class{cls}"
        name = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
        body = ", ".join(f"c{j}" for j in mask.nonzero().flatten().tolist())
        lines.append(f"{name} :- {body}.")
    return lines
