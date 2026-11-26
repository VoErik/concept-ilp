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
    where each rule is a conjunction of literals (concepts, and with `negation` also "not concept").

    Literal j is in rule r with soft weight w = sigmoid(theta[r, j]). The soft conjunction
    prod_j (1 - w_j * (1 - l_j)) has, for binary l, the log  -(1 - l) @ softplus(theta).
    OR over a class's rules is a logsumexp. After training, literal j is in rule r iff w > 0.5.
    """

    def __init__(self, n_concepts, n_classes, rules_per_class=1, negation=False):
        super().__init__()
        self.n_concepts, self.n_classes, self.rules_per_class = n_concepts, n_classes, rules_per_class
        self.negation = negation
        n_literals = 2 * n_concepts if negation else n_concepts
        self.theta = nn.Parameter(torch.randn(n_classes * rules_per_class, n_literals) * 0.5 - 2.0)

    def literals(self, c):
        """Literal j < n_concepts is concept j; literal n_concepts + j is "not concept j"."""
        return torch.cat([c, 1 - c], -1) if self.negation else c

    def _per_class(self, scores):
        return scores.view(-1, self.n_classes, self.rules_per_class)

    def forward(self, c):
        log_and = -(1 - self.literals(c)) @ F.softplus(self.theta).T
        return self._per_class(log_and).logsumexp(-1)

    def rule_masks(self):
        """[rules, literals] bool: which literals each extracted rule contains."""
        return self.theta > 0

    def complexity(self):
        """Soft number of literals per rule; penalizing it prefers short rules (Occam's razor)."""
        return torch.sigmoid(self.theta).sum(-1).mean()

    @torch.no_grad()
    def class_scores(self, c):
        """[B, classes] discrete score of each class's best extracted rule: fewer missing literals
        is better, ties go to the longer (more specific) rule, empty rules never fire.
        A score >= 0 means the rule fully fires."""
        mask = self.rule_masks().float()
        length = mask.sum(-1)
        lit = self.literals(c)
        score = -((1 - lit) @ mask.T) * (lit.shape[1] + 1) + length
        score = score.masked_fill(length == 0, float("-inf"))
        return self._per_class(score).max(-1).values

    @torch.no_grad()
    def predict(self, c):
        """Symbolic prediction with the extracted rules: the best-scoring class wins.

        Returns (predictions, fired), where fired says whether the winning rule is fully satisfied.
        """
        best, preds = self.class_scores(c).max(-1)
        return preds, best >= 0


class ConceptModel(nn.Module):
    def __init__(self, backbone, num_classes, img_size=224, n_concepts=1024, k=16,
                 rules_per_class=1, negation=False, pretrained=True):
        super().__init__()
        self.classifier = Classifier(backbone, num_classes, img_size, pretrained)
        self.sae = TopKSAE(self.classifier.num_features, n_concepts, k)
        self.rules = RuleLayer(n_concepts, num_classes, rules_per_class, negation)

    def forward(self, x, finetune=False):
        with torch.set_grad_enabled(finetune and self.training):
            f = self.classifier.features(x)
        logits = self.classifier.head(f)
        f = f.detach()
        recon, z = self.sae(f)
        concepts = (z > 0).float()  # z carries SAE gradients, the comparison does not
        return dict(features=f, logits=logits, recon=recon, z=z, concepts=concepts,
                    rule_logits=self.rules(concepts))


def losses(model, out, y, rule_sparsity=0.0):
    f = out["features"]
    return dict(
        cls=F.cross_entropy(out["logits"], y),
        sae=(out["recon"] - f).pow(2).sum() / f.pow(2).sum(),  # relative reconstruction error
        rules=F.cross_entropy(out["rule_logits"], out["logits"].argmax(-1).detach())
        + rule_sparsity * model.rules.complexity(),
    )


def format_rules(rules, class_names=None, concept_names=None):
    """One Prolog-style line per non-empty rule, e.g. `laysan_albatross :- c12, \\+ c507.`
    (`\\+` is Prolog's "not"). With `concept_names`, each line gets a comment naming its concepts."""
    m = rules.n_concepts
    lines = []
    for r, mask in enumerate(rules.rule_masks().cpu()):
        cls = r // rules.rules_per_class
        if not mask.any():
            continue
        name = class_names[cls] if class_names else f"class{cls}"
        name = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
        literals = [(j % m, j >= m) for j in mask.nonzero().flatten().tolist()]
        body = ", ".join(("\\+ " if neg else "") + f"c{j}" for j, neg in literals)
        line = f"{name} :- {body}."
        if concept_names is not None:
            line += "  % " + "; ".join(f"c{j} = {concept_names[j]}" for j, _ in literals)
        lines.append(line)
    return lines
