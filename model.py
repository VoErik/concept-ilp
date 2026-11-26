"""Image classifier + sparse autoencoder (SAE) + differentiable rule learner.

The three parts are trained together but only talk through detached tensors::

    image --classifier--> features --head--> logits              (loss: labels)
                          features.detach() --SAE--> latents      (loss: reconstruction)
                          latents > 0 = binary concepts --rules--> rule logits
                                                                  (loss: match classifier predictions)

So the SAE never sees labels, and the rule learner explains the classifier rather than the data.

The SAE runs at one of two levels:

* ``"image"``: on the pooled feature vector the classifier's head uses (one vector per image).
  An image-level concept is on if its latent is among the image's top k.
* ``"patch"``: on the backbone's region features (ViT patch tokens, or the cells of a CNN's
  last feature map), one vector per region with shared SAE weights. A patch concept is on in a
  region if its latent is among that region's top k. The rule learner sees "concept c is on in
  some region", i.e. the fact ``has(_, c)``.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

CONCEPT_LEVELS = ("image", "patch")
POOLINGS = ("model", "mean")


class Classifier(nn.Module):
    """Any timm model, split into region features, pooled features and a linear head.

    Attributes:
        net (nn.Module): The timm model.
        num_features (int): Dimension of the pooled and of the region feature vectors.
        pool (str): How the head's input is pooled: ``"model"`` (the backbone's own pooling, e.g.
            the CLS token for DINOv2) or ``"mean"`` (the average of the region features, so the
            decision is a sum of per-region contributions).
    """

    def __init__(self, name, num_classes, img_size=224, pretrained=True, pool="model"):
        """Create the timm model.

        Args:
            name (str): timm model name, e.g. ``"vit_small_patch14_dinov2.lvd142m"`` or ``"resnet50"``.
            num_classes (int): Number of output classes of the new linear head.
            img_size (int): Input size. ViTs are built for it (pretrained position embeddings are
                resized); CNNs accept any size.
            pretrained (bool): Load pretrained weights.
            pool (str): ``"model"`` or ``"mean"``, see the class attributes.

        Raises:
            ValueError: For an unknown ``pool``.
        """
        super().__init__()
        if pool not in POOLINGS:
            raise ValueError(f"pool must be one of {POOLINGS}, got {pool!r}")
        self.pool = pool
        try:
            self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, img_size=img_size)
        except TypeError:  # models without an img_size argument, e.g. CNNs
            self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
        self.num_features = self.net.num_features

    def forward_all(self, x):
        """Compute pooled and region features in one backbone pass.

        Args:
            x (torch.Tensor): ``[B, 3, H, W]`` normalized images.

        Returns:
            tuple[torch.Tensor, torch.Tensor, tuple[int, int]]: Pooled features ``[B, D]`` (the
            head's input, see ``pool``), region features ``[B, R, D]`` in row-major order, and the
            region grid ``(rows, cols)`` with ``rows * cols == R``.
        """
        fmap = self.net.forward_features(x)
        if fmap.ndim == 4:  # CNN-style feature map
            nchw = fmap.shape[1] == self.num_features
            regions = (fmap.permute(0, 2, 3, 1) if nchw else fmap)  # [B, H, W, C], as e.g. Swin returns it
            b, h, w, c = regions.shape
            regions, grid = regions.reshape(b, h * w, c), (h, w)
        else:
            regions = fmap[:, getattr(self.net, "num_prefix_tokens", 0):]  # drop CLS / register tokens
            grid = tuple(getattr(getattr(self.net, "patch_embed", None), "grid_size", None) or ())
            if len(grid) != 2 or grid[0] * grid[1] != regions.shape[1]:
                side = int(round(regions.shape[1] ** 0.5))
                grid = (side, regions.shape[1] // side)
        pooled = regions.mean(1) if self.pool == "mean" else self.net.forward_head(fmap, pre_logits=True)
        return pooled, regions, grid

    def head(self, f):
        """Apply the linear head to pooled features ``[B, D]``; returns logits ``[B, classes]``."""
        return self.net.get_classifier()(f)


class TopKSAE(nn.Module):
    """Sparse autoencoder that keeps the k largest latents per input vector (Gao et al., 2024).

    TopK gives exactly k active latents per vector, so "latent > 0" is a natural binary concept.
    Works on any leading shape, e.g. ``[B, D]`` or ``[B, R, D]``.

    Attributes:
        k (int): Active latents per input vector.
        enc (nn.Linear): Encoder ``D -> n_latents``.
        dec (nn.Linear): Decoder ``n_latents -> D``; column j is concept j's feature direction.
    """

    def __init__(self, d, n_latents, k):
        """Initialize with the decoder as the (normalized) transpose of the encoder.

        Args:
            d (int): Input feature dimension.
            n_latents (int): Number of latents (concepts).
            k (int): Active latents per input vector.
        """
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d, n_latents)
        self.dec = nn.Linear(n_latents, d)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.enc.weight.T, dim=0))
            self.dec.bias.zero_()

    def encode(self, x):
        """Return latents ``[..., n_latents]``: the k largest pre-activations (ReLU-ed), others 0."""
        pre = self.enc(x - self.dec.bias)
        values, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, F.relu(values))

    def forward(self, x):
        """Return ``(reconstruction, latents)`` for input ``x`` of shape ``[..., D]``."""
        z = self.encode(x)
        return self.dec(z), z


class RuleLayer(nn.Module):
    """Differentiable DNF over binary concepts: ``class <- rule_1 OR ... OR rule_R``.

    Each rule is a conjunction of literals: concepts, and with ``negation`` also "not concept".
    Literal j is in rule r with soft weight ``w = sigmoid(theta[r, j])``. The soft conjunction
    ``prod_j (1 - w_j * (1 - l_j))`` has, for binary literals l, the log
    ``-(1 - l) @ softplus(theta)``; OR over a class's rules is a logsumexp. After training, literal
    j is in rule r iff ``w > 0.5`` (``theta > 0``), which gives crisp, readable rules.

    Attributes:
        n_concepts (int): Number of input concepts.
        n_classes (int): Number of classes.
        rules_per_class (int): Rules (disjuncts) per class.
        negation (bool): Whether "not concept" literals are allowed.
        theta (nn.Parameter): ``[n_classes * rules_per_class, n_literals]`` membership logits.
    """

    def __init__(self, n_concepts, n_classes, rules_per_class=1, negation=False):
        """Initialize all memberships small (``w`` around 0.12), i.e. nearly empty rules.

        Args:
            n_concepts (int): Number of input concepts.
            n_classes (int): Number of classes.
            rules_per_class (int): Rules (disjuncts) per class.
            negation (bool): Allow "not concept" literals.
        """
        super().__init__()
        self.n_concepts, self.n_classes, self.rules_per_class = n_concepts, n_classes, rules_per_class
        self.negation = negation
        n_literals = 2 * n_concepts if negation else n_concepts
        self.theta = nn.Parameter(torch.randn(n_classes * rules_per_class, n_literals) * 0.5 - 2.0)

    def literals(self, c):
        """Turn concepts ``[B, n_concepts]`` into literals: ``[c]``, or ``[c, 1 - c]`` with negation."""
        return torch.cat([c, 1 - c], -1) if self.negation else c

    def _per_class(self, scores):
        """Reshape per-rule scores ``[B, rules]`` to ``[B, n_classes, rules_per_class]``."""
        return scores.view(-1, self.n_classes, self.rules_per_class)

    def forward(self, c):
        """Soft class scores (log-probability that the class's DNF holds), ``[B, n_classes]``.

        Args:
            c (torch.Tensor): Binary concepts ``[B, n_concepts]``.
        """
        log_and = -(1 - self.literals(c)) @ F.softplus(self.theta).T
        return self._per_class(log_and).logsumexp(-1)

    def rule_masks(self):
        """Return ``[rules, literals]`` bool: which literals each extracted rule contains.

        Rule r belongs to class ``r // rules_per_class``.
        """
        return self.theta > 0

    def complexity(self):
        """Soft number of literals per rule; penalizing it prefers short rules (Occam's razor)."""
        return torch.sigmoid(self.theta).sum(-1).mean()

    @torch.no_grad()
    def class_scores(self, c):
        """Discrete score of each class's best extracted rule.

        Fewer missing literals is better, ties go to the longer (more specific) rule, and empty
        rules never fire.

        Args:
            c (torch.Tensor): Binary concepts ``[B, n_concepts]``.

        Returns:
            torch.Tensor: ``[B, n_classes]`` scores; a score ``>= 0`` means the rule fully fires.
        """
        mask = self.rule_masks().float()
        length = mask.sum(-1)
        lit = self.literals(c)
        score = -((1 - lit) @ mask.T) * (lit.shape[1] + 1) + length
        score = score.masked_fill(length == 0, float("-inf"))
        return self._per_class(score).max(-1).values

    @torch.no_grad()
    def predict(self, c):
        """Symbolic prediction with the extracted rules: the best-scoring class wins.

        Args:
            c (torch.Tensor): Binary concepts ``[B, n_concepts]``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Predicted classes ``[B]``, and ``[B]`` bool saying
            whether the winning rule fully fires (otherwise it was only the closest rule).
        """
        best, preds = self.class_scores(c).max(-1)
        return preds, best >= 0


class ConceptModel(nn.Module):
    """Classifier, SAE and rule layer, trained jointly with detached interfaces.

    Attributes:
        level (str): ``"image"`` or ``"patch"``, where the SAE runs (see the module docstring).
        classifier (Classifier): Backbone and linear head.
        sae (TopKSAE): Concept extractor.
        rules (RuleLayer): Rule learner over image-level binary concepts.
    """

    def __init__(self, backbone, num_classes, img_size=224, n_concepts=1024, k=32,
                 rules_per_class=1, negation=False, pretrained=True, level="image", pool="model"):
        """Build the three parts.

        Args:
            backbone (str): timm model name.
            num_classes (int): Number of classes.
            img_size (int): Input image size.
            n_concepts (int): SAE latents.
            k (int): Active SAE latents per input vector (per image, or per region).
            rules_per_class (int): Rules (disjuncts) per class.
            negation (bool): Allow "not concept" literals.
            pretrained (bool): Load pretrained backbone weights.
            level (str): ``"image"`` or ``"patch"``.
            pool (str): Pooling of the classifier head's input, see `Classifier`.

        Raises:
            ValueError: For an unknown ``level`` or ``pool``.
        """
        super().__init__()
        if level not in CONCEPT_LEVELS:
            raise ValueError(f"level must be one of {CONCEPT_LEVELS}, got {level!r}")
        self.level = level
        self.classifier = Classifier(backbone, num_classes, img_size, pretrained, pool)
        self.sae = TopKSAE(self.classifier.num_features, n_concepts, k)
        self.rules = RuleLayer(n_concepts, num_classes, rules_per_class, negation)

    def forward(self, x, finetune=False):
        """Run all three parts.

        Args:
            x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
            finetune (bool): Let gradients flow into the backbone (only in training mode).

        Returns:
            dict[str, torch.Tensor | tuple]: With ``V`` = 1 vector per image (image level) or the
            ``R`` regions (patch level):

            * ``logits`` ``[B, classes]``: classifier scores.
            * ``features`` ``[B, D]`` or ``[B, R, D]``: the SAE's (detached) input.
            * ``recon``: SAE reconstruction, same shape as ``features``.
            * ``z`` ``[B, n_concepts]`` or ``[B, R, n_concepts]``: SAE latents.
            * ``concepts`` ``[B, n_concepts]``: binary image-level concepts (patch level: on in
              some region).
            * ``strength`` ``[B, n_concepts]``: image-level concept activation (patch level:
              maximum over regions).
            * ``rule_logits`` ``[B, classes]``: soft rule scores.
            * ``grid`` ``(rows, cols)``: the region grid.
        """
        with torch.set_grad_enabled(finetune and self.training):
            pooled, patches, grid = self.classifier.forward_all(x)
        logits = self.classifier.head(pooled)
        f = (pooled if self.level == "image" else patches).detach()
        recon, z = self.sae(f)
        if self.level == "image":
            concepts, strength = (z > 0).float(), z
        else:
            concepts, strength = (z > 0).any(1).float(), z.max(1).values
        # z carries SAE gradients, the binary concepts do not
        return dict(logits=logits, features=f, recon=recon, z=z, concepts=concepts, strength=strength,
                    rule_logits=self.rules(concepts), grid=grid)


def losses(model, out, y, rule_sparsity=0.0):
    """The three training losses; they touch disjoint parameters, so they can simply be summed.

    Args:
        model (ConceptModel): The model (for the rule complexity penalty).
        out (dict): Output of ``ConceptModel.forward``.
        y (torch.Tensor): ``[B]`` true labels.
        rule_sparsity (float): Weight of the rule-length penalty.

    Returns:
        dict[str, torch.Tensor]: ``cls`` (cross-entropy with the labels), ``sae`` (squared
        reconstruction error relative to the feature energy) and ``rules`` (cross-entropy with
        the classifier's predictions plus the length penalty).
    """
    f = out["features"]
    return dict(
        cls=F.cross_entropy(out["logits"], y),
        sae=(out["recon"] - f).pow(2).sum() / f.pow(2).sum(),
        rules=F.cross_entropy(out["rule_logits"], out["logits"].argmax(-1).detach())
        + rule_sparsity * model.rules.complexity(),
    )


def format_rules(rules, class_names=None, concept_names=None, patch=False):
    """Write the extracted rules in Prolog syntax, one line per non-empty rule.

    Args:
        rules (RuleLayer): Trained rule layer.
        class_names (list[str], optional): Class names for the rule heads.
        concept_names (list[str], optional): A description per concept; if given, each line gets
            a ``%`` comment describing its concepts.
        patch (bool): Patch-level concepts; write literals as ``has(_, c12)`` ("concept 12 is on
            in some region") instead of ``c12``.

    Returns:
        list[str]: Lines such as ``laysan_albatross :- c12, \\+ c507.`` (``\\+`` is Prolog's "not").
    """
    m = rules.n_concepts
    lines = []
    for r, mask in enumerate(rules.rule_masks().cpu()):
        cls = r // rules.rules_per_class
        if not mask.any():
            continue
        name = class_names[cls] if class_names else f"class{cls}"
        name = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
        literals = [(j % m, j >= m) for j in mask.nonzero().flatten().tolist()]
        atom = (lambda j: f"has(_, c{j})") if patch else (lambda j: f"c{j}")
        body = ", ".join(("\\+ " if neg else "") + atom(j) for j, neg in literals)
        line = f"{name} :- {body}."
        if concept_names is not None:
            line += "  % " + "; ".join(f"c{j} = {concept_names[j]}" for j, _ in literals)
        lines.append(line)
    return lines
