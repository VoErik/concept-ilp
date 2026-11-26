"""The model to explain, the concept extractor and the rule learner.

* `Classifier`: any timm model with a new linear head. It is the fixed object being explained.
  `split` runs it up to a *concept site* and `finish` runs the rest, so concepts can be read and
  edited where the model actually computes with them:

  * ``"image"``: the head's input (pooled features), one vector per image.
  * ``"patch"``: one vector per image region, on the model's causal path. For ViTs these are the
    patch tokens entering the last block (the CLS token reads them there); for CNNs the cells
    of the last feature map (the head pools them).

* `TopKSAE`: a sparse autoencoder on the activations at the site; its latents are the concepts.
* `RuleLayer`: one rule per class, a conjunction of binary features, learned to reproduce the
  classifier's predictions.
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

SITES = ("image", "patch")


class Classifier(nn.Module):
    """A timm model with a linear head for ``num_classes``.

    Attributes:
        net (nn.Module): The timm model.
        num_features (int): Dimension of the activations at both concept sites.
        is_vit (bool): Whether the model is a timm VisionTransformer.
    """

    def __init__(self, backbone, num_classes, img_size=224, pretrained=True):
        """Create the timm model.

        Args:
            backbone (str): timm model name, e.g. ``"vit_small_patch14_dinov2.lvd142m"`` or ``"resnet50"``.
            num_classes (int): Number of classes of the new head.
            img_size (int): Input size; ViTs are built for it, CNNs accept any size.
            pretrained (bool): Load pretrained weights.
        """
        super().__init__()
        try:
            self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes, img_size=img_size)
        except TypeError:  # models without an img_size argument, e.g. CNNs
            self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
        self.num_features = self.net.num_features
        self.is_vit = hasattr(self.net, "blocks") and hasattr(self.net, "_pos_embed")

    def forward(self, x):
        """Return logits ``[B, classes]`` for normalized images ``[B, 3, H, W]``."""
        return self.net(x)

    def split(self, x, site):
        """Run the model up to a concept site.

        Args:
            x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
            site (str): ``"image"`` or ``"patch"``.

        Returns:
            tuple: ``(acts, ctx)``. ``acts`` is ``[B, D]`` (image) or ``[B, R, D]`` (patch, regions
            in row-major order); ``ctx`` is what `finish` needs besides ``acts``.
        """
        if site == "image":
            return self.net.forward_head(self.net.forward_features(x), pre_logits=True), None
        if self.is_vit:
            net = self.net
            t = net.norm_pre(net.patch_drop(net._pos_embed(net.patch_embed(x))))
            t = net.blocks[:-1](t)
            p = net.num_prefix_tokens
            return t[:, p:], (t[:, :p], tuple(net.patch_embed.grid_size))
        fmap = self.net.forward_features(x)
        nchw = fmap.shape[1] == self.num_features
        cells = fmap.permute(0, 2, 3, 1) if nchw else fmap  # [B, H, W, C], as e.g. Swin returns it
        b, h, w, c = cells.shape
        return cells.reshape(b, h * w, c), (nchw, (h, w))

    def finish(self, acts, ctx, site):
        """Run the rest of the model from (possibly edited) activations at a concept site.

        Args:
            acts (torch.Tensor): Activations as returned by `split`.
            ctx: Context returned by `split`.
            site (str): ``"image"`` or ``"patch"``.

        Returns:
            torch.Tensor: Logits ``[B, classes]``.
        """
        if site == "image":
            return self.net.get_classifier()(acts)
        if self.is_vit:
            t = self.net.blocks[-1](torch.cat([ctx[0], acts], 1))
            return self.net.forward_head(self.net.norm(t))
        nchw, (h, w) = ctx
        fmap = acts.reshape(len(acts), h, w, -1)
        return self.net.forward_head(fmap.permute(0, 3, 1, 2) if nchw else fmap)

    @torch.no_grad()
    def region_weights(self, acts, ctx):
        """How much the classifier reads each region at the patch site.

        For ViTs: the CLS token's attention to each patch token in the last block (mean over
        heads), i.e. how the classification token aggregates the regions. For CNNs: uniform, as the
        head averages all cells.

        Args:
            acts (torch.Tensor): ``[B, R, D]`` patch-site activations from `split`.
            ctx: Context from `split`.

        Returns:
            torch.Tensor: ``[B, R]`` non-negative weights (ViT: share of the CLS token's attention).
        """
        if not self.is_vit:
            return torch.full(acts.shape[:2], 1 / acts.shape[1], device=acts.device)
        block, prefix = self.net.blocks[-1], ctx[0]
        h = block.norm1(torch.cat([prefix, acts], 1))
        attn = block.attn
        qkv = attn.qkv(h).reshape(*h.shape[:2], 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k = attn.q_norm(qkv[0][:, :, :1]), attn.k_norm(qkv[1])  # query: the CLS token only
        weights = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)  # [B, heads, 1, tokens]
        return weights.mean(1)[:, 0, prefix.shape[1]:]


def grid_of(ctx):
    """Region grid ``(rows, cols)`` from the context `Classifier.split` returns at the patch site."""
    return ctx[1]


class TopKSAE(nn.Module):
    """Sparse autoencoder that keeps the k largest latents per input vector (Gao et al., 2024).

    TopK gives exactly k active latents per vector, so "latent > 0" is a natural binary concept.
    Works on any leading shape, e.g. ``[B, D]`` or ``[B, R, D]``.

    Attributes:
        k (int): Active latents per input vector.
        enc (nn.Linear): Encoder ``D -> n_concepts``.
        dec (nn.Linear): Decoder ``n_concepts -> D``; column c is concept c's direction.
    """

    def __init__(self, d, n_concepts, k):
        """Initialize with the decoder as the normalized transpose of the encoder.

        Args:
            d (int): Activation dimension.
            n_concepts (int): Number of latents (concepts).
            k (int): Active latents per input vector.
        """
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d, n_concepts)
        self.dec = nn.Linear(n_concepts, d)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(self.enc.weight.T, dim=0))
            self.dec.bias.zero_()

    def encode(self, x):
        """Return latents ``[..., n_concepts]``: the k largest pre-activations (ReLU-ed), others 0."""
        pre = self.enc(x - self.dec.bias)
        values, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, F.relu(values))

    def forward(self, x):
        """Return ``(reconstruction, latents)`` for ``x`` of shape ``[..., D]``."""
        z = self.encode(x)
        return self.dec(z), z


class RuleLayer(nn.Module):
    """Rules per class in disjunctive normal form: ``class <- rule_1 OR ... OR rule_R``.

    Each rule is a conjunction of binary features, learned as a soft relaxation: feature j is in
    rule r with soft weight ``w = sigmoid(theta[r, j])``. The soft conjunction
    ``prod_j (1 - w_j * (1 - f_j))`` has, for binary features f, the log
    ``-(1 - f) @ softplus(theta)``; the OR over a class's rules is a logsumexp. After training,
    feature j is in rule r iff ``theta > 0``, which gives crisp rules. Rule r belongs to class
    ``r // rules_per_class``.

    Attributes:
        rules_per_class (int): Rules (disjuncts) per class.
        theta (nn.Parameter): ``[classes * rules_per_class, features]`` membership logits.
    """

    def __init__(self, n_features, n_classes, rules_per_class=1):
        """Initialize all memberships small (``w`` around 0.12), i.e. nearly empty rules.

        Args:
            n_features (int): Number of binary input features.
            n_classes (int): Number of classes.
            rules_per_class (int): Rules (disjuncts) per class.
        """
        super().__init__()
        self.rules_per_class = rules_per_class
        self.theta = nn.Parameter(torch.randn(n_classes * rules_per_class, n_features) * 0.5 - 2.0)

    def _per_class(self, scores):
        """Reshape per-rule scores ``[B, rules]`` to ``[B, classes, rules_per_class]``."""
        return scores.view(len(scores), -1, self.rules_per_class)

    def forward(self, f):
        """Soft class scores (log-probability that some rule of the class holds), ``[B, classes]``."""
        return self._per_class(-(1 - f) @ F.softplus(self.theta).T).logsumexp(-1)

    def rule_masks(self):
        """Return ``[rules, features]`` bool: the features in each extracted rule."""
        return self.theta > 0

    def complexity(self):
        """Soft number of features per rule; penalizing it prefers short rules (Occam's razor)."""
        return torch.sigmoid(self.theta).sum(-1).mean()

    @torch.no_grad()
    def rule_scores(self, f):
        """Discrete score of every extracted rule.

        Fewer missing features is better, ties go to the longer (more specific) rule, and empty
        rules never fire.

        Args:
            f (torch.Tensor): ``[B, features]`` binary features.

        Returns:
            torch.Tensor: ``[B, rules]`` scores; ``>= 0`` means the rule fully fires.
        """
        mask = self.rule_masks().float()
        length = mask.sum(-1)
        f = f.float().to(mask.device)
        score = -((1 - f) @ mask.T) * (f.shape[1] + 1) + length
        return score.masked_fill(length == 0, float("-inf"))

    @torch.no_grad()
    def class_scores(self, f):
        """Score of each class's best rule, ``[B, classes]`` (see `rule_scores`)."""
        return self._per_class(self.rule_scores(f)).max(-1).values

    @torch.no_grad()
    def predict(self, f):
        """Predict with the extracted rules.

        Args:
            f (torch.Tensor): ``[B, features]`` binary features.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Predicted classes ``[B]``, ``[B]`` bool
            whether the winning rule fully fires (otherwise it was only the closest rule), and the
            winning rule's index ``[B]``.
        """
        best, rule = self.rule_scores(f).max(-1)
        return rule // self.rules_per_class, best >= 0, rule

    @torch.no_grad()
    def prune(self, f, targets, min_support=3, min_precision=0.5):
        """Drop unreliable rules (only with several rules per class).

        A rule is kept if it fully fires on at least ``min_support`` training images of its class
        and at least ``min_precision`` of the images it fires on are of its class. Each class keeps
        its best rule regardless, so pruning only removes extra disjuncts (e.g. catch-alls).

        Args:
            f (torch.Tensor): ``[N, features]`` binary features of the fitting images.
            targets (torch.Tensor): ``[N]`` their classes (the classifier's predictions).
            min_support (int): Minimum number of correct firings.
            min_precision (float): Minimum share of correct firings.

        Returns:
            RuleLayer: ``self``, with dropped rules emptied (they never fire).
        """
        if self.rules_per_class == 1:
            return self
        fires = self.rule_scores(f) >= 0  # [N, rules]
        rule_class = torch.arange(len(self.theta), device=fires.device) // self.rules_per_class
        correct = (fires & (targets.to(fires.device)[:, None] == rule_class)).sum(0)
        precision = correct / fires.sum(0).clamp(min=1)
        keep = (correct >= min_support) & (precision >= min_precision)
        keep[self._per_class(correct[None])[0].argmax(-1) + torch.arange(len(keep) // self.rules_per_class,
                                                                         device=keep.device) * self.rules_per_class] = True
        self.theta.data[~keep.to(self.theta.device)] = -10.0
        return self


def format_rules(rules, atoms, feature_concept, class_names=None, descriptions=None):
    """Write the extracted rules in Prolog syntax, one line per non-empty rule.

    Args:
        rules (RuleLayer): Trained rule layer.
        atoms (list[str]): Prolog atom for every feature, e.g. ``"has(_, c12)"``.
        feature_concept (torch.Tensor): ``[features]`` concept index of every feature.
        class_names (list[str], optional): Class names for the rule heads.
        descriptions (list[str], optional): Description per concept, added as a ``%`` comment.

    Returns:
        list[str]: Lines such as ``laysan_albatross :- has(_, c12), has(_, c507).  % c12: ...``. Of
        several features of the same concept only the last is written (features are ordered so
        that it implies the others, e.g. ``regions(c12, 4)`` implies ``regions(c12, 1)``).
    """
    lines = []
    for r, mask in enumerate(rules.rule_masks().cpu()):
        if not mask.any():
            continue
        k = r // rules.rules_per_class  # several rules of a class become several Prolog clauses
        name = class_names[k] if class_names else f"class{k}"
        name = "".join(ch if ch.isalnum() else "_" for ch in name.lower())
        # one feature per concept: the last, i.e. the strongest of nested ones like regions(c, 1) / regions(c, 4)
        features = list({int(feature_concept[j]): j for j in mask.nonzero().flatten().tolist()}.values())
        line = f"{name} :- {', '.join(atoms[j] for j in features)}."
        if descriptions is not None:
            concepts = dict.fromkeys(int(feature_concept[j]) for j in features)
            line += "  % " + "; ".join(f"c{c}: {descriptions[c]}" for c in concepts)
        lines.append(line)
    return lines
