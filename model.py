"""The model to explain and the propositional baseline.

* `Classifier`: any timm model with a linear head, as a toolbox `VisionModel` (loading, transforms,
  layers, hooks). It is the fixed object being explained; nothing here changes its architecture.
  `split` runs it up to the *concept site* and `finish` runs the rest (``finish(*split(x))``
  equals ``forward(x)`` exactly), so concepts can be read and edited where the model computes
  with them: one vector per image region, on the model's causal path. For ViTs these are the patch
  tokens entering the last block (the CLS token reads them there); for CNNs the cells of the last
  feature map (the head pools them).
* `RuleLayer`: rules per class, conjunctions of binary features, learned to reproduce the
  classifier's predictions (the propositional baseline for the ILP programs).

The concepts are the latents of a sparse autoencoder on the concept site
(`toolbox.torch.sae.SparseAutoencoder`).
"""

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from toolbox.torch.models import VisionModel, VisionModelConfig


class Classifier(VisionModel):
    """A timm model with a linear head for ``num_classes``, with access to its concept site.

    Attributes:
        model (nn.Module): The timm model (layer names are relative to it).
        num_features (int): Dimension of the activations at the concept site.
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
        cfg = VisionModelConfig(name=backbone, n_classes=num_classes, pretrained=pretrained,
                                kwargs={"img_size": img_size}, input_size=(3, img_size, img_size))
        try:
            super().__init__(cfg)
        except TypeError:  # models without an img_size argument, e.g. CNNs
            super().__init__(replace(cfg, kwargs={}))
        self.num_features = self.model.num_features
        self.is_vit = hasattr(self.model, "blocks") and hasattr(self.model, "_pos_embed")

    def head_name(self):
        """Name of the classification head module (e.g. ``"head"`` or ``"fc"``)."""
        head = self.model.get_classifier()
        return next(name for name, module in self.model.named_modules() if module is head)

    def forward(self, x):
        """Return logits ``[B, classes]`` for normalized images ``[B, 3, H, W]``."""
        return self.model(x)

    def split(self, x):
        """Run the model up to the concept site.

        Args:
            x (torch.Tensor): ``[B, 3, H, W]`` normalized images.

        Returns:
            tuple: ``(acts, ctx)``. ``acts`` is ``[B, R, D]``, one vector per region (row-major
            order); ``ctx`` is what `finish` needs besides ``acts``; ``ctx[1]`` is the region grid
            ``(rows, cols)``.
        """
        if self.is_vit:
            net = self.model
            t = net.norm_pre(net.patch_drop(net._pos_embed(net.patch_embed(x))))
            t = net.blocks[:-1](t)
            p = net.num_prefix_tokens
            return t[:, p:], (t[:, :p], tuple(net.patch_embed.grid_size))
        fmap = self.model.forward_features(x)
        nchw = fmap.shape[1] == self.num_features
        cells = fmap.permute(0, 2, 3, 1) if nchw else fmap  # [B, H, W, C], as e.g. Swin returns it
        b, h, w, c = cells.shape
        return cells.reshape(b, h * w, c), (nchw, (h, w))

    def finish(self, acts, ctx):
        """Run the rest of the model from (possibly edited) activations at the concept site.

        Args:
            acts (torch.Tensor): ``[B, R, D]`` activations as returned by `split`.
            ctx: Context returned by `split`.

        Returns:
            torch.Tensor: Logits ``[B, classes]``.
        """
        if self.is_vit:
            t = self.model.blocks[-1](torch.cat([ctx[0], acts], 1))
            return self.model.forward_head(self.model.norm(t))
        nchw, (h, w) = ctx
        fmap = acts.reshape(len(acts), h, w, -1)
        return self.model.forward_head(fmap.permute(0, 3, 1, 2) if nchw else fmap)

    @torch.no_grad()
    def region_weights(self, acts, ctx):
        """How much the classifier reads each region.

        For ViTs: the norm of each patch token's contribution to the CLS token's attention output
        in the last block (attention weight times value, over all heads, through the output
        projection), i.e. how much each region moves the classification token. For CNNs (and ViTs
        without a CLS token): uniform, as the head averages all cells.

        Args:
            acts (torch.Tensor): ``[B, R, D]`` activations from `split`.
            ctx: Context from `split`.

        Returns:
            torch.Tensor: ``[B, R]`` non-negative weights.
        """
        if not self.is_vit or self.model.num_prefix_tokens == 0:
            return torch.full(acts.shape[:2], 1 / acts.shape[1], device=acts.device)
        block, prefix = self.model.blocks[-1], ctx[0]
        h = block.norm1(torch.cat([prefix, acts], 1))
        attn = block.attn
        B, N, C = h.shape
        qkv = attn.qkv(h).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = attn.q_norm(qkv[0][:, :, :1]), attn.k_norm(qkv[1]), qkv[2]
        weights = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)  # [B, H, 1, N]
        # Value-weighted contribution of each patch token to the CLS update: [B, H, R, D_head]
        p = prefix.shape[1]
        contrib = weights[:, :, 0, p:].unsqueeze(-1) * v[:, :, p:, :]
        # Concatenate heads [B, R, C], project through W_O, and take L2 norm per region
        out = attn.proj(contrib.transpose(1, 2).reshape(B, N - p, C))
        return out.norm(dim=-1)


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

