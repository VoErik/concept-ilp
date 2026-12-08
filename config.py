"""Settings of the stages, as dataclasses (YAML and ``key=value`` overrides via `toolbox.config`).

Each stage writes its settings to ``config.yaml`` in its output folder, so every run folder says
how it was made, and the next stage (and the notebook) restores the earlier one from there. The
model and the SAE are configured with the toolbox's own `VisionModelConfig` and `SAEConfig`
(nested settings, e.g. ``model.name=resnet50`` or ``sae.k=16``).
"""

from dataclasses import dataclass, field

from toolbox.optim import OptimizerConfig
from toolbox.torch.models import VisionModelConfig
from toolbox.torch.sae import SAEConfig


@dataclass
class ClassifierConfig:
    """Stage ``classifier``: train the model to explain.

    Attributes:
        out: Output folder (required).
        dataset: Registered dataset: ``clevr_hans`` or ``folder``.
        data_root: Data folder; defaults to the dataset's registered one.
        classes: Keep only these classes (names, e.g. ``["class 0","class 1"]``); empty: all of them
            (the stage fills in the names).
        model: The classifier (``toolbox.torch.models.VisionModelConfig``; any timm model name).
            ``n_classes`` is set from the data. Images are resized to the model's input size.
        epochs: Training epochs.
        optim: Optimizer of the head (``toolbox.optim.OptimizerConfig``).
        backbone_lr: Learning rate of the backbone; 0 keeps it frozen.
        batch_size: Images per batch.
        num_workers: Loader worker processes.
        seed: Random seed.
    """

    out: str = ""
    dataset: str = "clevr_hans"
    data_root: str | None = None
    classes: list[str] | None = None
    model: VisionModelConfig = field(
        default_factory=lambda: VisionModelConfig(name="vit_small_patch14_dinov2.lvd142m", pretrained=True))
    epochs: int = 30
    optim: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(name="adamw", lr=1e-3))
    backbone_lr: float = 0.0
    batch_size: int = 64
    num_workers: int = 4
    seed: int = 0


@dataclass
class ConceptConfig:
    """Stage ``concepts``: train an SAE on the classifier's patch activations at one layer.

    Attributes:
        model: Folder of a trained classifier (the positional argument).
        out: Output folder (required).
        layer: The concept site: the layer whose output the SAE decomposes, one vector per patch.
            The default, the output of a ViT-S's second-to-last block, is what its last block
            reads (where the class token attends to the patches); for a CNN e.g. ``layer4``.
        sae: The SAE (``toolbox.torch.sae.SAEConfig``); ``d_in`` is set from the layer, and
            ``dead_after`` is capped at the number of training vectors (one pass).
        steps: SAE training steps.
        batch_size: Activation vectors per step.
        optim: SAE optimizer.
        seed: Random seed.
    """

    model: str = ""
    out: str = ""
    layer: str = "blocks.10"
    sae: SAEConfig = field(default_factory=lambda: SAEConfig(d_in=0, n_latents=1024, activation="topk", k=8))
    steps: int = 20000
    batch_size: int = 1024
    optim: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(name="adam", lr=1e-3))
    seed: int = 0
