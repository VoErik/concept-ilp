from dataclasses import dataclass, field

from toolbox import OptimizerConfig, ScheduleConfig
from toolbox.torch import SAEConfig, VisionModelConfig


@dataclass
class ClassifierConfig:
    """Stage ``classifier``: train the model to explain.

    Attributes:
        out: Output folder (required).
        dataset: Registered dataset: ``clevr_hans`` or ``folder``.
        data_root: Data folder; defaults to the dataset's registered one.
        classes: Keep only these classes (names, e.g. ``["class 0","class 1"]``); empty: all of them
            (the stage fills in the names).
        model: The classifier (``toolbox.torch.VisionModelConfig``; any timm model name).
            ``n_classes`` is set from the data. Images are resized to the model's input size.
        epochs: Training epochs.
        optim: Optimizer (``toolbox.OptimizerConfig``); ``lr`` is the head's learning rate, the
            schedule applies to the backbone's too.
        backbone_lr: Learning rate of the backbone; 0 keeps it frozen (only the head is trained).
        precision: Training precision: ``"bf16"``, ``"fp16"`` (with loss scaling) or ``"fp32"``.
        grad_checkpointing: Recompute activations in the backward pass instead of storing them
            (less memory, slower; timm models that support it).
        batch_size: Images per batch.
        num_workers: Loader worker processes.
        seed: Random seed.
    """

    out: str = ""
    dataset: str = "clevr_hans"
    data_root: str | None = "/home/voigt/share/CLEVR-Hans3"
    classes: list[str] | None = None
    model: VisionModelConfig = field(
        default_factory=lambda: VisionModelConfig(name="vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True))
    epochs: int = 10
    optim: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(
        name="adamw", lr=1e-3, weight_decay=0.05, schedule=ScheduleConfig(name="cosine", warmup_steps=300)))
    backbone_lr: float = 1e-5
    precision: str = "bf16"
    grad_checkpointing: bool = False
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 0


@dataclass
class ConceptConfig:
    """Stage ``concepts``: train SAEs on the classifier's patch activations at some layers.

    Stage 2a warm-starts each SAE on cached patch activations (`steps`, fast); Stage 2b optionally
    fine-tunes it end-to-end (`e2e_epochs > 0`) by hard-replacing the layer's spatial tokens in the
    frozen classifier and matching its own logits (KL + centered-logit MSE, no ground-truth labels).

    Attributes:
        model: Folder of a trained classifier (the positional argument).
        out: Output folder (required).
        layers: The layers whose outputs the SAEs decompose, one vector per patch (for a CNN e.g.
            ``layer4``).
        shared: One SAE for all layers, trained on the vectors of all of them (the layers must have
            the same width); otherwise one SAE per layer.
        sae: The SAE (``toolbox.torch.SAEConfig``; ``matryoshka`` for the Matryoshka loss); ``d_in``
            is set from the layer, and ``dead_after`` is capped at the number of training vectors.
        steps: Warm-start SAE training steps on cached activations (0 skips warm-start; requires
            ``sae.checkpoint_path``).
        batch_size: Activation vectors per warm-start step.
        optim: Warm-start SAE optimizer.
        e2e_epochs: End-to-end fine-tuning epochs through the frozen classifier (0 disables e2e).
        e2e_batch_size: Images per end-to-end step.
        e2e_lr: Learning rate for end-to-end fine-tuning (Adam with cosine decay).
        recon_coef: Weight on normalized reconstruction loss (FVU, plus Matryoshka prefixes).
        kl_coef: Weight on temperature-scaled KL divergence to the frozen classifier's predictions.
        logit_coef: Weight on MSE between centered SAE-replaced logits and unmodified logits.
        kl_temp: Softmax temperature for the KL term (softens confident training predictions).
        precision: Precision for the frozen classifier forward/backward during e2e (``"bf16"``,
            ``"fp16"``, or ``"fp32"``); the SAE itself always runs in fp32.
        seed: Random seed.
    """

    model: str = ""
    out: str = ""
    layers: list[str] = field(default_factory=lambda: ["blocks.8"])
    shared: bool = False
    sae: SAEConfig = field(default_factory=lambda: SAEConfig(
        d_in=0, n_latents=1024, activation="topk", k=8, aux_k=32, dead_after=200000, matryoshka=[64, 256]
    ))
    steps: int = 20000
    batch_size: int = 1024
    optim: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(name="adam", lr=1e-3))
    e2e_epochs: int = 10
    e2e_batch_size: int = 32
    e2e_lr: float = 3e-4
    recon_coef: float = 1.0
    kl_coef: float = 1.0
    logit_coef: float = 0.1
    kl_temp: float = 2.0
    precision: str = "bf16"
    seed: int = 0


@dataclass
class Config:
    """All stages (``config.yaml``; stage ``all`` runs them in order).

    Attributes:
        out: Output folder of the run (required for ``all``): the classifier goes to ``out``, the
            concepts to ``out/concepts``.
        classifier: Settings of the ``classifier`` stage.
        concepts: Settings of the ``concepts`` stage.
    """

    out: str = ""
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    concepts: ConceptConfig = field(default_factory=ConceptConfig)
