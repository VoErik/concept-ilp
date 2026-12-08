"""Settings of the stages, as dataclasses (YAML and ``key=value`` overrides via `toolbox.config`).

Each stage writes its settings to ``config.yaml`` in its output folder, so every run folder says
how it was made, and later stages (and the notebook) restore the earlier ones from there.
"""

from dataclasses import dataclass, field

from toolbox.optim import OptimizerConfig


@dataclass
class ClassifierConfig:
    """Stage ``classifier``: train the model to explain.

    Attributes:
        out: Output folder (required).
        dataset: Registered dataset: ``clevr_hans`` or ``folder``.
        data_root: Data folder; defaults to the dataset's registered one.
        classes: Keep only these classes (names, e.g. ``["class 0","class 1"]``); empty: all of them
            (the stage fills in the names).
        backbone: Any timm model name.
        img_size: Input size.
        pretrained: Start from pretrained weights.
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
    backbone: str = "vit_small_patch14_dinov2.lvd142m"
    img_size: int = 224
    pretrained: bool = True
    epochs: int = 30
    optim: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(name="adamw", lr=1e-3))
    backbone_lr: float = 0.0
    batch_size: int = 64
    num_workers: int = 4
    seed: int = 0


@dataclass
class ConceptConfig:
    """Stage ``concepts``: train an SAE on the classifier's region activations.

    Attributes:
        model: Folder of a trained classifier (the positional argument).
        out: Output folder (required).
        n_concepts: SAE latents.
        k: Active concepts per region (``topk``; on average for ``batchtopk``).
        activation: SAE activation, ``topk`` (exactly k per region: "on" is a natural binary
            concept), ``batchtopk`` or ``relu`` (see ``toolbox.torch.sae``).
        aux_k: Dead latents in the auxiliary loss against dead concepts (0: off).
        steps: SAE training steps.
        batch_size: Activation vectors per step.
        optim: SAE optimizer.
        seed: Random seed.
    """

    model: str = ""
    out: str = ""
    n_concepts: int = 1024
    k: int = 8
    activation: str = "topk"
    aux_k: int = 0
    steps: int = 20000
    batch_size: int = 1024
    optim: OptimizerConfig = field(default_factory=lambda: OptimizerConfig(name="adam", lr=1e-3))
    seed: int = 0


@dataclass
class ILPConfig:
    """Stage ``ilp``: learn first-order rules over entities with Popper, one program per class.

    Attributes:
        concepts: Folder of a concept run (the positional argument).
        out: Subfolder of the concept run for the results.
        entities: What the rules quantify over (see ``entities.py``): ``grid`` (blocks of pool x pool
            cells), ``tokens`` (segments of the classifier's own concept-site tokens) or ``scene``
            (CLEVR-Hans: the scene files' objects, an oracle upper bound).
        pool: ``grid``: cells per block side (1: single cells).
        scale: ``tokens``: segment granularity (larger: larger segments).
        min_size: ``tokens``: minimum segment size in cells.
        cover: A concept holds for an entity if on in more than this share of its cells (0: any cell).
        attended: Facts only for the attended entities, the fewest holding this share of the
            classifier's attention (1: all entities). Default: 0.5 for ``grid`` (many small
            entities), 1 for ``tokens`` and ``scene`` (a few objects, and a rule may need all of them).
        concepts_per_class: Concepts selected per class.
        selection: ``causal`` (jointly, by their effect on the classifier) or ``frequency`` (the
            most class-specific ones).
        min_share: Causal selection: test concepts on in attended cells (half the attention) of at least this share
            of the training images.
        views: Augmented views per training image as extra examples (0: none; ignored without
            augmentation and with ``tokens`` or ``scene`` entities).
        relations: Entity relations and positions, from ``adjacent above left`` and
            ``left_half right_half`` (CLEVR-Hans7: all of them).
        max_examples: Examples per class's Popper task (a random sample, at most half positives).
        jobs: Classes searched in parallel (one process each).
        timeout: Popper search time per class (seconds).
        max_vars: Popper: variables per clause (the image plus entities).
        max_body: Popper: body literals per clause.
        max_rules: Clauses per program (and rules per class of the propositional baseline).
        sparsity: Propositional baseline's rule-length penalty.
        steps: Propositional baseline's training steps.
    """

    concepts: str = ""
    out: str = "ilp"
    entities: str = "grid"
    pool: int = 2
    scale: float = 1.0
    min_size: int = 2
    cover: float = 0.0
    attended: float | None = None
    concepts_per_class: int = 5
    selection: str = "causal"
    min_share: float = 0.05
    views: int = 4
    relations: list[str] = field(default_factory=lambda: ["adjacent", "above"])
    max_examples: int = 1000
    jobs: int = 4
    timeout: int = 600
    max_vars: int = 5
    max_body: int = 6
    max_rules: int = 2
    sparsity: float = 0.1
    steps: int = 6000


@dataclass
class CorrectConfig:
    """Stage ``correct``: fine-tune the classifier so that it no longer relies on flagged concepts.

    Attributes:
        concepts: Folder of a concept run (the positional argument; with an ilp run for ``oracle``).
        out: Output folder for the corrected classifier (required).
        flag: Indices of the concepts the classifier should not use, e.g. ``[430,138]``.
        oracle: CLEVR-Hans: instead flag the explanation's concepts that encode a training
            confounder (a simulated user who knows the true rules).
        explanation: ``oracle``: the ilp run (its ``out`` subfolder of the concept run) to look at.
        epochs: Passes over the training images.
        lr: Learning rate (AdamW).
        weight: Weight of the invariance term.
    """

    concepts: str = ""
    out: str = ""
    flag: list[int] | None = None
    oracle: bool = False
    explanation: str = "ilp"
    epochs: int = 5
    lr: float = 1e-4
    weight: float = 1.0
