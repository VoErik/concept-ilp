from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

import clevr
from concepts import concept_edit, concept_gradients, describe_concepts, gradient_concepts, mean_activations
from utils import load_concepts
from viz import IMAGENET_MEAN, IMAGENET_STD, show_concept, show_concept_maps


def concept_descriptions(data, outputs):
    """Per concept a description: the objects it fires on for CLEVR-Hans with scene files
    (`clevr.describe_concepts`), else the classes it fires on (`concepts.describe_concepts`)."""
    if data.name == "clevr_hans":
        objects = clevr.load_scene_objects(data.test)
        if objects is not None:
            return clevr.describe_concepts(clevr.concept_objects(outputs["test"], objects, outputs["test"]["grid"]))
    return describe_concepts(outputs["test"], data.classes)


@dataclass
class Explanation:
    """One image's prediction and concepts, unedited (``before``) and with ``ablated`` concepts
    edited (``after``; the same as ``before`` when nothing is edited).

    Attributes:
        image (torch.Tensor): ``[3, H, W]`` normalized image.
        label (int | None): True class, if known.
        before (dict): `concepts.concept_gradients` output of the unedited image.
        after (dict): The same with the edit.
        ablated (list[int]): Edited concepts.
        mode (str): ``"zero"`` or ``"mean"``.
        classes (list[str]): Class names.
        descriptions (list[str]): Per concept a description.
        mean (tuple): Normalization mean.
        std (tuple): Normalization std.
    """

    image: torch.Tensor
    label: int | None
    before: dict
    after: dict
    ablated: list
    mode: str
    classes: list
    descriptions: list
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD

    @property
    def original(self):
        """``{class: probability}`` without the edit."""
        return dict(zip(self.classes, self.before["logits"][0].softmax(-1).tolist()))

    @property
    def probabilities(self):
        """``{class: probability}`` with the edit."""
        return dict(zip(self.classes, self.after["logits"][0].softmax(-1).tolist()))

    @property
    def prediction(self):
        """Predicted class with the edit."""
        return self.classes[int(self.after["logits"][0].argmax())]

    @property
    def target(self):
        """Class whose gradient gives the attributions."""
        return self.classes[int(self.after["target"][0])]

    def concepts(self, top=None, positive=False):
        """The concepts on in the (edited) image and the edited ones, by attribution, largest first.

        Args:
            top (int, optional): Keep only the first ``top``.
            positive (bool): Keep only concepts with positive attribution (evidence for the target).

        Returns:
            list[dict]: Per concept ``concept``, ``activation`` (strongest patch), ``attribution``
            (gradient x activation of the target's log probability, summed over the patches),
            ``attribution_before`` (the same without the edit), ``patches`` (number of patches it is
            on in) and ``description``.
        """
        now, then = gradient_concepts(self.after, 0, top=0), gradient_concepts(self.before, 0, top=0)
        patches = (self.after["latents"][0] > 0).sum(0)
        order = sorted(set(now["active"]) | set(self.ablated), key=lambda c: -now["attribution"][c].item())
        rows = [{"concept": c, "activation": now["strength"][c].item(), "attribution": now["attribution"][c].item(),
                 "attribution_before": then["attribution"][c].item(), "patches": int(patches[c]),
                 "description": self.descriptions[c]} for c in order]
        rows = [r for r in rows if r["attribution"] > 0] if positive else rows
        return rows[:top]

    def where(self, concept, edited=True):
        """``[rows, cols]`` activation of a concept per patch (0 where off), with or without the edit."""
        grads = self.after if edited else self.before
        rows, cols = grads["grid"]
        return grads["latents"][0][:, concept].view(rows, cols)

    def show(self, top=7, concepts=None, ncols=4, edited=True):
        """Plot the image's positive attribution per patch and where concepts are on.

        Args:
            top (int): Number of concepts with the largest positive attribution to show.
            concepts (Sequence[int], optional): Concepts to show instead.
            ncols (int): Panels per row.
            edited (bool): With the edit (else without).

        Returns:
            matplotlib.figure.Figure: See `viz.show_concept_maps`.
        """
        grads = self.after if edited else self.before
        if concepts is None:
            ranked = gradient_concepts(grads, 0, top=0)
            concepts = sorted((c for c in ranked["active"] if ranked["attribution"][c] > 0),
                              key=lambda c: -ranked["attribution"][c].item())[:top]
        header = f"label {self.classes[self.label]}" if self.label is not None else None
        if self.ablated and edited:
            header = (f"{header}, " if header else "") + f"{len(self.ablated)} concepts {self.mode}-ablated"
        return show_concept_maps(self.image, grads, list(concepts), 0, header, None, self.mean, self.std, ncols,
                                 self.descriptions, self.classes)

    def __repr__(self, top=10):
        probs = " ".join(f"{k} {v:.3f}" for k, v in self.original.items())
        lines = [f"label {self.classes[self.label] if self.label is not None else '?'}, prediction "
                 f"{self.classes[int(self.before['logits'][0].argmax())]} ({probs})"]
        if self.ablated:
            probs = " ".join(f"{k} {v:.3f}" for k, v in self.probabilities.items())
            lines.append(f"{self.mode}-ablating {self.ablated}: prediction {self.prediction} ({probs})")
        rows = self.concepts()
        lines.append(f"{len(rows)} concepts; attribution to log p({self.target}):")
        lines.append(f"{'concept':>8} {'act':>7} {'attr':>9} {'before':>9} {'patches':>7}  description")
        lines += [f"{r['concept']:>8} {r['activation']:>7.3f} {r['attribution']:>+9.4f} "
                  f"{r['attribution_before']:>+9.4f} {r['patches']:>7}  {r['description']}" for r in rows[:top]]
        return "\n".join(lines)


class Explorer:
    """Prediction, concepts and concept edits of single images, for interactive use.

    ``ex(image)`` explains an image (a test index, a path, a PIL image or a normalized tensor);
    ``ex(image, ablate=[...], mode="mean")`` edits concepts first. See `Explanation`.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        data (data.Data): The dataset with the classifier's transforms.
        outputs (dict): ``train`` and ``test`` `concepts.encode_dataset` outputs.
        layer (str): The concept site.
        descriptions (list[str], optional): Per concept a description; defaults to
            `concept_descriptions`.
    """

    def __init__(self, model, sae, data, outputs, layer, descriptions=None):
        self.model, self.sae, self.data, self.outputs, self.layer = model, sae, data, outputs, layer
        self.classes = list(data.classes)
        self.means = mean_activations(outputs["train"], sae.cfg.n_latents)
        self.descriptions = descriptions if descriptions is not None else concept_descriptions(data, outputs)

    @classmethod
    def from_run(cls, concept_dir, dev=None):
        """An explorer of a concept run (see `utils.load_concepts`)."""
        cfg, model, sae, data, outputs = load_concepts(concept_dir, dev)
        return cls(model, sae, data, outputs, cfg.layer)

    def load(self, image):
        """``(x [3, H, W], label or None)`` of a test index, a path, a PIL image or a normalized tensor."""
        if isinstance(image, torch.Tensor):
            return image, None
        if isinstance(image, int):
            return self.data.view("test")[image]
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        return self.data.eval_transform(image.convert("RGB")), None

    def __call__(self, image, target=None, ablate=(), mode="zero"):
        """Explain one image, optionally with concepts ablated.

        Args:
            image (int | str | Path | PIL.Image.Image | torch.Tensor): See `load`.
            target (int | str, optional): Class (index or name) whose log probability is
                differentiated; defaults to the predicted one (after the edit).
            ablate (Sequence[int]): Concepts to set to 0 (``mode="zero"``) or to their mean
                activation over the training patches (``mode="mean"``) in every patch.
            mode (str): ``"zero"`` or ``"mean"``.

        Returns:
            Explanation: Prediction and concepts with and without the edit.
        """
        if mode not in ("zero", "mean"):
            raise ValueError(f"mode must be 'zero' or 'mean', not {mode!r}")
        x, label = self.load(image)
        target = [self.classes.index(target) if isinstance(target, str) else target] if target is not None else None
        before = concept_gradients(self.model, self.sae, x[None], self.layer, target)
        after = before
        ablate = [int(c) for c in ablate]
        if ablate:
            edit = concept_edit(self.model, self.sae, ablate, self.means if mode == "mean" else None)
            with self.model.intervene({self.layer: edit}):
                after = concept_gradients(self.model, self.sae, x[None], self.layer, target)
        return Explanation(x.cpu(), label, before, after, ablate, mode, self.classes, self.descriptions,
                           self.data.mean, self.data.std)

    def concept(self, concept, k=8, split="test", ncols=8):
        """The ``k`` images of a split where a concept is strongest, with where it is on
        (`viz.show_concept`)."""
        return show_concept(self.data.view(split), self.outputs[split], concept, k, self.data.mean, self.data.std,
                            ncols, self.descriptions[concept])
