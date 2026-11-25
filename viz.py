"""Simple image-grid plots for inspecting data, predictions and SAE concepts.

Every function returns a matplotlib `Figure`: notebooks display it automatically,
scripts can call `fig.savefig(path)`.
"""

import math
import textwrap
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def denormalize(
    images: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Undo `transforms.Normalize` on a `[B, C, H, W]` batch and clamp to [0, 1]."""
    images = images.detach().float().cpu()
    mean_t = torch.as_tensor(mean, dtype=images.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, dtype=images.dtype).view(1, -1, 1, 1)
    return (images * std_t + mean_t).clamp(0.0, 1.0)


def show_images(
    images: torch.Tensor,
    titles: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    ncols: int = 8,
    size: float = 2.0,
    suptitle: Optional[str] = None,
) -> Figure:
    """Plot a `[B, C, H, W]` batch with values in [0, 1] as a grid, one title per image."""
    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * size, nrows * (size + 0.4)), squeeze=False
    )
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(images[i].permute(1, 2, 0).numpy())
        if titles is not None:
            style = {"color": colors[i]} if colors is not None else {}
            ax.set_title(textwrap.fill(titles[i], 20), fontsize=8, **style)
    if suptitle is not None:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def _label(idx: int, class_names: Optional[Sequence[str]]) -> str:
    if class_names is not None and 0 <= idx < len(class_names):
        return class_names[idx]
    return str(idx)


def show_batch(
    images: torch.Tensor,
    labels: Optional[torch.Tensor | Sequence[int]] = None,
    class_names: Optional[Sequence[str]] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    max_items: Optional[int] = None,
    ncols: int = 8,
) -> Figure:
    """Plot a normalized batch as produced by a DataLoader, titled with class names."""
    images = denormalize(images[:max_items], mean, std)
    titles = None
    if labels is not None:
        titles = [_label(int(y), class_names) for y in list(labels)[: len(images)]]
    return show_images(images, titles, ncols=ncols)


def show_samples(
    dataset: Dataset,
    indices: Sequence[int],
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    ncols: int = 8,
) -> Figure:
    """Plot fixed dataset items by index, so the same images show up on every run.

    Use a dataset with the eval transform to see what the classifier sees at test time.
    """
    items = [dataset[int(i)] for i in indices]
    images = torch.stack([img for img, _ in items])
    labels = [int(y) for _, y in items]
    return show_batch(images, labels, getattr(dataset, "classes", None), mean, std, ncols=ncols)


def show_predictions(
    images: torch.Tensor,
    targets: torch.Tensor | Sequence[int],
    preds: torch.Tensor | Sequence[int],
    class_names: Optional[Sequence[str]] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    max_items: Optional[int] = None,
    ncols: int = 8,
) -> Figure:
    """Plot images titled `true / pred`, green when correct and red when wrong."""
    images = denormalize(images[:max_items], mean, std)
    pairs = list(zip(list(targets), list(preds)))[: len(images)]
    titles, colors = [], []
    for t, p in pairs:
        t, p = int(t), int(p)
        titles.append(f"{_label(t, class_names)} / {_label(p, class_names)}")
        colors.append("green" if t == p else "red")
    return show_images(images, titles, colors, ncols=ncols)


def show_concept(
    dataset: Dataset,
    activations: torch.Tensor,
    latent: int,
    k: int = 8,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    ncols: int = 8,
) -> Figure:
    """Plot the `k` dataset images that most strongly activate SAE latent `latent`.

    `activations` is `[N, n_latents]`, with row `i` belonging to `dataset[i]`
    (compute it with an unshuffled loader and the eval transform).
    """
    acts = activations[:, latent].detach().float().cpu()
    top = torch.topk(acts, k=min(k, len(acts)))
    items = [dataset[int(i)] for i in top.indices]
    images = denormalize(torch.stack([img for img, _ in items]), mean, std)
    class_names = getattr(dataset, "classes", None)
    titles = [
        f"{a:.2f} | {_label(int(y), class_names)}"
        for a, (_, y) in zip(top.values.tolist(), items)
    ]
    return show_images(images, titles, ncols=ncols, suptitle=f"Concept {latent}")
