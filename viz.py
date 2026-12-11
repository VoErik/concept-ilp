import math

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from concepts import patch_concepts
from rules import predicate


def denormalize(images, mean, std):
    """``[B, 3, H, W]`` normalized images back in ``[0, 1]`` on the CPU."""
    mean = torch.as_tensor(mean).view(1, -1, 1, 1)
    std = torch.as_tensor(std).view(1, -1, 1, 1)
    return (images.detach().float().cpu() * std + mean).clamp(0, 1)


def overlay(ax, grid_map, w, h, dim=0.55, outline=0.2):
    """Dim an image where a patch map is low and outline where it is above ``outline`` times its maximum."""
    m = grid_map.float().clamp(min=0)
    m = m / m.max() if m.max() > 0 else m
    m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
    shade = torch.zeros(h, w, 4)
    shade[..., 3] = dim * (1 - m.sqrt())
    ax.imshow(shade.numpy(), extent=(0, w, h, 0))
    if 0 < outline < m.max():
        lines = ax.contour(torch.arange(w) + 0.5, torch.arange(h) + 0.5, m.numpy(), levels=[outline],
                           colors="white", linewidths=1.0)
        lines.set_path_effects([pe.withStroke(linewidth=2.2, foreground="black", alpha=0.6)])
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)


def show_images(images, maps=None, titles=None, ncols=8, size=2.0, suptitle=None):
    """Plot ``[B, 3, H, W]`` images in ``[0, 1]`` in a grid, each with an optional ``[rows, cols]`` patch map."""
    n = len(images)
    ncols = max(1, min(ncols, n))
    fig, axes = plt.subplots(math.ceil(n / ncols), ncols, figsize=(ncols * size, math.ceil(n / ncols) * (size + 0.5)),
                             squeeze=False, layout="constrained")
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        _, h, w = images[i].shape
        ax.imshow(images[i].permute(1, 2, 0).numpy())
        if maps is not None and maps[i] is not None:
            overlay(ax, maps[i], w, h)
        if titles is not None:
            ax.set_title(titles[i], fontsize=7)
    if suptitle:
        fig.suptitle(suptitle)
    plt.close(fig)
    return fig


def show_concept(model, sae, data, out, layer, concept, k=8, split="test", ncols=8):
    """The ``k`` images of a split where a concept is strongest, each with where it is on.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): The layer's SAE.
        data (data.Data): The dataset.
        out (dict): `concepts.encode` output on ``split``.
        layer (str): The layer.
        concept (int): The concept.
        k (int): Number of images.
        split (str): The split of ``out``.
        ncols (int): Images per row.
    """
    top = out["strength"][layer][:, concept].float().topk(k)
    index = top.indices.tolist()
    x = data.images(split, index)
    z, grid = patch_concepts(model, sae, x, layer)
    predicted = out["logits"].argmax(-1)
    titles = [f"{split} {i}: {a:.2f} | {data.classes[predicted[i]]}" for i, a in zip(index, top.values.tolist())]
    return show_images(denormalize(x, data.mean, data.std), z[..., concept].view(-1, *grid), titles, ncols,
                       suptitle=predicate(layer, concept))


def show_image(model, saes, data, out, index, concepts=None, top=7, split="test", ncols=8):
    """One image, then where each of its concepts is on: by default those with the largest attribution
    to the predicted class over all layers of ``out``.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        saes (dict[str, toolbox.torch.SparseAutoencoder]): SAE per layer.
        data (data.Data): The dataset.
        out (dict): `concepts.encode` output on ``split``.
        index (int): The image.
        concepts (Sequence[tuple[str, int]], optional): ``(layer, concept)`` pairs to show.
        top (int): Number of concepts if ``concepts`` is not given.
        split (str): The split of ``out``.
        ncols (int): Panels per row.
    """
    if concepts is None:
        ranked = [(out["attribution"][layer][index, c].item(), layer, c) for layer in out["attribution"]
                  for c in out["attribution"][layer][index].topk(top).indices.tolist()]
        concepts = [(layer, c) for _, layer, c in sorted(ranked, reverse=True)[:top]]
    x = data.images(split, [index])
    maps, titles = [None], [f"{split} {index}: {data.classes[out['labels'][index]]} / "
                            f"{data.classes[out['logits'][index].argmax()]}"]
    codes = {layer: patch_concepts(model, saes[layer], x, layer) for layer in {layer for layer, _ in concepts}}
    for layer, c in concepts:
        z, grid = codes[layer]
        maps.append(z[0, :, c].view(grid))
        titles.append(f"{predicate(layer, c)} | {out['strength'][layer][index, c]:.2f} | "
                      f"attr {out['attribution'][layer][index, c]:.2g}")
    images = denormalize(x, data.mean, data.std).expand(len(maps), -1, -1, -1)
    return show_images(images, maps, titles, ncols)
