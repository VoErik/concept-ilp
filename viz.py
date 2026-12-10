import math
import textwrap

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from concepts import active_concepts, gradient_concepts, patch_map

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"
DIM = 0.55
OUTLINE = 0.2


def denormalize(images, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Undo ``transforms.Normalize``.

    Args:
        images (torch.Tensor): ``[B, C, H, W]`` normalized images.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.

    Returns:
        torch.Tensor: ``[B, C, H, W]`` images in ``[0, 1]`` on the CPU.
    """
    images = images.detach().float().cpu()
    mean_t = torch.as_tensor(mean, dtype=images.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, dtype=images.dtype).view(1, -1, 1, 1)
    return (images * std_t + mean_t).clamp(0.0, 1.0)


def show_images(images, titles=None, colors=None, ncols=8, size=2.0, suptitle=None, maps=None, points=None):
    """Plot images in a grid, optionally with heatmaps and keypoints on top.

    Args:
        images (torch.Tensor): ``[B, C, H, W]`` images in ``[0, 1]``.
        titles (Sequence[str], optional): One title per image.
        colors (Sequence[str], optional): One title color per image.
        ncols (int): Images per row.
        size (float): Size of each image in inches.
        suptitle (str, optional): Figure title.
        maps (Sequence[torch.Tensor | None], optional): Per image a ``[rows, cols]`` map, e.g. of
            a concept's activations, or None for no overlay (see `overlay`).
        points (list, optional): Per image a list of ``(x, y, label)`` to mark, in pixels.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * (size + 0.7)), squeeze=False,
                             layout="constrained")
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        _, h, w = images[i].shape
        ax.imshow(images[i].permute(1, 2, 0).numpy())
        if maps is not None and maps[i] is not None:
            overlay(ax, maps[i], w, h)
        if points is not None:
            for x, y, label in points[i]:
                ax.plot(x, y, "o", ms=4, mec="black", mfc="cyan")
                ax.annotate(label, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=6, color="cyan")
        if titles is not None:
            style = {"color": colors[i]} if colors is not None else {}
            ax.set_title(_wrap(titles[i]), fontsize=7, **style)
    if suptitle is not None:
        fig.suptitle(suptitle)
    plt.close(fig)  # shown once by the notebook's display, not again by the inline backend
    return fig


def overlay(ax, grid_map, w, h, dim=DIM, outline=OUTLINE):
    """Dim an image where a map is low and outline where it is high.

    The map is scaled to its maximum and upsampled smoothly to the image; negative values count as
    0. The image keeps its brightness at the maximum and is darkened by ``dim`` where the map is 0
    (square-root falloff, so weak activations stay visible). A white line with a dark edge encloses
    the region above ``outline`` times the maximum.

    Args:
        ax (matplotlib.axes.Axes): Axes showing the image.
        grid_map (torch.Tensor): ``[rows, cols]`` map over the patch grid.
        w (int): Image width in pixels.
        h (int): Image height in pixels.
        dim (float): Darkening where the map is 0, from 0 (none) to 1 (black).
        outline (float | None): Outline level relative to the maximum; None for no outline.
    """
    m = grid_map.detach().float().cpu().clamp(min=0)
    m = m / m.max() if m.max() > 0 else m
    m = F.interpolate(m[None, None], size=(h, w), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
    shade = torch.zeros(h, w, 4)
    shade[..., 3] = dim * (1 - m.sqrt())
    ax.imshow(shade.numpy(), extent=(0, w, h, 0))
    if outline is not None and 0 < outline < m.max():
        lines = ax.contour(torch.arange(w) + 0.5, torch.arange(h) + 0.5, m.numpy(), levels=[outline],
                           colors="white", linewidths=1.0)
        lines.set_path_effects([pe.withStroke(linewidth=2.2, foreground="black", alpha=0.6)])
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)


def _wrap(text, width=26, max_lines=5):
    """Wrap each line of ``text`` to ``width`` characters, keeping at most ``max_lines`` lines."""
    lines = [wrapped for line in text.split("\n") for wrapped in (textwrap.wrap(line, width) or [""])]
    return "\n".join(lines[:max_lines - 1] + ([" ".join(lines[max_lines - 1:])[:width - 3] + "..."]
                                              if len(lines) > max_lines else lines[max_lines - 1:]))


def _label(idx, class_names):
    """Class name of ``idx`` if available, otherwise the index as text."""
    if class_names is not None and 0 <= idx < len(class_names):
        return class_names[idx]
    return str(idx)


def show_batch(images, labels=None, class_names=None, mean=IMAGENET_MEAN, std=IMAGENET_STD, max_items=None, ncols=8):
    """Plot a normalized batch as produced by a DataLoader, titled with class names.

    Args:
        images (torch.Tensor): ``[B, C, H, W]`` normalized images.
        labels (Sequence[int], optional): Labels to show as titles.
        class_names (Sequence[str], optional): Names for the labels.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        max_items (int, optional): Show only the first ``max_items`` images.
        ncols (int): Images per row.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    images = denormalize(images[:max_items], mean, std)
    titles = None
    if labels is not None:
        titles = [_label(int(y), class_names) for y in list(labels)[: len(images)]]
    return show_images(images, titles, ncols=ncols)


def show_samples(dataset, indices, mean=IMAGENET_MEAN, std=IMAGENET_STD, ncols=8):
    """Plot fixed dataset items by index, so the same images show up on every run.

    Use a dataset with the eval transform to see what the classifier sees at test time.

    Args:
        dataset (Dataset): Dataset returning ``(image, label)``; ``.classes`` is used if present.
        indices (Sequence[int]): Items to show.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Images per row.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    items = [dataset[int(i)] for i in indices]
    images = torch.stack([img for img, _ in items])
    labels = [int(y) for _, y in items]
    return show_batch(images, labels, getattr(dataset, "classes", None), mean, std, ncols=ncols)


def show_predictions(images, targets, preds, class_names=None, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                     max_items=None, ncols=8):
    """Plot images titled ``true / predicted``, green when correct and red when wrong.

    Args:
        images (torch.Tensor): ``[B, C, H, W]`` normalized images.
        targets (Sequence[int]): True labels.
        preds (Sequence[int]): Predicted labels.
        class_names (Sequence[str], optional): Names for the labels.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        max_items (int, optional): Show only the first ``max_items`` images.
        ncols (int): Images per row.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    images = denormalize(images[:max_items], mean, std)
    pairs = list(zip(list(targets), list(preds)))[: len(images)]
    titles, colors = [], []
    for t, p in pairs:
        t, p = int(t), int(p)
        titles.append(f"{_label(t, class_names)} / {_label(p, class_names)}")
        colors.append("green" if t == p else "red")
    return show_images(images, titles, colors, ncols=ncols)


def _maps(out, concept, indices):
    """``[len(indices), rows, cols]`` heatmaps of ``concept``."""
    rows, cols = out["grid"]
    return patch_map(out, concept)[indices].view(-1, rows, cols)


def show_concept(dataset, out, concept, k=8, mean=IMAGENET_MEAN, std=IMAGENET_STD, ncols=8, description=None):
    """Plot the ``k`` images that most strongly activate a concept, with where it is on.

    Args:
        dataset (Dataset): The dataset ``out`` was computed on (unshuffled, eval transform).
        out (dict): Output of `concepts.encode_dataset` on ``dataset``.
        concept (int): Concept index.
        k (int): Number of images.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Images per row.
        description (str, optional): Shown in the figure title, e.g. from `concepts.describe_concepts`.

    Returns:
        matplotlib.figure.Figure: The figure; titles show activation and class.
    """
    top = torch.topk(out["strength"][:, concept].float(), k=min(k, len(out["strength"])))
    items = [dataset[int(i)] for i in top.indices]
    images = denormalize(torch.stack([img for img, _ in items]), mean, std)
    class_names = getattr(dataset, "classes", None)
    titles = [f"{a:.2f} | {_label(int(y), class_names)}" for a, (_, y) in zip(top.values.tolist(), items)]
    title = f"Concept {concept}" + (f": {textwrap.shorten(description, 110)}" if description else "")
    return show_images(images, titles, ncols=ncols, suptitle=title, maps=_maps(out, concept, top.indices))


def show_active_concepts(dataset, out, index, top=8, mean=IMAGENET_MEAN, std=IMAGENET_STD, ncols=8,
                         descriptions=None):
    """Plot one image's strongest active concepts, each over the image where it is on.

    Args:
        dataset (Dataset): The dataset ``out`` was computed on (unshuffled, eval transform).
        out (dict): Output of `concepts.encode_dataset` on ``dataset``.
        index (int): The image.
        top (int): Number of concepts (strongest first, see `concepts.active_concepts`).
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Panels per row.
        descriptions (Sequence[str], optional): Per concept a description for its panel title.

    Returns:
        matplotlib.figure.Figure: The image, then one panel per concept.
    """
    image, label = dataset[int(index)]
    shown = active_concepts(out, int(index))[:top]
    images = denormalize(image[None], mean, std).expand(len(shown) + 1, -1, -1, -1)
    titles = [f"image {index} | {_label(int(label), getattr(dataset, 'classes', None))}"]
    titles += [f"c{c} {a:.2f}" + (f": {descriptions[c]}" if descriptions is not None else "") for c, a in shown]
    rows, cols = out["grid"]
    maps = [None] + [patch_map(out, c)[int(index)].view(rows, cols) for c, _ in shown]
    return show_images(images, titles, ncols=ncols, suptitle=f"Image {index}: its {len(shown)} strongest concepts",
                       maps=maps)


def show_concept_maps(image, grads, concepts, i=0, header=None, suptitle=None, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                      ncols=8, descriptions=None, class_names=None):
    """Plot an image with its total positive attribution per patch, then where each concept is on.

    Args:
        image (torch.Tensor): ``[3, H, W]`` normalized image.
        grads (dict): `concepts.concept_gradients` output for a batch containing the image.
        concepts (Sequence[int]): Concepts to show, one panel each.
        i (int): The image in the batch of ``grads``.
        header (str, optional): First line of the first panel's title.
        suptitle (str, optional): Figure title.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Panels per row.
        descriptions (Sequence[str], optional): Per concept a description for its panel title.
        class_names (Sequence[str], optional): Class names.

    Returns:
        matplotlib.figure.Figure: Titles give the class whose gradient is used and each concept's
        activation (strongest patch) and attribution (summed over the patches).
    """
    ranked = gradient_concepts(grads, i, top=0)
    rows, cols = grads["grid"]
    target = int(grads["target"][i])
    prob = grads["logits"][i].softmax(-1)[target].item()
    images = denormalize(image[None], mean, std).expand(len(concepts) + 1, -1, -1, -1)
    titles = [(f"{header}\n" if header else "") + f"gradient of {_label(target, class_names)} (p={prob:.2f})"]
    titles += [f"c{c} act {ranked['strength'][c]:.2f} attr {ranked['attribution'][c]:+.3g}"
               + (f": {descriptions[c]}" if descriptions is not None else "") for c in concepts]
    maps = [grads["attribution"][i].clamp(min=0).sum(-1).view(rows, cols)]
    maps += [grads["latents"][i][:, c].view(rows, cols) for c in concepts]
    return show_images(images, titles, ncols=ncols, suptitle=suptitle, maps=maps)


def show_gradient_concepts(dataset, grads, index, i=0, top=7, mean=IMAGENET_MEAN, std=IMAGENET_STD, ncols=8,
                           descriptions=None):
    """Plot one image's active concepts that the gradient of its class points to, where they are on.

    Args:
        dataset (Dataset): Dataset of the image (eval transform), for its label and class names.
        grads (dict): `concepts.concept_gradients` output for a batch containing the image.
        index (int): The image's index in ``dataset`` (for titles and its label).
        i (int): The image in the batch of ``grads``.
        top (int): Number of concepts to show (see `concepts.gradient_concepts`, ``both``).
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Panels per row.
        descriptions (Sequence[str], optional): Per concept a description for its panel title.

    Returns:
        matplotlib.figure.Figure: See `show_concept_maps`.
    """
    image, label = dataset[int(index)]
    classes = getattr(dataset, "classes", None)
    ranked = gradient_concepts(grads, i, top=max(top, 20))
    target = _label(int(grads["target"][i]), classes)
    title = (f"Image {index}: {len(ranked['both'])} of the {len(ranked['gradient'])} concepts the gradient of "
             f"{target} points to most are on ({len(ranked['active'])} on in all)")
    return show_concept_maps(image, grads, ranked["both"][:top], i, f"image {index} | {_label(int(label), classes)}",
                             title, mean, std, ncols, descriptions, classes)


def show_bars(groups, series, title=None, ylabel=None, reference=None, reference_label="chance", ylim=(0, 1),
              fmt="{:.2f}", size=(6.0, 3.2)):
    """Grouped bar chart with value labels, e.g. one metric for several classes and explanations.

    Args:
        groups (Sequence[str]): Category labels on the x axis.
        series (dict[str, Sequence[float]]): Up to three named series, one value per group; colored
            in the fixed `SERIES_COLORS` order. NaN values are marked ``n/a``.
        title (str, optional): Chart title.
        ylabel (str, optional): Y-axis label.
        reference (Sequence[float], optional): Per group a reference value (e.g. chance), drawn as a
            dashed line across the group's bars.
        reference_label (str): Legend label of the reference.
        ylim (tuple[float, float] | None): Y-axis limits; None to fit the data.
        fmt (str): Format of the value labels.
        size (tuple[float, float]): Figure size in inches.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    if len(series) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} series; split the chart instead")
    n = len(series)
    width = 0.7 / max(n, 1)
    fontsize = 8 if n * len(groups) <= 9 else 6.5  # value labels must stay narrower than their bars
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    handles = []
    for j, (name, values) in enumerate(series.items()):
        x = [g + (j - (n - 1) / 2) * width for g in range(len(groups))]
        keep = [(xi, v) for xi, v in zip(x, values) if v == v]  # drop NaN
        bars = ax.bar([xi for xi, _ in keep], [v for _, v in keep], width * 0.9, color=SERIES_COLORS[j], zorder=2)
        ax.bar_label(bars, [fmt.format(v) for _, v in keep], padding=2, fontsize=fontsize, color=TEXT)
        for xi, v in zip(x, values):
            if v != v:
                ax.text(xi, 0, "n/a", ha="center", va="bottom", fontsize=fontsize, color=TEXT_SECONDARY)
        handles.append(Patch(color=SERIES_COLORS[j], label=name))
    if reference is not None:
        for g, v in enumerate(reference):
            if v == v:
                ax.hlines(v, g - 0.4, g + 0.4, colors=TEXT, linestyles="--", linewidth=1.2, zorder=3)
        handles.append(Line2D([], [], color=TEXT, linestyle="--", linewidth=1.2, label=reference_label))
    ax.set_xticks(range(len(groups)), groups, color=TEXT)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel or "", color=TEXT_SECONDARY)
    ax.set_title(title or "", color=TEXT, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_SECONDARY)
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    plt.close(fig)
    return fig


def show_shares(shares, values, rows, row_labels=None, title=None):
    """Heatmap of what each row (e.g. a concept) fires on: per attribute, the share of each value.

    Args:
        shares (dict[str, torch.Tensor]): Per attribute an ``[n, n_values]`` tensor of shares (rows
            sum to 1), e.g. ``clevr.concept_objects(...)["shares"]``.
        values (dict[str, list[str]]): Per attribute its value names.
        rows (Sequence[int]): Rows to show (e.g. the concepts an explanation uses).
        row_labels (Sequence[str], optional): One label per shown row.
        title (str, optional): Chart title.

    Returns:
        matplotlib.figure.Figure: The figure; attributes are separated by white gaps.
    """
    attributes = list(shares)
    columns = [(a, v) for a in attributes for v in values[a]]
    data = torch.cat([shares[a][list(rows)] for a in attributes], 1).numpy()
    fig, ax = plt.subplots(figsize=(0.45 * len(columns) + 1.5, 0.4 * len(rows) + 1.6), layout="constrained")
    ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if data[i, j] >= 0.05:
                ax.text(j, i, f"{data[i, j]:.2f}"[1:] if data[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=7, color="white" if data[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(len(columns)), [v for _, v in columns], rotation=60, ha="right", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(rows)), row_labels or [f"c{r}" for r in rows], fontsize=8, color=TEXT)
    start = 0
    for a in attributes:  # attribute names above, gaps between attributes
        ax.text(start + (len(values[a]) - 1) / 2, -0.6, a, ha="center", va="bottom", fontsize=8, color=TEXT_SECONDARY)
        start += len(values[a])
        ax.axvline(start - 0.5, color="white", linewidth=3)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title or "", color=TEXT, loc="left", pad=26)
    plt.close(fig)
    return fig


def show_regions(images, regions, grid, boxes=None, titles=None, ncols=4, size=3.0, image_size=(480, 320)):
    """Plot images with their regions in colour and, optionally, annotated boxes.

    Args:
        images (torch.Tensor): ``[B, C, H, W]`` images in ``[0, 1]``.
        regions (Sequence[torch.Tensor]): Per image ``[R]`` long, the patch's region or -1
            (`regions.find_regions`).
        grid (tuple[int, int]): Patch grid ``(rows, cols)``.
        boxes (Sequence[list], optional): Per image boxes ``[x, y, w, h]`` in the original image's
            pixels, drawn as white rectangles.
        titles (Sequence[str], optional): One title per image.
        ncols (int): Images per row.
        size (float): Size of each image in inches.
        image_size (tuple[int, int]): The original image's ``(width, height)``, to scale the boxes.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * (size + 0.5)), squeeze=False,
                             layout="constrained")
    colors = plt.get_cmap("tab20")
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        _, h, w = images[i].shape
        ax.imshow(images[i].permute(1, 2, 0).numpy())
        ids = regions[i].view(*grid)
        shade = torch.zeros(*grid, 4)
        for m in range(int(ids.max()) + 1):
            shade[ids == m] = torch.tensor([*colors(m % 20)[:3], 0.55], dtype=shade.dtype)
        ax.imshow(shade.numpy(), extent=(0, w, h, 0), interpolation="nearest")
        for x, y, bw, bh in (boxes[i] if boxes is not None else []):
            sx, sy = w / image_size[0], h / image_size[1]
            ax.add_patch(Rectangle((x * sx, y * sy), bw * sx, bh * sy, fill=False, ec="white", lw=1.0))
        if titles is not None:
            ax.set_title(_wrap(titles[i]), fontsize=8)
    plt.close(fig)
    return fig
