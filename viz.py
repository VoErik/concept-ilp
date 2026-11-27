"""Plots for inspecting data, predictions, concepts and rules.

Every function returns a closed matplotlib ``Figure``, so a notebook shows it exactly once: as the
cell's last expression, or with ``display(fig)`` (e.g. in a loop). Scripts can call
``fig.savefig(path)``. Images are expected as produced by the datasets (normalized
``[C, H, W]`` tensors) and are denormalized with the model's ``mean`` / ``std``.

Patch-level concept activations are drawn over the image: regions where the concept is off are
darkened, regions where it is on keep their colors and are outlined.

Charts (`show_bars`, `show_shares`) use a fixed, colorblind-safe series order (blue, orange, aqua),
print their values on the marks, and keep text in neutral inks.
"""

import math
import textwrap

import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from evaluate import explain_prediction, patch_map

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")  # categorical slots, always assigned in this order
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"
WITNESS = "#f47230"  # frame of the regions an ILP clause is bound to (see `show_clause`)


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
        maps (Sequence[torch.Tensor | None], optional): Per image a ``[rows, cols]`` concept map
            (cells ``> 0`` are highlighted, the others darkened), or None for no overlay.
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
            on = maps[i] > 0
            shade = torch.zeros(*on.shape, 4)
            shade[..., 3] = (~on).float() * 0.7  # darken regions where the concept is off
            ax.imshow(shade.numpy(), extent=(0, w, h, 0), interpolation="nearest")
            rows, cols = on.shape
            for r, c in on.nonzero().tolist():
                ax.add_patch(Rectangle((c * w / cols, r * h / rows), w / cols, h / rows,
                                       fill=False, edgecolor="yellow", linewidth=1))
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
    """``[len(indices), rows, cols]`` heatmaps of ``concept``, or None for image-level outputs."""
    if "patch_idx" not in out:
        return None
    rows, cols = out["grid"]
    return patch_map(out, concept)[indices].view(-1, rows, cols)


def show_concept(dataset, out, concept, k=8, mean=IMAGENET_MEAN, std=IMAGENET_STD, ncols=8, description=None):
    """Plot the ``k`` images that most strongly activate a concept (with heatmaps at patch level).

    Args:
        dataset (Dataset): The dataset ``out`` was computed on (unshuffled, eval transform).
        out (dict): Output of `evaluate.encode_dataset` on ``dataset``.
        concept (int): Concept index.
        k (int): Number of images.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Images per row.
        description (str, optional): Shown in the figure title, e.g. from `evaluate.describe_concepts`.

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


def show_explanation(dataset, index, out, rules, summary, descriptions=None, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                     max_literals=7):
    """Explain one prediction: the image, then each feature of the rule that decided it.

    The first panel shows the image with the classifier's and the rules' prediction (green if
    they agree). Each further panel shows one feature of the winning rule: at the patch site,
    where its concept is on; the title says whether the feature is satisfied.

    Args:
        dataset (Dataset): The dataset ``out`` was computed on.
        index (int): Item to explain.
        out (dict): Output of `evaluate.encode_dataset` on ``dataset``.
        rules (RuleLayer): The rules to explain with.
        summary (dict): The feature variant the rules use, from `evaluate.summaries`.
        descriptions (list[str], optional): One description per concept.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        max_literals (int): Show at most this many literals of the rule.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    class_names = getattr(dataset, "classes", None)
    image, label = dataset[index]
    explanation = explain_prediction(rules, summary["test"][index])
    clf = int(out["logits"][index].argmax())
    # one feature per concept, the strongest, as in `model.format_rules`
    literals = list({int(summary["concept"][f]): (f, sat) for f, sat in explanation["literals"]}.values())
    hidden = len(literals) - max_literals
    literals = literals[:max_literals]
    n = 1 + len(literals)
    images = denormalize(image[None], mean, std).expand(n, -1, -1, -1)
    status = "rule fires" if explanation["fired"] else "closest rule"
    titles = [f"true: {_label(label, class_names)}\nclassifier: {_label(clf, class_names)}\n"
              f"rules: {_label(explanation['pred'], class_names)} ({status})"]
    colors = ["green" if explanation["pred"] == clf else "red"]
    maps = [None] if "patch_idx" in out else None  # no overlay on the first panel
    for feature, satisfied in literals:
        concept = int(summary["concept"][feature])
        text = f"{summary['atoms'][feature]} " + ("✓" if satisfied else "✗")
        if descriptions is not None:
            text += f" {textwrap.shorten(descriptions[concept], 70)}"
        titles.append(text)
        colors.append("green" if satisfied else "red")
        if maps is not None:
            maps.append(_maps(out, concept, [index])[0])
    suptitle = f"Rule for {_label(explanation['pred'], class_names)}" + (f" ({hidden} more features)" if hidden > 0 else "")
    return show_images(images, titles, colors, ncols=n, size=2.6, suptitle=suptitle, maps=maps)


def show_parts(dataset, indices, regions, mean=IMAGENET_MEAN, std=IMAGENET_STD, ncols=4):
    """Plot images with their CUB part keypoints, as mapped onto the transformed image.

    Useful to check the part-based evaluation: keypoints should sit on the right body parts.

    Args:
        dataset (CUB200): The dataset ``regions`` was computed on.
        indices (Sequence[int]): Items to show.
        regions (dict): Output of `cub.part_regions`.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Images per row.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    items = [dataset[int(i)] for i in indices]
    images = denormalize(torch.stack([img for img, _ in items]), mean, std)
    names = regions["part_names"]
    points = [[(*regions["part_xy"][i, p].tolist(), names[p]) for p in range(len(names)) if regions["visible"][i, p]]
              for i in indices]
    titles = [_label(int(y), getattr(dataset, "classes", None)) for _, y in items]
    return show_images(images, titles, ncols=ncols, size=3.0, points=points)


def show_clause(dataset, indices, clause, assignments, grid, domains=None, titles=None, mean=IMAGENET_MEAN,
                std=IMAGENET_STD, ncols=4, suptitle=None):
    """Plot images with the regions an ILP clause binds.

    A clause's variables are existential: ``c751(A)`` holds if *some* region A has concept 751, and
    one satisfying assignment (the witness) suffices. Each witness region gets a thick orange frame
    and a label with its variable and the predicates the clause requires there, e.g.
    ``"A: c10 c60"``. With ``domains``, every region a variable could be bound to (its unary
    literals hold there) stays bright with a thin yellow outline; all other regions are darkened.

    Args:
        dataset (Dataset): The dataset the regions were computed on (eval transform).
        indices (Sequence[int]): Items to show.
        clause (list[tuple[str, tuple[int, ...]]]): Clause body, as from `ilp.run_popper`.
        assignments (Sequence[dict[int, int]]): Per image the region of each variable, from
            `ilp.clause_assignment`.
        grid (tuple[int, int]): Region grid ``(rows, cols)``.
        domains (Sequence[dict[int, list[int]]], optional): Per image the candidate regions of each
            variable, from `ilp.variable_regions`.
        titles (Sequence[str], optional): One title per image.
        mean (Sequence[float]): Normalization mean.
        std (Sequence[float]): Normalization std.
        ncols (int): Images per row.
        suptitle (str, optional): Figure title, e.g. the clause as text.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    names = "IABCDEFGH"  # as in `ilp.format_program`
    required = {}
    for pred, args in clause:
        if len(args) == 1:
            required.setdefault(args[0], []).append(pred)
    rows, cols = grid
    images = denormalize(torch.stack([dataset[int(i)][0] for i in indices]), mean, std)
    maps = []
    for n, assignment in enumerate(assignments):
        bright = torch.zeros(rows * cols)
        bright[list(assignment.values())] = 1
        for regions in (domains[n].values() if domains is not None else []):
            bright[list(regions)] = 1
        maps.append(bright.view(rows, cols))
    fig = show_images(images, titles, ncols=ncols, size=3.0, suptitle=suptitle, maps=maps)
    _, h, w = images[0].shape
    cell_w, cell_h = w / cols, h / rows
    for ax, assignment in zip(fig.axes, assignments):
        by_region = {}
        for v, r in sorted(assignment.items()):
            by_region.setdefault(r, []).append(f"{names[v]}: {' '.join(sorted(required.get(v, [])))}".strip())
        for r, labels in by_region.items():
            y, x = divmod(r, cols)
            ax.add_patch(Rectangle((x * cell_w, y * cell_h), cell_w, cell_h, fill=False, edgecolor=WITNESS,
                                   linewidth=2.5))
            above = y > 0  # label above the witness, or below it in the first row
            ax.text((x + 0.5) * cell_w, y * cell_h - 1 if above else (y + 1) * cell_h + 1, "\n".join(labels),
                    ha="center", va="bottom" if above else "top", fontsize=7, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    return fig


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
