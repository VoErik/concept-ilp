from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import torch
from PIL import ImageDraw, ImageFont
from torchvision import transforms
from torchvision.utils import make_grid


def _annotate_tile(
    img_chw: torch.Tensor,
    text: str,
    font: ImageFont.ImageFont,
) -> torch.Tensor:
    pil_img = transforms.ToPILImage()(img_chw)
    draw = ImageDraw.Draw(pil_img)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pad_x, pad_y = 4, 2

    draw.rectangle(
        [0, 0, text_w + 2 * pad_x, text_h + 2 * pad_y],
        fill=(0, 0, 0),
    )
    draw.text((pad_x, pad_y), text, fill=(255, 255, 255), font=font)
    return transforms.ToTensor()(pil_img)


def show_batch(
    images: torch.Tensor,
    labels: Optional[Union[torch.Tensor, Sequence[int]]] = None,
    class_names: Optional[Sequence[str]] = None,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    nrow: int = 8,
    max_items: Optional[int] = None,
    show_index: bool = True,
    save_path: Optional[str] = None,
) -> None:
    """Visualize a `[B, C, H, W]` image batch with `make_grid` and per-tile labels."""
    imgs = images.detach().cpu()
    if max_items is not None:
        imgs = imgs[:max_items]

    mean_t = torch.tensor(mean, dtype=imgs.dtype, device=imgs.device).view(1, -1, 1, 1)
    std_t = torch.tensor(std, dtype=imgs.dtype, device=imgs.device).view(1, -1, 1, 1)
    imgs = (imgs * std_t + mean_t).clamp(0.0, 1.0)

    if labels is not None:
        raw_labels = (
            labels.detach().cpu().tolist()
            if isinstance(labels, torch.Tensor)
            else list(labels)
        )
        if max_items is not None:
            raw_labels = raw_labels[:max_items]

        font = ImageFont.load_default()
        tiles = []
        for img_chw, idx in zip(imgs, raw_labels):
            has_name = class_names is not None and 0 <= idx < len(class_names)
            if has_name and show_index:
                text = f"{idx}: {class_names[idx]}"
            elif has_name:
                text = str(class_names[idx])
            else:
                text = str(idx)
            tiles.append(_annotate_tile(img_chw, text, font))
        imgs = torch.stack(tiles)

    grid = make_grid(imgs, nrow=nrow, padding=2)
    grid_np = grid.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots(figsize=(max(6.0, nrow * 1.8), max(3.0, (len(imgs) / nrow) * 2.0)))
    ax.imshow(grid_np)
    ax.axis("off")

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()