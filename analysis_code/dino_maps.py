from __future__ import annotations
import math
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image, ImageFilter, ImageOps
MODEL_NAME = "dinov2_vitb14_reg"
PATCH_SIZE = 14
DEFAULT_LONG_EDGE = 518
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def feature_geometry(
    image_size: tuple[int, int],
    long_edge: int = DEFAULT_LONG_EDGE,
    patch_size: int = PATCH_SIZE,
) -> tuple[int, int]:
    """Return a positive W×H geometry whose dimensions are patch multiples."""

    width, height = image_size
    if width <= 0 or height <= 0 or long_edge < patch_size or patch_size <= 0:
        raise ValueError("Invalid image or feature geometry")
    scale = long_edge / max(width, height)
    resized_width = max(patch_size, int(round(width * scale / patch_size)) * patch_size)
    resized_height = max(patch_size, int(round(height * scale / patch_size)) * patch_size)
    return resized_width, resized_height

def interior_valid_mask(height: int, width: int, radius: int) -> np.ndarray:
    """Mask the border where a full local-search neighbourhood is unavailable."""

    if height <= 0 or width <= 0 or radius < 0:
        raise ValueError("Invalid mask geometry or radius")
    if 2 * radius >= min(height, width):
        raise ValueError("Local radius leaves no valid interior patches")
    mask = np.ones((height, width), dtype=bool)
    if radius:
        mask[:radius, :] = False
        mask[-radius:, :] = False
        mask[:, :radius] = False
        mask[:, -radius:] = False
    return mask

def local_cosine_dissimilarity(
    source_features: Any,
    target_features: Any,
    radius: int,
) -> Any:
    """Directional local cosine dissimilarity averaged over feature layers.

    Inputs are torch tensors with shape L×C×H×W and L2-normalised channels.
    For each source location and layer, the minimum bounded cosine cost among
    target locations in the square radius is retained.  The returned H×W map
    lies in [0, 1], up to floating-point error.
    """

    import torch

    if source_features.ndim != 4 or source_features.shape != target_features.shape:
        raise ValueError("Feature inputs must share L×C×H×W geometry")
    if radius < 0:
        raise ValueError("Local radius cannot be negative")
    _, _, height, width = source_features.shape
    if 2 * radius >= min(height, width):
        raise ValueError("Local radius leaves no valid interior patches")
    best = torch.full(
        (source_features.shape[0], height, width),
        torch.inf,
        dtype=source_features.dtype,
        device=source_features.device,
    )
    for dy in range(-radius, radius + 1):
        source_y0 = max(0, -dy)
        source_y1 = min(height, height - dy)
        target_y0 = source_y0 + dy
        target_y1 = source_y1 + dy
        for dx in range(-radius, radius + 1):
            source_x0 = max(0, -dx)
            source_x1 = min(width, width - dx)
            target_x0 = source_x0 + dx
            target_x1 = source_x1 + dx
            source = source_features[
                :, :, source_y0:source_y1, source_x0:source_x1
            ]
            target = target_features[
                :, :, target_y0:target_y1, target_x0:target_x1
            ]
            similarity = (source * target).sum(dim=1).clamp(-1.0, 1.0)
            cost = (1.0 - similarity) / 2.0
            region = best[:, source_y0:source_y1, source_x0:source_x1]
            best[:, source_y0:source_y1, source_x0:source_x1] = torch.minimum(
                region, cost
            )
    return best.mean(dim=0).clamp(0.0, 1.0)

def aligned_cosine_dissimilarity(source_features: Any, target_features: Any) -> Any:
    if source_features.ndim != 4 or source_features.shape != target_features.shape:
        raise ValueError("Feature inputs must share L×C×H×W geometry")
    similarity = (source_features * target_features).sum(dim=1).clamp(-1.0, 1.0)
    return ((1.0 - similarity) / 2.0).mean(dim=0).clamp(0.0, 1.0)

def null_adjusted_map(
    raw_map: np.ndarray, valid_mask: np.ndarray, null_threshold: float
) -> np.ndarray:
    if raw_map.shape != valid_mask.shape:
        raise ValueError("Raw map and valid mask geometry differ")
    if not np.isfinite(raw_map).all() or not math.isfinite(null_threshold):
        raise ValueError("Semantic map and threshold must be finite")
    calibrated = np.maximum(raw_map.astype(np.float32) - null_threshold, 0.0)
    calibrated[~valid_mask] = 0.0
    return calibrated

def translate_with_edge_fill(image: Image.Image, dx: int, dy: int) -> Image.Image:
    """Integer translation with replicated boundaries and no synthetic seams."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    padding = max(abs(dx), abs(dy), 1)
    padded = np.pad(
        rgb,
        ((padding, padding), (padding, padding), (0, 0)),
        mode="edge",
    )
    y0 = padding - dy
    x0 = padding - dx
    shifted = padded[y0 : y0 + rgb.shape[0], x0 : x0 + rgb.shape[1]]
    return Image.fromarray(shifted.copy(), mode="RGB")

def make_null_control(image: Image.Image, specification: dict[str, Any]) -> Image.Image:
    control = translate_with_edge_fill(
        image, int(specification["dx"]), int(specification["dy"])
    )
    blur_radius = float(specification["blur_radius"])
    if blur_radius > 0:
        control = control.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return control

def load_oriented_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")

class DinoV2PatchExtractor:
    """Offline, explicitly weighted DINOv2 patch-token extractor."""

    def __init__(
        self,
        repository: Path,
        weights: Path,
        device: str,
        last_layers: int,
    ) -> None:
        import torch

        if not repository.is_dir() or not weights.is_file():
            raise FileNotFoundError("DINOv2 repository or weights are missing")
        if last_layers <= 0:
            raise ValueError("last_layers must be positive")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device not in {"cuda", "cpu"}:
            raise ValueError("device must be auto, cuda, or cpu")
        self.device = torch.device(device)
        self.last_layers = last_layers
        self.model = torch.hub.load(
            str(repository), MODEL_NAME, source="local", pretrained=False, verbose=False
        )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def encode(self, image: Image.Image, geometry: tuple[int, int]) -> Any:
        import torch
        import torch.nn.functional as torch_f

        resized = image.resize(geometry, Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32).copy() / 255.0
        tensor = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        tensor = (tensor - self.mean) / self.std
        autocast_enabled = self.device.type == "cuda"
        with torch.inference_mode(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            layers = self.model.get_intermediate_layers(
                tensor, n=self.last_layers, reshape=True, norm=True
            )
        features = torch.stack(
            [torch_f.normalize(layer[0].float(), dim=0) for layer in layers], dim=0
        )
        return features
