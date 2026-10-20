"""Prepare uploaded images at the resolution used for CIFAR-10 evaluation."""

from PIL import Image

from .config import IMAGE_SIZE
from .dip import transform_pil


def prepare_image(image, *, apply_dip=False):
    """Resize before DIP so upload and test-set preprocessing use the same scale."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")
    resized = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR
    )
    return transform_pil(resized) if apply_dip else resized
