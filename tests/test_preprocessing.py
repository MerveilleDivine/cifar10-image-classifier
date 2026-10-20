import numpy as np
import pytest
from PIL import Image

from src.dip import transform_pil
from src.preprocessing import prepare_image


def test_uploaded_image_is_resized_before_dip():
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (80, 120, 3), dtype=np.uint8))
    expected = transform_pil(image.resize((32, 32), resample=Image.Resampling.BILINEAR))

    np.testing.assert_array_equal(np.asarray(prepare_image(image, apply_dip=True)), np.asarray(expected))


def test_raw_and_dip_inputs_have_the_same_rgb_dimensions():
    image = Image.new("L", (200, 100), 128)
    for apply_dip in (False, True):
        prepared = prepare_image(image, apply_dip=apply_dip)
        assert prepared.mode == "RGB"
        assert prepared.size == (32, 32)


def test_cifar_size_image_uses_the_existing_dip_pipeline():
    image = Image.fromarray(np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8))
    np.testing.assert_array_equal(np.asarray(prepare_image(image, apply_dip=True)), np.asarray(transform_pil(image)))


def test_invalid_upload_is_rejected():
    with pytest.raises(TypeError, match="PIL"):
        prepare_image(None)
