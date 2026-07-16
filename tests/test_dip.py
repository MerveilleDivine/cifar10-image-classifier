import numpy as np
import pytest
from PIL import Image

from src.dip import edge_detect, enhance_image, morph_cleanup, segment_image, transform_pil


@pytest.fixture
def sample_bgr_image():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[8:24, 8:24] = (30, 140, 240)
    return image


def test_enhancement_and_segmentation_preserve_shape(sample_bgr_image):
    enhanced = enhance_image(sample_bgr_image)
    segmented = segment_image(enhanced)

    assert enhanced.shape == sample_bgr_image.shape
    assert segmented.shape == sample_bgr_image.shape
    assert enhanced.dtype == np.uint8
    assert segmented.dtype == np.uint8


@pytest.mark.parametrize("method", ["canny", "sobel"])
def test_edge_detection_returns_uint8_map(sample_bgr_image, method):
    edges = edge_detect(sample_bgr_image, method=method)

    assert edges.shape == sample_bgr_image.shape[:2]
    assert edges.dtype == np.uint8


def test_edge_detection_rejects_unknown_method(sample_bgr_image):
    with pytest.raises(ValueError, match="canny.*sobel"):
        edge_detect(sample_bgr_image, method="laplacian")


def test_morphology_validates_parameters():
    mask = np.zeros((8, 8), dtype=np.uint8)

    with pytest.raises(ValueError, match="positive odd"):
        morph_cleanup(mask, kernel_size=2)
    with pytest.raises(ValueError, match="greater than 0"):
        morph_cleanup(mask, iterations=0)


def test_pil_transform_preserves_rgb_size(sample_bgr_image):
    image = Image.fromarray(sample_bgr_image[:, :, ::-1], mode="RGB")

    transformed = transform_pil(image)

    assert transformed.mode == "RGB"
    assert transformed.size == image.size


def test_pil_transform_rejects_non_image():
    with pytest.raises(TypeError, match="PIL image"):
        transform_pil(np.zeros((4, 4, 3), dtype=np.uint8))
