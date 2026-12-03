import cv2
import numpy as np
import pytest

from Lab3.scripts.image_segmentation import (
    load_and_preprocess_image,
    segment_image_kmeans,
)


def test_load_and_preprocess_image(tmp_path):
    image = np.zeros((20, 20, 3), dtype=np.uint8)

    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), image)

    resized, pixels = load_and_preprocess_image(str(path))

    assert resized.shape == (400, 400, 3)
    assert pixels.shape == (160000, 3)


def test_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_preprocess_image(str(tmp_path / "missing.jpg"))


def test_segmentation_shape():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:5] = [255, 0, 0]
    image[5:] = [0, 255, 0]

    pixels = image.reshape(-1, 3)

    segmented, centroids = segment_image_kmeans(
        pixels, image.shape, k=2
    )

    assert segmented.shape == image.shape
    assert centroids.shape == (2, 3)
    assert segmented.dtype == np.uint8


def test_number_of_colors():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:5] = [255, 0, 0]
    image[5:] = [0, 0, 255]

    segmented, _ = segment_image_kmeans(
        image.reshape(-1, 3), image.shape, k=2
    )

    colors = np.unique(segmented.reshape(-1, 3), axis=0)

    assert len(colors) == 2
