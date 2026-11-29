import numpy as np
import pytest
import torch

from ensattack.data import DATA_DIR, class_names, load_images, load_labels, to_unit

pytestmark = pytest.mark.skipif(not (DATA_DIR / "images.csv").exists(),
                                reason="dataset not downloaded (run scripts/fetch_data.sh)")


def test_labels_cover_all_1000_images_in_imagenet_range():
    ids, labels = load_labels()
    assert len(ids) == len(labels) == 1000 == len(set(ids))
    assert labels.dtype == np.int64
    assert labels.min() >= 0 and labels.max() <= 999


def test_label_is_csv_label_minus_one():
    # The CSV uses the 1001-class Inception convention (0 = background).
    ids, labels = load_labels()
    folding_chair = labels[ids.index("cc13c2bc5cdd1f44")]  # TrueLabel 560 in images.csv
    assert folding_chair == 559
    assert class_names()[folding_chair] == "folding chair"


def test_images_load_as_uint8_rgb_at_native_299():
    ids, _ = load_labels()
    x = load_images(ids[:4])
    assert x.dtype == torch.uint8
    assert x.shape == (4, 3, 299, 299)


def test_to_unit_maps_uint8_onto_the_8bit_grid_in_0_1():
    x = torch.tensor([0, 1, 128, 255], dtype=torch.uint8)
    y = to_unit(x)
    assert y.dtype == torch.float32
    torch.testing.assert_close(y * 255, torch.tensor([0.0, 1.0, 128.0, 255.0]))
