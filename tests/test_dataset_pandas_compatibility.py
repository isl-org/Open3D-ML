
import numpy as np
import pytest

from ml3d.datasets.utils.dataprocessing import DataProcessing


@pytest.mark.parametrize("separator", [" ", "   ", "\t", " \t"])
def test_semantic3d_point_cloud(tmp_path, separator):
    path = tmp_path / "points.txt"

    rows = [
        ["1.5", "2.5", "-3.5", "100", "255", "0", "0"],
        ["4.5", "5.5", "6.5", "200", "0", "255", "0"],
    ]

    path.write_text(
        "\n".join(separator.join(row) for row in rows),
        encoding="utf-8",
    )

    result = DataProcessing.load_pc_semantic3d(str(path))

    expected = np.array([
        [1.5, 2.5, -3.5, 100, 255, 0, 0],
        [4.5, 5.5, 6.5, 200, 0, 255, 0],
    ])

    assert result.shape == (2, 7)
    np.testing.assert_allclose(result, expected)


def test_semantic3d_labels(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text("0\n1\n2\n8\n", encoding="utf-8")

    result = DataProcessing.load_label_semantic3d(str(path))

    np.testing.assert_array_equal(
        result.reshape(-1),
        [0, 1, 2, 8],
    )

    assert np.issubdtype(result.dtype, np.integer)


def test_semantic3d_single_point(tmp_path):
    path = tmp_path / "single_point.txt"
    path.write_text(
        "1.5 2.5 3.5 100 255 0 0\n",
        encoding="utf-8",
    )

    result = DataProcessing.load_pc_semantic3d(str(path))

    assert result.shape == (1, 7)

    np.testing.assert_allclose(
        result[0],
        [1.5, 2.5, 3.5, 100, 255, 0, 0],
    )
