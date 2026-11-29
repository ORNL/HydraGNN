"""Check historical Voronoi feature layouts using generated CSV inputs."""

import numpy as np
import pytest
import torch

from examples.mechanics.fiber_composites.voronoi_damage import data

pytestmark = pytest.mark.mpi_skip()


def write_tables(root, nodes, count):
    material = root / "v1" / "m1"
    material.mkdir(parents=True)
    for index in range(1, count + 1):
        np.savetxt(material / f"SVE{index}.csv", nodes, delimiter=",")
    responses = np.arange(count, dtype=np.float32)[:, None] + np.arange(13)[None, :]
    np.savetxt(material / "AllFld_SVE.csv", responses, delimiter=",")


def test_voronoi_revised_and_paper_layouts_produce_the_same_graphs(tmp_path):
    # Different middle fractions keep columns distinguishable after min-max
    # scaling; columns that differ only by an affine transform would not.
    minima = np.arange(16, dtype=np.float32) * 1000
    spans = np.arange(1, 17, dtype=np.float32) * 64
    fractions = np.arange(1, 17, dtype=np.float32) / 32
    revised_nodes = np.stack((minima, minima + spans * fractions, minima + spans))
    # Independent historical CSV schema, not the loader's mapping constant.
    paper_order = [0, 1, 2, 0, 4, 13, 14, 15, 5, 6, 7, 9, 11, 10, 12, 8]
    paper_nodes = np.column_stack([revised_nodes[:, i] for i in paper_order])
    revised_root, paper_root = tmp_path / "revised", tmp_path / "paper"
    write_tables(revised_root, revised_nodes, 400)
    write_tables(paper_root, paper_nodes, 400)

    revised = data.prepare(revised_root)
    paper = data.prepare(paper_root, feature_layout="paper")
    expected_middle = (
        torch.tensor(
            [1, 2, 3, 1, 5, 14, 15, 16, 6, 7, 8, 10, 12, 11, 13, 9],
            dtype=torch.float32,
        )
        / 32
    )
    expected_features = torch.stack((torch.zeros(16), expected_middle, torch.ones(16)))
    expected_pos = torch.from_numpy(revised_nodes[:, :2] / 100)
    np.testing.assert_array_equal(
        revised["normalization"]["x_min"],
        [
            0,
            1000,
            2000,
            0,
            4000,
            13000,
            14000,
            15000,
            5000,
            6000,
            7000,
            9000,
            11000,
            10000,
            12000,
            8000,
        ],
    )
    np.testing.assert_array_equal(
        revised["normalization"]["x_range"],
        [64, 128, 192, 64, 320, 896, 960, 1024, 384, 448, 512, 640, 768, 704, 832, 576],
    )
    assert revised["normalization"]["input_feature_layout"] == "revised"
    assert paper["normalization"]["input_feature_layout"] == "paper"
    assert revised["source_ids"] == paper["source_ids"]
    assert set(revised["source_ids"]) == {f"v1/m1/SVE{i}" for i in range(1, 401)}
    assert revised["splits"] == paper["splits"]
    assert [len(ids) for ids in revised["splits"].values()] == [360, 20, 20]
    assert len(revised["graphs"]) == len(paper["graphs"]) == 400
    for actual, historical in zip(revised["graphs"], paper["graphs"], strict=True):
        torch.testing.assert_close(actual.x, expected_features, rtol=0, atol=0)
        torch.testing.assert_close(actual.pos, expected_pos, rtol=0, atol=0)
        torch.testing.assert_close(actual.x[:, 0], actual.x[:, 3], rtol=0, atol=0)
        for field in ("x", "pos", "edge_index", "edge_attr", "y"):
            torch.testing.assert_close(
                getattr(actual, field), getattr(historical, field), rtol=0, atol=0
            )


def test_voronoi_rejects_unknown_layout_before_reading_files(tmp_path):
    with pytest.raises(ValueError, match="feature_layout must be revised or paper"):
        data.prepare(tmp_path / "does-not-exist", feature_layout="unsupported")


def test_voronoi_paper_layout_rejects_one_bad_duplicate_coordinate(tmp_path):
    nodes = np.arange(48, dtype=np.float32).reshape(3, 16)
    nodes[:, 3] = nodes[:, 0]
    nodes[-1, 3] += 1
    write_tables(tmp_path, nodes, 1)
    with pytest.raises(ValueError, match="duplicated centroid x in column 3"):
        data.prepare(tmp_path, feature_layout="paper")
