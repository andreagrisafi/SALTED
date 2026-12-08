"""Tests for backend-independent cube voxelization."""

import numpy as np

from salted.cp2k.utils import build_gvec as build_orthogonal_gvec
from salted.density_fitting import build_gvec, cell_from_voxel, read_density_cube
from salted.df2cube import cell_heights, cube_grid_points


def test_cube_reader_preserves_skew_voxel_vectors(tmp_path):
    cube_path = tmp_path / "skew.cube"
    cube_path.write_text(
        "density\n"
        "skew-grid regression test\n"
        "    1    0.100000   -0.200000    0.300000\n"
        "    2    0.400000    0.050000    0.000000\n"
        "    2    0.000000    0.500000    0.075000\n"
        "    2    0.025000    0.000000    0.600000\n"
        "    1    0.000000    0.000000    0.000000    0.000000\n"
        " 0 1 2 3 4 5 6 7\n"
    )

    density, nside, voxel, origin = read_density_cube(str(cube_path))

    assert nside == (2, 2, 2)
    np.testing.assert_array_equal(density.ravel(), np.arange(8.0))
    np.testing.assert_allclose(
        voxel,
        [[0.4, 0.05, 0.0], [0.0, 0.5, 0.075], [0.025, 0.0, 0.6]],
        rtol=0.0,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(origin, [0.1, -0.2, 0.3], rtol=0.0, atol=1.0e-15)


def test_general_reciprocal_grid_matches_orthogonal_implementation():
    nside = (3, 5, 7)
    spacing = np.array([0.2, 0.3, 0.4])

    for metric in ("identity", "coulomb"):
        expected_g, expected_norm, expected_idx = build_orthogonal_gvec(
            nside, spacing, metric
        )
        actual_g, actual_norm, actual_idx = build_gvec(
            nside, np.diag(spacing), metric
        )

        np.testing.assert_array_equal(actual_idx, expected_idx)
        np.testing.assert_allclose(actual_g, expected_g)
        np.testing.assert_allclose(actual_norm, expected_norm)


def test_general_reciprocal_grid_uses_full_cell_matrix():
    nside = (3, 3, 3)
    voxel = np.array(
        [[0.4, 0.05, 0.0], [0.0, 0.5, 0.075], [0.025, 0.0, 0.6]]
    )

    reciprocal_grid, norms, indices = build_gvec(nside, voxel, "identity")
    axes = [np.fft.fftfreq(n, 1.0 / n) for n in nside]
    integer_grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    reciprocal = 2.0 * np.pi * np.linalg.inv(cell_from_voxel(nside, voxel)).T
    expected = integer_grid[indices] @ reciprocal

    np.testing.assert_allclose(reciprocal_grid, expected)
    np.testing.assert_allclose(norms, np.linalg.norm(expected, axis=1))


def test_reconstruction_grid_and_cell_heights_support_skew_cells():
    nside = (2, 2, 1)
    voxel = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 2.0]])

    np.testing.assert_allclose(
        cube_grid_points(nside, voxel),
        [[0.0, 0.0, 0.0], [0.5, 1.0, 0.0], [1.0, 0.0, 0.0], [1.5, 1.0, 0.0]],
    )

    cell = cell_from_voxel(nside, voxel)
    volume = abs(np.linalg.det(cell))
    expected_heights = volume / np.linalg.norm(
        np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1
    )
    np.testing.assert_allclose(cell_heights(cell), expected_heights)
