from __future__ import annotations

from unittest.mock import patch

import numpy as np

from st_preprocess import Preprocessor, evaluate_gsr, evaluate_nc, evaluate_sf
from st_preprocess._engine import core, glmpoi
from st_preprocess._engine.nb_glm import stratified_size_factor_sample
from st_preprocess._engine.scran import (
    _compute_pool_size_factors,
    _pooling_linear_operator,
)


class RecordingPreprocessor:
    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def transform_stream(self, data, *, methods):
        matrix = np.asarray(data, dtype=float)
        self.inputs.append(matrix.copy())
        yield methods[0], matrix


def test_shifted_and_acosh_auto_use_each_external_size_factor():
    counts = np.arange(1, 25, dtype=float).reshape(4, 6)
    factors = [
        np.array([1, 2, 1, 2, 1, 2], dtype=float),
        np.array([3, 1, 4, 1, 5, 2], dtype=float),
    ]
    factor_names = ["_a", "_b"]
    names = core.list_method_names(
        factor_names, ["TRUE"], [False], [False],
        clip=["none"], svg=[False])
    selected = [
        "alpha:true" in name and (
            name.startswith("log(y/s + 1/(4α))")
            or name.startswith("acosh(2αy/s + 1)"))
        for name in names
    ]
    calls: list[tuple[np.ndarray, np.ndarray, object]] = []

    def capture(matrix, sf, overdispersion):
        calls.append((np.asarray(matrix).copy(), np.asarray(sf).copy(),
                      overdispersion))
        return np.asarray(matrix, dtype=np.float32)

    with (
        patch.object(glmpoi, "shifted_log_transform", side_effect=capture),
        patch.object(glmpoi, "acosh_transform", side_effect=capture),
    ):
        list(core.transform_stream(
            counts, factors, factor_names, ["TRUE"], [False], [False],
            mask_vector=selected, clip=["none"], svg=[False]))

    assert len(calls) == 4
    np.testing.assert_array_equal(calls[0][1], factors[0])
    np.testing.assert_array_equal(calls[1][1], factors[1])
    np.testing.assert_array_equal(calls[2][1], factors[0])
    np.testing.assert_array_equal(calls[3][1], factors[1])
    assert all(alpha is True for _, _, alpha in calls)


def test_stratified_alpha_sample_is_seeded_and_spans_size_factor_ranks():
    factors = np.linspace(0.1, 20.0, 10_000)
    first = stratified_size_factor_sample(factors, max_cells=2_000, seed=42)
    second = stratified_size_factor_sample(factors, max_cells=2_000, seed=42)

    np.testing.assert_array_equal(first, second)
    assert len(first) == 2_000
    assert first.min() < 5
    assert first.max() >= 9_995


def test_nb_glm_pearson_is_not_analytic_outer_product():
    counts = np.array([
        [0, 1, 8, 1, 12, 2],
        [5, 0, 1, 9, 2, 6],
    ], dtype=float)
    sf = np.array([0.2, 0.7, 1.4, 2.0, 5.0, 1.1])
    glm = glmpoi.pearson_residuals(
        counts, sf=sf, overdispersion=0.1, clipping=False)
    analytic = glmpoi.analytic_pearson_residuals(
        counts, sf=sf, overdispersion=0.1, clipping=False)
    assert np.max(np.abs(glm - analytic)) > 1e-4


def test_scran_matrix_free_pooling_matches_dense_lstsq():
    counts = np.array([
        [1, 3, 0, 2, 7, 1],
        [4, 0, 2, 8, 1, 3],
        [2, 5, 1, 0, 4, 6],
    ], dtype=float)
    lib_sizes = counts.sum(axis=0)
    pool_sizes = (2, 3, 4)
    order = np.argsort(lib_sizes)
    operator = _pooling_linear_operator(order, pool_sizes)
    dense = np.column_stack([
        operator.matvec(np.eye(counts.shape[1])[:, index])
        for index in range(counts.shape[1])
    ])
    cell_mass = counts.sum(axis=0) / lib_sizes
    rhs = np.concatenate([
        np.array([
            cell_mass[order][
                (start + np.arange(width)) % counts.shape[1]
            ].sum()
            for start in range(counts.shape[1])
        ]) / cell_mass.mean()
        for width in pool_sizes
    ])
    expected = np.linalg.lstsq(dense, rhs, rcond=None)[0] * lib_sizes
    expected /= np.median(expected)

    actual = _compute_pool_size_factors(counts, lib_sizes, pool_sizes)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_evaluate_nc_filters_cells_then_genes():
    counts = np.array([
        [30, 1, 1, 1, 0],
        [1, 30, 1, 1, 0],
        [0, 0, 0, 0, 1],
    ], dtype=float)
    preprocessor = RecordingPreprocessor()
    evaluate_nc(
        preprocessor, counts, ["raw"], min_counts=20,
        n_neighbors=1, n_components=1, n_repeats=1, random_state=1)

    assert preprocessor.inputs[0].shape == (2, 4)
    np.testing.assert_array_equal(
        preprocessor.inputs[0],
        np.array([[30, 1, 1, 1], [1, 30, 1, 1]], dtype=float))


def test_evaluate_gsr_filters_labels_with_cells():
    counts = np.array([
        [30, 1],
        [1, 30],
        [1, 0],
    ], dtype=float)
    preprocessor = RecordingPreprocessor()
    captured: list[np.ndarray] = []

    def score(_matrix, labels, **_kwargs):
        captured.append(np.asarray(labels))
        return 0.5

    with patch("st_preprocess.metrics.gene_structure_recovery", score):
        result = evaluate_gsr(
            preprocessor, counts, np.array(["a", "b", "dropped"]),
            ["raw"], min_counts=20)

    np.testing.assert_array_equal(captured[0], np.array(["a", "b"]))
    assert result.loc["raw", "ari"] == 0.5


def test_evaluate_sf_recomputes_gene_mask_after_cell_filter():
    raw = np.array([
        [5, 1, 0],
        [1, 5, 0],
        [1, 1, 1],
    ], dtype=float)
    simulated = np.array([
        [30, 0, 0],
        [0, 30, 0],
        [0, 0, 1],
    ], dtype=float)
    truth = simulated.copy()
    preprocessor = RecordingPreprocessor()

    with patch(
        "st_preprocess.simulation.simulate_random_walk",
        return_value=(simulated, truth),
    ):
        evaluate_sf(
            preprocessor, raw, ["raw"], trajectories=("random_walk",),
            min_counts=0, n_neighbors=1, n_components=1)

    assert preprocessor.inputs[0].shape == (2, 2)


def test_preprocessor_rejects_all_zero_cells_before_tmm():
    counts = np.array([[1, 2], [0, 0], [3, 4]], dtype=float)
    preprocessor = Preprocessor.canonical_371()

    try:
        preprocessor.transform_one(counts, "TMM")
    except ValueError as exc:
        assert "all-zero cells" in str(exc)
    else:
        raise AssertionError("all-zero cells must be rejected")
