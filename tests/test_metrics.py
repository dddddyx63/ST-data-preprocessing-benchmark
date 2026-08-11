import numpy as np
import pytest

from st_preprocess import (
    Preprocessor,
    SCToSTConfig,
    evaluate_nc,
    evaluate_sf,
    neighborhood_consistency,
    neighborhood_consistency_scores,
    simulate_linear_walk,
    simulate_random_walk,
    simulated_fidelity,
)


@pytest.fixture
def counts():
    rng = np.random.default_rng(12)
    return rng.poisson(3, size=(36, 24)).astype(float)


def test_nc_is_reproducible_and_uses_benchmark_scale(counts):
    first = neighborhood_consistency_scores(
        counts, n_neighbors=5, n_components=4,
        n_repeats=3, random_state=7)
    second = neighborhood_consistency_scores(
        counts, n_neighbors=5, n_components=4,
        n_repeats=3, random_state=7)
    assert np.array_equal(first, second)
    assert first.shape == (3,)
    assert np.all((0 <= first) & (first <= 5))
    assert neighborhood_consistency(
        counts, n_neighbors=5, n_components=4,
        n_repeats=3, random_state=7) == pytest.approx(first.mean())


def test_sf_is_neighbor_overlap_and_identical_input_reaches_k(counts):
    score = simulated_fidelity(
        counts, counts, n_neighbors=5, n_components=4)
    assert score == pytest.approx(5.0)


@pytest.mark.parametrize(
    "simulator", [simulate_random_walk, simulate_linear_walk])
def test_trajectory_simulations_are_reproducible(counts, simulator):
    first_counts, first_truth = simulator(
        counts, branch_length=8, random_state=4)
    second_counts, second_truth = simulator(
        counts, branch_length=8, random_state=4)
    assert first_counts.shape == counts.shape
    assert first_truth.shape == counts.shape
    assert np.array_equal(first_counts, second_counts)
    assert np.array_equal(first_truth, second_truth)
    assert np.all(first_counts >= 0)


def test_evaluate_nc_runs_selected_preprocessing(counts):
    result = evaluate_nc(
        Preprocessor.canonical_371(), counts,
        methods=["log(y/s + 1)_mean"],
        n_neighbors=4, n_components=3, n_repeats=2,
        random_state=1,
    )
    assert list(result.index) == ["log(y/s + 1)_mean"]
    assert list(result.columns) == ["repeat_1", "repeat_2", "mean"]


def test_evaluate_sf_runs_both_trajectories(counts):
    result = evaluate_sf(
        Preprocessor.canonical_371(), counts,
        methods=["log(y/s + 1)_mean"],
        min_counts=0,
        random_walk_branch_length=8,
        linear_walk_branch_length=8,
        n_neighbors=4,
        n_components=3,
    )
    assert list(result.index) == ["log(y/s + 1)_mean"]
    assert list(result.columns) == ["random_walk", "linear_walk"]
    assert np.isfinite(result.to_numpy()).all()


def test_sc_to_st_config_validates_percentages():
    with pytest.raises(ValueError, match="between zero and 100"):
        SCToSTConfig(noise_percentage=101)

