import sys

import numpy as np
import pytest

from st_preprocess import (
    Preprocessor,
    StrategySpace,
    canonical_371_names,
    preprocess_adata,
)


def test_canonical_inventory_is_exact_and_unique():
    names = canonical_371_names()
    assert len(names) == 371
    assert len(set(names)) == 371
    assert names[0] == "log(y/s + 1)_10"
    assert names[-1] == "y"
    assert sum(x.startswith("SCTransformV2") for x in names) == 16
    assert sum(x.startswith("pearson_analytic") for x in names) == 64


def test_listing_does_not_import_heavy_optional_packages():
    pp = Preprocessor.canonical_371()
    assert len(pp.strategy_names) == 371
    assert "scanpy" not in sys.modules
    assert "anndata" not in sys.modules


def test_custom_parameter_space_and_validation():
    pp = Preprocessor(StrategySpace(
        size_factors=(100, "mean"),
        overdispersion=(0.05,),
        clips=("none",),
        hvg=(False,),
        z_score=(False,),
        transformations=("log1p", "acosh", "pearson"),
    ))
    assert pp.strategy_names == (
        "log(y/s + 1)_100",
        "log(y/s + 1)_mean",
        "acosh(2αy/s + 1)_100_alpha:0.05",
        "acosh(2αy/s + 1)_mean_alpha:0.05",
        "pearson_alpha:0.05",
    )
    with pytest.raises(ValueError, match="positive"):
        StrategySpace(size_factors=(0,))
    with pytest.raises(ValueError, match="invalid clip"):
        StrategySpace(clips=("arbitrary",))


def test_transform_one_preserves_public_orientation():
    counts = np.array([
        [1, 0, 4, 2],
        [2, 1, 0, 3],
        [0, 3, 1, 1],
        [5, 2, 2, 0],
    ], dtype=float)
    pp = Preprocessor.canonical_371()
    result = pp.transform_one(counts, "log(y/s + 1)_mean")
    assert result.shape == counts.shape
    assert result.dtype == np.float32
    assert np.isfinite(result).all()

    hvg = pp.transform_one(counts, "log(y/s + 1)_mean_hvg_Z_score")
    assert hvg.shape == (counts.shape[0], 1)
    assert np.isfinite(hvg).all()


def test_exact_selector_does_not_expand_to_refinement_prefixes():
    counts = np.ones((4, 3))
    pp = Preprocessor.canonical_371()
    results = list(pp.transform_stream(
        counts, methods=["log(y/s + 1)_mean"]))
    assert [name for name, _ in results] == ["log(y/s + 1)_mean"]


def test_bad_counts_are_rejected():
    pp = Preprocessor.canonical_371()
    with pytest.raises(ValueError, match="non-negative"):
        pp.transform_one(np.array([[1, -1]]), "y")


def test_step_selection_resolves_one_canonical_strategy():
    pp = Preprocessor.canonical_371()
    assert pp.select_strategy(
        "shifted_log",
        size_factor="mean",
        overdispersion=0.05,
        hvg=True,
        z_score=True,
    ) == "log(y/s + 1/(4α))_mean_alpha:0.05_hvg_Z_score"
    assert pp.select_strategy(
        "pearson", overdispersion="auto", clip="sqrt_n30"
    ) == "pearson_alpha:true_clip:sqrt_n30"
    with pytest.raises(ValueError, match="not present"):
        pp.select_strategy("pearson", overdispersion=0, clip="none")


def test_pearson_auto_executes_estimated_overdispersion_workflow():
    counts = np.array([
        [1, 0, 4, 2, 3],
        [2, 1, 0, 3, 1],
        [0, 3, 1, 1, 5],
        [5, 2, 2, 0, 1],
        [1, 4, 2, 3, 0],
        [2, 2, 1, 4, 3],
    ], dtype=float)
    pp = Preprocessor.canonical_371()
    automatic = pp.transform_one(counts, "pearson_alpha:true_clip:none")
    fixed = pp.transform_one(counts, "pearson_alpha:0.05_clip:none")
    assert automatic.shape == counts.shape
    assert np.isfinite(automatic).all()
    assert not np.allclose(automatic, fixed)


def test_scran_failure_is_not_silently_relabelled_as_log1p(monkeypatch):
    from st_preprocess._engine import core

    def fail(_counts):
        raise ValueError("deliberate backend failure")

    monkeypatch.setattr(core._scranpy, "scran_normalize", fail)
    pp = Preprocessor.canonical_371()
    with pytest.raises(RuntimeError, match="no fallback was applied"):
        pp.transform_one(np.ones((4, 3)), "scran")


def test_transform_adata_by_steps_preserves_metadata_and_hvg_var():
    ad = pytest.importorskip("anndata")
    import pandas as pd

    counts = np.array([
        [1, 0, 4, 2, 3],
        [2, 1, 0, 3, 1],
        [0, 3, 1, 1, 5],
        [5, 2, 2, 0, 1],
    ], dtype=float)
    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame({"group": list("abcd")},
                         index=[f"cell_{i}" for i in range(4)]),
        var=pd.DataFrame({"symbol": list("ABCDE")},
                         index=[f"gene_{i}" for i in range(5)]),
        obsm={"spatial": np.arange(8).reshape(4, 2)},
    )
    pp = Preprocessor.canonical_371()
    out = pp.transform_adata(
        adata,
        transformation="shifted_log",
        size_factor="mean",
        overdispersion=0.05,
        hvg=True,
        z_score=True,
    )
    assert out is not adata
    assert out.shape == (4, 1)
    assert out.obs.equals(adata.obs)
    assert out.obsm["spatial"].shape == (4, 2)
    assert out.var_names[0] in adata.var_names
    assert out.layers["counts"].shape == out.shape
    assert np.isfinite(out.X).all()
    assert out.uns["st_preprocess"]["last_strategy"].endswith(
        "_hvg_Z_score")


def test_transform_adata_uses_requested_counts_layer():
    ad = pytest.importorskip("anndata")
    adata = ad.AnnData(X=np.zeros((3, 4)))
    adata.layers["raw_counts"] = np.arange(12).reshape(3, 4)
    pp = Preprocessor.canonical_371()
    out = pp.transform_adata(
        adata,
        method="log(y/s + 1)_mean",
        counts_layer="raw_counts",
    )
    assert out.shape == adata.shape
    assert not np.allclose(out.X, 0)
    assert np.array_equal(out.layers["counts"], adata.layers["raw_counts"])
    metadata = out.uns["st_preprocess"]
    assert metadata["history"][metadata["last_run"]]["counts_layer"] == "raw_counts"


def test_processed_adata_h5ad_roundtrip(tmp_path):
    ad = pytest.importorskip("anndata")
    adata = ad.AnnData(X=np.arange(12).reshape(3, 4))
    pp = Preprocessor.canonical_371()
    out = pp.transform_adata(
        adata, transformation="log1p", size_factor="mean", z_score=True)
    path = tmp_path / "processed.h5ad"
    out.write_h5ad(path)
    restored = ad.read_h5ad(path)
    assert restored.shape == (3, 4)
    assert restored.uns["st_preprocess"]["last_strategy"] == (
        "log(y/s + 1)_mean_Z_score")
    assert restored.uns["st_preprocess"]["last_run"] == "run_0001"


def test_top_level_preprocess_adata_convenience_function():
    ad = pytest.importorskip("anndata")
    adata = ad.AnnData(X=np.arange(12).reshape(3, 4))
    out = preprocess_adata(
        adata, transformation="log1p", size_factor=100, z_score=False)
    assert out.shape == adata.shape
    assert out.uns["st_preprocess"]["last_strategy"] == "log(y/s + 1)_100"
