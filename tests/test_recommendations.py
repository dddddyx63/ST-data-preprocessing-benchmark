import numpy as np
import pytest

from st_preprocess import (
    canonical_371_names,
    preprocess_platform,
    recommend_strategy,
    supported_platforms,
)


def test_all_supported_platforms_resolve_to_canonical_methods():
    canonical = set(canonical_371_names())
    for platform in supported_platforms():
        recommendation = recommend_strategy(platform)
        assert recommendation.method in canonical
        assert recommendation.score > 0
        assert recommendation.source.endswith("recommendation_group_summary.csv")


@pytest.mark.parametrize(
    ("alias", "slug"),
    [
        ("visium", "10x_visium"),
        ("Stereo-seq", "arrayseq_stereoseq"),
        ("10x Visium HD", "slideseqv2_visiumhd"),
        ("Xenium Prime", "xenium_5k"),
        ("seqFISH+", "merfish1000_seqfish_starmap_cosmx"),
        ("CosMx", "merfish1000_seqfish_starmap_cosmx"),
    ],
)
def test_platform_aliases(alias, slug):
    assert recommend_strategy(alias).slug == slug


def test_ambiguous_platforms_use_panel_size():
    assert recommend_strategy("MERFISH", panel_size=300).slug == "merfish_300"
    assert recommend_strategy("MERFISH", panel_size=1000).slug == (
        "merfish1000_seqfish_starmap_cosmx")
    assert recommend_strategy("Xenium", panel_size=300).slug == "xenium_v1"
    assert recommend_strategy("Xenium", panel_size=5000).slug == "xenium_5k"
    with pytest.raises(ValueError, match="ambiguous"):
        recommend_strategy("MERFISH")
    with pytest.raises(ValueError, match="unsupported platform"):
        recommend_strategy("unknown platform")


def test_preprocess_platform_returns_adata_with_recommendation_metadata(tmp_path):
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(7)
    adata = ad.AnnData(X=rng.poisson(2, size=(5, 12)).astype(float))
    out = preprocess_platform(adata, "10x Visium")

    recommendation = out.uns["st_preprocess"]["platform_recommendation"]
    assert out.shape == adata.shape
    assert recommendation["slug"] == "10x_visium"
    assert recommendation["method"] == "log(y/s + 1/(4α))_mean_alpha:0.1"
    assert out.uns["st_preprocess"]["last_strategy"] == recommendation["method"]

    path = tmp_path / "recommended.h5ad"
    out.write_h5ad(path)
    restored = ad.read_h5ad(path)
    assert restored.uns["st_preprocess"]["platform_recommendation"][
        "slug"] == "10x_visium"


def test_preprocess_platform_infers_merfish_panel_from_adata():
    ad = pytest.importorskip("anndata")
    adata = ad.AnnData(X=np.ones((3, 300)))
    out = preprocess_platform(adata, "MERFISH")
    assert out.uns["st_preprocess"]["platform_recommendation"][
        "slug"] == "merfish_300"
    assert out.uns["st_preprocess"]["last_strategy"] == (
        "acosh(2αy/s + 1)_mean_alpha:0.05")
