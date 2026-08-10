"""Platform-specific recommendations derived from Figure 6."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any


_SOURCE = (
    "st_preprocess/data/"
    "recommendation_group_summary.csv"
)


@dataclass(frozen=True)
class PlatformRecommendation:
    """The highest-ranked workflow for one Figure 6 recommendation group."""

    slug: str
    group: str
    platforms: tuple[str, ...]
    method: str
    score: float
    panel_size_min: int
    panel_size_max: int
    gelpu_min: float
    gelpu_max: float
    source: str = _SOURCE

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # Lists are maximally portable in AnnData.uns/HDF5.
        result["platforms"] = list(self.platforms)
        return result


_PROFILES = {
    "10x_visium": PlatformRecommendation(
        "10x_visium", "10x Visium", ("10x Visium",),
        "log(y/s + 1/(4α))_mean_alpha:0.1", 0.8547297297297298,
        17943, 36601, 0.2389189560435053, 1.5416310840575471,
    ),
    "arrayseq_stereoseq": PlatformRecommendation(
        "arrayseq_stereoseq", "Array-seq + Stereo-seq",
        ("Array-seq", "Stereo-seq"),
        "acosh(2αy/s + 1)_mean_alpha:0.05_hvg", 0.8684684684684684,
        18257, 32285, 0.0293873523184374, 0.2923046015554605,
    ),
    "slideseqv2_visiumhd": PlatformRecommendation(
        "slideseqv2_visiumhd", "Slide-seq V2 + Visium HD",
        ("Slide-seq V2", "Visium HD"), "Deseq2", 0.8378378378378377,
        19070, 28763, 0.0054895169001387, 0.031563317460585,
    ),
    "xenium_5k": PlatformRecommendation(
        "xenium_5k", "Xenium 5K", ("Xenium 5K",),
        "log(y/s + 1/(4α))_mean_alpha:0.01_Z_score", 0.8484984984984986,
        4624, 5101, 0.0406508925041245, 0.2736041524994694,
    ),
    "xenium_v1": PlatformRecommendation(
        "xenium_v1", "Xenium v1", ("Xenium v1",),
        "log(y/s + 1)_mean", 0.8935435435435434,
        248, 480, 0.1778484596224737, 1.1990833010320678,
    ),
    "merfish_300": PlatformRecommendation(
        "merfish_300", "MERFISH 300-panel", ("MERFISH",),
        "acosh(2αy/s + 1)_mean_alpha:0.05", 0.7885885885885887,
        300, 347, 0.1962215116561682, 2.4494568655057742,
    ),
    "merfish1000_seqfish_starmap_cosmx": PlatformRecommendation(
        "merfish1000_seqfish_starmap_cosmx",
        "MERFISH 1000-panel + seqFISH + STARmap + CosMx",
        ("MERFISH", "seqFISH+", "STARmap", "CosMx"),
        "log(y/s + 1/(4α))_mean_alpha:0.01_Z_score", 0.8382239382239381,
        1000, 1298, 0.1324028151062591, 1.5178998753633373,
    ),
}


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


_ALIASES = {
    # sST
    "10x": "10x_visium",
    "10xvisium": "10x_visium",
    "visium": "10x_visium",
    "arrayseq": "arrayseq_stereoseq",
    "stereoseq": "arrayseq_stereoseq",
    "stereo": "arrayseq_stereoseq",
    "arrayseqstereoseq": "arrayseq_stereoseq",
    "slideseq": "slideseqv2_visiumhd",
    "slideseqv2": "slideseqv2_visiumhd",
    "visiumhd": "slideseqv2_visiumhd",
    "10xvisiumhd": "slideseqv2_visiumhd",
    "slideseqv2visiumhd": "slideseqv2_visiumhd",
    # iST
    "xeniumv1": "xenium_v1",
    "xenium1": "xenium_v1",
    "xenium5k": "xenium_5k",
    "xeniumprime": "xenium_5k",
    "merfish300": "merfish_300",
    "merfish300panel": "merfish_300",
    "merfish1000": "merfish1000_seqfish_starmap_cosmx",
    "merfish1000panel": "merfish1000_seqfish_starmap_cosmx",
    "seqfish": "merfish1000_seqfish_starmap_cosmx",
    "seqfishplus": "merfish1000_seqfish_starmap_cosmx",
    "starmap": "merfish1000_seqfish_starmap_cosmx",
    "cosmx": "merfish1000_seqfish_starmap_cosmx",
    "merfish1000panelseqfishstarmapcosmx":
        "merfish1000_seqfish_starmap_cosmx",
}
for _slug, _profile in _PROFILES.items():
    _ALIASES.setdefault(_key(_slug), _slug)
    _ALIASES.setdefault(_key(_profile.group), _slug)


def supported_platforms() -> tuple[str, ...]:
    """Return user-facing platform names accepted without disambiguation."""
    return (
        "10x Visium", "Array-seq", "Stereo-seq", "Slide-seq V2",
        "Visium HD", "Xenium v1", "Xenium 5K", "MERFISH 300-panel",
        "MERFISH 1000-panel", "seqFISH+", "STARmap", "CosMx",
    )


def recommend_strategy(
    platform: str,
    *,
    panel_size: int | None = None,
) -> PlatformRecommendation:
    """Return the top-ranked Figure 6 workflow for a platform.

    Generic ``MERFISH`` and ``Xenium`` names require ``panel_size`` because
    their benchmark recommendations are split by panel size/version.
    """
    normalized = _key(platform)
    if normalized == "merfish":
        if panel_size is None:
            raise ValueError(
                "MERFISH is ambiguous; provide panel_size or use "
                "'MERFISH 300-panel'/'MERFISH 1000-panel'"
            )
        slug = "merfish_300" if panel_size < 600 else (
            "merfish1000_seqfish_starmap_cosmx")
    elif normalized == "xenium":
        if panel_size is None:
            raise ValueError(
                "Xenium is ambiguous; provide panel_size or use "
                "'Xenium v1'/'Xenium 5K'"
            )
        slug = "xenium_v1" if panel_size < 2000 else "xenium_5k"
    else:
        slug = _ALIASES.get(normalized)
        if slug is None:
            choices = ", ".join(supported_platforms())
            raise ValueError(f"unsupported platform {platform!r}; choose from: {choices}")
    return _PROFILES[slug]


def preprocess_platform(
    adata: Any,
    platform: str,
    *,
    panel_size: int | None = None,
    counts_layer: str | None = None,
    store_counts_layer: str | None = "counts",
    sanity_bin: str = "",
) -> Any:
    """Choose the top platform workflow and return a processed AnnData."""
    if panel_size is None and hasattr(adata, "n_vars"):
        panel_size = int(adata.n_vars)
    recommendation = recommend_strategy(platform, panel_size=panel_size)

    from .api import preprocess_adata
    out = preprocess_adata(
        adata,
        method=recommendation.method,
        counts_layer=counts_layer,
        store_counts_layer=store_counts_layer,
        sanity_bin=sanity_bin,
    )
    metadata = out.uns.setdefault("st_preprocess", {})
    metadata["platform_recommendation"] = recommendation.as_dict()
    last_run = metadata.get("last_run")
    if last_run:
        metadata["history"][last_run]["input_platform"] = platform
        metadata["history"][last_run]["recommendation_group"] = (
            recommendation.group)
        metadata["history"][last_run]["recommendation_score"] = (
            recommendation.score)
    return out
