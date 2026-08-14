"""High-level, dependency-light preprocessing API.

The internal transformation engine uses gene x cell matrices.  This module
provides a stable cells x genes public interface, validates parameters, and
defines the exact canonical 371-strategy inventory used in the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Iterator, Sequence

import numpy as np


Number = int | float
Parameter = Number | str

_ALL_TRANSFORMATIONS = (
    "log1p",
    "shifted_log",
    "acosh",
    "scran",
    "tmm",
    "deseq2",
    "pearson",
    "analytic_pearson",
    "sctransform",
    "random_quantile",
    "sanity",
    "normalisr",
    "scaled_counts",
    "raw",
)


def _normalise_auto(value: Parameter) -> Parameter:
    if isinstance(value, str) and value.lower() in {"auto", "true", "estimated"}:
        return "TRUE"
    return value


def _suffix(value: Parameter) -> str:
    return "true" if _normalise_auto(value) == "TRUE" else str(value)


def _display(value: Parameter) -> str:
    value = _normalise_auto(value)
    if value == "TRUE":
        return "true"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _refinements(base: str) -> list[str]:
    return [base, f"{base}_Z_score", f"{base}_hvg", f"{base}_hvg_Z_score"]


def canonical_371_names() -> tuple[str, ...]:
    """Return the exact, ordered strategy names in ``integrated_45_371``."""
    names: list[str] = []
    size_factors = (10, 100, 1000, "mean")
    alphas = (0, 0.01, 0.05, 0.1, "TRUE")
    clips = ("none", 10, "sqrt_n", "sqrt_n30")

    for sf in size_factors:
        names.extend(_refinements(f"log(y/s + 1)_{sf}"))
    for alpha in alphas:
        for sf in size_factors:
            names.extend(_refinements(
                f"log(y/s + 1/(4α))_{sf}_alpha:{_suffix(alpha)}"))
    for alpha in alphas:
        for sf in size_factors:
            names.extend(_refinements(
                f"acosh(2αy/s + 1)_{sf}_alpha:{_suffix(alpha)}"))
    for method in ("scran", "TMM", "Deseq2"):
        names.extend(_refinements(method))

    # The reviewed 371 inventory uses the GLM fit for non-zero/estimated alpha
    # and the analytic fit for fixed alpha 0--0.1.  Both expose four clips.
    for alpha in (0.01, 0.05, 0.1, "TRUE"):
        for clip in clips:
            names.extend(_refinements(
                f"pearson_alpha:{_suffix(alpha)}_clip:{clip}"))
    for alpha in (0, 0.01, 0.05, 0.1):
        for clip in clips:
            names.extend(_refinements(
                f"pearson_analytic_alpha:{_suffix(alpha)}_clip:{clip}"))
    for clip in clips:
        names.extend(_refinements(f"SCTransformV2_clip:{clip}"))
    for alpha in alphas:
        names.extend(_refinements(
            f"rand_quantile_fnc_alpha:{_suffix(alpha)}"))

    names.extend(("Sanity", "normalisr"))
    for sf in size_factors:
        names.extend(_refinements(f"y_{sf}"))
    names.append("y")

    if len(names) != 371 or len(set(names)) != 371:  # defensive invariant
        raise AssertionError("canonical strategy inventory must contain 371 unique names")
    return tuple(names)


@dataclass(frozen=True)
class StrategySpace:
    """Parameter space used to enumerate preprocessing strategies.

    Use :meth:`canonical_371` for the publication inventory.  Construct the
    dataclass directly to choose size factors, overdispersion, clipping,
    refinements, transformations, or SCTransform theta values.
    """

    size_factors: tuple[Parameter, ...] = (10, 100, 1000, "mean")
    overdispersion: tuple[Parameter, ...] = (0, 0.01, 0.05, 0.1, "auto")
    clips: tuple[Parameter, ...] = ("none", 10, "sqrt_n", "sqrt_n30")
    hvg: tuple[bool, ...] = (False, True)
    z_score: tuple[bool, ...] = (False, True)
    sctransform_theta: tuple[Parameter, ...] = ("auto",)
    transformations: tuple[str, ...] = _ALL_TRANSFORMATIONS
    hvg_fraction: float = 0.2
    svg: tuple[bool, ...] = (False,)
    svg_fraction: float = 0.2
    preset: str | None = None

    def __post_init__(self) -> None:
        if not self.size_factors:
            raise ValueError("size_factors cannot be empty")
        for value in self.size_factors:
            if isinstance(value, str):
                if value.lower() != "mean":
                    raise ValueError(f"invalid size factor: {value!r}")
            elif float(value) <= 0:
                raise ValueError("numeric size factors must be positive")
        for value in (*self.overdispersion, *self.sctransform_theta):
            value = _normalise_auto(value)
            if value != "TRUE" and float(value) < 0:
                raise ValueError("overdispersion/theta values must be non-negative")
        for value in self.clips:
            if isinstance(value, str):
                if value.lower() not in {"none", "sqrt_n", "sqrt_n30"}:
                    raise ValueError(f"invalid clip: {value!r}")
            elif float(value) <= 0:
                raise ValueError("numeric clips must be positive")
        if not 0 < self.hvg_fraction <= 1 or not 0 < self.svg_fraction <= 1:
            raise ValueError("gene-selection fractions must be in (0, 1]")
        unknown = set(self.transformations).difference(_ALL_TRANSFORMATIONS)
        if unknown:
            raise ValueError(f"unknown transformations: {sorted(unknown)}")
        if self.preset not in {None, "canonical-371"}:
            raise ValueError(f"unknown preset: {self.preset!r}")

    @classmethod
    def canonical_371(cls) -> "StrategySpace":
        return cls(preset="canonical-371")


def _family(name: str) -> str:
    if name.startswith("log(y/s + 1/(4α))"):
        return "shifted_log"
    if name.startswith("log(y/s + 1)"):
        return "log1p"
    if name.startswith("acosh("):
        return "acosh"
    if name.startswith("scran"):
        return "scran"
    if name.startswith("TMM"):
        return "tmm"
    if name.startswith("Deseq2"):
        return "deseq2"
    if name.startswith("pearson_analytic"):
        return "analytic_pearson"
    if name.startswith("pearson_alpha"):
        return "pearson"
    if name.startswith("SCTransform"):
        return "sctransform"
    if name.startswith("rand_quantile"):
        return "random_quantile"
    if name == "Sanity":
        return "sanity"
    if name == "normalisr":
        return "normalisr"
    if name == "y":
        return "raw"
    if name.startswith("y_"):
        return "scaled_counts"
    raise ValueError(f"cannot classify strategy {name!r}")


class Preprocessor:
    """Enumerate and execute preprocessing strategies.

    Matrices are cells x genes by default.  Results retain that orientation;
    HVG/SVG strategies naturally have fewer output genes.
    """

    def __init__(
        self,
        space: StrategySpace | None = None,
        *,
        sanity_bin: str = "",
        sanity_dims: int = 40,
        show_progress: bool = False,
    ) -> None:
        self.space = space or StrategySpace.canonical_371()
        self.sanity_bin = sanity_bin
        self.sanity_dims = sanity_dims
        self.show_progress = show_progress

    @classmethod
    def canonical_371(cls, **kwargs: Any) -> "Preprocessor":
        return cls(StrategySpace.canonical_371(), **kwargs)

    @property
    def strategy_names(self) -> tuple[str, ...]:
        if self.space.preset == "canonical-371":
            return canonical_371_names()
        names, _ = self._engine_inventory()
        enabled = set(self.space.transformations)
        return tuple(name for name in names if _family(name) in enabled)

    def _engine_inventory(self) -> tuple[list[str], dict[str, str]]:
        from ._engine import list_method_names

        overdispersion = [_normalise_auto(x) for x in self.space.overdispersion]
        theta = [_normalise_auto(x) for x in self.space.sctransform_theta]
        names = list_method_names(
            [f"_{x}" for x in self.space.size_factors],
            overdispersion,
            list(self.space.hvg),
            list(self.space.z_score),
            sctransform_theta=theta,
            clip=list(self.space.clips),
            svg=list(self.space.svg),
        )
        aliases = {name: name for name in names}
        if self.space.preset == "canonical-371":
            # A single automatic theta is named SCTransform by the engine; the
            # publication inventory calls the same implementation SCTransformV2.
            for name in names:
                if name.startswith("SCTransform_clip:"):
                    aliases[name] = name.replace("SCTransform", "SCTransformV2", 1)
        return names, aliases

    def _select(self, selectors: Sequence[str] | None) -> tuple[str, ...]:
        inventory = self.strategy_names
        if selectors is None:
            return inventory
        selected: list[str] = []
        for selector in selectors:
            matches = ([selector] if selector in inventory else
                       [name for name in inventory if name.startswith(selector)])
            if not matches:
                raise KeyError(f"no strategy matches {selector!r}")
            for name in matches:
                if name not in selected:
                    selected.append(name)
        return tuple(selected)

    def select_strategy(
        self,
        transformation: str,
        *,
        size_factor: Parameter = "mean",
        overdispersion: Parameter = "auto",
        clip: Parameter = "none",
        hvg: bool = False,
        z_score: bool = False,
        sctransform_theta: Parameter = "auto",
    ) -> str:
        """Resolve preprocessing steps to one exact strategy name.

        ``transformation`` accepts the values documented by
        :class:`StrategySpace`, for example ``log1p``, ``shifted_log``,
        ``acosh``, ``pearson``, ``analytic_pearson`` or ``sctransform``.
        A clear error is raised when the requested combination is not present
        in this preprocessor's strategy space.
        """
        aliases = {
            "log": "log1p",
            "log1p": "log1p",
            "shifted-log": "shifted_log",
            "shifted_log": "shifted_log",
            "analytic-pearson": "analytic_pearson",
            "sct": "sctransform",
            "raw_counts": "raw",
            "counts": "scaled_counts",
        }
        transformation = aliases.get(transformation.lower(), transformation.lower())
        if transformation not in _ALL_TRANSFORMATIONS:
            raise ValueError(f"unknown transformation: {transformation!r}")

        sf = _display(size_factor)
        alpha = _display(overdispersion)
        clip_name = _display(clip)
        theta = _display(sctransform_theta)
        bases: list[str]
        if transformation == "log1p":
            bases = [f"log(y/s + 1)_{sf}"]
        elif transformation == "shifted_log":
            bases = [f"log(y/s + 1/(4α))_{sf}_alpha:{alpha}"]
        elif transformation == "acosh":
            bases = [f"acosh(2αy/s + 1)_{sf}_alpha:{alpha}"]
        elif transformation == "scran":
            bases = ["scran"]
        elif transformation == "tmm":
            bases = ["TMM"]
        elif transformation == "deseq2":
            bases = ["Deseq2"]
        elif transformation == "pearson":
            bases = [f"pearson_alpha:{alpha}_clip:{clip_name}",
                     f"pearson_alpha:{alpha}"]
        elif transformation == "analytic_pearson":
            bases = [f"pearson_analytic_alpha:{alpha}_clip:{clip_name}",
                     f"pearson_analytic_alpha:{alpha}"]
        elif transformation == "sctransform":
            bases = []
            if (self.space.preset != "canonical-371" or
                    _normalise_auto(sctransform_theta) == "TRUE"):
                bases.append(f"SCTransformV2_clip:{clip_name}")
            bases.extend([
                f"SCTransform_theta:{theta}_clip:{clip_name}",
                f"SCTransform_clip:{clip_name}",
                f"SCTransform_theta:{theta}",
                "SCTransform",
            ])
        elif transformation == "random_quantile":
            bases = [f"rand_quantile_fnc_alpha:{alpha}"]
        elif transformation == "sanity":
            bases = ["Sanity"]
        elif transformation == "normalisr":
            bases = ["normalisr"]
        elif transformation == "scaled_counts":
            bases = [f"y_{sf}"]
        else:
            bases = ["y"]

        refinement = ("_hvg" if hvg else "") + ("_Z_score" if z_score else "")
        inventory = set(self.strategy_names)
        for base in bases:
            candidate = base + refinement
            if candidate in inventory:
                return candidate
        requested = bases[0] + refinement
        raise ValueError(
            f"requested steps resolve to {requested!r}, which is not present "
            "in the configured strategy space"
        )

    @staticmethod
    def _counts_and_spatial(
        data: Any,
        spatial: np.ndarray | None,
        orientation: str,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if hasattr(data, "X") and hasattr(data, "obsm"):
            if spatial is None:
                spatial = data.obsm.get("spatial")
            data = data.X
            orientation = "cells-by-genes"
        try:
            from scipy import sparse
            if sparse.issparse(data):
                data = data.toarray()
        except ImportError:  # scipy is a declared dependency; defensive only
            pass
        array = np.asarray(data, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("counts must be a two-dimensional matrix")
        if not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError("counts must contain finite, non-negative values")
        if orientation == "cells-by-genes":
            counts = array.T
        elif orientation == "genes-by-cells":
            counts = array
        else:
            raise ValueError("orientation must be 'cells-by-genes' or 'genes-by-cells'")
        if np.any(counts.sum(axis=0) <= 0):
            raise ValueError(
                "counts must not contain all-zero cells; filter empty cells "
                "before preprocessing"
            )
        if spatial is not None:
            spatial = np.asarray(spatial, dtype=np.float64)
            if spatial.ndim != 2 or spatial.shape[0] != counts.shape[1]:
                raise ValueError("spatial must have one row per cell")
        return counts, spatial

    def transform_stream(
        self,
        data: Any,
        *,
        methods: Sequence[str] | None = None,
        spatial: np.ndarray | None = None,
        orientation: str = "cells-by-genes",
    ) -> Iterator[tuple[str, np.ndarray]]:
        """Yield selected ``(strategy_name, matrix)`` results one at a time."""
        from ._engine import transform_stream

        selected = set(self._select(methods))
        counts, spatial = self._counts_and_spatial(data, spatial, orientation)
        totals = counts.sum(axis=0)
        mean_total = float(np.mean(totals))
        sc_all = [
            totals / mean_total
            if isinstance(value, str) and value.lower() == "mean"
            else totals / float(value)
            for value in self.space.size_factors
        ]

        engine_names, aliases = self._engine_inventory()
        if self.space.preset == "canonical-371":
            canonical = set(canonical_371_names())
            mask = [aliases[name] in canonical and aliases[name] in selected
                    for name in engine_names]
        else:
            enabled = set(self.space.transformations)
            mask = [name in selected and _family(name) in enabled for name in engine_names]

        for engine_name, matrix in transform_stream(
            counts,
            sc_all,
            [f"_{x}" for x in self.space.size_factors],
            [_normalise_auto(x) for x in self.space.overdispersion],
            list(self.space.hvg),
            list(self.space.z_score),
            mask_vector=mask,
            sanity_bin=self.sanity_bin,
            n_sanity_dims=self.sanity_dims,
            hvg_prob=self.space.hvg_fraction,
            sctransform_theta=[_normalise_auto(x)
                              for x in self.space.sctransform_theta],
            clip=list(self.space.clips),
            svg=list(self.space.svg),
            svg_prob=self.space.svg_fraction,
            spatial_coords=spatial,
            show_progress=self.show_progress,
        ):
            name = aliases[engine_name]
            output = np.asarray(matrix, dtype=np.float32)
            if orientation == "cells-by-genes":
                output = output.T
            yield name, output

    def transform_one(
        self,
        data: Any,
        method: str,
        **kwargs: Any,
    ) -> np.ndarray:
        """Run one exact strategy and return its matrix."""
        if method not in self.strategy_names:
            raise KeyError(f"unknown exact strategy {method!r}")
        results = list(self.transform_stream(data, methods=[method], **kwargs))
        if len(results) != 1:
            if not results and method in {"Sanity", "normalisr"}:
                raise RuntimeError(
                    f"{method} is unavailable; install/configure its optional backend")
            raise RuntimeError(f"expected one result for {method!r}, got {len(results)}")
        return results[0][1]

    @staticmethod
    def _unrefined_name(method: str) -> str:
        return (method.replace("_hvg", "")
                .replace("_svg:moran", "")
                .replace("_Z_score", ""))

    def _gene_indices(
        self,
        data: Any,
        method: str,
        spatial: np.ndarray | None,
    ) -> np.ndarray | None:
        if "_hvg" not in method and "_svg:moran" not in method:
            return None

        # Run the same transformation without gene selection/Z-score.  The
        # engine ranks HVGs/SVGs on this base matrix, so these indices exactly
        # match those used to produce the selected result.
        base_space = replace(
            self.space,
            hvg=(False,),
            z_score=(False,),
            svg=(False,),
            preset=None,
        )
        base_pp = Preprocessor(
            base_space,
            sanity_bin=self.sanity_bin,
            sanity_dims=self.sanity_dims,
            show_progress=False,
        )
        base_method = self._unrefined_name(method)
        if base_method.startswith("SCTransformV2"):
            base_method = base_method.replace("SCTransformV2", "SCTransform", 1)
        base = base_pp.transform_one(
            data, base_method, spatial=spatial, orientation="cells-by-genes")

        if "_hvg" in method:
            n = max(1, int(base.shape[1] * self.space.hvg_fraction))
            return np.argsort(np.var(base, axis=0))[::-1][:n]

        if spatial is None:
            raise ValueError("SVG selection requires adata.obsm['spatial']")
        from ._engine.helpers import svg_indices_moran
        indices = svg_indices_moran(
            base.T, np.asarray(spatial), prob=self.space.svg_fraction)
        return np.asarray(indices, dtype=int)

    def transform_adata(
        self,
        adata: Any,
        method: str | None = None,
        *,
        transformation: str | None = None,
        size_factor: Parameter = "mean",
        overdispersion: Parameter = "auto",
        clip: Parameter = "none",
        hvg: bool = False,
        z_score: bool = False,
        sctransform_theta: Parameter = "auto",
        counts_layer: str | None = None,
        store_counts_layer: str | None = "counts",
    ) -> Any:
        """Apply one strategy to AnnData and return a new AnnData object.

        Select the strategy either with an exact ``method`` name or with
        explicit preprocessing steps.  ``adata.X`` is used by default;
        ``counts_layer`` can point to raw counts in ``adata.layers``.
        Observation metadata and spatial coordinates are preserved.  HVG/SVG
        workflows subset ``var`` with the exact gene indices used internally.
        The applied strategy is appended to ``out.uns['st_preprocess']['history']``.
        """
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "AnnData output requires `pip install st-preprocess[anndata]`."
            ) from exc
        if not isinstance(adata, ad.AnnData):
            raise TypeError("transform_adata expects an anndata.AnnData object")
        if method is not None and transformation is not None:
            raise ValueError("provide either method or transformation steps, not both")
        if method is None:
            if transformation is None:
                raise ValueError("provide an exact method or a transformation")
            method = self.select_strategy(
                transformation,
                size_factor=size_factor,
                overdispersion=overdispersion,
                clip=clip,
                hvg=hvg,
                z_score=z_score,
                sctransform_theta=sctransform_theta,
            )
        elif method not in self.strategy_names:
            raise KeyError(f"unknown exact strategy {method!r}")

        if counts_layer is None:
            counts = adata.X
        else:
            if counts_layer not in adata.layers:
                raise KeyError(f"adata.layers has no {counts_layer!r} layer")
            counts = adata.layers[counts_layer]
        spatial = adata.obsm.get("spatial")
        result = self.transform_one(
            counts, method, spatial=spatial, orientation="cells-by-genes")
        indices = self._gene_indices(counts, method, spatial)

        if indices is not None:
            out = adata[:, indices].copy()
            selected_counts = counts[:, indices]
        elif result.shape[1] == adata.n_vars:
            out = adata.copy()
            selected_counts = counts
        else:
            # Latent-output methods (for example Sanity) no longer correspond
            # one-to-one with input genes, so create explicit component names.
            import copy
            import pandas as pd
            out = ad.AnnData(
                X=result,
                obs=adata.obs.copy(),
                var=pd.DataFrame(index=[f"component_{i + 1}"
                                        for i in range(result.shape[1])]),
            )
            for key, value in adata.obsm.items():
                out.obsm[key] = value.copy()
            for key, value in adata.obsp.items():
                out.obsp[key] = value.copy()
            out.uns = copy.deepcopy(adata.uns)
            selected_counts = None

        if store_counts_layer is not None and selected_counts is not None:
            out.layers[store_counts_layer] = selected_counts.copy()
        out.X = result
        record = {
            "strategy": method,
            "counts_layer": counts_layer or "X",
            "input_shape": [int(adata.n_obs), int(adata.n_vars)],
            "output_shape": [int(out.n_obs), int(out.n_vars)],
        }
        metadata = out.uns.setdefault("st_preprocess", {})
        history = metadata.setdefault("history", {})
        if isinstance(history, list):  # migrate outputs from the early API draft
            history = {f"run_{i + 1:04d}": value
                       for i, value in enumerate(history)}
            metadata["history"] = history
        run_key = f"run_{len(history) + 1:04d}"
        history[run_key] = record
        metadata["last_strategy"] = method
        metadata["last_run"] = run_key
        return out


def preprocess_adata(
    adata: Any,
    method: str | None = None,
    *,
    space: StrategySpace | None = None,
    sanity_bin: str = "",
    **steps: Any,
) -> Any:
    """Convenience wrapper for applying one strategy to AnnData.

    By default the canonical 371 strategy space is used.  Pass ``space`` to
    select from a custom parameter grid.
    """
    return Preprocessor(
        space or StrategySpace.canonical_371(), sanity_bin=sanity_bin
    ).transform_adata(adata, method=method, **steps)
