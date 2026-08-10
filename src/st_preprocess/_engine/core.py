"""Pure-Python transform pipeline.

Mirrors transforms.core API exactly but replaces every R call with a
Python implementation.  No rpy2 / R dependency anywhere in this file.

The final inventory size is determined by the user-provided size-factor,
overdispersion, clip, gene-selection and Z-score axes.  The public API also
provides a curated canonical 371-strategy profile.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from .helpers import (
    z_score_rows, hvg_indices, apply_gene_indices,
    svg_indices_moran_W, build_spatial_weights,
)
from .numpy_methods import deseq2_transform, tmm_normalize

# ---------------------------------------------------------------------------
# Pure-Python transformation backends.
# ---------------------------------------------------------------------------
from . import glmpoi as _glmpoi
from . import scran as _scranpy


def _run_isolated_transform(
    kind: str,
    counts: np.ndarray,
    *,
    timeout_seconds: float = 3600,
    sanity_bin: str = "",
    n_sanity_dims: int = 40,
) -> np.ndarray:
    """Run one special transform in a clean interpreter with a hard deadline.

    ``start_new_session`` gives the worker its own process group.  If the
    deadline expires, the worker and any executable it launched are killed as
    one unit.  A direct Python subprocess is used instead of multiprocessing's
    Linux ``fork``, which is unsafe after FAISS/CUDA and thread pools start.
    """
    deadline = time.monotonic() + float(timeout_seconds)
    worker_path = Path(__file__).parent / "isolated_worker.py"

    with tempfile.TemporaryDirectory(
        prefix=f"st_preprocess_{kind}_") as tmp:
        counts_path = os.path.join(tmp, "counts.npy")
        output_path = os.path.join(tmp, "result.npy")
        np.save(counts_path, np.asarray(counts))

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"{kind} timeout while preparing input (>{timeout_seconds:.0f}s)")

        command = [
            sys.executable, str(worker_path), kind, counts_path, output_path,
        ]
        if kind == "sanity":
            command.extend([
                "--sanity-bin", sanity_bin,
                "--n-sanity-dims", str(n_sanity_dims),
            ])

        proc = subprocess.Popen(command, start_new_session=True)
        try:
            return_code = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            raise TimeoutError(
                f"{kind} timeout (>{timeout_seconds:.0f}s); process group killed") from exc

        if return_code != 0:
            raise RuntimeError(
                f"isolated {kind} worker exited with code {return_code}")
        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError(f"isolated {kind} worker produced no result")
        return np.load(output_path)


# ---------------------------------------------------------------------------
# Suffix helpers  (identical to core.py)
# ---------------------------------------------------------------------------

def _theta_suffix(theta: Any) -> str:
    return "_theta:true" if isinstance(theta, str) else f"_theta:{theta}"

def _clip_suffix(clip: Any) -> str:
    return f"_clip:{clip.lower()}" if isinstance(clip, str) else f"_clip:{clip}"

def _gsel_suffix(gs: Any) -> str:
    if gs is None:
        return ""
    if gs == "hvg":
        return "_hvg"
    return f"_svg:{gs}"


# ---------------------------------------------------------------------------
# Clip helpers
# ---------------------------------------------------------------------------

def _py_clip(mat: np.ndarray, clip: Any, n_obs: int) -> np.ndarray:
    if isinstance(clip, str) and clip.lower() == "none":
        return mat
    if isinstance(clip, str) and clip.lower() == "sqrt_n":
        val = float(np.sqrt(n_obs))
    elif isinstance(clip, str) and clip.lower() == "sqrt_n30":
        val = float(np.sqrt(n_obs / 30.0))
    else:
        val = float(clip)
    return np.clip(mat, -val, val)


def _glmpoi_clip(clip: Any, n_obs: int):
    """Convert clip spec to the form expected by glmpoi_py._clip."""
    if isinstance(clip, str) and clip.lower() == "none":
        return False
    if isinstance(clip, str) and clip.lower() == "sqrt_n":
        return True          # glmpoi_py: True → sqrt(n_cells)
    if isinstance(clip, str) and clip.lower() == "sqrt_n30":
        return float(np.sqrt(n_obs / 30.0))
    return float(clip)


def _get_sc_theta(theta_val: Any) -> Optional[float]:
    """Convert overdispersion-scale theta to NB theta for scanpy."""
    if isinstance(theta_val, str):
        return None            # scanpy default (auto)
    if float(theta_val) == 0.0:
        return 1e10            # Poisson limit
    return 1.0 / float(theta_val)


# ---------------------------------------------------------------------------
# Gene selection axis builder  (identical to core.py)
# ---------------------------------------------------------------------------

def _build_gene_sel_axes(hvg: List[bool], svg: List[bool]) -> List[Any]:
    axes: List[Any] = []
    if False in hvg:
        axes.append(None)
    if True in hvg:
        axes.append("hvg")
    if True in svg:
        axes.append("moran")
    return axes


# ---------------------------------------------------------------------------
# Method name enumeration  (identical to core.py list_method_names)
# ---------------------------------------------------------------------------

def list_method_names(
    sc_all_name: List[str],
    overdispersion: list,
    hvg: List[bool],
    z_score: List[bool],
    sctransform_theta: Optional[List[Any]] = None,
    clip: Optional[List[Any]] = None,
    svg: Optional[List[bool]] = None,
) -> List[str]:
    if sctransform_theta is None:
        sctransform_theta = [0, 0.01, 0.05, 0.1, "TRUE"]
    if clip is None:
        clip = ["none", 10, "sqrt_n", "sqrt_n30"]
    if svg is None:
        svg = [False]

    gene_sel   = _build_gene_sel_axes(hvg, svg)
    multi_theta = len(sctransform_theta) > 1
    multi_clip  = len(clip) > 1
    names: List[str] = []

    def _add(base: str, gs: Any, zs: bool) -> None:
        names.append(base + _gsel_suffix(gs) + ("_Z_score" if zs else ""))

    # 1. log(y/s + 1)
    for sn in sc_all_name:
        for gs in gene_sel:
            for zs in z_score:
                _add(f"log(y/s + 1){sn}", gs, zs)

    # 2. shifted_log
    for alpha in overdispersion:
        for sn in sc_all_name:
            a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
            for gs in gene_sel:
                for zs in z_score:
                    _add(f"log(y/s + 1/(4α)){sn}{a_sfx}", gs, zs)

    # 3. acosh
    for alpha in overdispersion:
        for sn in sc_all_name:
            a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
            for gs in gene_sel:
                for zs in z_score:
                    _add(f"acosh(2αy/s + 1){sn}{a_sfx}", gs, zs)

    # 4-6. scran / TMM / DESeq2
    for label in ("scran", "TMM", "Deseq2"):
        for gs in gene_sel:
            for zs in z_score:
                _add(label, gs, zs)

    # 7. pearson
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        for c_val in clip:
            c_sfx = _clip_suffix(c_val) if multi_clip else ""
            for gs in gene_sel:
                for zs in z_score:
                    _add(f"pearson{a_sfx}{c_sfx}", gs, zs)

    # 8. pearson_analytic
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        for c_val in clip:
            c_sfx = _clip_suffix(c_val) if multi_clip else ""
            for gs in gene_sel:
                for zs in z_score:
                    _add(f"pearson_analytic{a_sfx}{c_sfx}", gs, zs)

    # 9. SCTransform
    for theta in sctransform_theta:
        t_sfx = _theta_suffix(theta) if multi_theta else ""
        for c_val in clip:
            c_sfx = _clip_suffix(c_val) if multi_clip else ""
            for gs in gene_sel:
                for zs in z_score:
                    _add(f"SCTransform{t_sfx}{c_sfx}", gs, zs)

    # 10. rand_quantile
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        for gs in gene_sel:
            for zs in z_score:
                _add(f"rand_quantile_fnc{a_sfx}", gs, zs)

    names.append("Sanity")
    names.append("normalisr")

    # 11. y / sf
    for sn in sc_all_name:
        for gs in gene_sel:
            for zs in z_score:
                _add(f"y{sn}", gs, zs)

    names.append("y")
    return names


def build_mask(all_names: List[str], methods: Optional[List[str]]) -> List[bool]:
    if not methods:
        return [True] * len(all_names)
    methods_lower = [m.lower() for m in methods]
    return [any(n.lower().startswith(m) for m in methods_lower) for n in all_names]


# ---------------------------------------------------------------------------
# Gene-sel / Z-score fan-out helper  (mirrors core.py _iter_gsel_z)
# ---------------------------------------------------------------------------

def _iter_gsel_z(
    base: np.ndarray,
    base_name: str,
    gene_sel: List[Any],
    Z: List[bool],
    mask_vector: List[bool],
    idx: int,
    pbar,
    hvg_prob: float = 0.2,
    spatial_W=None,
    spatial_S0: float = 1.0,
    svg_prob: float = 0.2,
) -> Generator[Tuple[int, str, np.ndarray], None, None]:
    n = len(gene_sel) * len(Z)
    if not any(mask_vector[idx: idx + n]):
        yield idx + n, None, None
        return

    sel_cache: dict = {}

    for gs in gene_sel:
        if gs not in sel_cache:
            if gs is None:
                sel_cache[gs] = base
            elif gs == "hvg":
                try:
                    indices = hvg_indices(base, prob=hvg_prob)
                    sel_cache[gs] = apply_gene_indices(base, indices)
                except Exception:
                    sel_cache[gs] = base
            elif gs == "moran":
                if spatial_W is not None:
                    try:
                        indices = svg_indices_moran_W(base, spatial_W, spatial_S0,
                                                      prob=svg_prob)
                        sel_cache[gs] = apply_gene_indices(base, indices)
                    except Exception:
                        sel_cache[gs] = base
                else:
                    sel_cache[gs] = base
            else:
                sel_cache[gs] = base
        c_sel = sel_cache[gs]

        for zs in Z:
            if mask_vector[idx]:
                name  = base_name + _gsel_suffix(gs) + ("_Z_score" if zs else "")
                c_out = z_score_rows(np.array(c_sel)) if zs else np.array(c_sel)
                pbar.set_postfix_str(name[-50:], refresh=False)
                pbar.update(1)
                yield idx + 1, name, c_out
            else:
                yield idx + 1, None, None
            idx += 1


# ---------------------------------------------------------------------------
# Inner stream generator
# ---------------------------------------------------------------------------

def _transform_stream_inner(
    counts, sc_all, sc_all_name, overdispersion, HVG, Z,
    mask_vector, gene_sel,
    sanity_bin, n_sanity_dims, hvg_prob,
    sctransform_theta, clip, svg, svg_prob,
    spatial_coords, show_progress,
    multi_theta, multi_clip, n_obs, n_gsz,
) -> Generator[Tuple[str, np.ndarray], None, None]:

    idx  = 0
    pbar = tqdm(total=sum(mask_vector), desc="transform_py", unit="method",
                disable=not show_progress)

    def _need(n: int) -> bool:
        return any(mask_vector[idx: idx + n])

    _spatial_W  = None
    _spatial_S0 = 1.0
    if spatial_coords is not None and "moran" in gene_sel:
        try:
            _spatial_W, _spatial_S0 = build_spatial_weights(spatial_coords)
        except Exception:
            pass

    def _emit_gen(base, base_name):
        nonlocal idx
        for new_idx, name, mat in _iter_gsel_z(
            base, base_name, gene_sel, Z,
            mask_vector, idx, pbar,
            hvg_prob=hvg_prob,
            spatial_W=_spatial_W, spatial_S0=_spatial_S0,
            svg_prob=svg_prob,
        ):
            idx = new_idx
            if name is not None:
                yield name, mat

    # Pre-compute size factors once (normed_sum) for glmpoi methods
    _sf_normed = _glmpoi._estimate_size_factors(counts)

    # ------------------------------------------------------------------
    # 1. log(y/s + 1)
    # ------------------------------------------------------------------
    for i, sf in enumerate(sc_all):
        base_name = f"log(y/s + 1){sc_all_name[i]}"
        if _need(n_gsz):
            yield from _emit_gen(np.log1p(counts / sf), base_name)
        else:
            idx += n_gsz

    # ------------------------------------------------------------------
    # 2. shifted_log  — glmpoi_py.shifted_log_transform
    #    Loop restructured: alpha-outer / sf-inner (mirrors core.py).
    #    For each (alpha, sf): normalise counts by sf first, then call
    #    shifted_log_transform with size_factors=1 (already normalised).
    # ------------------------------------------------------------------
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        n_this_alpha = len(sc_all) * n_gsz
        if not any(mask_vector[idx: idx + n_this_alpha]):
            idx += n_this_alpha
            continue

        od = True if isinstance(alpha, str) else alpha
        for i, sf in enumerate(sc_all):
            base_name = f"log(y/s + 1/(4α)){sc_all_name[i]}{a_sfx}"
            if _need(n_gsz):
                norm = counts / sf
                # pass sf=1 (already normalised); glmpoi uses normed_sum
                # only when overdispersion=True — in that case we need real sf
                if isinstance(alpha, str):
                    base = _glmpoi.shifted_log_transform(
                        counts, sf=_sf_normed, overdispersion=True)
                else:
                    ones = np.ones(counts.shape[1])
                    base = _glmpoi.shifted_log_transform(
                        norm, sf=ones, overdispersion=od)
                yield from _emit_gen(np.asarray(base, dtype=np.float32), base_name)
            else:
                idx += n_gsz

    # ------------------------------------------------------------------
    # 3. acosh  — glmpoi_py.acosh_transform
    # ------------------------------------------------------------------
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        n_this_alpha = len(sc_all) * n_gsz
        if not any(mask_vector[idx: idx + n_this_alpha]):
            idx += n_this_alpha
            continue

        od = True if isinstance(alpha, str) else float(alpha)
        for i, sf in enumerate(sc_all):
            base_name = f"acosh(2αy/s + 1){sc_all_name[i]}{a_sfx}"
            if _need(n_gsz):
                if isinstance(alpha, str):
                    base = _glmpoi.acosh_transform(
                        counts, sf=_sf_normed, overdispersion=True)
                else:
                    norm = counts / sf
                    ones = np.ones(counts.shape[1])
                    base = _glmpoi.acosh_transform(
                        norm, sf=ones, overdispersion=od)
                yield from _emit_gen(np.asarray(base, dtype=np.float32), base_name)
            else:
                idx += n_gsz

    # ------------------------------------------------------------------
    # 4. scran — pure-Python approximation of the Bioconductor workflow.
    # Never substitute another transform under the canonical scran label.
    # ------------------------------------------------------------------
    if _need(n_gsz):
        try:
            base = _scranpy.scran_normalize(counts)
        except Exception as e:
            raise RuntimeError(
                "scran preprocessing failed; no fallback was applied because "
                "returning log1p output under the scran label would be misleading"
            ) from e
        yield from _emit_gen(np.asarray(base, dtype=np.float32), "scran")
    else:
        idx += n_gsz

    # ------------------------------------------------------------------
    # 5. TMM
    # ------------------------------------------------------------------
    if _need(n_gsz):
        yield from _emit_gen(tmm_normalize(counts).astype(np.float32), "TMM")
    else:
        idx += n_gsz

    # ------------------------------------------------------------------
    # 6. DESeq2
    # ------------------------------------------------------------------
    if _need(n_gsz):
        yield from _emit_gen(deseq2_transform(counts).astype(np.float32), "Deseq2")
    else:
        idx += n_gsz

    # ------------------------------------------------------------------
    # 7. pearson  — glmpoi_py.pearson_residuals
    #    Plan-1: compute unclipped residuals once per alpha, apply clip in Python.
    # ------------------------------------------------------------------
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        od = True if isinstance(alpha, str) else alpha
        n_this_alpha = len(clip) * n_gsz
        if not any(mask_vector[idx: idx + n_this_alpha]):
            idx += n_this_alpha
            continue

        base_unclipped = _glmpoi.pearson_residuals(
            counts, sf=_sf_normed, overdispersion=od,
            clipping=False, overdispersion_shrinkage=True,
        ).astype(np.float32)

        for c_val in clip:
            c_sfx     = _clip_suffix(c_val) if multi_clip else ""
            base_name = f"pearson{a_sfx}{c_sfx}"
            if _need(n_gsz):
                base = _py_clip(base_unclipped, c_val, n_obs)
                yield from _emit_gen(base, base_name)
            else:
                idx += n_gsz

        del base_unclipped

    # ------------------------------------------------------------------
    # 8. pearson_analytic  — glmpoi_py.analytic_pearson_residuals
    #    Compute once per alpha and apply the requested clip variants.
    # ------------------------------------------------------------------
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        od = True if isinstance(alpha, str) else alpha
        n_this_alpha = len(clip) * n_gsz
        if not any(mask_vector[idx: idx + n_this_alpha]):
            idx += n_this_alpha
            continue
        base_unclipped = _glmpoi.analytic_pearson_residuals(
            counts, sf=_sf_normed, overdispersion=od, clipping=False,
        ).astype(np.float32)
        for c_val in clip:
            c_sfx = _clip_suffix(c_val) if multi_clip else ""
            base_name = f"pearson_analytic{a_sfx}{c_sfx}"
            if _need(n_gsz):
                yield from _emit_gen(_py_clip(base_unclipped, c_val, n_obs), base_name)
            else:
                idx += n_gsz
        del base_unclipped

    # ------------------------------------------------------------------
    # 9. SCTransform  — scanpy.experimental.pp.normalize_pearson_residuals
    #    Plan-1: unclipped once per theta, clip in Python.
    # ------------------------------------------------------------------
    n_sct_theta = len(sctransform_theta)
    n_sct_clip  = len(clip)
    n_sct_total = n_sct_theta * n_sct_clip * n_gsz

    if any(mask_vector[idx: idx + n_sct_total]):
        try:
            import anndata as ad
            import scanpy as sc
        except ImportError as exc:
            raise ImportError(
                "SCTransform strategies require the optional dependencies; "
                "install with `pip install st-preprocess[sctransform]`."
            ) from exc
        adata1 = ad.AnnData(X=counts.T)
        for theta in sctransform_theta:
            t_sfx        = _theta_suffix(theta) if multi_theta else ""
            sc_theta_val = _get_sc_theta(theta)
            n_this_theta = n_sct_clip * n_gsz

            if not any(mask_vector[idx: idx + n_this_theta]):
                idx += n_this_theta
                continue

            try:
                if sc_theta_val is None:
                    raw_unclipped = np.array(
                        sc.experimental.pp.normalize_pearson_residuals(
                            adata1, clip=float("inf"), inplace=False)["X"].T,
                        dtype=np.float32)
                else:
                    raw_unclipped = np.array(
                        sc.experimental.pp.normalize_pearson_residuals(
                            adata1, theta=sc_theta_val, clip=float("inf"),
                            inplace=False)["X"].T,
                        dtype=np.float32)
            except Exception as exc:
                raise RuntimeError(
                    f"SCTransform failed for theta={theta!r}"
                ) from exc

            for c_val in clip:
                c_sfx     = _clip_suffix(c_val) if multi_clip else ""
                base_name = f"SCTransform{t_sfx}{c_sfx}"
                if _need(n_gsz):
                    base = _py_clip(raw_unclipped, c_val, n_obs)
                    yield from _emit_gen(base, base_name)
                else:
                    idx += n_gsz

            del raw_unclipped
    else:
        idx += n_sct_total

    # ------------------------------------------------------------------
    # 10. rand_quantile  — glmpoi_py.randomized_quantile_residuals
    # ------------------------------------------------------------------
    for alpha in overdispersion:
        a_sfx = "_alpha:true" if isinstance(alpha, str) else f"_alpha:{alpha}"
        od = True if isinstance(alpha, str) else alpha
        base_name = f"rand_quantile_fnc{a_sfx}"
        if _need(n_gsz):
            base = _glmpoi.randomized_quantile_residuals(
                counts, sf=_sf_normed, overdispersion=od,
                overdispersion_shrinkage=True, seed=0,
            ).astype(np.float32)
            yield from _emit_gen(base, base_name)
        else:
            idx += n_gsz

    # ------------------------------------------------------------------
    # 11. Sanity — isolated process group with an end-to-end hard timeout
    # ------------------------------------------------------------------
    if idx < len(mask_vector) and mask_vector[idx]:
        try:
            res = _run_isolated_transform(
                "sanity", counts,
                timeout_seconds=3600,
                sanity_bin=sanity_bin,
                n_sanity_dims=n_sanity_dims,
            )
            pbar.set_postfix_str("Sanity", refresh=False)
            pbar.update(1)
            yield "Sanity", res
        except Exception as e:
            tqdm.write(f"  [SKIP] Sanity: {e}")
    idx += 1

    # ------------------------------------------------------------------
    # 12. normalisr — clean interpreter, never fork the CUDA/threaded parent
    # ------------------------------------------------------------------
    if idx < len(mask_vector) and mask_vector[idx]:
        try:
            res = _run_isolated_transform(
                "normalisr", counts, timeout_seconds=3600)
            pbar.set_postfix_str("normalisr", refresh=False)
            pbar.update(1)
            yield "normalisr", res
        except Exception as e:
            tqdm.write(f"  [SKIP] normalisr: {e}")
    idx += 1

    # ------------------------------------------------------------------
    # 13. y / size factor
    # ------------------------------------------------------------------
    for i, sf in enumerate(sc_all):
        base_name = f"y{sc_all_name[i]}"
        if _need(n_gsz):
            yield from _emit_gen((counts / sf).astype(np.float32), base_name)
        else:
            idx += n_gsz

    # ------------------------------------------------------------------
    # 14. y raw
    # ------------------------------------------------------------------
    if idx < len(mask_vector) and mask_vector[idx]:
        pbar.set_postfix_str("y", refresh=False)
        pbar.update(1)
        yield "y", np.array(counts, dtype=np.float32)

    pbar.close()


# ---------------------------------------------------------------------------
# Public generators / wrappers
# ---------------------------------------------------------------------------

def transform_stream(
    counts: np.ndarray,
    sc_all: list,
    sc_all_name: List[str],
    overdispersion: list,
    HVG: List[bool],
    Z: List[bool],
    mask_vector: List[bool],
    sanity_bin: str = "",
    n_sanity_dims: int = 40,
    hvg_prob: float = 0.2,
    sctransform_theta: Optional[List[Any]] = None,
    clip: Optional[List[Any]] = None,
    svg: Optional[List[bool]] = None,
    svg_prob: float = 0.2,
    spatial_coords: Optional[np.ndarray] = None,
    show_progress: bool = False,
) -> Generator[Tuple[str, np.ndarray], None, None]:
    """Yield (name, matrix) one at a time — O(1 matrix) peak memory."""
    if sctransform_theta is None:
        sctransform_theta = [0, 0.01, 0.05, 0.1, "TRUE"]
    if clip is None:
        clip = ["none", 10, "sqrt_n", "sqrt_n30"]
    if svg is None:
        svg = [False]

    gene_sel    = _build_gene_sel_axes(HVG, svg)
    multi_theta = len(sctransform_theta) > 1
    multi_clip  = len(clip) > 1
    counts      = np.array(counts, dtype=np.float64)
    n_obs       = counts.shape[1]
    n_gsz       = len(gene_sel) * len(Z)

    yield from _transform_stream_inner(
        counts, sc_all, sc_all_name, overdispersion, HVG, Z,
        mask_vector, gene_sel,
        sanity_bin, n_sanity_dims, hvg_prob,
        sctransform_theta, clip, svg, svg_prob,
        spatial_coords, show_progress,
        multi_theta, multi_clip, n_obs, n_gsz,
    )


def transform_mask(
    counts: np.ndarray,
    sc_all: list,
    sc_all_name: List[str],
    overdispersion: list,
    HVG: List[bool],
    Z: List[bool],
    mask_vector: List[bool],
    sanity_bin: str = "",
    n_sanity_dims: int = 40,
    hvg_prob: float = 0.2,
    sctransform_theta: Optional[List[Any]] = None,
    clip: Optional[List[Any]] = None,
    svg: Optional[List[bool]] = None,
    svg_prob: float = 0.2,
    spatial_coords: Optional[np.ndarray] = None,
    show_progress: bool = False,
) -> Tuple[List[np.ndarray], List[str]]:
    if sctransform_theta is None:
        sctransform_theta = [0, 0.01, 0.05, 0.1, "TRUE"]
    if clip is None:
        clip = ["none", 10, "sqrt_n", "sqrt_n30"]
    if svg is None:
        svg = [False]

    countslist: List[np.ndarray] = []
    namelist:   List[str]        = []
    for name, mat in transform_stream(
        counts, sc_all, sc_all_name, overdispersion, HVG, Z,
        mask_vector=mask_vector,
        sanity_bin=sanity_bin, n_sanity_dims=n_sanity_dims,
        hvg_prob=hvg_prob,
        sctransform_theta=sctransform_theta,
        clip=clip, svg=svg, svg_prob=svg_prob,
        spatial_coords=spatial_coords,
        show_progress=show_progress,
    ):
        countslist.append(mat)
        namelist.append(name)
    return countslist, namelist


def transform(
    counts: np.ndarray,
    sc_all: list,
    sc_all_name: List[str],
    overdispersion: list,
    HVG: List[bool],
    Z: List[bool],
    sanity_bin: str = "",
    n_sanity_dims: int = 40,
    hvg_prob: float = 0.2,
    sctransform_theta: Optional[List[Any]] = None,
    clip: Optional[List[Any]] = None,
    svg: Optional[List[bool]] = None,
    svg_prob: float = 0.2,
    spatial_coords: Optional[np.ndarray] = None,
    show_progress: bool = False,
) -> Tuple[List[np.ndarray], List[str]]:
    if sctransform_theta is None:
        sctransform_theta = [0, 0.01, 0.05, 0.1, "TRUE"]
    if clip is None:
        clip = ["none", 10, "sqrt_n", "sqrt_n30"]
    if svg is None:
        svg = [False]
    all_names = list_method_names(
        sc_all_name, overdispersion, HVG, Z,
        sctransform_theta=sctransform_theta, clip=clip, svg=svg)
    return transform_mask(
        counts, sc_all, sc_all_name, overdispersion, HVG, Z,
        mask_vector=[True] * len(all_names),
        sanity_bin=sanity_bin, n_sanity_dims=n_sanity_dims,
        hvg_prob=hvg_prob,
        sctransform_theta=sctransform_theta,
        clip=clip, svg=svg, svg_prob=svg_prob,
        spatial_coords=spatial_coords,
        show_progress=show_progress,
    )
