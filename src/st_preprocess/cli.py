"""Command-line interface for st-preprocess."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from .api import Preprocessor, StrategySpace
from .recommend import preprocess_platform, recommend_strategy


def _csv_values(text: str, *, numeric: bool = False) -> tuple:
    values = []
    for raw in text.split(","):
        value = raw.strip()
        special = {"mean", "auto", "true", "estimated", "none",
                   "sqrt_n", "sqrt_n30"}
        if numeric and value.lower() not in special:
            number = float(value)
            value = int(number) if number.is_integer() else number
        values.append(value)
    return tuple(values)


def _load(path: Path):
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        archive = np.load(path)
        if len(archive.files) != 1:
            raise ValueError("NPZ input must contain exactly one array")
        return archive[archive.files[0]]
    if path.suffix == ".h5ad":
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "H5AD input requires `pip install st-preprocess[anndata]`") from exc
        return ad.read_h5ad(path)
    raise ValueError("input must be .npy, single-array .npz, or .h5ad")


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def _preprocessor(args) -> Preprocessor:
    if args.preset == "canonical-371":
        space = StrategySpace.canonical_371()
    else:
        space = StrategySpace(
            size_factors=_csv_values(args.size_factors, numeric=True),
            overdispersion=_csv_values(args.overdispersion, numeric=True),
            clips=_csv_values(args.clip, numeric=True),
            hvg=(False, True) if args.hvg == "both" else (args.hvg == "yes",),
            z_score=(False, True) if args.z_score == "both" else
                    (args.z_score == "yes",),
            transformations=tuple(x.strip() for x in args.transformations.split(",")),
        )
    return Preprocessor(space, sanity_bin=args.sanity_bin,
                        show_progress=args.progress)


def _add_space_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--preset", choices=("canonical-371", "custom"),
                        default="canonical-371")
    parser.add_argument("--size-factors", default="10,100,1000,mean")
    parser.add_argument("--overdispersion", default="0,0.01,0.05,0.1,auto")
    parser.add_argument("--clip", default="none,10,sqrt_n,sqrt_n30")
    parser.add_argument("--hvg", choices=("no", "yes", "both"), default="both")
    parser.add_argument("--z-score", choices=("no", "yes", "both"), default="both")
    parser.add_argument("--transformations", default=",".join(
        StrategySpace().transformations))
    parser.add_argument("--sanity-bin", default="")
    parser.add_argument("--progress", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(prog="st-preprocess")
    commands = parser.add_subparsers(dest="command", required=True)

    list_parser = commands.add_parser("list", help="list strategy names")
    _add_space_args(list_parser)

    run_parser = commands.add_parser("run", help="materialize selected strategies")
    run_parser.add_argument("input", type=Path)
    run_parser.add_argument("output", type=Path)
    run_parser.add_argument("--methods", action="append", required=True,
                            help="exact name or prefix; repeat to select more")
    run_parser.add_argument("--orientation", choices=("cells-by-genes", "genes-by-cells"),
                            default="cells-by-genes")
    _add_space_args(run_parser)

    adata_parser = commands.add_parser(
        "adata", help="apply one strategy and write a processed .h5ad")
    adata_parser.add_argument("input", type=Path)
    adata_parser.add_argument("output", type=Path)
    selection = adata_parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--method", help="exact strategy name")
    selection.add_argument("--transformation", help="transformation step, e.g. log1p")
    selection.add_argument("--platform", help="choose the Figure 6 best strategy")
    adata_parser.add_argument("--panel-size", type=int,
                              help="optional platform disambiguation")
    adata_parser.add_argument("--size-factor", default="mean")
    adata_parser.add_argument("--alpha", default="auto")
    adata_parser.add_argument("--clip-step", default="none")
    adata_parser.add_argument("--theta", default="auto")
    adata_parser.add_argument("--use-hvg", action="store_true")
    adata_parser.add_argument("--use-z-score", action="store_true")
    adata_parser.add_argument("--counts-layer")
    adata_parser.add_argument("--store-counts-layer", default="counts",
                              help="output layer name, or 'none'")
    _add_space_args(adata_parser)

    recommend_parser = commands.add_parser(
        "recommend", help="show the Figure 6 best strategy for a platform")
    recommend_parser.add_argument("platform")
    recommend_parser.add_argument("--panel-size", type=int)

    args = parser.parse_args()
    if args.command == "recommend":
        recommendation = recommend_strategy(
            args.platform, panel_size=args.panel_size)
        print(json.dumps(recommendation.as_dict(), indent=2, ensure_ascii=False))
        return

    pp = _preprocessor(args)
    if args.command == "list":
        for name in pp.strategy_names:
            print(name)
        print(f"Total: {len(pp.strategy_names)}")
        return

    if args.command == "adata":
        data = _load(args.input)
        store_layer = (None if args.store_counts_layer.lower() == "none"
                       else args.store_counts_layer)
        if args.platform:
            output = preprocess_platform(
                data,
                args.platform,
                panel_size=args.panel_size,
                counts_layer=args.counts_layer,
                store_counts_layer=store_layer,
                sanity_bin=args.sanity_bin,
            )
        else:
            output = pp.transform_adata(
                data,
                method=args.method,
                transformation=args.transformation,
                size_factor=args.size_factor,
                overdispersion=args.alpha,
                clip=args.clip_step,
                hvg=args.use_hvg,
                z_score=args.use_z_score,
                sctransform_theta=args.theta,
                counts_layer=args.counts_layer,
                store_counts_layer=store_layer,
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output.write_h5ad(args.output)
        print(f"{output.uns['st_preprocess']['last_strategy']} -> {args.output}")
        return

    data = _load(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, matrix in pp.transform_stream(
        data, methods=args.methods, orientation=args.orientation):
        filename = f"{_safe_name(name)}.npy"
        np.save(args.output / filename, matrix)
        manifest.append({"strategy": name, "file": filename,
                         "shape": list(matrix.shape)})
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
