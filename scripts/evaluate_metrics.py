#!/usr/bin/env python3
"""Calculate NC, SF, or GSR for selected preprocessing workflows."""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad

from st_preprocess import Preprocessor, evaluate_gsr, evaluate_nc, evaluate_sf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("nc", "sf", "gsr"))
    parser.add_argument("input", type=Path, help="Raw-count H5AD input")
    parser.add_argument("output", type=Path, help="Output CSV")
    parser.add_argument(
        "--method", action="append", required=True,
        help="Exact canonical method name; repeat for multiple methods")
    parser.add_argument("--counts-layer")
    parser.add_argument("--cell-type-key", default="cell_type")
    parser.add_argument("--n-neighbors", type=int, default=50)
    parser.add_argument("--n-components", type=int, default=20)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--min-counts", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adata = ad.read_h5ad(args.input)
    counts = adata.layers[args.counts_layer] if args.counts_layer else adata.X
    preprocessor = Preprocessor.canonical_371(show_progress=True)
    common = {
        "n_neighbors": args.n_neighbors,
        "n_components": args.n_components,
    }
    if args.metric == "nc":
        result = evaluate_nc(
            preprocessor, counts, args.method,
            n_repeats=args.n_repeats,
            min_counts=args.min_counts,
            random_state=args.seed,
            **common,
        )
    elif args.metric == "sf":
        result = evaluate_sf(
            preprocessor, counts, args.method,
            min_counts=args.min_counts,
            random_state=args.seed, **common)
    else:
        if args.cell_type_key not in adata.obs:
            parser.error(f"obs has no column {args.cell_type_key!r}")
        result = evaluate_gsr(
            preprocessor, counts,
            adata.obs[args.cell_type_key].to_numpy(), args.method,
            min_counts=args.min_counts,
            random_state=args.seed, **common)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output)
    print(result)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
