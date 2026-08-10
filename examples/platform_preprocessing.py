"""Choose the benchmark recommendation for a platform and preprocess AnnData."""

import argparse

import anndata as ad

from st_preprocess import preprocess_platform, recommend_strategy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--platform", required=True)
    parser.add_argument("--counts-layer")
    args = parser.parse_args()

    adata = ad.read_h5ad(args.input)
    recommendation = recommend_strategy(
        args.platform, panel_size=adata.n_vars)
    print(f"Selected: {recommendation.method}")

    processed = preprocess_platform(
        adata,
        platform=args.platform,
        counts_layer=args.counts_layer,
    )
    processed.write_h5ad(args.output)


if __name__ == "__main__":
    main()

