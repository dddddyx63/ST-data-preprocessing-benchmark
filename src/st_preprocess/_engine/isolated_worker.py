"""Process-isolated workers for transforms unsafe after CUDA/thread startup.

This file is executed directly by the internal transformation engine. Keeping these
operations in a fresh interpreter avoids forking a process that already owns
FAISS/CUDA resources and many worker threads.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd


def run_sanity(counts_path: str, output_path: str,
               sanity_bin: str, n_dims: int) -> None:
    counts = np.load(counts_path, mmap_mode="r")
    with tempfile.TemporaryDirectory(prefix="st_preprocess_sanity_") as tmp:
        genes = [f"Gene_{i}" for i in range(counts.shape[0])]
        cells = [f"Cell_{i}" for i in range(counts.shape[1])]
        matrix_path = os.path.join(tmp, "matrix.tsv")
        pd.DataFrame(counts, index=genes, columns=cells).reset_index().rename(
            columns={"index": "GeneID"}
        ).to_csv(matrix_path, sep="\t", index=False)
        genes_path = os.path.join(tmp, "genes.txt")
        cells_path = os.path.join(tmp, "cells.txt")
        with open(genes_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(genes))
        with open(cells_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(cells))
        subprocess.run(
            [sanity_bin, "-f", matrix_path,
             "-mtx_genes", genes_path, "-mtx_cells", cells_path,
             "-d", tmp, "-n", str(n_dims)],
            check=True,
        )
        result = pd.read_csv(
            os.path.join(tmp, "log_transcription_quotients.txt"),
            sep="\t", header=0,
        ).iloc[:, 1:].values
        np.save(output_path, result)


def run_normalisr(counts_path: str, output_path: str) -> None:
    from normalisr import normalisr as nsr

    counts = np.load(counts_path, mmap_mode="r")
    norm_res = nsr.lcpm(counts, nth=1)
    covars = nsr.normcov(norm_res[3])
    size_factors = nsr.scaling_factor(counts)
    weight = nsr.compute_var(norm_res[0], covars)
    normvar_res = nsr.normvar(
        norm_res[0], covars, weight, size_factors, nth=1, normmean=True)
    np.save(output_path, normvar_res[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["sanity", "normalisr"])
    parser.add_argument("counts_path")
    parser.add_argument("output_path")
    parser.add_argument("--sanity-bin")
    parser.add_argument("--n-sanity-dims", type=int, default=40)
    args = parser.parse_args()

    if args.kind == "sanity":
        if not args.sanity_bin:
            parser.error("--sanity-bin is required for sanity")
        run_sanity(
            args.counts_path, args.output_path,
            args.sanity_bin, args.n_sanity_dims)
    else:
        run_normalisr(args.counts_path, args.output_path)


if __name__ == "__main__":
    main()
