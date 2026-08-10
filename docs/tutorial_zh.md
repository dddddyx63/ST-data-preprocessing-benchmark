# st-preprocess 中文教程

本教程介绍如何安装工具、查询平台推荐、运行单个预处理策略、自定义参数空间，以及如何理解输出 AnnData。

## 1. 安装

建议使用独立虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[anndata]"
```

如果需要 SCTransform：

```bash
python -m pip install ".[sctransform]"
```

验证安装：

```bash
st-preprocess list --preset canonical-371 | tail
```

最后一行应为 `Total: 371`。

## 2. 输入数据要求

推荐输入 AnnData：

- `adata.X` 或指定的 `adata.layers[...]` 必须是原始 counts；
- 矩阵方向为 cells/spots × genes；
- 数值必须有限、非负；
- 使用 SVG 策略时需要 `adata.obsm["spatial"]`；
- `obs`、`var`、`obsm` 和 `uns` 会保留到输出对象。

检查数据：

```python
import anndata as ad
import numpy as np
from scipy import sparse

adata = ad.read_h5ad("input.h5ad")
counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
minimum = counts.min() if not sparse.issparse(counts) else counts.data.min()
print(adata.shape, minimum)
```

## 3. 按平台自动选择最佳策略

先查询推荐但不运行：

```python
from st_preprocess import recommend_strategy

rec = recommend_strategy("10x Visium")
print(rec.group)
print(rec.method)
print(rec.score)
```

直接处理 AnnData：

```python
from st_preprocess import preprocess_platform

processed = preprocess_platform(
    adata,
    platform="10x Visium",
    counts_layer="counts",  # 原始 counts 在 X 时删除此参数
)
processed.write_h5ad("visium_preprocessed.h5ad")
```

MERFISH 和 Xenium 存在两个推荐子类型。传入 AnnData 时工具会使用 `adata.n_vars` 自动区分：

```python
merfish_out = preprocess_platform(merfish_adata, platform="MERFISH")
xenium_out = preprocess_platform(xenium_adata, platform="Xenium")
```

单独查询时需要 panel size：

```python
recommend_strategy("MERFISH", panel_size=300)
recommend_strategy("Xenium", panel_size=5000)
```

## 4. 运行一个指定策略

371 个标准策略的名称可以通过以下方式获得：

```python
from st_preprocess import Preprocessor

pp = Preprocessor.canonical_371()
print(len(pp.strategy_names))
print(pp.strategy_names[:10])
```

运行一个精确方法名：

```python
out = pp.transform_adata(
    adata,
    method="log(y/s + 1)_mean_hvg_Z_score",
    counts_layer="counts",
)
```

也可以使用便捷函数：

```python
from st_preprocess import preprocess_adata

out = preprocess_adata(
    adata,
    method="acosh(2αy/s + 1)_mean_alpha:0.05",
)
```

## 5. 按步骤构建策略

用户不必手写完整方法名：

```python
out = preprocess_adata(
    adata,
    transformation="shifted_log",
    size_factor=100,
    overdispersion=0.05,
    hvg=True,
    z_score=True,
)
```

可用 transformation 名称：

- `log1p`
- `shifted_log`
- `acosh`
- `scran`
- `tmm`
- `deseq2`
- `pearson`
- `analytic_pearson`
- `sctransform`
- `random_quantile`
- `sanity`
- `normalisr`
- `scaled_counts`
- `raw`

Pearson residual 示例：

```python
out = preprocess_adata(
    adata,
    transformation="pearson",
    overdispersion="auto",
    clip="sqrt_n30",
    hvg=False,
    z_score=False,
)
```

## 6. 自定义策略空间

```python
from st_preprocess import Preprocessor, StrategySpace

space = StrategySpace(
    size_factors=(100, "mean"),
    overdispersion=(0.01, 0.05, "auto"),
    clips=("none", 10, "sqrt_n"),
    hvg=(False, True),
    z_score=(False, True),
    transformations=("log1p", "acosh", "pearson"),
)
pp = Preprocessor(space)

for name in pp.strategy_names:
    print(name)
```

流式运行多个策略，只在内存中保留一个结果：

```python
for name, matrix in pp.transform_stream(
    adata,
    methods=["log(y/s + 1)", "acosh"],
):
    print(name, matrix.shape)
```

## 7. 输出 AnnData

工具返回新的 AnnData，不修改输入对象：

- `.X`：预处理后的表达矩阵；
- `.layers["counts"]`：默认保存本次使用的原始 counts；
- `.var`：HVG/SVG 策略会使用实际入选基因同步子集化；
- `.uns["st_preprocess"]["history"]`：运行记录；
- `.uns["st_preprocess"]["platform_recommendation"]`：平台推荐证据。

```python
meta = processed.uns["st_preprocess"]
print(meta["last_strategy"])
print(meta["last_run"])
print(meta.get("platform_recommendation"))
```

如果再次处理已经标准化过的 `.X`，应明确使用原始 counts layer：

```python
second = preprocess_adata(
    processed,
    method="log(y/s + 1)_mean",
    counts_layer="counts",
)
```

## 8. 命令行

查询推荐：

```bash
st-preprocess recommend "Xenium v1"
st-preprocess recommend MERFISH --panel-size 300
```

按平台处理：

```bash
st-preprocess adata input.h5ad output.h5ad \
  --platform "Xenium v1" \
  --counts-layer counts
```

按步骤处理：

```bash
st-preprocess adata input.h5ad output.h5ad \
  --transformation shifted_log \
  --size-factor mean \
  --alpha 0.05 \
  --use-hvg \
  --use-z-score
```

按完整名称处理：

```bash
st-preprocess adata input.h5ad output.h5ad \
  --method 'log(y/s + 1)_mean_Z_score'
```

## 9. 可选依赖

- AnnData I/O：`pip install ".[anndata]"`
- SCTransform：`pip install ".[sctransform]"`
- normalisr：`pip install ".[normalisr]"`
- Sanity：需另外安装 Sanity 可执行文件，并在 API 中设置 `sanity_bin`。

## 10. 推荐结果的解释

平台推荐是 Figure 6 分组内、基于 NC/SF/GSR 综合排名的 rank-1 workflow。它代表 benchmark 数据上的平均最优选择，不保证在每个新数据集或每个下游任务中都最优。建议保留推荐方法之外的 2–3 个高排名候选进行敏感性分析。

