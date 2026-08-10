# st-preprocess 项目交接文档

## 1. 项目概述

本项目将空间转录组预处理 benchmark 中的 371 种预处理策略整理为一个可独立安装、可上传至 GitHub 的 Python 工具包。

独立仓库目录名：

```text
st-preprocess/
```

工具包名称为 `st-preprocess`，Python 导入名称为 `st_preprocess`。

主要功能包括：

- 提供 benchmark 使用的完整 371 种标准预处理策略；
- 支持单独执行指定策略；
- 支持按步骤设置 transformation、size factor、overdispersion、clip、HVG、SVG 和 Z-score；
- 接收 NumPy、SciPy sparse matrix 或 AnnData；
- 返回预处理后的矩阵或新的 AnnData；
- 根据实验平台自动选择 Figure 6 中排名第一的预处理策略；
- 提供 Python API 和命令行接口；
- 提供安装配置、测试、示例、中文教程和 GitHub Actions。

## 2. 原始资料与结果来源

开发时参考的主要资料为：

```text
st_benchmark/Figure/Manuscript.docx
st_benchmark/Figure/Figures.pdf
st_benchmark/dyx_pp_bench/results/integrated_45_371
st_benchmark/dyx_pp_bench/src
st_benchmark/Figure/reproduced_45_371/Figure6/
  top20_workflow_recommendations/recommendation_group_summary.csv
```

独立项目没有复制 benchmark 的大型数据、运行结果、日志或服务器路径。Figure 6 的七组推荐摘要被收录在：

```text
src/st_preprocess/data/recommendation_group_summary.csv
```

该 CSV 会被一同打包到 Python wheel 中。

## 3. 已完成的工作

### 3.1 371 种策略

`Preprocessor.canonical_371()` 提供经过固定排序的 371 个唯一策略名称，包括：

- log1p 和 shifted log；
- acosh；
- scran、TMM 和 DESeq2；
- Pearson residual 与 analytic Pearson residual；
- SCTransform V2；
- random quantile；
- Sanity 和 normalisr；
- scaled counts 和 raw counts；
- HVG 与 Z-score 组合。

策略清单由 `canonical_371_names()` 生成，并通过单元测试检查数量、唯一性和代表性名称。

### 3.2 参数化预处理

用户可以使用完整方法名，也可以分别设置：

- `transformation`
- `size_factor`
- `overdispersion`
- `clip`
- `hvg`
- `hvg_fraction`
- `svg`
- `svg_fraction`
- `z_score`
- `sctransform_theta`

还可以通过 `StrategySpace` 创建自定义策略集合，并通过 `transform_stream()` 流式执行多个策略，以减少同时保存大量矩阵造成的内存压力。

### 3.3 AnnData 支持

AnnData 公共接口采用常见的 cells/spots × genes 方向。内部引擎需要时负责转换矩阵方向。

预处理结果具有以下行为：

- 返回新的 AnnData，不直接修改输入对象；
- `.X` 保存预处理结果；
- 默认将本次使用的原始 counts 保存到 `.layers["counts"]`；
- 保留 `obs`、`var`、`obsm` 和 `uns`；
- HVG/SVG 方法会同步更新基因维度；
- `.uns["st_preprocess"]` 保存策略、参数、历史记录和平台推荐证据。

### 3.4 平台推荐

`recommend_strategy()` 和 `preprocess_platform()` 封装了 Figure 6 的七组 rank-1 workflow：

1. 10x Visium
2. Array-seq + Stereo-seq
3. Slide-seq V2 + Visium HD
4. Xenium 5K
5. Xenium v1
6. MERFISH 300-panel
7. MERFISH 1000-panel + seqFISH+ + STARmap + CosMx

通用名称 `MERFISH` 和 `Xenium` 存在多个子组。对 AnnData 执行自动预处理时，工具会根据 `adata.n_vars` 推断；仅查询推荐时需要提供 `panel_size`，或直接使用明确的平台名称。

七组内置推荐的方法名称和分数已经逐项与 Figure 6 的推荐摘要 CSV 核对一致。

## 4. 目录结构

```text
st-preprocess/
├── .github/workflows/tests.yml   # GitHub Actions
├── docs/
│   ├── handover_zh.md            # 本交接文档
│   ├── recommendations.md        # 平台推荐表
│   └── tutorial_zh.md            # 中文使用教程
├── examples/
│   ├── custom_steps.py
│   └── platform_preprocessing.py
├── src/st_preprocess/
│   ├── _engine/                  # 底层预处理实现
│   ├── data/                     # Figure 6 推荐摘要
│   ├── api.py                    # 公共预处理 API
│   ├── cli.py                    # 命令行接口
│   ├── recommend.py              # 平台推荐逻辑
│   └── __init__.py               # 公共导出
├── tests/                        # 单元测试
├── pyproject.toml                # 构建、依赖和 CLI 配置
├── README.md
├── CITATION.cff
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
└── .gitignore
```

## 5. 主要使用接口

### 查询并执行平台推荐

```python
import anndata as ad
from st_preprocess import preprocess_platform, recommend_strategy

adata = ad.read_h5ad("input.h5ad")
rec = recommend_strategy("Xenium v1")
print(rec.method, rec.score)

processed = preprocess_platform(
    adata,
    platform="Xenium v1",
    counts_layer="counts",
)
```

### 执行一个标准策略

```python
from st_preprocess import preprocess_adata

processed = preprocess_adata(
    adata,
    method="log(y/s + 1)_mean_hvg_Z_score",
    counts_layer="counts",
)
```

### 自定义步骤和参数

```python
processed = preprocess_adata(
    adata,
    transformation="pearson",
    size_factor="mean",
    overdispersion="auto",
    clip="sqrt_n30",
    hvg=True,
    z_score=False,
    counts_layer="counts",
)
```

### 命令行

```bash
st-preprocess list --preset canonical-371
st-preprocess recommend "Xenium v1"
st-preprocess adata input.h5ad output.h5ad \
  --platform "Xenium v1" \
  --counts-layer counts
```

完整教程见 `docs/tutorial_zh.md`。

## 6. 安装与开发

推荐安装方式：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[anndata]"
```

开发环境：

```bash
python -m pip install ".[dev]"
pytest -q
python -m build
```

GitHub Actions 会在 Python 3.10、3.11 和 3.12 上运行测试并构建 wheel。

## 7. 已完成的验收

交接前完成了以下检查：

- `pytest -q`：21 项测试全部通过；
- Python 文件编译检查通过；
- wheel 构建成功；
- 在全新临时虚拟环境中安装 wheel 成功；
- `Preprocessor.canonical_371()` 返回 371 个策略；
- Figure 6 平台推荐查询成功；
- `preprocess_platform()` AnnData 预处理成功；
- H5AD 写入和重新读取成功；
- `st-preprocess recommend` 命令运行成功；
- `pip check` 无依赖冲突；
- Figure 6 推荐 CSV 被正确包含在 wheel 中；
- 源码、文档和测试中没有残留服务器绝对路径；
- 独立包不再导入旧的 `st_benchmark` 包。

## 8. 依赖与已知注意事项

- 基础依赖为 NumPy、SciPy、pandas、scikit-learn 和 tqdm。
- AnnData I/O 通过 `.[anndata]` 安装。
- SCTransform 通过 `.[sctransform]` 安装 Scanpy 等可选依赖。
- normalisr 需要安装 `normalisr` 可选依赖。
- Sanity 需要用户另外安装 Sanity 可执行文件，并通过 `sanity_bin` 指定位置。
- scran、TMM、DESeq2 等方法可能使用隔离执行路径，其运行成本高于纯 NumPy 方法。
- 输入必须是有限、非负的原始 counts。不要将已经对数化的 `.X` 当作 counts 再次输入。
- 平台推荐是 benchmark 数据上的组内平均最优方案，不保证对所有新数据和下游任务都绝对最优。

## 9. 后续维护建议

建议发布前完成：

1. 在 `CITATION.cff` 中补充最终论文 DOI 和 GitHub 仓库 URL；
2. 确认软件作者顺序、版本号和发布日期；
3. 在真实的不同平台 H5AD 数据上增加端到端集成测试；
4. 为可选的 SCTransform、normalisr 和 Sanity 配置独立 CI；
5. 发布 GitHub Release，并将构建的 wheel 上传为 release asset；
6. 如需发布到 PyPI，先使用 TestPyPI 验证包名和安装流程。

## 10. GitHub 上传流程

项目当前已经具备上传所需内容，但没有代替维护者创建远程仓库或推送代码。可执行：

```bash
cd st-preprocess
git init
git add .
git commit -m "Initial release of st-preprocess"
git branch -M main
git remote add origin <GitHub repository URL>
git push -u origin main
```

上传前建议再次运行：

```bash
python -m pip install ".[dev]"
pytest -q
python -m build
```
