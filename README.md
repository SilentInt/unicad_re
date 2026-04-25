# UniCAD-Re

Galaxy 异常检测模型的忠实重新实现，基于论文 *"Towards a Unified Framework of Clustering-based Anomaly Detection"* 的数学公式。

## 项目结构

```
UniCAD_re/
├── src/unicad_re/
│   ├── __init__.py          # 公开 API：Galaxy, GalaxyADBench, GalaxyConfig
│   ├── config.py            # GalaxyConfig 数据类（所有超参数 + 默认值）
│   ├── preprocessing.py     # StandardScaler (z-score) / RowScaler (L2归一化)
│   ├── model.py             # Encoder / Decoder / Autoencoder + 预训练
│   ├── em.py                # GalaxyEM：迭代 EM 核心（排除异常→更新网络→更新原型）
│   ├── gof.py               # GOFScorer：引力异常因子评分
│   ├── smm.py               # SMM（斜态混合模型）包装
│   ├── galaxy.py            # Galaxy 主类：fit / predict / predict_score
│   └── adapter.py           # GalaxyADBench：ADBench 接口适配器
├── tests/
│   └── test_galaxy.py       # 12 项单元/集成测试
├── scripts/
│   ├── run_benchmark.py     # 批量实验脚本（支持 npz/csv，灵活数据源配置）
│   ├── download_data.py     # ADBench 数据集下载脚本
│   └── acceptance_test.sh   # 验收测试（7 类 42 项检查）
├── data/                    # 数据集目录（见下方「数据集」章节）
└── pyproject.toml           # 项目配置 + ruff/pyright/mypy/pytest 集成
```

## 模型原理

Galaxy 基于引力类比：聚类中心对数据点施加"引力"，异常点受到的引力小，因此评分高。

**四阶段流水线**：

### 1. 预处理
- **z-score**（默认）：`(X - μ) / σ`，使用 sklearn StandardScaler
- **row-norm**：`X / ‖x_i‖`，逐行 L2 归一化
- **none**：跳过预处理

### 2. 自编码器预训练
- 编码器：`Linear(d → 128) → ReLU → Linear(128 → 128)`
- 解码器：对称结构
- 损失：`MSE(sum)`
- 优化：Adam(lr=3e-3) + StepLR(step=100, γ=0.1)，200 epoch

### 3. 迭代 EM（3 轮）

每轮三步：

| 步骤 | 操作 | 公式 |
|------|------|------|
| 排除异常 | GOF 评分 → 移除 top-1% | 评分 = 1 / Σforce |
| 更新网络 | 100 步 Adam(lr=3e-4) | L = MSE + 引力损失 |
| 更新原型 | 编码 → 拟合 SMM → 更新中心 | means/weights/covars |

引力公式（忠实原论文）：

```
force(x_i, μ_c) = w_c / (π · √det(Σ_c) · (1 + d²_maha))

d²_maha(x_i, μ_c) = Σ_j (x_ij - μ_cj)² / σ_cj²

标量损失: -Σ_i log(Σ_c force_ic)
矢量损失: -Σ_i log(‖Σ_c f⃗_ic‖)
```

### 4. GOF 评分

```
标量评分: score = 1 / Σ_c force(x_i, μ_c)
矢量评分: score = 1 / ‖Σ_c f⃗(x_i, μ_c)‖
```

> **关键实现细节**：`det(Σ)` 在 128 维隐空间中是 128 个方差值的乘积，float32 下必然下溢为零。实现中使用 float64 计算 `det_covars` 并缓存，避免数值下溢。

## 安装

```bash
# 基础安装
uv sync

# 含开发工具（pytest, ruff, pyright, mypy, pandas, tqdm）
uv sync --extra dev
```

**运行时依赖**：numpy, scipy, scikit-learn, torch, smm

**开发依赖**：pytest, pytest-cov, ruff, pyright, mypy, pandas, tqdm

## 数据集

### 下载

```bash
# Classical 表格数据集（默认，47 个）
uv run python scripts/download_data.py --output data

# 指定类别
uv run python scripts/download_data.py --output data \
    --categories Classical CV_by_ResNet18

# 全部类别
uv run python scripts/download_data.py --output data --all

# 指定单个数据集
uv run python scripts/download_data.py --output data \
    --datasets 2_annthyroid 38_thyroid 14_glass
```

### 目录结构

```
data/
├── Classical/          # 47 个表格异常检测数据集
├── CV_by_ResNet18/     # 61 个计算机视觉数据集（ResNet18 特征）
└── NLP_by_BERT/        # 13 个 NLP 数据集（BERT 特征）
```

### 支持的格式

| 格式 | 说明 |
|------|------|
| `.npz` | ADBench 标准格式，含 `X`（特征矩阵）和 `y`（0/1 标签） |
| `.csv` | 自定义数据，`y` 列为标签（0=正常/1=异常），其余列为特征；无 `y` 列时跳过指标评估 |

CSV 示例：
```csv
y,feat_0,feat_1,feat_2
0,1.2,-0.3,0.8
1,5.1,3.2,-1.0
0,0.9,0.1,-0.2
```

## 快速开始

### Python API

```python
from unicad_re import Galaxy, GalaxyConfig
import numpy as np

# 默认配置（论文超参数）
cfg = GalaxyConfig(device="auto")
model = Galaxy(cfg)

# 训练
X_train = np.random.randn(1000, 20)
model.fit(X_train)

# 预测异常评分（越高越异常）
X_test = np.random.randn(100, 20)
scores = model.predict(X_test)

# ADBench 兼容接口
scores2 = model.predict_score(X_test)  # 与 predict 等价
```

### 自定义配置

```python
cfg = GalaxyConfig(
    n_clusters=5,           # 聚类数
    outlier_ratio=0.02,     # 每轮排除的异常比例
    latent_dim=128,         # 隐空间维度
    hidden_dim=128,         # 隐藏层维度
    pretrain_epochs=200,    # 预训练轮数
    em_iters=3,             # EM 迭代轮数
    finetune_steps=100,     # 每轮微调步数
    score_type="vector",    # "scalar" 或 "vector"
    preprocess="z-score",   # "z-score", "row-norm", "none"
    gravity_version="scalar",  # EM 中引力损失版本
    seed=42,                # 随机种子
    device="auto",          # "auto", "cpu", "cuda"
)
```

### ADBench 适配器

```python
from unicad_re import GalaxyADBench

# ADBench 标准接口
clf = GalaxyADBench(seed=42, n_clusters=10, device="cpu")
clf.fit(X_train, y_train)        # y_train 被接受但忽略（无监督）
scores = clf.predict_score(X_test)
```

## 运行示例

### CPU 环境

```bash
# 快速验证（小数据集，少量训练步）
uv run python -c "
from unicad_re import Galaxy, GalaxyConfig
import numpy as np
cfg = GalaxyConfig(n_clusters=3, pretrain_epochs=5, em_iters=1,
                   finetune_steps=5, device='cpu')
model = Galaxy(cfg)
X = np.random.randn(500, 10)
model.fit(X)
scores = model.predict(X)
print(f'Scores shape: {scores.shape}, mean: {scores.mean():.4f}')
"

# 运行全部单元测试
uv run pytest tests/ -v

# 运行验收测试（42 项检查）
bash scripts/acceptance_test.sh
```

### GPU 环境

```bash
# 使用 GPU 加速训练（完整超参数）
uv run python -c "
from unicad_re import Galaxy, GalaxyConfig
import numpy as np
cfg = GalaxyConfig(device='cuda')  # 自动使用 GPU
model = Galaxy(cfg)
X = np.random.randn(5000, 50)
model.fit(X)
scores = model.predict(X)
print(f'Scores shape: {scores.shape}, mean: {scores.mean():.4f}')
"

# GPU + 自定义参数
uv run python -c "
from unicad_re import Galaxy, GalaxyConfig
cfg = GalaxyConfig(n_clusters=10, pretrain_epochs=200, em_iters=3,
                   finetune_steps=100, device='cuda')
model = Galaxy(cfg)
# ... 在实际数据上训练
"
```

### 基准实验

`run_benchmark.py` 支持灵活的数据源配置：

```bash
# --- 数据源选择 ---

# 全部 Classical 数据集
uv run python scripts/run_benchmark.py --data-dir data

# 指定子目录（CV / NLP 数据集）
uv run python scripts/run_benchmark.py --data-dir data --subdir CV_by_ResNet18

# 指定数据集名称（逗号分隔，在 data-dir/subdir/ 下查找）
uv run python scripts/run_benchmark.py --data-dir data \
    --datasets 2_annthyroid,38_thyroid

# 指定完整文件路径
uv run python scripts/run_benchmark.py \
    --datasets data/Classical/2_annthyroid.npz,data/Classical/38_thyroid.npz

# CSV 文件（需 --format csv，'y' 列为标签）
uv run python scripts/run_benchmark.py \
    --datasets my_data.csv --format csv

# --- CPU 调试（少量训练步） ---
uv run python scripts/run_benchmark.py \
    --data-dir data \
    --device cpu \
    --pretrain-epochs 5 \
    --em-iters 1 \
    --finetune-steps 5 \
    --output results/galaxy_cpu_debug.csv

# --- GPU 正式实验（完整超参数） ---
uv run python scripts/run_benchmark.py \
    --data-dir data \
    --device cuda \
    --output results/galaxy_gpu_full.csv

# --- 自定义参数 ---
uv run python scripts/run_benchmark.py \
    --data-dir data \
    --device cuda \
    --n-clusters 10 \
    --em-iters 3 \
    --score-type vector \
    --output results/galaxy_custom.csv
```

输出 CSV 包含列：`dataset, model, aucroc, aucpr, time_fit, time_infer, n_train, n_test, n_features, anomaly_ratio`

**CLI 参数一览**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data-dir` | `data` | 数据根目录 |
| `--subdir` | `Classical` | 子目录名（Classical / CV_by_ResNet18 / NLP_by_BERT） |
| `--datasets` | — | 指定数据集名称或路径（逗号分隔），覆盖目录扫描 |
| `--format` | `npz` | 数据格式（npz / csv） |
| `--output` | `results/galaxy_results.csv` | 输出 CSV 路径 |
| `--seed` | `42` | 随机种子 |
| `--max-workers` | `1` | 并行工作进程数 |
| `--device` | `auto` | 计算设备（auto / cpu / cuda） |
| `--n-clusters` | `10` | 聚类数 |
| `--em-iters` | `3` | EM 迭代轮数 |
| `--score-type` | `vector` | 评分模式（scalar / vector） |
| `--preprocess` | `z-score` | 预处理方式（z-score / row-norm / none） |
| `--pretrain-epochs` | `200` | 预训练轮数 |
| `--finetune-steps` | `100` | 每轮微调步数 |

## 默认超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_clusters` | 10 | 聚类数 |
| `outlier_ratio` | 0.01 | 每轮 EM 排除的异常比例 |
| `latent_dim` | 128 | 自编码器隐空间维度 |
| `hidden_dim` | 128 | 自编码器隐藏层维度 |
| `pretrain` | True | 是否预训练自编码器 |
| `pretrain_epochs` | 200 | 预训练轮数 |
| `pretrain_lr` | 3e-3 | 预训练学习率 |
| `pretrain_batch_size` | 1024 | 预训练批量大小 |
| `em_iters` | 3 | EM 迭代轮数 |
| `finetune_steps` | 100 | 每轮微调梯度步数 |
| `finetune_lr` | 3e-4 | 微调学习率 |
| `recon_term` | True | 微调时是否含重建损失 |
| `gravity_version` | "scalar" | EM 引力损失版本 |
| `score_type` | "vector" | GOF 评分模式 |
| `preprocess` | "z-score" | 预处理方式 |
| `seed` | 42 | 随机种子 |
| `device` | "auto" | 计算设备 |

## 质量保证

```bash
# Lint 检查
uv run ruff check src/ tests/

# 格式检查
uv run ruff format --check src/ tests/

# 静态类型检查
uv run pyright src/ tests/    # 0 errors
uv run mypy src/ tests/       # Success

# 单元测试（12 项）
uv run pytest tests/ -v

# 验收测试（7 类 42 项检查）
bash scripts/acceptance_test.sh
```

## 与原项目的区别

| 方面 | 原 UniCAD | UniCAD-Re |
|------|-----------|------------|
| 训练框架 | PyTorch Lightning | 原生 PyTorch |
| 引力计算 | 原论文公式 | 原论文公式 + float64 det_covars |
| SMM 导入 | `sys.path` 相对导入 | 包内包装 `unicad_re.smm` |
| 配置管理 | `__init__` 参数 | `GalaxyConfig` dataclass |
| 类型安全 | 无 | pyright + mypy 严格检查 |
| 代码质量 | 无 linter | ruff lint + format |
| 测试 | 无 | 12 项 pytest + 42 项验收 |
| ADBench 集成 | 依赖 adbench 包 | 独立实现（无需 keras） |
| 数据源 | 仅 ADBench .npz | .npz + .csv，可配置子目录/指定数据集 |
| 数据下载 | 手动 | `download_data.py` 一键下载 |
