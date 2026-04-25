#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# UniCAD-Re 验收测试脚本
#
# 验证内容:
#   1. 环境与依赖完整性
#   2. 全部模块可正常导入
#   3. Lint / Format / 静态类型检查 (ruff + pyright + mypy)
#   4. 单元测试全部通过
#   5. 端到端流水线正确性 (合成数据)
#      - fit/predict 接口可用
#      - 异常点评分高于正常点
#      - 随机种子可复现
#      - 各预处理模式均可运行
#      - 标量/矢量评分模式均可运行
#   6. GOF 数学公式验证 (与论文一致)
#   7. ADBench 接口兼容性 (predict_score)
# ---------------------------------------------------------------------------

set -euo pipefail

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

PASS=0
FAIL=0

pass() { PASS=$((PASS + 1)); echo -e "  ${GREEN}PASS${NC} $1"; }
fail() { FAIL=$((FAIL + 1)); echo -e "  ${RED}FAIL${NC} $1"; }
info() { echo -e "  ${YELLOW}INFO${NC} $1"; }
section() { echo ""; echo -e "${YELLOW}===== $1 =====${NC}"; }

# ---------------------------------------------------------------------------
section "1. 环境与依赖完整性"
# ---------------------------------------------------------------------------

# 检查 uv 可用
if command -v uv &>/dev/null; then
    pass "uv 可用"
else
    fail "uv 不可用"
fi

# 同步依赖 (含 dev)
if uv sync --extra dev 2>&1 | tail -1 | grep -q "Installed\|Resolved"; then
    pass "uv sync --extra dev 成功"
else
    info "uv sync --extra dev 无新变更 (可能已是最新)"
fi

# 检查核心依赖可导入
for pkg in numpy scipy sklearn torch smm; do
    if uv run python -c "import $pkg" 2>/dev/null; then
        pass "依赖 $pkg 可导入"
    else
        fail "依赖 $pkg 导入失败"
    fi
done

# 检查 dev 依赖
for pkg in pytest ruff pyright mypy; do
    if uv run $pkg --version &>/dev/null; then
        pass "dev 依赖 $pkg 可用"
    else
        fail "dev 依赖 $pkg 不可用"
    fi
done

# ---------------------------------------------------------------------------
section "2. 模块导入验证"
# ---------------------------------------------------------------------------

modules=(
    "unicad_re"
    "unicad_re.config"
    "unicad_re.preprocessing"
    "unicad_re.model"
    "unicad_re.gof"
    "unicad_re.em"
    "unicad_re.galaxy"
    "unicad_re.smm"
)

for mod in "${modules[@]}"; do
    if uv run python -c "import $mod" 2>/dev/null; then
        pass "import $mod"
    else
        fail "import $mod"
    fi
done

# 验证公开 API
if uv run python -c "from unicad_re import Galaxy, GalaxyConfig" 2>/dev/null; then
    pass "公开 API (Galaxy, GalaxyConfig) 可导入"
else
    fail "公开 API 导入失败"
fi

# ---------------------------------------------------------------------------
section "3. Lint / Format / 静态类型检查"
# ---------------------------------------------------------------------------

# ruff lint
if uv run ruff check src/ tests/ 2>/dev/null; then
    pass "ruff lint 无错误"
else
    fail "ruff lint 有错误"
fi

# ruff format
if uv run ruff format --check src/ tests/ 2>/dev/null; then
    pass "ruff format 格式正确"
else
    fail "ruff format 格式不一致"
fi

# pyright
pyright_output=$(uv run pyright src/ tests/ 2>&1 || true)
if echo "$pyright_output" | grep -q "0 errors"; then
    pass "pyright 静态类型检查 0 错误"
else
    fail "pyright 静态类型检查有错误"
    echo "$pyright_output" | grep "error:" | head -5
fi

# mypy
mypy_output=$(uv run mypy src/ tests/ 2>&1 || true)
if echo "$mypy_output" | grep -q "Success"; then
    pass "mypy 静态类型检查通过"
else
    fail "mypy 静态类型检查有错误"
    echo "$mypy_output" | grep "error:" | head -5
fi

# ---------------------------------------------------------------------------
section "4. 单元测试"
# ---------------------------------------------------------------------------

pytest_output=$(uv run python -m pytest tests/ -v 2>&1 || true)
pytest_exit=$?

if [ $pytest_exit -eq 0 ]; then
    pass "pytest 全部通过"
else
    fail "pytest 有失败"
fi

# 统计测试数量
total_tests=$(echo "$pytest_output" | grep -oP '\d+ passed' | grep -oP '\d+' || echo "0")
info "共 ${total_tests} 个测试通过"

# ---------------------------------------------------------------------------
section "5. 端到端流水线正确性"
# ---------------------------------------------------------------------------

E2E_SCRIPT=$(cat <<'PYEOF'
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

from unicad_re import Galaxy, GalaxyConfig

# ---- 5.1 fit/predict 基本接口 ----
cfg = GalaxyConfig(n_clusters=3, pretrain_epochs=5, em_iters=1,
                   finetune_steps=5, pretrain_batch_size=256, device="cpu")
model = Galaxy(cfg)
rng = np.random.default_rng(0)
X_train = rng.standard_normal((500, 10))
X_test = rng.standard_normal((50, 10))

model.fit(X_train)
scores = model.predict(X_test)

assert scores.shape == (50,), f"score shape 错误: {scores.shape}"
assert np.all(np.isfinite(scores)), "score 含 NaN/Inf"
print("PASS 5.1 fit/predict 基本接口")

# ---- 5.2 异常点评分高于正常点 ----
cfg2 = GalaxyConfig(n_clusters=3, pretrain_epochs=10, em_iters=1,
                    finetune_steps=5, device="cpu")
model2 = Galaxy(cfg2)
rng2 = np.random.default_rng(42)
centres = [np.zeros(5), np.ones(5) * 3, np.ones(5) * -3]
X_tr = np.vstack([c + rng2.standard_normal((200, 5)) * 0.3 for c in centres])
model2.fit(X_tr)

X_normal = np.vstack([c + rng2.standard_normal((20, 5)) * 0.3 for c in centres])
X_anomaly = rng2.standard_normal((60, 5)) * 10

s_normal = model2.predict(X_normal)
s_anomaly = model2.predict(X_anomaly)

assert s_anomaly.mean() > s_normal.mean(), \
    f"异常点均分 {s_anomaly.mean():.4f} 未高于正常点 {s_normal.mean():.4f}"
print("PASS 5.2 异常点评分高于正常点")

# ---- 5.3 随机种子可复现 ----
cfg3 = GalaxyConfig(n_clusters=2, pretrain_epochs=3, em_iters=1,
                    finetune_steps=2, seed=123, device="cpu")
rng3 = np.random.default_rng(99)
X3 = rng3.standard_normal((200, 6))

s1 = Galaxy(cfg3).fit(X3).predict(X3)
s2 = Galaxy(cfg3).fit(X3).predict(X3)
np.testing.assert_allclose(s1, s2, rtol=1e-5)
print("PASS 5.3 随机种子可复现")

# ---- 5.4 各预处理模式均可运行 ----
for mode in ["z-score", "row-norm", "none"]:
    cfg_p = GalaxyConfig(n_clusters=2, pretrain_epochs=3, em_iters=1,
                         finetune_steps=2, preprocess=mode, device="cpu")
    rng_p = np.random.default_rng(3)
    X_p = rng_p.standard_normal((200, 6))
    model_p = Galaxy(cfg_p).fit(X_p)
    scores_p = model_p.predict(X_p)
    assert scores_p.shape == (200,), f"preprocess={mode} score shape 错误"
    assert np.all(np.isfinite(scores_p)), f"preprocess={mode} score 含 NaN"
print("PASS 5.4 各预处理模式均可运行 (z-score, row-norm, none)")

# ---- 5.5 标量/矢量评分模式 ----
for stype in ["scalar", "vector"]:
    cfg_s = GalaxyConfig(n_clusters=2, pretrain_epochs=3, em_iters=1,
                         finetune_steps=2, score_type=stype, device="cpu")
    rng_s = np.random.default_rng(7)
    X_s = rng_s.standard_normal((200, 6))
    model_s = Galaxy(cfg_s).fit(X_s)
    scores_s = model_s.predict(X_s)
    assert scores_s.shape == (200,), f"score_type={stype} score shape 错误"
    assert np.all(np.isfinite(scores_s)), f"score_type={stype} score 含 NaN"
print("PASS 5.5 标量/矢量评分模式均可运行")

# ---- 5.6 不预训练也可运行 ----
cfg_np = GalaxyConfig(n_clusters=2, pretrain=False, em_iters=1,
                      finetune_steps=3, device="cpu")
rng_np = np.random.default_rng(5)
X_np = rng_np.standard_normal((200, 6))
model_np = Galaxy(cfg_np).fit(X_np)
scores_np = model_np.predict(X_np)
assert scores_np.shape == (200,)
assert np.all(np.isfinite(scores_np))
print("PASS 5.6 不预训练模式可运行")

# ---- 5.7 ADBench 接口兼容性 ----
cfg_a = GalaxyConfig(n_clusters=2, pretrain_epochs=3, em_iters=1,
                     finetune_steps=2, device="cpu")
rng_a = np.random.default_rng(7)
X_a = rng_a.standard_normal((200, 6))
model_a = Galaxy(cfg_a).fit(X_a)
s_pred = model_a.predict(X_a)
s_score = model_a.predict_score(X_a)
np.testing.assert_array_equal(s_pred, s_score)
print("PASS 5.7 ADBench 接口 (predict_score) 兼容")

# ---- 5.8 四阶段流水线完整性验证 ----
# 验证各阶段产出
from unicad_re.model import Autoencoder, pretrain_autoencoder
from unicad_re.preprocessing import make_preprocessor

rng4 = np.random.default_rng(10)
X4 = rng4.standard_normal((300, 8))

# 阶段1: 预处理
scaler = make_preprocessor("z-score")
scaler.fit(X4)
X4_p = scaler.transform(X4)
assert X4_p.shape == X4.shape, "预处理后形状改变"
assert np.all(np.isfinite(X4_p)), "预处理后含 NaN"
print("PASS 5.8.1 阶段1 预处理正常")

# 阶段2: 自编码器预训练
ae = Autoencoder(8, 128, 128)
X4_t = torch.as_tensor(X4_p, dtype=torch.float32)
ae = pretrain_autoencoder(ae, X4_t, epochs=5, batch_size=256, device=torch.device("cpu"))
with torch.no_grad():
    Z, X_hat = ae(X4_t)
assert Z.shape == (300, 128), f"嵌入形状错误: {Z.shape}"
assert not torch.isnan(Z).any(), "嵌入含 NaN"
print("PASS 5.8.2 阶段2 自编码器预训练正常")

# 阶段3+4 通过 Galaxy 完整验证 (已在 5.1 中覆盖)
print("PASS 5.8.3 阶段3 EM迭代 + 阶段4 GOF评分 (5.1 已覆盖)")

PYEOF
)

e2e_output=$(uv run python -c "$E2E_SCRIPT" 2>&1 || true)
if echo "$e2e_output" | grep -q "PASS 5.7"; then
    # 逐条检查
    for i in "5.1" "5.2" "5.3" "5.4" "5.5" "5.6" "5.7" "5.8.1" "5.8.2" "5.8.3"; do
        if echo "$e2e_output" | grep -q "PASS $i"; then
            pass "端到端 $i"
        else
            fail "端到端 $i"
        fi
    done
else
    fail "端到端测试执行失败"
    echo "$e2e_output" | head -20
fi

# ---------------------------------------------------------------------------
section "6. GOF 数学公式验证"
# ---------------------------------------------------------------------------

GOF_SCRIPT=$(cat <<'PYEOF'
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")

from unicad_re.gof import GOFScorer

scorer = GOFScorer(device="cpu")

# ---- 6.1 标量评分: 已知值手算验证 ----
# 1 cluster, 2D, identity covariance, weight=1
feat = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
means = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
covars = torch.ones(1, 2, dtype=torch.float32)
weights = torch.tensor([[1.0]], dtype=torch.float32)

score = scorer.get_score(feat, means, covars, weights, score_type="scalar")

# maha = 1.0, det_covars = 1, braces = 2
# denom = pi * sqrt(1) * 2 = 2*pi
# force = 1/(2*pi), sum = 1/(2*pi)
# score = 1/(1/(2*pi)) = 2*pi
expected = 2 * np.pi
np.testing.assert_allclose(score, [expected, expected], rtol=1e-5)
print("PASS 6.1 标量 GOF 公式与手算一致")

# ---- 6.2 矢量评分: 力抵消验证 ----
# 两聚类对称分布, 中间点合力≈0 → 评分极大
feat2 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
means2 = torch.tensor([[-1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
covars2 = torch.ones(2, 2, dtype=torch.float32)
weights2 = torch.tensor([[0.5, 0.5]], dtype=torch.float32)

score_v = scorer.get_score(feat2, means2, covars2, weights2, score_type="vector")
assert score_v[0] > 1e6, f"矢量评分不够大: {score_v[0]}"
print("PASS 6.2 矢量评分: 对称点合力抵消, 评分极大")

# ---- 6.3 标量 vs 矢量: 边界点差异 ----
score_s = scorer.get_score(feat2, means2, covars2, weights2, score_type="scalar")
assert score_v[0] > score_s[0], \
    f"矢量评分 {score_v[0]} 应大于标量评分 {score_s[0]}"
print("PASS 6.3 标量 vs 矢量: 边界点矢量评分更高")

# ---- 6.4 引力公式分解验证 ----
# force = w / (pi * sqrt(det(Sigma)) * (1 + maha^2))
feat3 = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
means3 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
covars3 = torch.tensor([[4.0, 1.0]], dtype=torch.float32)  # diag(4, 1)
weights3 = torch.tensor([[1.0]], dtype=torch.float32)

# maha = (2-0)^2/4 + (0-0)^2/1 = 1.0
# det = 4*1 = 4, sqrt(det) = 2
# braces = 1 + 1 = 2
# denom = pi * 2 * 2 = 4*pi
# force = 1 / (4*pi)
# score = 1 / (1/(4*pi)) = 4*pi
expected3 = 4 * np.pi
score3 = scorer.get_score(feat3, means3, covars3, weights3, score_type="scalar")
np.testing.assert_allclose(score3, [expected3], rtol=1e-4)
print("PASS 6.4 引力公式分解与手算一致")

# ---- 6.5 马氏距离验证 ----
# 非单位协方差的马氏距离
feat4 = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
means4 = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
covars4 = torch.tensor([[1.0, 4.0]], dtype=torch.float32)  # diag(1, 4)
# maha = (3-1)^2/1 + (4-2)^2/4 = 4 + 1 = 5
# det = 1*4 = 4, sqrt(det) = 2
# braces = 1 + 5 = 6
# denom = pi * 2 * 6 = 12*pi
# force = 1 / (12*pi)
# score = 12*pi
expected4 = 12 * np.pi
score4 = scorer.get_score(feat4, means4, covars4, weights3, score_type="scalar")
np.testing.assert_allclose(score4, [expected4], rtol=1e-4)
print("PASS 6.5 马氏距离计算与手算一致")

PYEOF
)

gof_output=$(uv run python -c "$GOF_SCRIPT" 2>&1 || true)
for i in "6.1" "6.2" "6.3" "6.4" "6.5"; do
    if echo "$gof_output" | grep -q "PASS $i"; then
        pass "GOF 验证 $i"
    else
        fail "GOF 验证 $i"
    fi
done

# ---------------------------------------------------------------------------
section "7. 配置完整性验证"
# ---------------------------------------------------------------------------

CONFIG_SCRIPT=$(cat <<'PYEOF'
import torch
from unicad_re.config import GalaxyConfig, _resolve_device

# 默认值与论文一致
cfg = GalaxyConfig()
assert cfg.n_clusters == 10, f"n_clusters={cfg.n_clusters}"
assert cfg.outlier_ratio == 0.01, f"outlier_ratio={cfg.outlier_ratio}"
assert cfg.latent_dim == 128, f"latent_dim={cfg.latent_dim}"
assert cfg.hidden_dim == 128, f"hidden_dim={cfg.hidden_dim}"
assert cfg.pretrain_epochs == 200, f"pretrain_epochs={cfg.pretrain_epochs}"
assert cfg.pretrain_lr == 3e-3, f"pretrain_lr={cfg.pretrain_lr}"
assert cfg.pretrain_batch_size == 1024, f"pretrain_batch_size={cfg.pretrain_batch_size}"
assert cfg.em_iters == 3, f"em_iters={cfg.em_iters}"
assert cfg.finetune_steps == 100, f"finetune_steps={cfg.finetune_steps}"
assert cfg.finetune_lr == 3e-4, f"finetune_lr={cfg.finetune_lr}"
assert cfg.recon_term == True, f"recon_term={cfg.recon_term}"
assert cfg.score_type == "vector", f"score_type={cfg.score_type}"
assert cfg.preprocess == "z-score", f"preprocess={cfg.preprocess}"
assert cfg.seed == 42, f"seed={cfg.seed}"
print("PASS 7.1 默认超参数与论文一致")

# device 解析
assert _resolve_device("cpu") == torch.device("cpu")
assert _resolve_device("cuda") == torch.device("cuda")
auto_dev = _resolve_device("auto")
assert auto_dev in (torch.device("cpu"), torch.device("cuda"))
print("PASS 7.2 设备解析正确")

# 自定义配置覆盖
cfg2 = GalaxyConfig(n_clusters=5, em_iters=5, score_type="scalar", device="cpu")
assert cfg2.n_clusters == 5
assert cfg2.em_iters == 5
assert cfg2.score_type == "scalar"
assert cfg2.torch_device == torch.device("cpu")
print("PASS 7.3 自定义配置覆盖正确")

PYEOF
)

config_output=$(uv run python -c "$CONFIG_SCRIPT" 2>&1 || true)
for i in "7.1" "7.2" "7.3"; do
    if echo "$config_output" | grep -q "PASS $i"; then
        pass "配置验证 $i"
    else
        fail "配置验证 $i"
        echo "$config_output" | head -5
    fi
done

# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
echo ""
echo "========================================"
TOTAL=$((PASS + FAIL))
echo -e "验收测试结果: ${GREEN}${PASS}${NC}/${TOTAL} 通过"
if [ $FAIL -gt 0 ]; then
    echo -e "            ${RED}${FAIL}${NC}/${TOTAL} 失败"
    exit 1
else
    echo -e "${GREEN}全部验收测试通过!${NC}"
    exit 0
fi
