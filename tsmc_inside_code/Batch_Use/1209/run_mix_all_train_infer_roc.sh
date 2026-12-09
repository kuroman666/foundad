#!/usr/bin/env bash
# Mix-all：三批合併 → Golden → training → 校準 median/std → median+2σ/median+3σ inference → ROC。
# 先啟用廠內 Python 環境。下方所有「請填入」與空字串都需修改。
set -euo pipefail
BATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="/workspace"
# 填廠內 tsmc_inside_code 的絕對路徑。
CODE_DIR=""
COMPANY_DINO_CKPT="${DATA_ROOT}/model_weight/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
MODEL_ID="Mix-all"
LAYER_ID="TMQB28"
WAFER_EDGE_MODE="auto"
CKPT_STEP=2000
# 傳給所有校準/測試 inference，先以 1 排查 Step 4.1。
export NUM_WORKERS="${NUM_WORKERS:-1}"

# 同一層別，三包合併供挑 Golden；訓練仍沿用最多 48 個 Golden 圖塊。
# 之後用這三包非 Golden 圖片的分數計算 median/std（母體 std，ddof=0）。
TRAIN_POOLS=(
    "${DATA_ROOT}/請填入/W639/訓練圖片池"
    "${DATA_ROOT}/請填入/W642/訓練圖片池"
    "${DATA_ROOT}/請填入/W646/訓練圖片池"
)
# dataset1：三包全正常、三包全異常，不能與訓練池使用相同圖片。
DATASET1_NORMAL=(
    "${DATA_ROOT}/請填入/dataset1/正常包1"
    "${DATA_ROOT}/請填入/dataset1/正常包2"
    "${DATA_ROOT}/請填入/dataset1/正常包3"
)
DATASET1_ANOMALY=(
    "${DATA_ROOT}/請填入/dataset1/異常包1"
    "${DATA_ROOT}/請填入/dataset1/異常包2"
    "${DATA_ROOT}/請填入/dataset1/異常包3"
)
DATASET2_ANOMALY=(
    "${DATA_ROOT}/請填入/dataset2/異常包1"
    "${DATA_ROOT}/請填入/dataset2/異常包2"
    "${DATA_ROOT}/請填入/dataset2/異常包3"
)

if [[ "$CODE_DIR" != /* || ! -f "${CODE_DIR}/Batch_Use/run_mix_all_workflow.py" ]]; then
    echo "請填 CODE_DIR：廠內 tsmc_inside_code 的完整路徑。" >&2
    exit 1
fi

# 固定 Python 與舊版模型 .sh 繼承的工作目錄，不受 terminal 所在位置影響。
cd "${CODE_DIR}"
echo "目前工作目錄：$(pwd)"
echo "Golden 檔案：${CODE_DIR}/1_auto_golden.py"

python "${CODE_DIR}/Batch_Use/run_mix_all_workflow.py" \
    --code-dir "$CODE_DIR" \
    --backbone "$COMPANY_DINO_CKPT" \
    --model-id "$MODEL_ID" --layer "$LAYER_ID" \
    --train-pools "${TRAIN_POOLS[@]}" \
    --dataset1-normal "${DATASET1_NORMAL[@]}" \
    --dataset1-anomaly "${DATASET1_ANOMALY[@]}" \
    --dataset2-anomaly "${DATASET2_ANOMALY[@]}" \
    --edge-mode "$WAFER_EDGE_MODE" --ckpt-step "$CKPT_STEP" \
    --output-dir "${BATCH_DIR}/results_mix_all/${MODEL_ID}_${LAYER_ID}"
