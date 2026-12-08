#!/usr/bin/env bash
# 廠內三步驟入口：先啟用已安裝套件的 Python 環境，再核對下方批次、層別與路徑。
# 任一步驟失敗便停止；不自動保存或沿用 threshold。
set -e

# ==================== 廠內設定（執行前核對） ====================
# 自動使用本檔所在目錄；將本檔與原本三支 .sh 放在同一資料夾。
CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 每組任務四個參數，圖片路徑不要求固定目錄格式。
# $1：模型批次識別；$2：模型層別識別；$3：訓練池；$4：推論／校準池。
if [ "$#" -ne 4 ]; then
    echo "用法：bash example_run_three_steps.sh DATASET_ID LAYER_ID TRAIN_POOL INFER_POOL" >&2
    exit 1
fi
DATASET_ID="$1"
LAYER_ID="$2"
TRAIN_POOL="$3"
INFER_POOL="$4"

if [[ ! "${DATASET_ID}" =~ ^[A-Za-z0-9_-]+$ ]] || [[ ! "${LAYER_ID}" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "DATASET_ID / LAYER_ID 只可使用英數字、底線和連字號" >&2
    exit 1
fi

export COMPANY_DINO_CKPT="${COMPANY_DINO_CKPT:-/workspace/model_weight/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth}"
export WAFER_EDGE_MODE=auto   # 晶圓自動判斷；矩形面板請改成 off
unset TRAIN_EPOCHS            # 移除模擬用的 20 epochs，恢復原訓練規則
export CKPT_STEP=2000         # 原訓練規則會依樣本數換算 epochs，非保證恰好 2000 次更新
export TRAIN_BATCH_SIZE=8
# ==============================================================
cd "${CODE_DIR}"

# 開始前先核對路徑，避免完成 training 後才發現測試圖片池不存在。
for pool in "${TRAIN_POOL}" "${INFER_POOL}"; do
    if [ ! -d "${pool}" ]; then
        echo "找不到圖片池，請修改上方廠內設定：${pool}" >&2
        exit 1
    fi
done
if [ ! -f "${COMPANY_DINO_CKPT}" ]; then
    echo "找不到 DINOv3 預訓練權重：${COMPANY_DINO_CKPT}" >&2
    exit 1
fi

# 第一步：找 Golden image。
bash "${CODE_DIR}/run_1_auto_golden.sh" "${DATASET_ID}" "${LAYER_ID}" "${TRAIN_POOL}"

# 第二步：training。成功後會產生訓練紀錄，供下面自動取得模型。
bash "${CODE_DIR}/run_2_train_fab_no_gt.sh" "${DATASET_ID}" "${LAYER_ID}" "${TRAIN_POOL}"

# 自動讀取第二步記錄的實際模型，不需要手填 train-step 數字。
TRAIN_META="${CODE_DIR}/datasets/wafer_${DATASET_ID}_${LAYER_ID}_4shot/train_meta_wafer.json"
CHECKPOINT="$(python - "${TRAIN_META}" <<'PYTHON'
import json
import sys
from pathlib import Path

metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
checkpoint = Path(metadata["ckpt_files"][0])
if not checkpoint.is_absolute():
    raise SystemExit(f"訓練紀錄的 checkpoint 必須是完整路徑：{checkpoint}")
if not checkpoint.is_file():
    raise SystemExit(f"找不到 training 產生的模型：{checkpoint}")
print(checkpoint)
PYTHON
)"
echo "第三步使用模型：${CHECKPOINT}"

# 第三步：inference，計算 Median + 3 Sigma，並在終端顯示數值。
THRESH_MODE=auto SIGMA_K=3 bash "${CODE_DIR}/run_inside_infer_eval_old.sh" "${INFER_POOL}" "${CHECKPOINT}"

# 後續只做 inference：單獨執行第三支 .sh，填入實際圖片池、完整 checkpoint 路徑及記下的 threshold。
# 不要重新執行整份檔案，也不要照抄以下占位文字：
# bash /程式目錄/run_inside_infer_eval_old.sh /後續圖片池 /模型完整路徑/train-stepN.pth.tar 你記下的數值
# 批次執行範例（僅供參考，不會自動執行）：
# bash run_batch_three_steps.sh \
#   W639 TMQB28 "/訓練圖片池A" "/校準圖片池A" \
#   W639 TMTH31 "/訓練圖片池B" "/校準圖片池B"
