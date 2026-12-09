#!/usr/bin/env bash
# dataset2 全部已確認為異常：評估固定切點的檢出率與漏檢數。
# 每次評估一個模型。此資料沒有正常樣本，無法計算 ROC/AUROC 或正常誤報率。
set -euo pipefail
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="/workspace"
MODEL="W639"
# 建議填 dataset1 校準後或廠內既定的 threshold，再用 dataset2 驗證。
FIXED_THRESHOLD=""

# 可增加或刪除行數；每行是此模型一包異常資料的完整排名 CSV。
ANOMALY_CSVS=(
    "${DATA_ROOT}/請填入異常包1排名CSV路徑/escape_ranking_report.csv"
    "${DATA_ROOT}/請填入異常包2排名CSV路徑/escape_ranking_report.csv"
    "${DATA_ROOT}/請填入異常包3排名CSV路徑/escape_ranking_report.csv"
)
OUTPUT_DIR="${TOOLS_DIR}/results/dataset2/${MODEL}"

if [[ -z "$FIXED_THRESHOLD" || ${#ANOMALY_CSVS[@]} -eq 0 ]]; then
    echo "請填 FIXED_THRESHOLD 與至少一份異常排名 CSV。" >&2
    exit 1
fi
for csv in "${ANOMALY_CSVS[@]}"; do
    if [[ -z "$csv" || "$csv" == *請填入* ]]; then
        echo "請填妥 ANOMALY_CSVS 的排名 CSV 路徑。" >&2
        exit 1
    fi
done

python "${TOOLS_DIR}/evaluate_model_pools.py" \
    --model "$MODEL" \
    --anomaly-csv "${ANOMALY_CSVS[@]}" \
    --threshold "$FIXED_THRESHOLD" \
    --output-dir "$OUTPUT_DIR"
