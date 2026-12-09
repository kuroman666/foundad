#!/usr/bin/env bash
# 僅評估已存在的排名 CSV，不會啟動模型 inference。
# dataset1：三包正常、三包異常；dataset2：全異常，可增減 CSV 行數。
set -euo pipefail
DATA_ROOT="/workspace"
# 請填廠內 score_evaluation_tools 資料夾的絕對路徑。
TOOLS_DIR=""
BATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$TOOLS_DIR" != /* || ! -f "${TOOLS_DIR}/evaluate_two_datasets.py" ]]; then
    echo "請填 TOOLS_DIR：score_evaluation_tools 的完整路徑。" >&2
    exit 1
fi
# 單模型範例：此固定切點僅供該模型 dataset1；dataset2 三包合併後僅沿用最佳 F1。
# 多模型版本見 1209/run_four_models_two_datasets_roc.sh，各模型有自己的變數。
FIXED_THRESHOLDS='[]'  # 請填數值，例如：'[0.18, 0.25, 0.35]'

# ===== 請填模型名稱：填此模型兩組資料的排名 CSV =====
python "${TOOLS_DIR}/evaluate_two_datasets.py" \
    --model "請填模型名稱" \
    --normal-csv \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset1/正常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset1/正常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset1/正常包3/escape_ranking_report.csv" \
    --anomaly-csv \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset1/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset1/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset1/異常包3/escape_ranking_report.csv" \
    --dataset2-csv \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset2/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset2/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/請填模型名稱/dataset2/異常包3/escape_ranking_report.csv" \
    --threshold "${FIXED_THRESHOLDS}" \
    --criterion f1 \
    --output-dir "${BATCH_DIR}/results_roc/請填模型名稱"
