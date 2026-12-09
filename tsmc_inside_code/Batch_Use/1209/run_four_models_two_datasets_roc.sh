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
# 每個模型獨立設定 dataset1 的固定切點；空陣列需填寫。
# 格式例如 '[0.18, 0.25, 0.35]'，不是已驗證的實際門檻。
# dataset2 僅沿用該模型在 dataset1 的最佳 F1，不套用下方全部固定值。
FIXED_THRESHOLDS_W639='[]'
FIXED_THRESHOLDS_W642='[]'
FIXED_THRESHOLDS_W646='[]'
FIXED_THRESHOLDS_MIXED_222='[]'

# ===== W639：填此模型兩組資料的排名 CSV =====
python "${TOOLS_DIR}/evaluate_two_datasets.py" \
    --model "W639" \
    --normal-csv \
        "${DATA_ROOT}/請填入/W639/dataset1/正常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W639/dataset1/正常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W639/dataset1/正常包3/escape_ranking_report.csv" \
    --anomaly-csv \
        "${DATA_ROOT}/請填入/W639/dataset1/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W639/dataset1/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W639/dataset1/異常包3/escape_ranking_report.csv" \
    --dataset2-csv \
        "${DATA_ROOT}/請填入/W639/dataset2/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W639/dataset2/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W639/dataset2/異常包3/escape_ranking_report.csv" \
    --threshold "${FIXED_THRESHOLDS_W639}" \
    --criterion f1 \
    --output-dir "${BATCH_DIR}/results_roc/W639"

# ===== W642：填此模型兩組資料的排名 CSV =====
python "${TOOLS_DIR}/evaluate_two_datasets.py" \
    --model "W642" \
    --normal-csv \
        "${DATA_ROOT}/請填入/W642/dataset1/正常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W642/dataset1/正常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W642/dataset1/正常包3/escape_ranking_report.csv" \
    --anomaly-csv \
        "${DATA_ROOT}/請填入/W642/dataset1/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W642/dataset1/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W642/dataset1/異常包3/escape_ranking_report.csv" \
    --dataset2-csv \
        "${DATA_ROOT}/請填入/W642/dataset2/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W642/dataset2/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W642/dataset2/異常包3/escape_ranking_report.csv" \
    --threshold "${FIXED_THRESHOLDS_W642}" \
    --criterion f1 \
    --output-dir "${BATCH_DIR}/results_roc/W642"

# ===== W646：填此模型兩組資料的排名 CSV =====
python "${TOOLS_DIR}/evaluate_two_datasets.py" \
    --model "W646" \
    --normal-csv \
        "${DATA_ROOT}/請填入/W646/dataset1/正常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W646/dataset1/正常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W646/dataset1/正常包3/escape_ranking_report.csv" \
    --anomaly-csv \
        "${DATA_ROOT}/請填入/W646/dataset1/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W646/dataset1/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W646/dataset1/異常包3/escape_ranking_report.csv" \
    --dataset2-csv \
        "${DATA_ROOT}/請填入/W646/dataset2/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W646/dataset2/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/W646/dataset2/異常包3/escape_ranking_report.csv" \
    --threshold "${FIXED_THRESHOLDS_W646}" \
    --criterion f1 \
    --output-dir "${BATCH_DIR}/results_roc/W646"

# ===== mixed-222：填此模型兩組資料的排名 CSV =====
python "${TOOLS_DIR}/evaluate_two_datasets.py" \
    --model "mixed-222" \
    --normal-csv \
        "${DATA_ROOT}/請填入/mixed-222/dataset1/正常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/mixed-222/dataset1/正常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/mixed-222/dataset1/正常包3/escape_ranking_report.csv" \
    --anomaly-csv \
        "${DATA_ROOT}/請填入/mixed-222/dataset1/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/mixed-222/dataset1/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/mixed-222/dataset1/異常包3/escape_ranking_report.csv" \
    --dataset2-csv \
        "${DATA_ROOT}/請填入/mixed-222/dataset2/異常包1/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/mixed-222/dataset2/異常包2/escape_ranking_report.csv" \
        "${DATA_ROOT}/請填入/mixed-222/dataset2/異常包3/escape_ranking_report.csv" \
    --threshold "${FIXED_THRESHOLDS_MIXED_222}" \
    --criterion f1 \
    --output-dir "${BATCH_DIR}/results_roc/mixed-222"
