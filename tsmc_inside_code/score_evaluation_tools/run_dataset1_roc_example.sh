#!/usr/bin/env bash
# 每次評估一個模型；複製本檔，分別填 W639、W642、W646、Mixed-222、Mixed-all。
# 正常三包必須已確認全正常；異常三包必須已確認全異常。
set -euo pipefail
TOOLS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

DATA_ROOT="/workspace"

MODEL="W639"
# 將「請填入...」換成相對於 DATA_ROOT 的實際 CSV 路徑，不是原圖資料夾。
# 例如："${DATA_ROOT}/foundad/tsmc_inside_code/wafer_escape_results/Inference_W639_TMQB28/某包/執行時間/escape_ranking_report.csv"
NORMAL_CSV_1="${DATA_ROOT}/請填入正常包1排名CSV路徑/escape_ranking_report.csv"
NORMAL_CSV_2="${DATA_ROOT}/請填入正常包2排名CSV路徑/escape_ranking_report.csv"
NORMAL_CSV_3="${DATA_ROOT}/請填入正常包3排名CSV路徑/escape_ranking_report.csv"
ANOMALY_CSV_1="${DATA_ROOT}/請填入異常包1排名CSV路徑/escape_ranking_report.csv"
ANOMALY_CSV_2="${DATA_ROOT}/請填入異常包2排名CSV路徑/escape_ranking_report.csv"
ANOMALY_CSV_3="${DATA_ROOT}/請填入異常包3排名CSV路徑/escape_ranking_report.csv"
# 填你要評估的固定 threshold，例如 0.18；不會影響 AUROC 或最佳切點。
FIXED_THRESHOLDS='[]'  # 請填數值，例如：'[0.18, 0.25, 0.35]'
# 結果放本腳本所在目錄的 results/dataset1/模型名/ 下，每次建立新目錄。
OUTPUT_DIR="${TOOLS_DIR}/results/dataset1/${MODEL}"

for value in "$NORMAL_CSV_1" "$NORMAL_CSV_2" "$NORMAL_CSV_3" \
             "$ANOMALY_CSV_1" "$ANOMALY_CSV_2" "$ANOMALY_CSV_3" "${FIXED_THRESHOLDS}"; do
    if [[ -z "$value" || "$value" == *請填入* ]]; then
        echo "請先填妥六份排名 CSV 路徑與 FIXED_THRESHOLDS。" >&2
        exit 1
    fi
done

python "${TOOLS_DIR}/evaluate_model_pools.py" \
    --model "$MODEL" \
    --normal-csv "$NORMAL_CSV_1" "$NORMAL_CSV_2" "$NORMAL_CSV_3" \
    --anomaly-csv "$ANOMALY_CSV_1" "$ANOMALY_CSV_2" "$ANOMALY_CSV_3" \
    --threshold "${FIXED_THRESHOLDS}" \
    --criterion f1 \
    --output-dir "$OUTPUT_DIR"
