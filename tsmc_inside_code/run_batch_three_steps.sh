#!/usr/bin/env bash
set -euo pipefail

# 每組任務四個參數：DATASET_ID LAYER_ID TRAIN_POOL INFER_POOL。
# 依序執行各模型的 Golden -> Training -> Inference -> Threshold。
# 任務失敗就停止；與只做推論的 run_inference_batch.sh 不同。
CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${CODE_DIR}"

if [ "$#" -eq 0 ] || [ $(( $# % 4 )) -ne 0 ]; then
    echo "ERROR：每組任務必須有四個參數：DATASET_ID LAYER_ID TRAIN_POOL INFER_POOL" >&2
    exit 1
fi
TOTAL_TASKS=$(( $# / 4 ))
TASK_NO=0

# 先檢查全部任務，避免開始長訓練後才發現後續路徑不存在。
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i+=4)); do
    DATASET_ID="${ARGS[i]}"
    LAYER_ID="${ARGS[i+1]}"
    if [[ ! "${DATASET_ID}" =~ ^[A-Za-z0-9_-]+$ ]] || [[ ! "${LAYER_ID}" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "ERROR：模型批次／層別只可使用英數字、底線和連字號" >&2
        exit 1
    fi
    for pool in "${ARGS[i+2]}" "${ARGS[i+3]}"; do
        if [ ! -d "${pool}" ]; then
            echo "ERROR：找不到圖片資料夾：${pool}" >&2
            exit 1
        fi
    done
done

echo "FoundAD Batch 開始，共 ${TOTAL_TASKS} 組模型"
while [ "$#" -ge 4 ]; do
    DATASET_ID="$1"
    LAYER_ID="$2"
    TRAIN_POOL="$3"
    INFER_POOL="$4"
    shift 4
    TASK_NO=$((TASK_NO + 1))
    MODEL_TAG="${DATASET_ID}_${LAYER_ID}"

    # Checkpoint 維持原本 logs/ 規則；這裡只分開各模型的 inference 結果。
    export OUTPUT_ROOT="./wafer_escape_results/models/${MODEL_TAG}"
    mkdir -p "${OUTPUT_ROOT}"
    echo ""
    echo "========== Task ${TASK_NO}/${TOTAL_TASKS}：${MODEL_TAG} =========="
    echo "Train Pool：${TRAIN_POOL}"
    echo "Infer Pool：${INFER_POOL}"
    echo "Output    ：${OUTPUT_ROOT}"

    # 原 inference 會寫入本次結果路徑；避免依字典排序誤讀舊圖片池的報告。
    FAB_INFERENCE_RESULT_FILE="$(mktemp "${CODE_DIR}/${OUTPUT_ROOT#./}/batch_result.XXXXXX.json")"
    export FAB_INFERENCE_RESULT_FILE
    trap 'rm -f "${FAB_INFERENCE_RESULT_FILE}"' EXIT

    bash "${CODE_DIR}/example_run_three_steps.sh" \
        "${DATASET_ID}" \
        "${LAYER_ID}" \
        "${TRAIN_POOL}" \
        "${INFER_POOL}"

    THRESH_FILE="$(python - "${FAB_INFERENCE_RESULT_FILE}" <<'PYTHON'
import json
import sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
report = Path(result["run_dir"]) / "threshold_summary.txt"
if not report.is_file():
    raise SystemExit(f"本次 inference 缺少 threshold 報告：{report}")
print(report.resolve())
PYTHON
)"
    echo "[完成] ${MODEL_TAG}"
    echo "Threshold 報告：${THRESH_FILE}"
    cat "${THRESH_FILE}"
    rm -f "${FAB_INFERENCE_RESULT_FILE}"
    trap - EXIT
    unset FAB_INFERENCE_RESULT_FILE
done

echo ""
echo "所有 ${TOTAL_TASKS} 組模型任務完成"
