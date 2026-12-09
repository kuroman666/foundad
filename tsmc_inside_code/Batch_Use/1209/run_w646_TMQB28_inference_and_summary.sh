#!/usr/bin/env bash
# 1209 使用：一支模型推論十個圖片池，結束後彙整這次全部結果。
# 請先啟用廠內 Python 環境，再修改下方模型檔名及十個圖片完整路徑。
set -euo pipefail
BATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export BATCH_DATE="$(basename "${BATCH_DIR}")"

# 廠內圖片共同根目錄；十包圖片路徑都從這裡開始。
DATA_ROOT="/workspace"

# 請自行填入廠內模型 .sh 的完整絕對路徑。
# 例如：/workspace/你的程式資料夾/run_inside_infer_eval_old_w646_TMQB28.sh
INFER_SCRIPT="workspace/你的程式資料夾/run_inside_infer_eval_old_w646_TMQB28.sh"

# 廠內小工具在 Foundad-main 外面：請改填它的完整絕對路徑。
# 例如：export SUMMARY_TOOL="/實際位置/Annie/workspace好用小工具/For_FoundAD/summarize_inference_results.py"
# 未填則使用專案內的預設位置；也可在執行前 export SUMMARY_TOOL。
export SUMMARY_TOOL="${SUMMARY_TOOL:-}"


if [[ "${INFER_SCRIPT}" != /* ]]; then
    echo "請先填寫 INFER_SCRIPT：廠內模型 .sh 的完整絕對路徑。" >&2
    exit 1
fi

# 彙整 CSV 與本次 log 放在此日期資料夾下的新結果目錄，不覆蓋前次。
export SUMMARY_ROOT="${BATCH_DIR}"

# 例如："${DATA_ROOT}/dataset/DA_Wafer_use/W642/TMQB28/normal"。
# 下方通用腳本維持放在 Batch_Use；模型路徑使用上方手填的 INFER_SCRIPT。
bash "${BATCH_DIR}/../run_inference_and_summary.sh" \
    "${INFER_SCRIPT}" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第01個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第02個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第03個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第04個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第05個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第06個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第07個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第08個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第09個圖片資料夾相對路徑" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/請填入第10個圖片資料夾相對路徑"
