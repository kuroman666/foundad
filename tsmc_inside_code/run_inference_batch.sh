#!/usr/bin/env bash
set -euo pipefail

# 請在 FoundAD 專案根目錄執行
cd "$(dirname "$0")"

# ========================================
# Inference 任務設定
# ========================================

DATA_ROOT="/workspace"

# 每個 Task 分別保留日誌；失敗仍繼續下一個 Task。
LOG_DIR="./wafer_escape_results/batch_logs/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "${LOG_DIR}"
SUCCESS_TASKS=()
FAILED_TASKS=()

# 共用執行方式：只定義一次，不需要為各模型修改。
TASK_NO=0
run_task() {
    local script="$1"
    shift
    local script_name="${script##*/}"
    TASK_NO=$((TASK_NO + 1))
    local task_log="${LOG_DIR}/task${TASK_NO}_${script_name%.sh}.log"
    local status

    echo ""
    echo "task ${script_name} 開始（第 ${TASK_NO} 組）"
    if bash "${script}" "$@" 2>&1 | tee "${task_log}"; then
        SUCCESS_TASKS+=("${script_name}")
        echo "task ${script_name} 成功"
    else
        status=$?
        if [ "${status}" -eq 130 ] || [ "${status}" -eq 143 ]; then exit "${status}"; fi
        FAILED_TASKS+=("${script_name}（exit=${status}）")
        echo "task ${script_name} 失敗（exit=${status}），繼續下一組；log：${task_log}" >&2
    fi
    return 0
}

# ========================================
# 只修改以下四組：每組只填一次 .sh 檔名，再列出要推論的圖片池。
# 成功／失敗訊息與 log 名稱都會自動使用該 .sh 的檔名。
# ========================================

# Task 1
run_task "run_inside_infer_eval_old_w639_TMQB28.sh" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/W642/TMQB28/normal" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/W642/TMQB28/chipping" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/W646/TMQB28/abnormal"

# Task 2
run_task "run_inside_infer_eval_old_w639_TMTH31.sh" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/W642/TMTH31/normal" \
    "${DATA_ROOT}/dataset/DA_Wafer_use/W647/TMTH31/chipping"

# Task 3
run_task "請填入_Task3_推論腳本.sh" \
    "/請填入_Task3_圖片池1完整路徑" \
    "/請填入_Task3_圖片池2完整路徑"

# Task 4
run_task "請填入_Task4_推論腳本.sh" \
    "/請填入_Task4_圖片池1完整路徑" \
    "/請填入_Task4_圖片池2完整路徑"

# ========================================
# 以下是執行結果統計，不需要修改。
# ========================================
echo ""
echo "批次執行結束：成功 ${#SUCCESS_TASKS[@]} 個，失敗 ${#FAILED_TASKS[@]} 個"
echo "日誌目錄：${LOG_DIR}"
if [ "${#SUCCESS_TASKS[@]}" -gt 0 ]; then
    printf '成功：%s\n' "${SUCCESS_TASKS[@]}"
fi
if [ "${#FAILED_TASKS[@]}" -gt 0 ]; then
    printf '失敗：%s\n' "${FAILED_TASKS[@]}"
    # 所有 Task 都已嘗試過；最後才回傳失敗，避免誤認全部成功。
    exit 1
fi
