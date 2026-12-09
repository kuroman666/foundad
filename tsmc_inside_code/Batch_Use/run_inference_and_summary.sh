#!/usr/bin/env bash
# 通用工具：同一模型推論多個圖片池，完成後彙整「本次」產生的排名表。
# 用法：bash run_inference_and_summary.sh 模型腳本.sh 圖片池1 [圖片池2 ...]
set -euo pipefail

BATCH_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${BATCH_ROOT}/.." && pwd)"
cd "${PROJECT_DIR}"

if [ "$#" -lt 2 ]; then
    echo "用法：bash run_inference_and_summary.sh 模型腳本.sh 圖片池1 [圖片池2 ...]" >&2
    exit 1
fi
INFER_SCRIPT="$1"
shift
if [[ "${INFER_SCRIPT}" != /* ]]; then
    INFER_SCRIPT="${PROJECT_DIR}/${INFER_SCRIPT}"
fi
INFER_POOLS=("$@")
# 可由日期入口或環境指定外部工具的絕對路徑；未填時保留 repo 內預設結構。
SUMMARY_TOOL="${SUMMARY_TOOL:-${PROJECT_DIR}/workspace好用小工具/For_FoundAD/summarize_inference_results.py}"
echo "PROJECT_DIR=${PROJECT_DIR}"
echo "SUMMARY_TOOL=${SUMMARY_TOOL}"
if [[ "${SUMMARY_TOOL}" != /* ]]; then
    echo "SUMMARY_TOOL 請填完整絕對路徑，不要修改 PROJECT_DIR。" >&2
    exit 1
fi

# 依目前分層腳本的慣例：w646_TMQB28 -> Inference_W646_TMQB28。
# 若該模型自己設定了不同 OUTPUT_ROOT，可執行前 export RESULT_ROOT=其實際結果目錄。
MODEL_NAME="$(basename "${INFER_SCRIPT}" .sh)"
MODEL_KEY="${MODEL_NAME#run_inside_infer_eval_old_}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_DIR}/wafer_escape_results/Inference_${MODEL_KEY^^}}"
LATEST_INDEX="${RESULT_ROOT}/latest_inside_infer_old_summary.csv"

# 全部先檢查，避免推論到一半才發現路徑漏填。
if [ ! -f "${INFER_SCRIPT}" ]; then
    echo "找不到模型腳本：${INFER_SCRIPT}" >&2
    exit 1
fi
if [ ! -f "${SUMMARY_TOOL}" ]; then
    echo "找不到彙整工具：${SUMMARY_TOOL}；請在日期入口設定 SUMMARY_TOOL 的實際完整路徑。" >&2
    exit 1
fi
for pool in "${INFER_POOLS[@]}"; do
    if [ ! -d "${pool}" ]; then
        echo "找不到圖片池，請在日期腳本填入實際完整路徑：${pool}" >&2
        exit 1
    fi
done

# 日期腳本可用 SUMMARY_ROOT 將彙整存回 Batch_Use/日期/；模型原始結果位置不變。
SUMMARY_ROOT="${SUMMARY_ROOT:-${RESULT_ROOT}/batch_summaries}"
RUN_DIR="${SUMMARY_ROOT}/results_${MODEL_KEY^^}_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "${RUN_DIR}"
START_MARKER="${RUN_DIR}/started.marker"
touch "${START_MARKER}"
echo "模型：$(basename "${INFER_SCRIPT}")"
echo "圖片池：${#INFER_POOLS[@]} 包"
echo "本次紀錄：${RUN_DIR}"

# 1. 原本的模型推論腳本；所有圖片池依序傳入。不執行 Golden 或 training。
bash "${INFER_SCRIPT}" "${INFER_POOLS[@]}" 2>&1 | tee "${RUN_DIR}/inference.log"

# 2. 只取這次 inference 清單指向的實際 Report_CSV，不掃舊結果、不重算 threshold。
# latest 清單須在本次開始後更新，而且報告數必須與傳入圖片池數相同。
python - "${LATEST_INDEX}" "${START_MARKER}" "${#INFER_POOLS[@]}" "${RUN_DIR}/report_files.list" <<'PYTHON'
import csv
import sys
from pathlib import Path
index, marker, expected, output = sys.argv[1:]
index = Path(index)
if not index.is_file():
    raise SystemExit(f'找不到本次結果清單：{index}；請確認 RESULT_ROOT 與模型腳本 OUTPUT_ROOT 一致')
if index.stat().st_mtime_ns < Path(marker).stat().st_mtime_ns:
    raise SystemExit(f'結果清單未在本次更新，不彙整舊結果：{index}')
with index.open(encoding='utf-8-sig', newline='') as stream:
    reader = csv.DictReader(stream)
    if not reader.fieldnames or 'Report_CSV' not in reader.fieldnames:
        raise SystemExit(f'結果清單缺少 Report_CSV 欄：{index}')
    rows = list(reader)
if len(rows) != int(expected):
    raise SystemExit(f'預期 {expected} 份報告，清單實際 {len(rows)} 份；停止彙整以免漏收')
reports = []
for row in rows:
    report = Path(row['Report_CSV']).resolve()
    if not report.is_file():
        raise SystemExit(f'清單指向的報告不存在：{report}')
    if report.stat().st_mtime_ns < Path(marker).stat().st_mtime_ns:
        raise SystemExit(f'清單指向舊報告，不納入本次彙整：{report}')
    reports.append(str(report))
if len(set(reports)) != len(reports):
    raise SystemExit('結果清單含重複報告，不重複統計')
with Path(output).open('wb') as stream:
    for report in reports:
        stream.write(report.encode('utf-8') + b'\0')
PYTHON
mapfile -d '' -t REPORT_FILES < "${RUN_DIR}/report_files.list"

# 3. 使用現有小工具，收齊前一步的結果。
python "${SUMMARY_TOOL}" "${REPORT_FILES[@]}" \
    --output "${RUN_DIR}/inference_summary.csv" 2>&1 | tee "${RUN_DIR}/summary.log"

echo "完成：$(basename "${INFER_SCRIPT}")"
echo "彙整 CSV：${RUN_DIR}/inference_summary.csv"
