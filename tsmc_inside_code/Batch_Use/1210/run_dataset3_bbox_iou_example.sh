#!/usr/bin/env bash
# 先以更新後的 inference Python 跑 dataset3，取得 predicted_bboxes.json。
# 先看 overlays 的 GT/預測框對位，再看 IoU 與 precision/recall。
set -euo pipefail
BATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="/workspace"
CODE_DIR=""  # 填廠內 tsmc_inside_code 的絕對路徑
MODEL="W639"
PREDICTIONS="${DATA_ROOT}/請填入模型本次結果/predicted_bboxes.json"
IMAGE_ROOT="${DATA_ROOT}/請填入dataset3原圖與JSON資料夾"
# 若 JSON 是 {"adc":{"object":[{"coord":[[2484,805,2521,840]]}]}} 用以下設定。
# 字面單一鍵 "adc object coord" 也支援。實際層級不同請改此行。
GT_PATH="adc.object.coord"
IOU_THRESHOLD=0.5  # 配對門檻，不是 anomaly score threshold

if [[ "$CODE_DIR" != /* || ! -f "${CODE_DIR}/bbox_evaluation_tools/evaluate_bbox_iou.py" ]]; then
    echo "請填 CODE_DIR：廠內 tsmc_inside_code 的完整路徑。" >&2
    exit 1
fi
python "${CODE_DIR}/bbox_evaluation_tools/evaluate_bbox_iou.py" \
    --predictions "$PREDICTIONS" \
    --image-root "$IMAGE_ROOT" \
    --gt-path "$GT_PATH" \
    --iou-threshold "$IOU_THRESHOLD" \
    --output-dir "${BATCH_DIR}/results_bbox/dataset3/${MODEL}"
# 預設 GT 是原圖 pixel xyxy、連續座標面積；不自動翻轉、旋轉或縮放。
# 若 GT 是 [0,1] 正規化座標，加 --gt-space normalized。
# 若 GT 畫布與原圖尺寸不同，加 --gt-width 標註寬 --gt-height 標註高。
# 若末端為包含像素的角點，確認兩邊定義一致後加 --inclusive。
