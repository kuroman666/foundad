#!/usr/bin/env bash
# 範例：依序執行原本三支 .sh。請先啟用 Python 環境，再修改以下設定。
# 任一步驟失敗便停止；不自動保存或沿用 threshold。
set -e

# ==================== 可修改的設定 ====================
CODE_DIR="/home/annie/foundad-fresh/tsmc_inside_code"
DATASET_ID="MURA_SIM_001"  # 訓練批次
LAYER_ID="PANEL_SIM_A"     # 訓練層別
TRAIN_POOL="/home/annie/mura_factory_sim_5000/DA_Wafer_use/MURA_SIM_001/PANEL_SIM_A/other_status"
INFER_POOL="/home/annie/mura_factory_sim_5000/DA_Wafer_use/MURA_SIM_002/PANEL_SIM_A/other_status"

# 第三步使用的 FoundAD 模型：請核對 training 實際產生的檔名。
# 此處是已測試完成的短訓練模型範例；若更改訓練長度，請修改 step 數字。
CHECKPOINT="${CODE_DIR}/logs/wafer_${DATASET_ID}_${LAYER_ID}_4shot/dinov3fab_${LAYER_ID}/train-step120.pth.tar"

export COMPANY_DINO_CKPT="/home/annie/foundad-offline/models/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
export WAFER_EDGE_MODE=off  # Mura 矩形面板；晶圓依需求改 auto/on
export TRAIN_EPOCHS=20     # 模擬短訓練；正式原預設請改成 unset TRAIN_EPOCHS
# ======================================================

# 第一步：找 Golden image。
bash "${CODE_DIR}/run_1_auto_golden.sh" "${DATASET_ID}" "${LAYER_ID}" "${TRAIN_POOL}"

# 第二步：training。完成後確認 CHECKPOINT 是否為你要使用的模型。
bash "${CODE_DIR}/run_2_train_fab_no_gt.sh" "${DATASET_ID}" "${LAYER_ID}" "${TRAIN_POOL}"

# 第三步：inference，計算 Median + 3 Sigma，並在終端顯示數值。
THRESH_MODE=auto SIGMA_K=3 bash "${CODE_DIR}/run_inside_infer_eval_old.sh" "${INFER_POOL}" "${CHECKPOINT}"

# 後續只做 inference 時，請另外執行下列指令，不要重新執行整份範例。
# 最後數字請換成你實際記錄的 threshold；取消註解後可單獨複製執行。
# bash "${CODE_DIR}/run_inside_infer_eval_old.sh" "${INFER_POOL}" "${CHECKPOINT}" 0.9234592318534851
