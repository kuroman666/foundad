Mura 5000×5000 人工操作實測已完成（PANEL_SIM_A；20 epochs 短訓練）。
完整說明：simulation/MURA_5000_廠內手動操作說明.txt
最新成功驗證：simulation/validation/completed_run.json
逐張預測對照：simulation/validation/prediction_vs_ground_truth.csv
資料：/home/annie/mura_factory_sim_5000
執行結果仍放在本目錄的 datasets/、logs/、wafer_escape_results/。
流程通過；短訓練與示範門檻仍有誤報和漏報，不能視為上線準確率驗收。

現在只分別執行原三支 .sh；串接入口已移除。
inference 預設 Median+3Sigma，列出 Median/Sigma/Threshold；後續人工填入數值即固定沿用。
詳見操作手冊第十二節。
