Mura 5000×5000 人工操作實測已完成（PANEL_SIM_A；20 epochs 短訓練）。
完整說明：simulation/MURA_5000_廠內手動操作說明.txt
最新成功驗證：simulation/validation/completed_run.json
逐張預測對照：simulation/validation/prediction_vs_ground_truth.csv
資料：/home/annie/mura_factory_sim_5000
執行結果仍放在本目錄的 datasets/、logs/、wafer_escape_results/。
流程通過；短訓練與示範門檻仍有誤報和漏報，不能視為上線準確率驗收。

新增 run_factory_pipeline.sh：all 串接三步驟，infer 沿用保存門檻，calibrate 明確重算 Median+3Sigma。
詳見操作手冊第十二節；保存的門檻與執行紀錄位於 wafer_escape_results/，不上傳 Git。
