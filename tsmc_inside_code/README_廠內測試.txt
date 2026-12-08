FoundAD 廠內程式與操作入口（2026-12-08 更新）

此資料夾為廠內主程式。請先閱讀「廠內更新與攜帶說明.txt」與「廠內檔案清單.txt」。
程式可放在廠內任意位置，但應保留本資料夾的相對階層。
空字串、請填入、JSON 空陣列 [] 都是待設定內容，不是可直接使用的廠內參數。

一、原本人工三步驟
  bash /實際位置/tsmc_inside_code/run_1_auto_golden.sh 批次 層別 /訓練池
  bash /實際位置/tsmc_inside_code/run_2_train_fab_no_gt.sh 批次 層別 /訓練池
  bash /實際位置/tsmc_inside_code/run_inside_infer_eval_old.sh /推論池 /模型/train-stepN.pth.tar
第一步挑 4 張 Golden、最多 48 個純化圖塊；第二步訓練這些圖塊。
訓練不是把整個來源池所有圖片都當成樣本。
第三步預設 auto、median+3σ，列出 median、母體 std(ddof=0) 與 threshold。
後續只做 inference，可在最後追加固定 threshold 數值，不重做 Golden/training。
原圖路徑不需要固定「批次/層別/種類」格式，但結果會用末端目錄命名。
輸出：datasets/（Golden 與訓練紀錄）、logs/（模型）、wafer_escape_results/（報告與圖片）。

二、三步驟與多模型批次
example_run_three_steps.sh：四個參數為批次識別、層別識別、訓練池、推論池。
  bash example_run_three_steps.sh W639 TMQB28 /訓練池 /校準池
讀取 train_meta_wafer.json 的實際 checkpoint，不需手填 step 數字。
run_batch_three_steps.sh：每四參數一組，依序執行多模型三步驟；失敗即停止。
各模型 inference 存 wafer_escape_results/models/<識別>_<層別>/。
run_inference_batch.sh：四組既有模型的 inference-only；跨 Task 失敗後繼續。
每組只填一次模型 .sh 名稱與圖片路徑，訊息和 log 自動使用 .sh 名稱。
模型 .sh 名稱不決定實際權重，仍必須核對其 checkpoint。

三、日期批次與推論彙整
通用腳本放 Batch_Use/；日期設定放 Batch_Use/1209/。
Batch_Use/run_inference_and_summary.sh：一個模型、多個池 inference 後收集本次結果。
1209/run_w646_TMQB28_inference_and_summary.sh：十包圖片設定入口。
INFER_SCRIPT 需自行填廠內模型 .sh 的絕對路徑；DATA_ROOT 預設 /workspace。
使用 workspace好用小工具/For_FoundAD/summarize_inference_results.py 統計模型判定數。
共同彙整與 log 放在日期資料夾下 results_<模型>_<時間>_<PID>/。
原始 inference 報告仍留模型自己的 OUTPUT_ROOT。詳細見 Batch_Use/README.txt。

四、dataset1 ROC 與 dataset2 全異常
score_evaluation_tools/ 包含標籤生成、單 CSV 評估、多包合併與兩組資料串接。
dataset1 三包全正常、三包全異常：按你已確認的來源分類產生圖片級 0/1 標籤。
使用完整 escape_ranking_report.csv，不使用模型預測 Status 代替真實標籤。
run_dataset1_roc_example.sh：多切點格式 FIXED_THRESHOLDS='[0.18, 0.25, 0.35]'。
輸出 AUROC、最佳 F1/Youden、各固定切點 P/R，以及同圖多切點 ROC PNG/SVG。
run_dataset2_all_anomaly_example.sh：全異常只評估固定切點的檢出率、漏檢等。
全異常無法計算 ROC/AUROC 或正常誤報率。
Batch_Use/run_two_datasets_roc_example.sh：單模型 dataset1 選點後自動傳給 dataset2。
1209/run_four_models_two_datasets_roc.sh：W639、W642、W646、mixed-222 依序評估。
以上評估入口只讀已有分數 CSV，不會啟動 inference。
詳見 score_evaluation_tools/README.txt；每個模型各自評估，不混合模型分數。

五、Mix-all 新訓練至兩組測試完整流程
日期入口：Batch_Use/1209/run_mix_all_train_infer_roc.sh。
共用主程式：Batch_Use/run_mix_all_workflow.py（不是放在 score_evaluation_tools）。
合併 W639/W642/W646 池 → Golden → training → 合併池校準 median/std →
固定 median+2σ、median+3σ 各對 dataset1 六包與 dataset2 三包 inference → 評估。
完整結果放日期資料夾/results_mix_all/<模型>_<層別>/run_<時間>/。
同一校準值固定套用所有測試池，不在各測試池重新算 median/std。
dataset1 ROC 標出最佳 F1、median+2σ、median+3σ，包含各點 P/R。
dataset2 另輸出上述兩固定值與沿用最佳 F1 的檢出率/漏檢結果。
此流程共 18 包次固定切點 inference，另有一次校準 inference。
詳細見 Batch_Use/1209/README.txt 與 score_evaluation_tools/README.txt 第十三節。

六、進度顯示與 bbox 座標
3_infer_fab_no_gt_old.py 已增加切塊/縫合/存圖進度及靜默子程序 15 秒提示。
提示表示子程序存活，不保證 GPU 有實際進展。
inference 另輸出 predicted_bboxes.json（與 ranking CSV 同目錄），保存原圖框座標。
包括無框圖片；既有只含框數的舊 CSV 無法直接恢復座標，需重新 inference。
bbox_evaluation_tools/evaluate_bbox_iou.py：原圖 GT/預測疊圖、IoU 與一對一框級 P/R。
日期入口：Batch_Use/1209/run_dataset3_bbox_iou_example.sh。
GT 原圖與同名 JSON 放一起；預設 GT_PATH=adc.object.coord，實際階層可能需調整。
先看 overlays 的綠色 GT/紅色預測對位，再解讀數字。
結果位於日期資料夾/results_bbox/dataset3/<模型>/run_<時間>/。
詳見 bbox_evaluation_tools/README.txt。

七、驗證與離線環境
先啟用已備妥的 Python/GPU 環境，權重與 foundad/、hub_cache/ 須齊備。
ROC 繪圖需 matplotlib；bbox 疊圖需 Pillow；這些在本機離線環境已有。
離線環境與權重不在 GitHub，請另行攜帶；不要假設複製程式就會安裝套件。
歷史 Mura 5000 大圖實測詳見 simulation/MURA_5000_廠內手動操作說明.txt。
最新多包/多切點、兩組資料傳點、Mix-all 串接、bbox 已通過隔離替身與數值測試。
未完成真實廠內 GPU/資料驗收，真實 GT JSON 階層尚未確認。
本機只有 W639 TMQB28 模型專用 .sh 範例，其他模型腳本/權重仍需在廠內準備。
