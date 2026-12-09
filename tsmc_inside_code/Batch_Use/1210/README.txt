1210 進廠操作：收取 Mixed-all 結果；Mixed-222 6-shot 校準後跑十包（2026-12-10）

入口只改上方設定，再使用已啟用的 FoundAD Python 環境執行。
所有 CODE_DIR 填廠內 Foundad-main（等同本機 tsmc_inside_code）的絕對路徑。
不是只帶這兩支入口就足夠，末尾有依賴清單。

一、Mixed-all 還在跑：先看已完成 inference 與 ROC
檔案：collect_mixed_all_results.py
填 CODE_DIR、MIXEDALL_RUN_DIR。後者是這次精確的：
  .../results_mix_all/<模型>_<層別>/run_<時間>/
不要填 results_mix_all 上層，也不會自動挑歷史最新資料夾。
執行：
  python /實際位置/Foundad-main/Batch_Use/1210/collect_mixed_all_results.py
WATCH=False 查一次；改 True 會每 30 秒更新，直到全部完成，可 Ctrl+C 停止收集。
此入口不啟動 GPU inference、不動模型或原資料，原 Mix-all 工作不受影響。
若校準檔還沒產生會顯示等待來源資訊；原任務若已失敗，WATCH 不會修復原任務，
需查看原 run 的 1_golden.log、2_training.log、calibration/ 與各 inference.log。

從原 run/inference/median_plus_2sigma 或 median_plus_3sigma 的本次 result_pointer.json
讀每包完成結果，檢查 checkpoint、固定 threshold 與實際報告存在，拒絕錯誤結果。
同一 threshold 組 dataset1 三正常三異常齊全，即可畫 ROC，不必等 dataset2 完成。
不要求原本最後才產生的 inference_reports.json 已經存在。
每次重查會沿用未變動的評估報告，不重跑 GPU。

收集輸出：本日期資料夾/results_mixedall_collection/<原 run 名稱>/
  RESULTS.txt                 每包原始 ranking CSV、圖片目錄與 log 的實際位置。
  pool_status.csv/json        18 包次的完成/尚未完成或失敗/無效狀態。
  per_pool_counts.csv         每包模型判定數，非真實標籤的 precision/recall。
  evaluation/EVALUATION_RESULTS.txt  ROC 與評估的直接完整路徑。
  evaluation/evaluation_status.json  各組完成/pending/failed 與錯誤。
沒有 result_pointer.json 只能知道「沒有完成」，不能單靠缺檔判斷是否卡住。

二、Mixed-222 (6 shot)：三池共同校準完成後，跑十包並產生 ROC
檔案：run_mixed222_ten_pools.py
填 CODE_DIR、CALIBRATION_JSON、BACKBONE、十個 POOLS 的 path。
CALIBRATION_JSON 指向正在跑的 1209 三池共同校準完成後產生的 combined_thresholds.json。
入口明確要求校準已完成；沒有 JSON 會提示停止，不會用每個測試池重新算門檻。
checkpoint 自動取校準 JSON 的 checkpoint，不另外填另一個模型路徑。
請先核對它確實是 mixed-222 的 6-shot 權重，不是過去的 4-shot。
明確傳 checkpoint 時，通用 .sh 會從 logs/<實際 DATA_NAME>/dinov3... 取得模型與 Golden，
不會因 .sh fallback SHOTS=4 改用另一個權重。所需 6-shot datasets/Golden 仍應保留。
通用 inference .sh 的 score/濾波設定也需與原校準一致；工具檢查 score_mode 一致。

十包分類：
  dataset1_normal：三包全正常。
  dataset1_anomaly：三包全異常。
  dataset2_anomaly：三包全異常。
  chipping：一包 dataset3，不混入 dataset1 ROC。
每包 role、key 是配對用途；只修改 path 就能維持三組分類。
NUM_WORKERS=1，模型讀圖/切塊/縫合先逐張排查；畫框階段仍逐張。
預設 THRESHOLD_KEYS=['median_plus_2sigma','median_plus_3sigma']，
兩個固定值各跑十包，總計 20 包次，不是把十包合成一個自動校準池。
若先求一組結果，可只保留一個 key；已開始後更改 key 需要換 WORK_DIR。
執行：
  python /實際位置/Foundad-main/Batch_Use/1210/run_mixed222_ten_pools.py
不要與同一個 Mixed-222 的校準/其他 inference 同時跑，避免共用 tile/cache 路徑互撞。

結果固定在 WORK_DIR（預設本日期資料夾/results_mixed222_6shot）：
  configuration.json         checkpoint/資料/固定值設定，防止續跑混用舊模型。
  RESULTS.txt                直接查看每包排名表、原始圖片結果目錄及 log 位置。
  pool_status.csv/json       每包狀態與錯誤，會在每一包執行前後更新。
  per_pool_counts.csv        每包實際模型判定數。
  median_plus_2sigma/<pool key>/attempt_<時間>/：每包各次 inference 原始結果。
  median_plus_3sigma/<pool key>/attempt_<時間>/：另一固定值結果。
  evaluation/EVALUATION_RESULTS.txt：ROC/各組 metrics 的直接位置。
每個成功 inference 的目錄通常有 escape_ranking_report.csv、threshold_stats.json、
predicted_bboxes.json（需使用更新後的 inference Python）及 anomaly_images/。
沒超過門檻的圖片依原流程不輸出紅框圖，但仍會列在完整排名 CSV。

續跑與故障：
某包失敗會記 failed 與 log，再嘗試下一包；所有包嘗試後若未齊全回傳 exit=2。
Ctrl+C 中斷保留當前狀態。直接重跑相同入口/WORK_DIR：
  只沿用通過 checkpoint/圖片池/threshold/報告驗證的成功包；失敗或中斷包重新完整 inference。
  不會從已消耗部分 Tile .npy 的 Step 4 直接續算。
模型/資料路徑/threshold/edge-mode 改變，請設定新的 WORK_DIR，不覆蓋原結果。
成功記錄對應的原圖內容也請保持不變；不要在續跑期間修改或替換原圖。
每個 inference 真正卡住仍需人工檢查 log/資源；此入口沒有強制 timeout，
也沒有把「仍在執行」誤報成「已完成」。失敗繼續只發生在子程序確實結束之後。

三、兩支入口的評估定義
同一個 threshold 組的 dataset1 六包齊，就產生：
  evaluation/dataset1/run_<時間>/roc_all_thresholds.png/svg
  evaluation/dataset1/run_<時間>/best/metrics.txt
  evaluation/dataset1/run_<時間>/fixed_thresholds.csv
圖上標最佳 F1、median+2sigma、median+3sigma（若只選一個 key 則只標該固定值），
列 threshold 與對應 P/R；全程使用相同一組 ranking 分數做各切點判斷。
不同固定 threshold 的 inference 分數若有輕微差異，不會混成一條曲線：
評估採第一個完整 threshold 組的六包 CSV，每份實際路徑由報告/狀態表保留。
各組內若 score_mode 不一致則不評估。

dataset2 三包齊：
  evaluation/dataset2_fixed/run_<時間>/fixed_thresholds.csv：兩個固定 median 切點。
有 dataset1 最佳 F1 後：
  evaluation/dataset2_best_f1/run_<時間>/fixed/metrics.txt：沿用最佳值的 TP/FN/recall。
這是讀分數的切點評估，不會再用最佳 F1 跑一輪紅框 inference。
最佳值下的紅框可能與上述兩固定值不同，如需圖片必須另做固定最佳值 inference。
dataset2 全異常，不畫 ROC/AUROC，precision=1 不代表正常圖片誤報少。
若 dataset1/dataset2 尚未齊全，evaluation_status 明列 pending，不把缺圖當正常。

chipping 不加入圖片級 ROC；保留兩個 threshold 各自的 prediction bbox JSON。
要做 GT IoU，使用 1210/run_dataset3_bbox_iou_example.sh，PREDICTIONS 填本次 chipping
成功目錄的 predicted_bboxes.json，IMAGE_ROOT 填原圖/JSON；先確認 GT_PATH 與疊圖。

四、此次新增與依賴（都在 tsmc_inside_code/Foundad-main 下）
新增日期入口與文件：
  Batch_Use/1210/collect_mixed_all_results.py
  Batch_Use/1210/run_mixed222_ten_pools.py
  Batch_Use/1210/README.txt
新增共用主程式：
  Batch_Use/collect_mix_all_completed.py
  Batch_Use/run_calibrated_inference_batch.py
  Batch_Use/completed_pool_evaluation.py
需保留：
  Batch_Use/run_mix_all_workflow.py（只引用 run_logged，不會重跑訓練）。
  score_evaluation_tools/ 全部現行 .py（ROC 需 matplotlib）。
  run_inside_infer_eval_old.sh 與 3_infer_fab_no_gt_old.py、foundad/、hub_cache/。
  環境、DINO 權重、實際模型 checkpoint、模型 Golden/metadata、原圖另行攜帶。
Mixed-all 收集不改動正在跑的舊流程；Mixed-222 也不重新訓練或重新校準。

五、驗證
已用替身 inference + 真實 ROC 工具測試 20 包次、某包失敗後繼續、
續跑只重跑失敗包、成功不重跑、六包齊先畫 ROC、dataset2 固定/最佳切點、
Mixed-all 部分結果收集與設定混用拒絕。尚未在廠內正式資料/GPU 驗證。

六、dataset3 chipping bbox 對位/IoU 入口（從 1209 移入）
run_dataset3_bbox_iou_example.sh：設定 CODE_DIR、MODEL、PREDICTIONS、IMAGE_ROOT、GT_PATH，
啟用環境後 bash /實際位置/Foundad-main/Batch_Use/1210/run_dataset3_bbox_iou_example.sh。
結果自動存到本日期資料夾/results_bbox/dataset3/<MODEL>/run_<時間>/。
需保留 CODE_DIR/bbox_evaluation_tools/evaluate_bbox_iou.py；比對演算法及參數不變。
先看 overlays 對位，再看 metrics.txt/json；詳細見 bbox_evaluation_tools/README.txt。
