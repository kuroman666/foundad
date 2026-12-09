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
日期入口：Batch_Use/1210/run_dataset3_bbox_iou_example.sh。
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

2026-12-10 Step 4.1 排查與 worker 設定
原版 run_inside_infer_eval_old.sh、W639 TMQB28 專用版新增 NUM_WORKERS="${NUM_WORKERS:-1}"，
呼叫 Python 時傳 --num_workers "${NUM_WORKERS}"，預設先用 1 排查。
Mix-all 日期入口 export NUM_WORKERS="${NUM_WORKERS:-1}"，所有 inference 都會沿用。
可直接編輯該行，或執行 NUM_WORKERS=4 bash /入口.sh ...；不要將 --num_workers 4
直接加在原 .sh 命令列後面，該 .sh 不解析這個 Python 選項，會誤認為圖片池/threshold。
直接執行 Python 可用 --num_workers 1/2/4，必須為正整數。
控制 CPU 切塊、模型 DataLoader 讀圖與 Step 4.1 縫合/濾波 worker 上限，
不是 GPU 數、不是 infer_batch_size，也不是最後畫框存圖的平行張數。
Step 4.2 畫框存圖仍逐張。NUM_WORKERS=1 讓切塊/縫合走逐張分支，
不代表整個程序只能使用一條 CPU thread；DataLoader 仍可能有一個讀圖 worker。
worker 越多越可能增加 RAM、磁碟負載，請先小量資料用 1 跑通，再試 2/4。

兩份 3_infer_fab_no_gt_old.py 已增加並保存到 log：
  [DEBUG] 開始 Pass 1：Golden 縫合
  [DEBUG] Pass 1 完成，準備處理 N 張圖片；Golden 預先縫合數；Workers
RAW 模式/無 Golden 時 Pass 1 會略過。Pass 1 未完成則問題在其內或建立參考的階段；
完成後仍無第一張進度，需查看單張運算/worker 啟動與 RAM/I/O，不能因此斷定死鎖。
這次沒有改 ProcessPoolExecutor 啟動方式或增加背景假進度，也未改分數/門檻/bbox。

Tile .npy 在縫合時會刪除，不要直接對部分消耗的暫存續跑 Step 4。
正常重跑完整原 inference .sh 會新建結果目錄、清理新暫存並重新執行模型輸出 Tile；
PNG 切塊快取可沿用，與已刪除的推論 .npy 不同，不需為此刪除 Golden/訓練模型。

本次程式同步清單：
  tsmc_inside_code/3_infer_fab_no_gt_old.py
  tsmc_inside_code/run_inside_infer_eval_old.sh
  tsmc_inside_code/run_inside_infer_eval_old_w639_TMQB28.sh
  tsmc_inside_code/Batch_Use/1209/run_mix_all_train_infer_roc.sh
專案根目錄 3_infer_fab_no_gt_old.py、run_inside_infer_eval_old.sh 也同步上述功能；
根目錄 .sh 並修正既有 PY} heredoc/函式結尾語法，不是廠內版本新出現的問題。
廠內其他自訂模型 .sh 未在本機，請比照新增 NUM_WORKERS 與 --num_workers 傳入行。

2026-12-10 廠內彙整工具在 Foundad-main 之外
PROJECT_DIR 仍是 Foundad-main（等同本機 tsmc_inside_code），不要改成 Batch_Use/1209。
廠內 workspace好用小工具/ 可獨立放在 Annie 下，不必搬進模型專案。
修改程式：Batch_Use/run_inference_and_summary.sh，以及日期入口
Batch_Use/1209/run_w646_TMQB28_inference_and_summary.sh。
日期入口的 export SUMMARY_TOOL="${SUMMARY_TOOL:-}" 請改填實際完整絕對路徑，例如：
  export SUMMARY_TOOL="/實際位置/Annie/workspace好用小工具/For_FoundAD/summarize_inference_results.py"
上例不是已知的實際根路徑，請填廠內真實位置；不得只填 summarize_inference_results.py。
也可執行前設定環境變數 SUMMARY_TOOL；通用腳本會沿用、不再覆寫它。
若未設定，仍使用 PROJECT_DIR/workspace好用小工具/For_FoundAD/ 的 repo 內預設位置。
通用腳本顯示 PROJECT_DIR、SUMMARY_TOOL，並在 inference 前檢查檔案存在。
找不到時停止並提示，不會自動搜尋到另一份同名工具。
INFER_SCRIPT、RESULT_ROOT、SUMMARY_ROOT 的意義與存放位置不變。
彙整 Python 沒有修改；只調整如何找到它，原本本機結構也繼續支援。

2026-12-10 既有 mixed-222 模型：W639/W642/W646 正常池共同校準
日期入口：Batch_Use/1209/run_mixed_three_pool_calibration.py。
共用主程式：Batch_Use/calibrate_existing_model.py，重用 Batch_Use/run_mix_all_workflow.py
的 run_logged（只引用子程序執行函式，不執行 Mix-all 的 main，不跑 Golden/訓練）。
需一起保留上述三個檔案與原通用 inference .sh/Python/模型依賴。

在日期入口上方填：DATA_ROOT、CODE_DIR、CHECKPOINT、DINO_CKPT、三個 POOLS 路徑。
CODE_DIR 是廠內 Foundad-main 的完整路徑，不會自動猜測；CHECKPOINT 填既有
run_inside_infer_eval_old_mixed-222_639642646_TMQB28.sh 實際使用的同一個 .pth.tar。
第一個校準來源已確認是 W639，不是 W636。三池均必須人工確認為正常影像。
NUM_WORKERS 預設 1，確認可跑通後再提高。先啟用 FoundAD 環境，再執行：
  python /實際位置/Foundad-main/Batch_Use/1209/run_mixed_three_pool_calibration.py

流程：同一 checkpoint 分別推論三個正常池，明確 cwd=CODE_DIR，各池輸出分開。
本流程使用 run_inside_infer_eval_old.sh，並明確傳 checkpoint；不修改/直接呼叫模型專用 .sh。
若模型專用 .sh 的 core_ratio、邊緣濾波、raw_score_mode 等與通用版不同，
請先核對一致，僅 checkpoint 相同不保證分數設定相同。score_mode 從實際 JSON 讀取，
不硬寫 FILTERED_ROBUST；三池必須一致。
每池 auto threshold 只用於當次推論顯示/產圖，共同門檻由逐張 reference_scores 重算。
不平均三批的 median 或 std，不從四捨五入的 ranking Max_Score/summary 統計取值。
合併以每張影像計數，1000 張池會比 100 張池影響大；不是每批等權重。
std 為母體標準差 ddof=0，以 Python float64 計算，保留 JSON 中已保存的分數，
因此末幾位可能與逐批原程式 float32 計算不同，不代表模型分數改變。

結果在日期入口旁 results_mixed_calibration/run_<時間>/：
  pool_01/、pool_02/、pool_03/：各池原始 inference 結果與 inference.log、result_pointer.json。
  combined_thresholds.json：模型、checkpoint、各池樣本數/來源、median、std、
    median_plus_2sigma、median_plus_3sigma，以及全部合併 reference_scores。
  combined_thresholds.txt：方便人工抄數值的簡表。
  combined_reference_scores.csv：池名、該池參考分數序號、分數，供核對。
CSV 序號是 reference_scores 順序，不是排名名次，不能假裝逐列對上原圖名。
後續 inference 要手動填選定的完整 threshold 數值，腳本不改任何模型 .sh 設定。

驗證與限制：
指標檔須指向本次目錄、同 checkpoint、同圖片池，參考分數有限且樣本數一致。
ranking 不得只有 Golden，避免原統計程式 fallback Golden 來校準。
原參考選擇會優先排除 Golden 與 escape_ 檔名；無非 escape_ 非 Golden 時退回全部
非 Golden。本工具保留原規則，記錄被排除數；不能因此自動證明所選影像全正常。
同池路徑、父子重疊、已解析後同一檔案路徑會拒絕；不對改名複製影像做內容雜湊。
中途失敗不輸出 combined_thresholds.json，不掃歷史結果；先前成功的各池輸出保留。
已用既有模型替身驗證不同池張數合併（不是平均三組 median）、cwd、完整精度門檻，
並測試錯 checkpoint、錯樣本數、不一致模式與僅 Golden 的拒絕行為。
未在廠內真實 mixed-222 權重與三批原圖上驗證。

2026-12-10 今日入口放 Batch_Use/1210/，詳見該目錄 README.txt。
新增 collect_mixed_all_results.py：讀精確 Mixed-all run 的完成結果，列每包排名/圖片/log，
dataset1 六包齊即可獨立產生 ROC；不更動目前正在跑的訓練/inference。
新增 run_mixed222_ten_pools.py：讀已完成共同校準 JSON 的 checkpoint 與 median+2σ/3σ，
各對 dataset1 六包、dataset2 三包、chipping 一包 inference，共 20 包次。
逐包保存狀態與實際位置，失敗後繼續；相同設定重跑只跳過驗證成功的包，
不從殘缺 Tile 暫存續接。模型/資料/threshold 設定改變需新 WORK_DIR。
共用新增 Batch_Use/completed_pool_evaluation.py、collect_mix_all_completed.py、
run_calibrated_inference_batch.py；需一起保留 run_mix_all_workflow.py 的 run_logged。
Mixed-222 6-shot 以校準 JSON 的實際 checkpoint 為準，不從模型標籤猜權重。
詳細結果索引 RESULTS.txt、pool_status.csv；ROC/指標索引 evaluation/EVALUATION_RESULTS.txt。
不重新做 Golden/訓練/校準；不用在結果最後才靠人工掃目錄找排名表。
