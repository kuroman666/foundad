進廠批次腳本擺放規則

Batch_Use/
  run_inference_and_summary.sh              通用：一個模型、多個圖片池推論後彙整
  1209/
    run_w646_TMQB28_inference_and_summary.sh  1209 日期用設定
    README.txt

日期專用腳本放 MMDD/；通用工具放 Batch_Use 根目錄。
模型推論 .sh 仍放 tsmc_inside_code 根目錄，與現有 W639 腳本相同。
彙整小工具保留原位置：
  workspace好用小工具/For_FoundAD/summarize_inference_results.py
未搬移、修改該彙整工具。

通用用法（先啟用廠內可執行 inference 的 Python 環境）：
  bash /程式根目錄/Batch_Use/run_inference_and_summary.sh \
    run_inside_infer_eval_old_w646_TMQB28.sh \
    "/任意位置/圖片池1" "/其他位置/圖片池2"
支援一個或多個圖片池，沒有固定目錄格式；只 inference，不 Golden/training。
日期檔已列十個位置，僅需修改腳本名與十個完整路徑。
要用新的日期時，把日期專用 .sh 複製至新的 MMDD 子資料夾，日期標籤會自動跟隨資料夾名。

前置條件：
  模型腳本檔案必須存在；請先設定好其 checkpoint、backbone 和固定 threshold。
  腳本必須像現有 run_inside_infer_eval_old_w639_TMQB28.sh 一樣，
  在 OUTPUT_ROOT 下輸出 latest_inside_infer_old_summary.csv（含 Report_CSV 欄）。
  預設由模型腳本檔名推測 Inference_W646_TMQB28 結果目錄。
  若模型內 OUTPUT_ROOT 不同，執行前 export RESULT_ROOT="實際結果根目錄"。

流程與輸出：
  1. 先檢查模型腳本、小工具及全部圖片池路徑。
  2. bash 模型腳本，依序傳入所有圖片池。
  3. 讀取本次更新的 latest 清單，核對報告數與圖片池數一致。
  4. python 原彙整工具，傳入每份本次排名 CSV，輸出彙整表。
  僅收本次報告，不以資料夾排序掃入歷史結果；不重新計算或改寫 threshold。

日期入口 export SUMMARY_ROOT="${BATCH_DIR}"，因此 1209 的共同彙整放在：
  Batch_Use/1209/results_W646_TMQB28_<執行時間>_<PID>/
    inference_summary.csv  每包統計與 TOTAL 列
    inference.log          推論輸出
    summary.log            彙整輸出
    report_files.list      本次報告清單（NUL 分隔，供程式讀取）
    started.marker         本次開始時間校驗
直接呼叫通用工具且未指定 SUMMARY_ROOT 時，則存回模型結果目錄的 batch_summaries/。
RESULT_ROOT 是「原始模型結果在哪」，SUMMARY_ROOT 是「共同彙整要存哪」，兩者不同。
日期入口的 INFER_SCRIPT 為待填設定，請自行填入廠內模型 .sh 的絕對路徑；
通用工具亦相容只填模型檔名。DATA_ROOT 是 /workspace，不要重複加入 dataset/DA_Wafer_use。
既有 summarize_inference_results.py 沒有被取代，仍是最後實際執行的 Python 彙整程式。
原本的 inference 排名表、圖片、threshold 報告仍留在模型原有目錄。

有任何 inference 錯誤、缺結果或彙整失敗時回傳非零狀態，不會顯示全部完成。
這裡採「推論全部成功才彙整」，不同於 run_inference_batch.sh 的跨 Task 失敗後繼續。
本工具讀取各報告中的模型判定統計，不代表真實標註的 precision/recall，也不重新校準門檻。

驗證：已使用十包隔離推論替身、現有真實彙整工具測試完整流程及總計；
亦測試缺路徑、失敗、報告不足、重複／舊報告拒絕，不啟動真實模型。
實際 W646 模型與圖片路徑待補齊後才能在廠內執行。

Mix-all 完整流程：run_mix_all_workflow.py（共用主程式）。
使用入口：1209/run_mix_all_train_infer_roc.sh，填廠內路徑後執行。
主程式依序處理合併圖片池、Golden、訓練、校準、兩組 inference 與 ROC。
評估工具仍放在 CODE_DIR/score_evaluation_tools/，進廠需一起攜帶。

其他現行入口與依賴：
  run_two_datasets_roc_example.sh：單模型已有 CSV，dataset1 → 最佳切點 → dataset2。
  run_mix_all_workflow.py：合併三池、Golden、training、校準、兩組測試及 ROC 共用流程。
  1209/run_four_models_two_datasets_roc.sh：W639/W642/W646/mixed-222 既有 CSV 評估。
  1209/run_mix_all_train_infer_roc.sh：Mix-all 從訓練到結果的日期入口。
  1209/run_dataset3_bbox_iou_example.sh：dataset3 bbox 對位與 IoU。
ROC 入口 TOOLS_DIR 手填 score_evaluation_tools 的絕對路徑；Mix-all/bbox 的 CODE_DIR
手填 tsmc_inside_code 的絕對路徑。上述待填項目不會自動猜成廠內配置。
多固定切點用 FIXED_THRESHOLDS='[0.18, 0.25, 0.35]'，保留外層引號。
這些值只是格式示範；空陣列 [] 需要填寫，單個也寫成 '[0.18]'。
兩組評估的結果在腳本同目錄/results_roc/<模型>/run_<時間>/。
Mix-all 的結果在同目錄/results_mix_all/<模型>_<層別>/run_<時間>/。
bbox 的結果在同目錄/results_bbox/dataset3/<模型>/run_<時間>/。
完整進廠檔案、需攜帶的環境及近期異動見 ../廠內更新與攜帶說明.txt。
