FoundAD 多份推論結果統計

summarize_inference_results.py 僅用 Python 標準函式庫，不需 GPU。
範例：
  python summarize_inference_results.py /結果A/escape_ranking_report.csv /結果B/escape_ranking_report.csv --output /輸出/inference_summary.csv
也可傳入含 ranking CSV 的時間目錄；若給上層資料夾則選其最新時間子目錄。
要精確收本次結果時，建議用 Batch_Use/run_inference_and_summary.sh，
它讀本次 summary 索引並直接傳入 CSV，避免讀到歷史結果。

輸出各包 Golden/Normal/Anomaly 數、模型判定比例、threshold 及 TOTAL 列。
這些是模型 Status 統計，不是人工真實標籤，不是 precision/recall 或 AUROC。
預設輸出位置由 --output 決定，沒填時在 terminal 工作目錄的 inference_summary.csv。
報告 threshold 可能是四位小數；校準與傳遞需用 threshold_stats.json 完整精度。
只讀原報告，不重新推論、不改 threshold。部分輸入出錯時可能保留部分彙整並回傳非零。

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
