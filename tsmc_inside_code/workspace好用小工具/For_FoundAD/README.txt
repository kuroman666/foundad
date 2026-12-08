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
