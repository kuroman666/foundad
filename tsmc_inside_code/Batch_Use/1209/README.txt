1209：W646 / TMQB28 十圖片池 inference + 結果彙整

1. 編輯同目錄 run_w646_TMQB28_inference_and_summary.sh：
   DATA_ROOT="/workspace"
   十個圖片參數使用 "${DATA_ROOT}/dataset/DA_Wafer_use/實際批次/實際層別/實際種類"。
   把每行「請填入...」換成該包在 DA_Wafer_use 下的實際相對路徑。
   若圖片不在這個結構，也可直接把整行換成完整路徑。

2. INFER_SCRIPT 是模型腳本的絕對路徑：
   INFER_SCRIPT=""
   請將空字串填成廠內實際完整路徑，例如：
   INFER_SCRIPT="/workspace/你的程式資料夾/run_inside_infer_eval_old_w646_TMQB28.sh"
   此路徑由你指定；未填或不是絕對路徑時會提示並停止。
   請確認模型腳本存在，且 checkpoint、backbone、threshold 正確。

3. 彙整工具仍實際使用原本這支 Python，沒有被取代或停用：
   tsmc_inside_code/workspace好用小工具/For_FoundAD/summarize_inference_results.py
   通用 .sh 最後會 python 該工具，傳入本次全部排名 CSV。

4. 啟用廠內 Python 環境後執行：
   bash /程式根目錄/Batch_Use/1209/run_w646_TMQB28_inference_and_summary.sh

5. 共同彙整結果及 log 存在日期 batch 的同一層：
   Batch_Use/1209/results_W646_TMQB28_<執行時間>_<PID>/
     inference_summary.csv  每包統計與 TOTAL
     inference.log          推論過程
     summary.log            原 Python 彙整工具的輸出
     report_files.list      本次報告清單
     started.marker         本次開始時間校驗
   每次建立新資料夾，不覆蓋上次；不取決於終端原先所在位置。
   此日期入口的 export SUMMARY_ROOT="${BATCH_DIR}" 控制這個位置。

原始 inference 排名表、threshold、圖片仍放在模型自己的 wafer_escape_results 目錄，
只有本次共同彙整和 log 存回 1209，不搬移原始結果。
預設讀模型結果根目錄 wafer_escape_results/Inference_W646_TMQB28；
若模型 .sh 的 OUTPUT_ROOT 不同，執行前 export RESULT_ROOT="其實際完整路徑"。

目前 server 尚未有 W646 腳本，十個路徑仍是待填範例。
已用十圖片池隔離替身及既有真實 Python 彙整工具通過串接測試，未啟動真實模型。

dataset3 chipping bbox：run_dataset3_bbox_iou_example.sh。
先用更新後的 inference Python 產生 predicted_bboxes.json，再填本入口的設定。
比對工具位於 tsmc_inside_code/bbox_evaluation_tools/，請一起帶進廠。
先確認 GT 綠框／預測紅框的 overlays 對位，再看框級 IoU 與 precision/recall。
結果：本日期資料夾/results_bbox/dataset3/<MODEL>/run_<時間>/。
詳細 GT JSON 支援格式與座標定義見 bbox_evaluation_tools/README.txt。

本日期資料夾的其他工作（先啟用已安裝依賴的 Python 環境）：

A. run_four_models_two_datasets_roc.sh
填 TOOLS_DIR、DATA_ROOT、每模型 dataset1 六份 CSV 與 dataset2 的異常 CSV，
可在 --dataset2-csv 下自行加至三包或更多。FIXED_THRESHOLDS='[0.18, 0.25, 0.35]'。
只讀已有分數，四模型依序執行；失敗即停止。dataset1 的最佳 F1 自動傳給 dataset2。
輸出 results_roc/<模型>/run_<時間>/，含 threshold_transfer.json 與各組結果。

B. run_mix_all_train_infer_roc.sh
填 CODE_DIR、DATA_ROOT、backbone 路徑、模型/層別識別，三訓練池、dataset1 六池、dataset2 三池。
呼叫上一層 run_mix_all_workflow.py；所有 Python 評估工具仍須保留在 score_evaluation_tools/。
合併池用符號連結，來源不可搬移；從合併池選 Golden，再訓練最多 48 個圖塊。
以合併池非 Golden 分數校準 median/std（不是訓練 loss），固定 median+2σ/median+3σ
分別做兩組資料的 inference，共 18 包次，另有一次校準 inference。
輸出 results_mix_all/<模型>_<層別>/run_<時間>/：
  calibration_thresholds.json：完整精度 median/std/median+2σ/median+3σ。
  inference/：兩個固定切點全部原始 inference 結果，各包分開。
  evaluation/run_*/dataset1/run_*/roc_all_thresholds.png/svg：最佳 F1 與兩個 median 切點。
  evaluation/run_*/dataset1/run_*/fixed_thresholds.csv：固定切點 P/R 等數值。
  evaluation/run_*/dataset2/run_*/fixed/metrics.txt：沿用最佳 F1 的全異常檢出率/漏檢數。
  dataset2_sigma_evaluation/run_*/fixed_thresholds.csv：dataset2 的兩個 median 切點。
訓練 checkpoint 仍在 tsmc_inside_code/logs/，Golden 在 datasets/，需一起保留。
MODEL_ID/LAYER_ID 已有資料時會停止，避免誤沿用舊 Golden/模型。
詳見 score_evaluation_tools/README.txt 第十三節。

C. run_dataset3_bbox_iou_example.sh
填 CODE_DIR、PREDICTIONS、IMAGE_ROOT、GT_PATH；用更新後的 inference 先產生座標 JSON。
IOU_THRESHOLD 是框配對門檻，不是 anomaly score threshold。
原圖與 JSON 預設同名；欄位/尺寸錯誤會列 alignment_errors.csv，不把缺 GT 當正常。
先檢查疊圖；廠內真實 JSON 仍需實際確認階層。

這些入口與相關資料夾的檔案對照見 tsmc_inside_code/廠內檔案清單.txt。
