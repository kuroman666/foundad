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
   由 SUMMARY_TOOL 指定；repo 內預設為 tsmc_inside_code/workspace好用小工具/For_FoundAD/summarize_inference_results.py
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

dataset3 chipping bbox 入口已移至 ../1210/run_dataset3_bbox_iou_example.sh。
先用更新後的 inference Python 產生 predicted_bboxes.json，再填本入口的設定。
比對工具位於 tsmc_inside_code/bbox_evaluation_tools/，請一起帶進廠。
先確認 GT 綠框／預測紅框的 overlays 對位，再看框級 IoU 與 precision/recall。
結果：../1210/results_bbox/dataset3/<MODEL>/run_<時間>/。
詳細 GT JSON 支援格式與座標定義見 bbox_evaluation_tools/README.txt。

本日期資料夾的其他工作（先啟用已安裝依賴的 Python 環境）：

A. run_four_models_two_datasets_roc.sh
填 TOOLS_DIR、DATA_ROOT、每模型 dataset1 六份 CSV 與 dataset2 的異常 CSV，
dataset2 已列三包；每模型使用各自 FIXED_THRESHOLDS_W639/W642/W646/MIXED_222，值填 JSON 陣列字串。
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

C. ../1210/run_dataset3_bbox_iou_example.sh（已移至 1210）
填 CODE_DIR、PREDICTIONS、IMAGE_ROOT、GT_PATH；用更新後的 inference 先產生座標 JSON。
IOU_THRESHOLD 是框配對門檻，不是 anomaly score threshold。
原圖與 JSON 預設同名；欄位/尺寸錯誤會列 alignment_errors.csv，不把缺 GT 當正常。
先檢查疊圖；廠內真實 JSON 仍需實際確認階層。

這些入口與相關資料夾的檔案對照見 tsmc_inside_code/廠內檔案清單.txt。

2026-12-10 廠內外同步：Mix-all 工作目錄修正
修改程式：Batch_Use/1209/run_mix_all_train_infer_roc.sh、Batch_Use/run_mix_all_workflow.py。
入口在執行 Python 前 cd "$CODE_DIR"，並顯示工作目錄與 Golden Python 路徑。
共用 run_logged 的每次呼叫都明確傳 cwd=code，Popen 指定該 cwd；
因此 Golden、training、校準/測試 inference 與評估子程序均從 tsmc_inside_code 執行。
直接執行 Python 主程式同樣生效；不需要依賴舊版 .sh 自行 cd。
已核對 example_run_three_steps.sh、run_batch_three_steps.sh、run_inference_batch.sh、
Batch_Use/run_inference_and_summary.sh 與原三支模型 .sh，現行版本已有切目錄設定。
上述同類入口不重複修改；ROC/IoU 工具本身使用明確檔案路徑，不依賴模型工作目錄。
本次不修改 checkpoint、threshold、資料路徑、訓練規則與結果存放位置。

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

2026-12-10 模型獨立切點與 dataset2 三包設定
修改：Batch_Use/1209/run_four_models_two_datasets_roc.sh。
四個模型分別使用 FIXED_THRESHOLDS_W639、FIXED_THRESHOLDS_W642、
FIXED_THRESHOLDS_W646、FIXED_THRESHOLDS_MIXED_222，不再共用同一組固定值。
各變數填 JSON 字串，例如 '[0.18, 0.25, 0.35]'；範例數字不是實際模型門檻。
Bash 變數不能使用連字號，因此 mixed-222 的變數名為 MIXED_222。
每模型 dataset1 三正常三異常 CSV 合併評估 ROC/AUROC、最佳 F1 與模型專屬固定值 P/R。
每模型 dataset2 明列三份異常 CSV，合併為該模型一份評估，不逐包各算最佳值。
dataset2 自動固定套用該模型 dataset1 的最佳 F1，不會把人工固定值全套至 dataset2。
Python 評估邏輯不變；全異常 dataset2 不計算 ROC/AUROC。
通用 Batch_Use/run_two_datasets_roc_example.sh 同步列三份 dataset2 CSV，
它是單模型範例，因此保留單一 FIXED_THRESHOLDS 供該模型使用。
score_evaluation_tools/run_dataset2_all_anomaly_example.sh 也列三份待填 CSV；
這支單獨評估入口仍需手填 FIXED_THRESHOLD，不會自動讀 dataset1。
Mix-all 入口原本已有三個 dataset2 圖片池，保留其額外 median+2σ/median+3σ 評估，
不受此處「既有 CSV 兩組串接只傳最佳 F1」的設定改動影響。
不同模型應評估同一組原圖，避免同圖重複與訓練/測試交疊；不會按圖片內容自動去重。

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
