Anomaly Score 評估：多圖片池產生 labels.csv、AUROC 與切點 precision/recall

程式位置：/home/annie/foundad-fresh/tsmc_inside_code/score_evaluation_tools
請先啟用環境，並 cd 到此資料夾；或使用完整路徑執行各 .py。

一、目前工具
  generate_labels.py：掃描多個已確認正常／異常圖片池，產生 labels.csv。
  evaluate_best_threshold.py：排名 CSV + labels.csv，計算 AUROC、最佳切點及 precision/recall。
  evaluate_fixed_threshold.py：排名 CSV + labels.csv + 指定 threshold，評估固定切點。
  score_evaluation_common.py：以上工具共用的模組，請一起帶進廠並放同一資料夾。
標籤生成與數值計算僅用 Python 標準函式庫。ROC 繪圖另需 matplotlib；
本機 foundad-offline 環境已安裝，可離線使用，不需要 GPU 或模型。
若沒有 matplotlib，可在評估指令加 --no-plot，僅輸出數值與對照表。

二、正常與異常有多包，先生成 labels.csv（推薦）
你指定的 normal-dirs 內所有圖片視為真實正常 0，anomaly-dirs 視為真實異常 1。
這表示分類由你事先確認；不是由分數、Status 或資料夾文字自動猜測。
會遞迴掃描圖片，支援 jpg/jpeg/png/bmp/tif/tiff/webp，不分副檔名大小寫。
只產生標籤／對照紀錄，不搬動、合併或修改原始圖片，也不修改排名 CSV。

範例：兩包正常、兩包異常，可自由增加路徑：
  python generate_labels.py \
    --normal-dirs "/正常資料包A" "/正常資料包B" \
    --anomaly-dirs "/異常資料包A" "/異常資料包B" \
    --ranking-csv "/結果/escape_ranking_report.csv" \
    --output "/結果/labels.csv"

--ranking-csv 建議提供：逐列對照原圖，labels.csv 的 filename 保留排名表的原文，
讓後面兩支程式能直接對上。來源圖片多於排名列時，只輸出排名中有評估的部分。
labels.csv 欄位：
  filename：與排名表一致的名稱（即使含 Rank 前綴，也保留該文字）。
  label：0 正常／1 異常。
  source_path：實際原圖完整路徑，供人工核對。
  pool_path / relative_path：來源包與包內路徑。
  match_method：exact、basename、rank_prefix 等匹配方式。
另輸出 labels.generation.json，記錄來源包、樣本數及匹配設定。

三、其中一類可以是 0 包
全異常（不填 --normal-dirs 即正常 0 包）：
  python generate_labels.py \
    --anomaly-dirs "/異常包A" "/異常包B" \
    --ranking-csv "/結果/escape_ranking_report.csv" --output "/結果/labels.csv"

全正常（不填 --anomaly-dirs 即異常 0 包）：
  python generate_labels.py \
    --normal-dirs "/正常包A" "/正常包B" \
    --ranking-csv "/結果/escape_ranking_report.csv" --output "/結果/labels.csv"

也可明確寫空選項，例如 --normal-dirs --anomaly-dirs "/異常包A"。
兩類同時 0 包或總共沒有圖片會報錯；不存在的資料夾也會報錯。
重複列出同一包或重疊父子資料夾時，同一實體路徑不重複加入；
同一來源若被同時指定為正常與異常會報錯。

四、Rank 字眼與檔名如何對照
正式 inference 排名表有兩個不同欄位：
  Original_Filename：原圖名，正常情況下沒有加 Rank 前綴，預設用此欄匹配。
  Saved_Anomaly_Filename：加上 Rank...Score...Box... 的輸出圖名，不是預設匹配欄。

新預設 --match auto 的順序：
  1. 優先完整原名匹配。
  2. 找不到時，以唯一 basename 匹配（支援標籤有完整路徑而排名只有檔名）。
  3. 仍找不到時，嘗試已知 Rank001_Score0.1234_Box02_ 或 Rank001_ 前綴，
     以及原 inference 將 / 換成 __ 的輸出路徑；必須唯一才能採用。
不會對所有檔名亂刪 Rank，也不會用模糊相似度猜測。
原圖若本來就叫 Rank100_natural.png，能原名精確匹配時就保留，不先刪字。

若你自己的 CSV 檔名欄不是 Original_Filename，生成及評估時都加：
  --filename-column 你自己的欄位名
例如只有 Saved_Anomaly_Filename 欄，可指定該欄；但此欄對未輸出的正常圖
常沒有有效檔名，因此正式完整評估仍應使用 Original_Filename，不能只評估輸出的異常圖。

不同包若有相同檔名，需由完整路徑／包名相對路徑來區分。
無法唯一匹配時，生成工具不會寫入／覆蓋 labels.csv，另輸出 labels.match_errors.csv，
列出無法匹配的檔名與候選來源。不要為了略過錯誤而把缺標籤圖片當成正常。
如果合併圖片時用了自訂改名，而且原名無法從新名恢復，必須提供／保留原新檔名對照；
單靠分數排名或任意猜前綴無法保證對應正確。

可選 --match exact 僅匹配完整文字；--match basename 僅匹配末端檔名，重名會報錯。
不指定 --ranking-csv 也可生成 labels：filename 會寫來源完整路徑，
後續評估 auto 模式仍可唯一對上原名／Rank 名；但優先推薦直接對照排名生成。

五、再執行兩種評估
最佳 F1 切點與 AUROC：
  python evaluate_best_threshold.py "/結果/escape_ranking_report.csv" --labels-csv "/結果/labels.csv"

改用 Youden J（TPR-FPR 最大）：
  python evaluate_best_threshold.py "/結果/escape_ranking_report.csv" --labels-csv "/結果/labels.csv" --criterion youden

固定 threshold=0.18：
  python evaluate_fixed_threshold.py "/結果/escape_ranking_report.csv" --labels-csv "/結果/labels.csv" --threshold 0.18

同分最高最佳值時選較高 threshold；同分圖片不任意拆開。
分數越高越異常，score >= threshold 判異常；異常是正類 1。
預設分數欄是 Max_Score，可用 --score-column Raw_Max_Score 等改成其他欄。

全正常／全異常資料：
  labels 生成與兩個評估入口都接受。
  最佳切點程式：AUROC、最佳 threshold 回傳 N/A（JSON 為 null），仍輸出樣本與匹配對照。
  固定切點程式：輸出可定義的 precision/recall 與 TP/FP/FN/TN，AUROC 為 N/A。
  沒有預測異常時 precision 為 N/A；沒有真實異常時 recall 為 N/A。
  單一類別無法衡量正常和異常的分離能力，不會造出 AUROC 或可靠最佳切點。

六、也保留原先的手動標籤輸入方式
可手動建立最簡單的 labels.csv：
  filename,label
  normal_001.jpg,0
  defect_001.jpg,1

或排名 CSV 自己有 anomaly 欄時，直接省略 --labels-csv。
可用 --label-column y_true 改用其他排名表標籤欄。
外部 labels 的欄名不同，可用 --labels-key-column image_path --labels-value-column anomaly。
Status、Num_BBoxes、輸出圖名都是模型結果，不能當作真實標籤。
預設排除 Status 以 GOLDEN 開頭的訓練參考圖；明確要包含時加 --include-golden，
生成工具和評估工具應採相同設定。Status 只用來篩選 Golden，不會拿來決定真實類別。

七、評估輸出
未指定 --output-dir 時，在排名 CSV 旁的 score_evaluation/ 建立含時間戳的結果目錄。
--output-dir 可指定位置；明確使用同一目錄重跑會更新同名報告。
  metrics.txt / metrics.json：指標、切點、輸入和真實標籤來源。
  filename_matches.csv：每張排名圖名對上哪個標籤名／來源路徑，以及匹配方法。
  predictions.csv：有切點時才有，逐圖真實標籤、分數、預測及是否正確。
  threshold_sweep.csv：有兩類真實標籤時，兩支評估程式都會輸出各候選切點與 FPR/Recall。
  roc_curve.png：ROC 曲線圖，200 dpi，可直接開啟。
  roc_curve.svg：同一張圖的向量版本，方便縮放或放入報告。

請先看 filename_matches.csv，確認檔名對照合理，再判讀指標。
固定切點 AUROC 不會隨 threshold 變化，precision/recall 才會。
precision=TP/(TP+FP)，recall=TP/(TP+FN)。

八、實測與限制
已驗證多正常／異常包、任一類 0 包、完整 Rank/Score/Box 前綴、僅 Rank 前綴、
合法原始 Rank 檔名、含空白中文路徑、重名衝突、錯誤改名、來源類別衝突。
125 組同分／負分資料與 sklearn AUROC、最佳 F1、Youden、固定切點混淆矩陣交叉比對通過。
以真實 Mura 模擬資料的兩正常包／五異常包對齊既有 8 列排名，結果仍為：
  AUROC=0.8；最佳 F1 threshold=0.351064、precision=1、recall=0.8。
  固定 threshold=0.18、precision=0.571429、recall=0.8。
報告位置：simulation/validation/score_evaluation_pools/。

這是圖片級分數切點評估，不是像素 AUROC，也不是最終紅框／形態學過濾的品質。
最佳 threshold 由這份資料的真實標籤挑出，不是獨立測試準確率；
應在校準集選點後固定，再用另一批資料評估。
排名 CSV 可能只保存 6 位小數，切點依 CSV 精度計算，不能恢復原始未四捨五入分數。

九、ROC 圖與資料夾整理
評估相關四支 .py 與本 README 已集中到 score_evaluation_tools/，
主模型程式根目錄不再保留它們的副本。
推薦用法：
  source /home/annie/foundad-offline/activate.sh
  cd /home/annie/foundad-fresh/tsmc_inside_code/score_evaluation_tools
  python generate_labels.py --normal-dirs "/正常包A" --anomaly-dirs "/異常包A" --ranking-csv "/結果/排名.csv" --output "/結果/labels.csv"
  python evaluate_best_threshold.py "/結果/排名.csv" --labels-csv "/結果/labels.csv"
  python evaluate_fixed_threshold.py "/結果/排名.csv" --labels-csv "/結果/labels.csv" --threshold 0.18

兩支評估程式有正常／異常兩類時預設都會畫 ROC 圖：
  X 軸：False Positive Rate（誤報率，1-specificity）。
  Y 軸：True Positive Rate（recall）。
  圖例顯示 AUROC，並標出本次最佳或固定 threshold 對應的點及 precision/recall。
  虛線是隨機排序參考線；圖上亦標記樣本與正常／異常數量。
最佳與固定 threshold 的 AUROC 相同是正常現象，切點只改變曲線上標示的位置。
圖與 metrics.txt/json、predictions.csv、filename_matches.csv 存在同一個輸出目錄。
只有單一類別時 AUROC 為 N/A，不畫 ROC，不會造出不存在的曲線。
--no-plot 時不畫圖；重用同一 --output-dir 時會清除不適用的舊 ROC 圖，避免看錯批次。
輸出預設仍在輸入排名 CSV 旁的 score_evaluation/<名稱與時間戳>/，
不會把模型權重、原圖或既有 inference 報告移入工具資料夾。

十、直接帶進廠：同模型六包排名 CSV 一次評估
新增 run_dataset1_roc_example.sh 與 evaluate_model_pools.py。
請把本資料夾所有 .py 一起帶進廠，先啟用有 matplotlib 的 Python 環境。
編輯 run_dataset1_roc_example.sh：
  MODEL：本次模型名稱。
  NORMAL_CSV_1～3：此模型三包已確認全正常圖片的排名 CSV 絕對路徑。
  ANOMALY_CSV_1～3：此模型三包已確認全異常圖片的排名 CSV 絕對路徑。
  FIXED_THRESHOLD：你要評估的數值。
執行：bash run_dataset1_roc_example.sh
每次評估一個模型，可複製腳本給 W639、W642、W646、Mixed-222、Mixed-all。
使用完整 escape_ranking_report.csv，不是只有異常輸出圖的清單，不是 summary.csv。
不需搬動原圖；來源包必須已人工確認類別，不能用預測 Status 當真實標籤。
預設排除 GOLDEN；其他 Status 不影響真實標籤。不同包同名圖片加來源編號區分。
同一圖片若在不同包重複出現，應由使用者先去重；包編號只能解決名字碰撞。
輸出：本工具資料夾/results/dataset1/<MODEL>/run_<時間>/
  merged_scores_labels.csv：合併分數、0/1 標籤及來源 CSV／原圖名。
  best/：最佳 F1 threshold、precision、recall、AUROC、ROC PNG/SVG。
  fixed/：指定 threshold 的 precision、recall、AUROC、ROC PNG/SVG。
兩個目錄另有 metrics.txt/json、predictions.csv 等對照報告。
最佳預設 F1 最大，可將腳本 --criterion f1 改為 --criterion youden。
這個入口不執行模型推論；尚未推論的模型須先取得六份排名 CSV。
五個模型分別評估，不混合模型分數；此入口尚未繪製五模型疊圖。
Python 入口 --normal-csv/--anomaly-csv 接受任意包數，包含單類 0 包；
只有單一類別時 AUROC/ROC/最佳切點不可定義，固定切點仍輸出可定義指標。
同一份資料選最佳點並回報的指標屬於該資料上的結果，應另用獨立資料驗證。
已以六包替身 CSV 驗證：同名圖片、排除 Golden、AUROC=1、兩套 ROC PNG/SVG 輸出。

十一、dataset2 全異常資料
使用 run_dataset2_all_anomaly_example.sh，填 DATA_ROOT、MODEL、FIXED_THRESHOLD，
以及 ANOMALY_CSVS 陣列：每行一份此模型的異常包排名 CSV，行數可增減。
執行：bash run_dataset2_all_anomaly_example.sh
結果：本工具資料夾/results/dataset2/<MODEL>/run_<時間>/fixed/。
看 metrics.txt/json 的 recall、TP、FN，以及 predictions.csv 的逐圖判定。
recall=TP/(TP+FN) 是異常檢出率，1-recall 是漏檢率。
全異常資料沒有正常樣本，無法計算 ROC/AUROC、FPR 或有辨別能力的最佳切點。
若有預測異常，precision 為 1，僅因為資料全異常，不能用來證明正常誤報少；
若沒有預測異常，precision 無定義。沒有真實異常的反例不在此資料中。
共用入口仍建立 best/，其中最佳切點與 AUROC 是 N/A，且不產生 ROC 圖。
建議將 dataset1 校準得到的切點固定後帶入 dataset2；若 dataset1 是最終測試集，
應另外準備校準資料選點，避免把同資料選點結果當獨立測試表現。
五個模型各自設定自己的切點，比較 dataset2 的 recall、TP、FN。

十二、多固定切點 ROC，以及 dataset1 → dataset2 自動串接（最新用法）
run_dataset1_roc_example.sh 改用引號包住的 JSON 數值陣列：
  FIXED_THRESHOLDS='[0.18, 0.25, 0.35]'
上列數值只是格式示範，請填實際想評估的切點。
每個切點分別產生 fixed_01/、fixed_02/、fixed_03/ 報告；只有一個切點時仍叫 fixed/。
總目錄另有 fixed_thresholds.csv，列所有固定切點與 precision/recall 等指標。
roc_all_thresholds.png/svg：同一張 ROC 上標出最佳切點及所有固定切點，
圖例列 threshold、precision、recall；同座標點可能重疊，圖例仍各自保留。
最佳標準預設 F1，可改 --criterion youden；不是以人工固定切點中挑最佳。

串接使用：
  通用範例：Batch_Use/run_two_datasets_roc_example.sh
  1209 四模型：Batch_Use/1209/run_four_models_two_datasets_roc.sh
請填 TOOLS_DIR（廠內 score_evaluation_tools 完整路徑）、DATA_ROOT、
FIXED_THRESHOLDS，以及各模型 dataset1 正常/異常六份排名與 dataset2 異常排名。
dataset2 可在 --dataset2-csv 下增加或減少路徑，每行一份 CSV。
執行 bash 對應腳本即可，不需先手動執行兩份單資料集 .sh。
共用 evaluate_two_datasets.py 依序呼叫兩次同一評估工具，
從本次 dataset1/best/metrics.json 精確讀取 threshold，再傳入 dataset2，
不會搜尋舊結果，也不會因換模型沿用到上一模型的值。
此入口僅評估已存在的分數 CSV，不啟動 inference、不更動模型腳本。

串接輸出：batch 腳本所在資料夾/results_roc/<模型>/run_<時間>/
  dataset1/run_<時間>/roc_all_thresholds.png/svg：多切點 ROC。
  dataset1/run_<時間>/best/metrics.txt：最佳切點與指標。
  dataset1/run_<時間>/fixed_XX/metrics.txt：各固定切點指標。
  dataset2/run_<時間>/fixed/metrics.txt：沿用最佳切點後的 recall/TP/FN。
  threshold_transfer.json：模型名、最佳準則、完整切點值、兩組指標及實際結果路徑。
  dataset1_result.txt / dataset2_result.txt：本次實際輸出位置。
dataset2 全異常不畫 ROC。串接任一步失敗即停止，不會用舊切點往下跑。
四模型預設依 W639、W642、W646、mixed-222 順序執行，失敗即停止。
若各模型要用不同人工固定切點，可個別修改該模型 --threshold 後的數字。
注意五/四模型比較應使用相同圖片；使用者仍需避免同圖跨包重複或訓練/測試洩漏。
已以替身分數驗證三個固定切點同圖、最佳切點精確傳遞及 dataset2 全異常指標。

固定切點使用 FIXED_THRESHOLDS='[0.18, 0.25, 0.35]'；外層引號必須保留。
空陣列 [] 為待填設定，執行時會報錯；僅一個切點可寫 '[0.18]'。

十三、Mix-all 從訓練到兩組測試與 ROC
入口：Batch_Use/1209/run_mix_all_train_infer_roc.sh。
填 CODE_DIR、DATA_ROOT、backbone、MODEL_ID、LAYER_ID、三個訓練來源，
以及 dataset1 三正常三異常圖片池與 dataset2 三異常圖片池；這裡填原圖資料夾。
執行：bash /實際路徑/Batch_Use/1209/run_mix_all_train_infer_roc.sh
搭配本工具資料夾全部 Python，環境需有原模型依賴與 matplotlib。

流程與統計定義：
1. 三批原圖建立唯一檔名的符號連結合併池，combined_sources.json 記錄原圖對應。
   不改動原圖；來源必須保持存在，不可刪除該合併池（Golden 紀錄會用到）。
2. 執行原 run_1_auto_golden.sh，從整體池挑 4 Golden、最多 48 純化圖塊。
3. 執行原 run_2_train_fab_no_gt.sh，訓練這些 Golden 圖塊；非全部三批圖片訓練。
   正式設定清除 TRAIN_EPOCHS，batch=8，CKPT_STEP 預設 2000；實際 step 從 metadata 讀。
4. 對合併池做校準 inference，讀 threshold_stats.json 的非 Golden median/std，
   std 為母體標準差 ddof=0，儲存完整精度 median+2σ/median+3σ，非從 summary 四位小數讀值。
   訓練本身不輸出這組影像分數統計；校準 inference 是必要步驟。
   校準池若混入異常，可能抬高 threshold，不代表已驗證的正常分數分布。
5. dataset1 六包與 dataset2 三包，分別以固定 median+2σ、median+3σ 各做一次 inference，共 18 包次。
   各包獨立輸出目錄，避免同名或 summary 被覆蓋。這個做法會比只跑一次分數較耗時。
6. 比較兩次分數一致後，用 dataset1 畫 ROC，標出最佳 F1、median+2σ、median+3σ 及 P/R。
   若兩次分數不一致會停止，保留結果供核對，不會混成一條 ROC。
7. dataset2 同時有 median+2σ/median+3σ 指標，以及自動沿用 dataset1 最佳 F1 的另一份指標。
   dataset2 全異常，不輸出 ROC/AUROC。

輸出：Batch_Use/1209/results_mix_all/<MODEL_ID>_<LAYER_ID>/run_<時間>/
  combined_training_pool/、combined_sources.json：合併池與來源對照。
  1_golden.log、2_training.log：原步驟紀錄。
  calibration/：校準 inference；calibration_thresholds.json：median/std/median+2σ/median+3σ。
  inference/median_plus_2sigma/、inference/median_plus_3sigma/：兩組資料全部 inference 原始結果。
  inference_reports.json：所有排名 CSV 的本次實際位置。
  evaluation/run_*/dataset1/run_*/roc_all_thresholds.png/svg：dataset1 ROC 與三個切點。
  evaluation/run_*/dataset1/run_*/fixed_thresholds.csv：median+2σ/median+3σ 的 P/R 等指標。
  evaluation/run_*/dataset2/run_*/fixed/metrics.txt：沿用最佳 F1 的 dataset2 表現。
  evaluation/run_*/threshold_transfer.json：最佳切點傳遞紀錄。
  dataset2_sigma_evaluation/run_*/fixed_thresholds.csv：dataset2 的 median+2σ/median+3σ 指標。
Golden 與訓練模型仍依原三支 .sh 放 datasets/、logs/、wafer_escape_results/ 下。
同 MODEL_ID/LAYER_ID 若已有模型資料目錄會停止，請新建識別，避免誤用舊 Golden/權重。
不自動刪除或覆蓋既有模型，不修改原三支 .sh。
檢查來源路徑／實體檔重複；不對大圖做內容雜湊，改名複製的相同圖片仍須人工排除。
同資料選點所得 P/R 屬 dataset1 內結果；dataset2 全異常只驗證異常檢出能力。

Mix-all 流程主程式已移至 Batch_Use/run_mix_all_workflow.py；
1209/run_mix_all_train_infer_roc.sh 呼叫該檔，評估工具仍由 CODE_DIR/score_evaluation_tools/ 讀取。
進廠請一起保留 Batch_Use 與 score_evaluation_tools 兩個資料夾。

Mix-all ROC 圖例及 fixed_thresholds.csv 的 threshold_name 明確標記 median+2sigma、median+3sigma。
這兩個值均固定取自同一次合併池校準統計，不在每個測試池重新計算。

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
