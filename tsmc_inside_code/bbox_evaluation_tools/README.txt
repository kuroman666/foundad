dataset3 chipping：原圖 GT 與模型 bbox 對位及 IoU

1. 推論座標保存
更新後的 3_infer_fab_no_gt_old.py（tsmc_inside_code 與專案根目錄兩份）
會在 escape_ranking_report.csv 同一目錄新增 predicted_bboxes.json。
包含每張原圖 filename/source_path/width/height/status/image_score，以及 boxes：
  {"xyxy":[xmin,ymin,xmax,ymax],"score":框區域分數}
無框圖片也保留 boxes=[]，不能只評估輸出的異常紅框圖，否則會漏算 FN。
座標是最終濾波、合併、padding 後實際畫出的紅框，已由縮小熱圖映回原圖，
原點左上角、X 向右、Y 向下。不是 1024 畫布座標或三合一對照圖座標。
既有 ranking CSV 只有框數，未保存座標；只有舊圖時不能可靠還原，需重新 inference。
原 .sh 不需修改；原偵測門檻、濾波與畫框流程保持不變。

2. 工具與入口
evaluate_bbox_iou.py：比對工具，需 Pillow（既有 FoundAD 環境已有）。
入口範例：Batch_Use/1210/run_dataset3_bbox_iou_example.sh。
填 CODE_DIR、DATA_ROOT、MODEL、PREDICTIONS、IMAGE_ROOT、GT_PATH。
模型 score threshold 取決於該份 inference 結果，會記入 metrics.json。
IOU_THRESHOLD 是判斷框是否配對成功的門檻，與模型 score threshold 不同。

3. JSON 與檔名
預設 image001.jpg 與 image001.json 放同一資料夾，子目錄保留對應。
以匯出的原圖 filename 對應，不使用 Rank... 輸出檔名。
--image-root 指定後以該根目錄 + filename 尋找原圖，JSON 換成同名 .json。
省略 --image-root 則用匯出 source_path。不同命名規則需先修改對照方式。
預設 --gt-path adc.object.coord，支援：
  {"adc":{"object":[{"coord":[[2484,805,2521,840]]}]}}
  {"adc object coord":[[2484,805,2521,840]]}
鍵名忽略大小寫、空白與底線，階層由 . 分隔；中間陣列會展開。
coord 可為單框 [x1,y1,x2,y2]、多框 [[...],[...]]，或索引鍵字典：
  {"0":2484,"1":805,"2":2521,"3":840}
空 coord=[] 是已明確標註無框；缺 JSON/缺鍵/錯格式不當作正常，會列錯並停止。
目前沒有真實廠內 JSON，以上屬支援的格式，尚未證實等同廠內實際階層。
不會解析整段 "0 2484 1 805 ..." 字串，以免誤解索引與座標。

4. 對位規則
預設 GT 必須是原圖像素 xyxy，直接與預測比較；不自動猜縮放與旋轉。
GT 若為 0~1，明確加 --gt-space normalized。
GT 若標於不同尺寸，明確加 --gt-width 5000 --gt-height 5000 等實際值。
上述尺寸轉換不能修正裁切偏移、左右翻轉或旋轉；這些需先釐清再調整。
若原圖有 EXIF 旋轉，工具停止，避免與模型讀圖方向不同。
預設 IoU 連續面積：(xmax-xmin)*(ymax-ymin)，座標上限可到 W/H。
若確認 GT 與模型均採含末端像素的角點定義，可加 --inclusive，面積使用 +1，
此時座標上限 W-1/H-1。模型匯出保持實際畫圖端點，不偷偷修改座標。
超界、反序、非有限或零面積框（連續模式）會報錯，不擅自裁切或交換角點。

5. 輸出
Batch_Use/1210/results_bbox/dataset3/<MODEL>/run_<時間>/
  overlays/：GT 綠框，預測紅框，與原圖等比例縮小顯示；不改計算座標。
  per_image.csv：圖名、尺寸、GT JSON、GT/預測框數、TP/FP/FN、疊圖對照。
  pairwise_iou.csv：每個預測框與每個 GT 框 IoU、是否配對；索引從 0 起。
  gt_best_iou.csv：各 GT 最佳 IoU，完全漏檢為 0。
  metrics.txt/json：框級 precision、recall、TP/FP/FN、IoU 統計及座標設定。
  alignment_errors.csv：檔名/座標驗證失敗清單；有錯時不產生整體指標。
先檢查 overlays 確認對位。疊圖產生不代表已由人確認座標正確。
配對使用最大配對數的一對一匹配，優先走較高 IoU 邊；不保證總 IoU 最大。
同 GT 多個預測框僅一個計 TP，其餘為 FP；未匹配 GT 為 FN。
matched_mean_iou 只平均配對成功框，不能單看它忽略漏檢。
gt_mean_best_iou 包含漏檢為 0，但不做一對一限制，需搭配 recall 一起看。
這不是 mAP、pixel IoU，也不直接使用瑕疵遮罩；不混淆框級與圖片級評估。
全異常資料仍能比較 bbox IoU/recall；框級 precision 能反映多餘預測框，
前提是所有目標 GT 完整標注，否則未標瑕疵會被誤算 FP。
