#!/usr/bin/env python
"""校準完成後使用：Mixed-222 6-shot，兩固定門檻推論十包與 ROC。"""
from pathlib import Path
import sys

# ================= 進廠只改此區 =================
DATA_ROOT='/workspace'
CODE_DIR=''  # Foundad-main 的完整絕對路徑。
CALIBRATION_JSON=''  # 1209 三池共同校準產生的 combined_thresholds.json，須已完成。
BACKBONE=f'{DATA_ROOT}/model_weight/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
MODEL='Mixed-222_6shot'
NUM_WORKERS=1
EDGE_MODE='auto'
# 預設兩組固定門檻各做十包；只想先看 3σ，可只留 'median_plus_3sigma'。
THRESHOLD_KEYS=['median_plus_2sigma','median_plus_3sigma']
# 同設定重跑會跳過成功包；模型/門檻/資料改變時請改用新的 WORK_DIR。
WORK_DIR=Path(__file__).resolve().parent/'results_mixed222_6shot'
POOLS=[
    {'key':'d1_normal1','role':'dataset1_normal','path':f'{DATA_ROOT}/請填入/dataset1/正常包1'},
    {'key':'d1_normal2','role':'dataset1_normal','path':f'{DATA_ROOT}/請填入/dataset1/正常包2'},
    {'key':'d1_normal3','role':'dataset1_normal','path':f'{DATA_ROOT}/請填入/dataset1/正常包3'},
    {'key':'d1_anomaly1','role':'dataset1_anomaly','path':f'{DATA_ROOT}/請填入/dataset1/異常包1'},
    {'key':'d1_anomaly2','role':'dataset1_anomaly','path':f'{DATA_ROOT}/請填入/dataset1/異常包2'},
    {'key':'d1_anomaly3','role':'dataset1_anomaly','path':f'{DATA_ROOT}/請填入/dataset1/異常包3'},
    {'key':'d2_anomaly1','role':'dataset2_anomaly','path':f'{DATA_ROOT}/請填入/dataset2/異常包1'},
    {'key':'d2_anomaly2','role':'dataset2_anomaly','path':f'{DATA_ROOT}/請填入/dataset2/異常包2'},
    {'key':'d2_anomaly3','role':'dataset2_anomaly','path':f'{DATA_ROOT}/請填入/dataset2/異常包3'},
    {'key':'d3_chipping','role':'chipping','path':f'{DATA_ROOT}/請填入/dataset3/chipping'},
]
# =================================================


def main():
    if not CODE_DIR or not Path(CODE_DIR).is_absolute() or not CALIBRATION_JSON or not Path(CALIBRATION_JSON).is_absolute():
        sys.exit('請先填 CODE_DIR、CALIBRATION_JSON、十包圖片路徑，並確認校準已完成。')
    sys.path.insert(0,str(Path(CODE_DIR)/'Batch_Use'))
    from run_calibrated_inference_batch import run
    try:
        return run(dict(code_dir=CODE_DIR,calibration_json=CALIBRATION_JSON,backbone=BACKBONE,model=MODEL,
                        num_workers=NUM_WORKERS,edge_mode=EDGE_MODE,threshold_keys=THRESHOLD_KEYS,work_dir=str(WORK_DIR),pools=POOLS))
    except (OSError,ValueError,KeyError,TypeError) as e:sys.exit(f'設定或來源錯誤：{e}')


if __name__=='__main__':sys.exit(main())
