#!/usr/bin/env python
"""既有 mixed-222 模型，W639/W642/W646 三個正常池共同校準；只修改下方設定。"""
from pathlib import Path
import subprocess
import sys

# ================= 廠內設定 =================
DATA_ROOT = "/workspace"
CODE_DIR = ""  # 請填 Foundad-main（相當於 tsmc_inside_code）的完整絕對路徑。
CHECKPOINT = ""  # 填 mixed-222 專用 .sh 實際使用的同一個 .pth.tar。
DINO_CKPT = f"{DATA_ROOT}/model_weight/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
MODEL = "mixed-222_639642646_TMQB28"
POOLS = {
    "W639": f"{DATA_ROOT}/請填入/W639/TMQB28/normal",
    "W642": f"{DATA_ROOT}/請填入/W642/TMQB28/normal",
    "W646": f"{DATA_ROOT}/請填入/W646/TMQB28/normal",
}
NUM_WORKERS = 1  # 先用單 worker；確認可跑通後才提高。
# ============================================


def main():
    if not CODE_DIR or not Path(CODE_DIR).is_absolute() or not CHECKPOINT or not Path(CHECKPOINT).is_absolute():
        sys.exit("請先填 CODE_DIR、CHECKPOINT 的廠內完整絕對路徑。")
    script = Path(CODE_DIR)/'Batch_Use/calibrate_existing_model.py'
    if not script.is_file():
        sys.exit(f'找不到共用校準主程式：{script}')
    command = [sys.executable,str(script),'--code-dir',CODE_DIR,'--checkpoint',CHECKPOINT,
               '--backbone',DINO_CKPT,'--model',MODEL,'--num-workers',str(NUM_WORKERS),
               '--output-dir',str(Path(__file__).resolve().parent/'results_mixed_calibration')]
    for name,pool in POOLS.items():command.extend(['--pool',name,pool])
    try:
        subprocess.run(command,cwd=CODE_DIR,check=True)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)


if __name__=='__main__':main()
