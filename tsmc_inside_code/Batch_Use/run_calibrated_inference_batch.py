#!/usr/bin/env python
"""既有校準門檻 → 十池固定 threshold inference；逐包記錄、失敗繼續、成功可續用。"""
import hashlib
import json
import math
import os
import re
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from completed_pool_evaluation import ROLES, read_thresholds, validate_pointer, write_json, write_index, evaluate_ready
from run_mix_all_workflow import run_logged


def run(config):
    code=Path(config['code_dir']).resolve(strict=True)
    calibration=Path(config['calibration_json']).resolve(strict=True)
    data,thresholds=read_thresholds(calibration)
    if config.get('threshold_keys'):
        thresholds={k:thresholds[k] for k in config['threshold_keys']}
    checkpoint=Path(data['checkpoint']).resolve(strict=True)
    backbone=Path(config['backbone']).resolve(strict=True)
    if not checkpoint.is_file() or not checkpoint.name.endswith('.pth.tar') or not backbone.is_file():
        raise ValueError('checkpoint/backbone 不存在或格式不符')
    for rel in ['run_inside_infer_eval_old.sh','score_evaluation_tools/evaluate_model_pools.py']:
        if not (code/rel).is_file():raise ValueError(f'找不到：{code/rel}')
    if config['num_workers']<1:raise ValueError('NUM_WORKERS 必須 >=1')
    pools=config['pools']
    if len(pools)!=10 or any(sum(p['role']==role for p in pools)!=n for role,n in zip(ROLES,[3,3,3,1])):
        raise ValueError('需要十池：dataset1 正常3/異常3、dataset2 異常3、chipping1')
    keys=[p['key'] for p in pools]
    if len(set(keys))!=10 or not all(re.fullmatch(r'[A-Za-z0-9_-]+',k) for k in keys):raise ValueError('pool key 必須唯一且只含英數字/底線/連字號')
    paths=[Path(p['path']).resolve() for p in pools]
    for i,path in enumerate(paths):
        for other in paths[:i]:
            if path==other or path in other.parents or other in path.parents:raise ValueError('十個圖片池有相同或父子重疊目錄')
    for pool,path in zip(pools,paths):pool['path']=str(path)
    work=Path(config['work_dir']).resolve();work.mkdir(parents=True,exist_ok=True)
    # 同一工作目錄只允許同模型/門檻/資料，避免把上一輪成功誤當這次結果。
    identity=dict(code_dir=str(code),checkpoint=str(checkpoint),checkpoint_size=checkpoint.stat().st_size,
                  checkpoint_mtime_ns=checkpoint.stat().st_mtime_ns,backbone=str(backbone),thresholds=thresholds,
                  calibration_json=str(calibration),model=config['model'],pools=pools,edge_mode=config.get('edge_mode','auto'))
    settings=work/'configuration.json'
    if settings.exists() and json.loads(settings.read_text())!=identity:
        raise ValueError('WORK_DIR 已有不同模型/資料/門檻設定；請換一個 WORK_DIR，避免混用結果')
    write_json(settings,identity)
    state_path=work/'pool_status.json';previous=json.loads(state_path.read_text()) if state_path.exists() else []
    lookup={(r['threshold_key'],r['pool_key']):r for r in previous};records=[]
    for threshold_key,threshold in thresholds.items():
        for pool in pools:
            record=dict(threshold_key=threshold_key,threshold_name=threshold_key,threshold=threshold,pool_key=pool['key'],
                        role=pool['role'],pool=pool['path'],status='pending',report_csv='',run_dir='',log='',error='')
            old=lookup.get((threshold_key,pool['key']))
            if old and old['status']=='completed':
                try:
                    validate_pointer(old['pointer'],checkpoint,threshold,pool['path'],work/threshold_key/pool['key'])
                    record=old
                except (OSError,ValueError,KeyError,TypeError):pass
            records.append(record)
    write_index(work,records)
    env=os.environ.copy();env.update(COMPANY_DINO_CKPT=str(backbone),NUM_WORKERS=str(config['num_workers']),
                                    WAFER_EDGE_MODE=config.get('edge_mode','auto'),THRESH_MODE='fixed')
    for index,record in enumerate(records,1):
        if record['status']=='completed':
            print(f"[{index}/{len(records)}] 沿用成功結果：{record['threshold_key']} / {record['pool_key']}",flush=True)
            continue
        print(f"[{index}/{len(records)}] 開始：{record['threshold_key']} / {record['pool_key']}",flush=True)
        attempt=work/record['threshold_key']/record['pool_key']/datetime.now().strftime('attempt_%Y%m%d_%H%M%S_%f')
        attempt.mkdir(parents=True,exist_ok=False);pointer=attempt/'result_pointer.json'
        record.update(status='running',log=str(attempt/'inference.log'),pointer=str(pointer),error='')
        write_index(work,records)
        try:
            if not Path(record['pool']).is_dir():raise ValueError(f"圖片池不存在：{record['pool']}")
            child=env.copy();child.update(OUTPUT_ROOT=str(attempt),FAB_INFERENCE_RESULT_FILE=str(pointer))
            run_logged(['bash',code/'run_inside_infer_eval_old.sh',record['pool'],checkpoint,
                        format(Decimal(str(record['threshold'])),'f')],child,Path(record['log']),cwd=code)
            info,stats,_=validate_pointer(pointer,checkpoint,record['threshold'],record['pool'],attempt)
            if data.get('score_mode') and stats['score_mode']!=data['score_mode']:
                raise ValueError('本次 inference score_mode 與校準分數模式不同')
            record.update(status='completed',report_csv=info['report_csv'],run_dir=info['run_dir'],score_mode=stats['score_mode'])
        except (OSError,ValueError,KeyError,TypeError) as e:
            record.update(status='failed',error=str(e))
            print(f"[失敗，繼續下一包] {record['pool_key']}: {e}",flush=True)
        except KeyboardInterrupt:
            record.update(status='interrupted',error='使用者中斷；重跑會重新 inference 此包')
            write_index(work,records)
            raise
        write_index(work,records)
        # 六包齊全便畫 ROC，無須等剩餘包全部成功。
        evaluate_ready(code,config['model'],thresholds,records,work/'evaluation')
    statuses=evaluate_ready(code,config['model'],thresholds,records,work/'evaluation')
    print(f'\n逐包結果：{work}/RESULTS.txt\nROC/指標：{work}/evaluation/EVALUATION_RESULTS.txt',flush=True)
    for key,value in statuses.items():print(key, value,flush=True)
    print('chipping 原始框座標在該包 run_dir/predicted_bboxes.json；另用 bbox 入口比對 GT。',flush=True)
    return 0 if all(r['status']=='completed' for r in records) and all(v['status']=='completed' for v in statuses.values()) else 2
