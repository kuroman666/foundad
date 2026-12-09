#!/usr/bin/env python
"""讀目前 Mix-all 指定 run 內的完成結果；六包齊即可另外畫 ROC，不重跑 GPU。"""
import json
from pathlib import Path
from completed_pool_evaluation import read_thresholds,validate_pointer,write_index,evaluate_ready


def collect(code_dir,run_dir,output_dir,model='Mixed-all'):
    code,source,output=Path(code_dir).resolve(strict=True),Path(run_dir).resolve(strict=True),Path(output_dir).resolve()
    if not source.is_dir():raise ValueError('MIXEDALL_RUN_DIR 必須是精確的 run 資料夾')
    data,thresholds=read_thresholds(source/'calibration_thresholds.json')
    checkpoint=Path(data['checkpoint'])
    records=[]
    for key,threshold in thresholds.items():
        for role in ('dataset1_normal','dataset1_anomaly','dataset2_anomaly'):
            for index in range(1,4):
                task=source/'inference'/key/role/f'pool{index}'
                pointer=task/'result_pointer.json'
                record=dict(threshold_key=key,threshold_name=key,threshold=threshold,pool_key=f'{role}_{index}',role=role,pool='',
                            status='pending_or_failed',report_csv='',run_dir='',log=str(task/'inference.log'),error='尚無完成結果指標；可能尚未輪到、正在執行或已失敗')
                if pointer.exists():
                    try:
                        info,stats,_=validate_pointer(pointer,checkpoint,threshold,scope=task)
                        record.update(status='completed',report_csv=info['report_csv'],run_dir=info['run_dir'],pool=info['pool'],score_mode=stats['score_mode'],error='')
                    except (OSError,ValueError,KeyError,TypeError) as e:record.update(status='invalid',error=str(e))
                records.append(record)
    write_index(output,records)
    statuses=evaluate_ready(code,model,thresholds,records,output/'evaluation')
    print(f'完成 {sum(r["status"]=="completed" for r in records)}/{len(records)} 包次；逐包結果：{output}/RESULTS.txt',flush=True)
    for key,value in statuses.items():print(key,value,flush=True)
    return records,statuses
