#!/usr/bin/env python
"""共用：列出已完成的 inference，按 dataset 角色評估；不從 Status 猜標籤。"""
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from run_mix_all_workflow import run_logged


ROLES = ('dataset1_normal', 'dataset1_anomaly', 'dataset2_anomaly', 'chipping')
THRESHOLD_NAMES = {'median_plus_2sigma': 'median+2sigma', 'median_plus_3sigma': 'median+3sigma'}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def read_thresholds(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    values = {key: float(data[key]) for key in THRESHOLD_NAMES}
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError('兩個固定 threshold 必須是有限的非負數值')
    median, std = float(data['median']), float(data['std'])
    if not math.isfinite(median) or not math.isfinite(std) or std < 0:
        raise ValueError('median/std 無效')
    for k, sigma in [('median_plus_2sigma', 2), ('median_plus_3sigma', 3)]:
        if not math.isclose(values[k], median + sigma*std, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f'{k} 不符合 median+{sigma}*std')
    return data, values


def validate_pointer(pointer, checkpoint, threshold, pool=None, scope=None):
    info = json.loads(Path(pointer).read_text(encoding='utf-8'))
    if Path(info['checkpoint']).resolve() != Path(checkpoint).resolve():
        raise ValueError('checkpoint 不符')
    if pool is not None and Path(info['pool']).resolve() != Path(pool).resolve():
        raise ValueError('圖片池不符')
    for key in ('report_csv', 'threshold_stats', 'run_dir'):
        path = Path(info[key]).resolve()
        if not path.exists():
            raise ValueError(f'缺少 {key}: {path}')
        if scope is not None and not path.is_relative_to(Path(scope).resolve()):
            raise ValueError('結果指向本次 task 以外的位置')
    stats = json.loads(Path(info['threshold_stats']).read_text(encoding='utf-8'))
    if stats.get('threshold_mode') != 'fixed' or not math.isclose(float(stats['effective_threshold']), threshold, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('結果未使用指定固定 threshold')
    if stats.get('score_mode') not in ('FILTERED_ROBUST', 'RAW_UNFILTERED'):
        raise ValueError('缺少或未知 score_mode')
    with Path(info['report_csv']).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'Original_Filename', 'Max_Score', 'Status'} <= set(reader.fieldnames or []):
            raise ValueError('ranking CSV 欄位不完整')
        rows = list(reader)
    if not rows:
        raise ValueError('ranking CSV 為空')
    return info, stats, rows


def write_index(output, records):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'pool_status.json', records)
    fields = ['threshold_name', 'threshold', 'pool_key', 'role', 'pool', 'status', 'report_csv', 'run_dir', 'log', 'error']
    with (output/'pool_status.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    with (output/'per_pool_counts.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['threshold_name','pool_key','role','status','non_golden','predicted_anomaly','predicted_pass','report_csv'])
        for record in records:
            rows=[]
            if record['status']=='completed':
                with Path(record['report_csv']).open(encoding='utf-8-sig',newline='') as stream:
                    rows=[r for r in csv.DictReader(stream) if not r['Status'].upper().startswith('GOLDEN')]
            writer.writerow([record['threshold_name'],record['pool_key'],record['role'],record['status'],len(rows),
                             sum(r['Status']=='ANOMALY' for r in rows),sum(r['Status'].startswith('PASS') for r in rows),record.get('report_csv','')])
    lines=['每包結果位置（模型 Status 統計不是人工標註指標）']
    for r in records:
        lines.append(f"{r['threshold_name']} | {r['pool_key']} | {r['role']} | {r['status']}\n  report={r.get('report_csv','')}\n  run_dir={r.get('run_dir','')}\n  log={r.get('log','')}\n  error={r.get('error','')}")
    (output/'RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def evaluate_ready(code, model, thresholds, records, output):
    """每個角色獨立檢查；dataset1 齊六包就畫圖，不等 dataset2/chipping。"""
    code, output = Path(code), Path(output)
    tools = code/'score_evaluation_tools'
    statuses = {}
    def choose(role, count):
        for key in thresholds:
            rows=[r for r in records if r['threshold_key']==key and r['role']==role]
            if len(rows)==count and all(r['status']=='completed' for r in rows):
                return rows
        return None
    # normal/anomaly 必須取同一個 inference threshold 組，避免混用不同執行設定。
    first = None
    for key in thresholds:
        normal=[r for r in records if r['threshold_key']==key and r['role']=='dataset1_normal']
        anomaly=[r for r in records if r['threshold_key']==key and r['role']=='dataset1_anomaly']
        if len(normal)==len(anomaly)==3 and all(r['status']=='completed' for r in normal+anomaly):
            first=(normal,anomaly);break
    second=choose('dataset2_anomaly',3)
    def evaluate(tag, normal, anomaly, values, names):
        modes={r.get('score_mode') for r in normal+anomaly}
        if len(modes)!=1 or None in modes:raise ValueError('來源分數模式不一致，停止評估')
        directory=output/tag;directory.mkdir(parents=True,exist_ok=True)
        identity=[(r['report_csv'],Path(r['report_csv']).stat().st_size,Path(r['report_csv']).stat().st_mtime_ns) for r in normal+anomaly]
        fingerprint=hashlib.sha256(json.dumps([identity,values,names],sort_keys=True).encode()).hexdigest()
        done=directory/'completed.json'
        if done.is_file():
            old=json.loads(done.read_text())
            if old['fingerprint']==fingerprint and (Path(old['result'])/'best/metrics.json').is_file():
                return Path(old['result'])
        pointer=directory/'latest_result.txt'
        command=[sys.executable,str(tools/'evaluate_model_pools.py'),'--model',model]
        if normal:command+=['--normal-csv',*[r['report_csv'] for r in normal]]
        command+=['--anomaly-csv',*[r['report_csv'] for r in anomaly],'--threshold',*map(str,values),
                  '--threshold-labels',*names,'--output-dir',str(directory),'--result-file',str(pointer)]
        run_logged(command, None, directory/'evaluation.log', cwd=code)
        result=Path(pointer.read_text())
        write_json(done,dict(fingerprint=fingerprint,result=str(result)))
        return result
    all_keys=list(thresholds);values=list(thresholds.values());names=[THRESHOLD_NAMES.get(k,k) for k in all_keys]
    dataset1_result=None
    if first:
        try:
            dataset1_result=evaluate('dataset1',*first,values,names)
            statuses['dataset1']=dict(status='completed',result=str(dataset1_result),roc=str(dataset1_result/'roc_all_thresholds.png'))
        except (OSError,ValueError,KeyError) as e:
            statuses['dataset1']=dict(status='failed',error=str(e))
    else:statuses['dataset1']=dict(status='pending',reason='同一組 threshold 的 dataset1 六包尚未齊全')
    if second:
        try:
            result=evaluate('dataset2_fixed',[],second,values,names)
            statuses['dataset2_fixed']=dict(status='completed',result=str(result))
        except (OSError,ValueError,KeyError) as e:statuses['dataset2_fixed']=dict(status='failed',error=str(e))
    else:statuses['dataset2_fixed']=dict(status='pending',reason='dataset2 三包尚未齊全')
    if second and dataset1_result:
        try:
            best=json.loads((dataset1_result/'best/metrics.json').read_text())['best']
            if best is None:raise ValueError('dataset1 沒有可用最佳切點')
            result=evaluate('dataset2_best_f1',[],second,[best['threshold']],['dataset1_best_f1'])
            statuses['dataset2_best_f1']=dict(status='completed',threshold=best['threshold'],result=str(result))
        except (OSError,ValueError,KeyError) as e:statuses['dataset2_best_f1']=dict(status='failed',error=str(e))
    else:statuses['dataset2_best_f1']=dict(status='pending',reason='需要 dataset1 最佳切點與 dataset2 三包')
    write_json(output/'evaluation_status.json',statuses)
    (output/'EVALUATION_RESULTS.txt').write_text('\n'.join(f'{key}: {json.dumps(value,ensure_ascii=False)}' for key,value in statuses.items())+'\n',encoding='utf-8')
    return statuses
