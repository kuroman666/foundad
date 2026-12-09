#!/usr/bin/env python
"""Mix-all: combined pool → Golden → training → calibration → fixed inference → ROC."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def run_logged(command, env, log, *, cwd):
    print(f'\n[工作目錄] {cwd}', flush=True)
    print('\n[執行] ' + ' '.join(map(str, command)), flush=True)
    with log.open('w', encoding='utf-8') as handle:
        process = subprocess.Popen(list(map(str, command)), env=env, cwd=str(cwd), stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                handle.write(line)
                handle.flush()
            code = process.wait()
            if code:
                raise ValueError(f'步驟失敗，exit={code}，紀錄：{log}')
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code-dir', type=Path, required=True)
    p.add_argument('--backbone', type=Path, required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--layer', required=True)
    p.add_argument('--train-pools', type=Path, nargs=3, required=True)
    p.add_argument('--dataset1-normal', type=Path, nargs=3, required=True)
    p.add_argument('--dataset1-anomaly', type=Path, nargs=3, required=True)
    p.add_argument('--dataset2-anomaly', type=Path, nargs=3, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--edge-mode', choices=['auto', 'on', 'off'], default='auto')
    p.add_argument('--ckpt-step', type=int, default=2000)
    a = p.parse_args()
    try:
        import re
        import matplotlib
        if not all(re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in [a.model_id, a.layer]):
            raise ValueError('模型與層別識別僅接受英數字、底線與連字號')
        if a.ckpt_step <= 0:
            raise ValueError('ckpt-step 必須大於 0')
        code = a.code_dir.resolve(strict=True)
        for name in ['run_1_auto_golden.sh', 'run_2_train_fab_no_gt.sh', 'run_inside_infer_eval_old.sh']:
            if not (code/name).is_file():
                raise ValueError(f'找不到：{code/name}')
        for name in ['evaluate_two_datasets.py', 'evaluate_model_pools.py']:
            if not (code/'score_evaluation_tools'/name).is_file():
                raise ValueError(f'找不到評估工具：{code / "score_evaluation_tools" / name}')
        if not a.backbone.is_file():
            raise ValueError(f'找不到預訓練權重：{a.backbone}')
        groups = [a.train_pools, a.dataset1_normal, a.dataset1_anomaly, a.dataset2_anomaly]
        for group in groups:
            for path in group:
                if not path.is_dir():
                    raise ValueError(f'圖片資料夾不存在：{path}')
        all_pools = [p.resolve() for group in groups for p in group]
        for i, pool in enumerate(all_pools):
            for other in all_pools[:i]:
                if pool == other or pool in other.parents or other in pool.parents:
                    raise ValueError(f'來源池重複或父子重疊，請分開訓練與測試資料：{pool} / {other}')
        model_data = code/'datasets'/f'wafer_{a.model_id}_{a.layer}_4shot'
        if model_data.exists():
            raise ValueError(f'此模型資料已存在，為避免沿用舊 Golden/模型，請更換 MODEL_ID：{model_data}')
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
        train_files, source_seen = [], set()
        for index, pool in enumerate(a.train_pools, 1):
            files = sorted(path for path in pool.rglob('*') if path.is_file() and path.suffix.lower() in extensions)
            if not files:
                raise ValueError(f'訓練來源沒有圖片：{pool}')
            for path in files:
                source = path.resolve()
                if source in source_seen:
                    raise ValueError(f'訓練來源圖片重複：{source}')
                source_seen.add(source)
                train_files.append((index, path, source))
        # 防止直接把相同原檔同時放進訓練與測試；不進行大型圖片內容雜湊。
        evaluation_seen = set()
        for group in groups[1:]:
            for pool in group:
                files = [x for x in pool.rglob('*') if x.is_file() and x.suffix.lower() in extensions]
                if not files:
                    raise ValueError(f'測試來源沒有圖片：{pool}')
                for path in files:
                    source = path.resolve()
                    if source in source_seen or source in evaluation_seen:
                        raise ValueError(f'訓練/測試或測試包間有重複原檔：{source}')
                    evaluation_seen.add(source)
        output = a.output_dir.resolve()/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        output.mkdir(parents=True, exist_ok=False)
        combined = output/'combined_training_pool'
        combined.mkdir()
        manifest = []
        for serial, (pool_index, original, source) in enumerate(train_files, 1):
            # 平面唯一檔名避免不同批次同名；僅建立符號連結，不修改來源。
            dest = combined/f'pool{pool_index}_{serial:07d}{original.suffix.lower()}'
            dest.symlink_to(source)
            manifest.append(dict(combined_filename=dest.name, source=str(source), pool_index=pool_index))
        save_json(output/'combined_sources.json', manifest)
        env = os.environ.copy()
        env.update(COMPANY_DINO_CKPT=str(a.backbone.resolve()), WAFER_EDGE_MODE=a.edge_mode,
                   CKPT_STEP=str(a.ckpt_step), TRAIN_BATCH_SIZE='8')
        env.pop('TRAIN_EPOCHS', None)
        env.pop('FAB_INFERENCE_RESULT_FILE', None)
        for stage, name in [('1_golden', 'run_1_auto_golden.sh'), ('2_training', 'run_2_train_fab_no_gt.sh')]:
            run_logged(['bash', code/name, a.model_id, a.layer, combined], env, output/(stage+'.log'), cwd=code)
        meta = json.loads((model_data/'train_meta_wafer.json').read_text())
        checkpoint = Path(meta['ckpt_files'][0])
        if not checkpoint.is_absolute() or not checkpoint.is_file():
            raise ValueError(f'訓練紀錄中的 checkpoint 無效：{checkpoint}')

        def infer(pool, result_root, tag, threshold=None):
            result_root.mkdir(parents=True, exist_ok=False)
            pointer = result_root/'result_pointer.json'
            child = env.copy()
            child.update(OUTPUT_ROOT=str(result_root), FAB_INFERENCE_RESULT_FILE=str(pointer),
                         THRESH_MODE='auto' if threshold is None else 'fixed', SIGMA_K='3')
            command = ['bash', code/'run_inside_infer_eval_old.sh', pool, checkpoint]
            if threshold is not None:
                # 舊 shell threshold 解析不接受科學記號，使用十進位字串。
                from decimal import Decimal
                command.append(format(Decimal(str(threshold)), 'f'))
            run_logged(command, child, result_root/(tag+'.log'), cwd=code)
            data = json.loads(pointer.read_text())
            if Path(data['checkpoint']).resolve() != checkpoint.resolve() or Path(data['pool']).resolve() != Path(pool).resolve():
                raise ValueError('推論結果與本次模型或圖片池不符')
            return data

        calibration = infer(combined, output/'calibration', 'calibration')
        stats = json.loads(Path(calibration['threshold_stats']).read_text())
        median, sigma = float(stats['median']), float(stats['std'])
        if stats['sample_count'] <= 0 or not all(math.isfinite(x) for x in [median, sigma]) or sigma < 0:
            raise ValueError('校準統計無效或沒有非 Golden 樣本')
        thresholds = {'median_plus_2sigma': median+2*sigma, 'median_plus_3sigma': median+3*sigma}
        if any(t < 0 for t in thresholds.values()):
            raise ValueError('舊 inference shell 不支援負 threshold，請檢查分數')
        save_json(output/'calibration_thresholds.json', dict(checkpoint=str(checkpoint), median=median, std=sigma,
                  sample_count=stats['sample_count'], calibration_stats=calibration['threshold_stats'], **thresholds))
        print(f'校準 median={median!r}, std={sigma!r}, median+2σ={thresholds["median_plus_2sigma"]!r}, median+3σ={thresholds["median_plus_3sigma"]!r}', flush=True)
        reports = {}
        for label, threshold in thresholds.items():
            reports[label] = {}
            for group_name, pools in [('dataset1_normal', a.dataset1_normal), ('dataset1_anomaly', a.dataset1_anomaly), ('dataset2_anomaly', a.dataset2_anomaly)]:
                reports[label][group_name] = []
                for index, pool in enumerate(pools, 1):
                    result = infer(pool, output/'inference'/label/group_name/f'pool{index}', 'inference', threshold)
                    reports[label][group_name].append(result['report_csv'])
        save_json(output/'inference_reports.json', reports)
        # 同一批分數在 median+2σ/median+3σ 下不應改變。若不一致，停止，不將不同分數混為同一 ROC。
        def scores(path):
            with Path(path).open(encoding='utf-8-sig', newline='') as handle:
                return {r['Original_Filename']: r['Max_Score'] for r in csv.DictReader(handle)
                        if not r['Status'].upper().startswith('GOLDEN')}
        labels = list(thresholds)
        for group in reports[labels[0]]:
            for first, second in zip(reports[labels[0]][group], reports[labels[1]][group]):
                if scores(first) != scores(second):
                    raise ValueError(f'兩次固定切點推論的分數不一致，請查看結果，尚未產生 ROC：{first} / {second}')
        script = code/'score_evaluation_tools/evaluate_two_datasets.py'
        base = reports[labels[0]]
        run_logged([sys.executable, script, '--model', a.model_id,
                    '--normal-csv', *base['dataset1_normal'], '--anomaly-csv', *base['dataset1_anomaly'],
                    '--dataset2-csv', *base['dataset2_anomaly'], '--threshold', *map(str,thresholds.values()),
                    '--threshold-labels', 'median+2sigma', 'median+3sigma',
                    '--criterion', 'f1', '--output-dir', output/'evaluation'], env, output/'evaluation.log', cwd=code)
        # dataset2 另列 median+2σ、median+3σ 的分數切點指標；自動串接工具另外評估最佳 F1。
        run_logged([sys.executable, code/'score_evaluation_tools/evaluate_model_pools.py', '--model', a.model_id,
                    '--anomaly-csv', *base['dataset2_anomaly'], '--threshold', *map(str,thresholds.values()),
                    '--threshold-labels', 'median+2sigma', 'median+3sigma',
                    '--output-dir', output/'dataset2_sigma_evaluation'], env, output/'dataset2_sigma_evaluation.log', cwd=code)
        print(f'\nMix-all 完成，全部結果：{output}', flush=True)
    except (OSError, ValueError, KeyError, ImportError) as error:
        p.exit(1, f'ERROR：{error}\n')


if __name__ == '__main__':
    main()
