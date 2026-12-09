#!/usr/bin/env python
"""同一既有模型推論多個正常池，合併逐張參考分數後計算共同門檻。"""
import argparse
import csv
import json
import math
import os
import statistics
from datetime import datetime
from pathlib import Path
from run_mix_all_workflow import run_logged


def read_scores(info, checkpoint, pool):
    if Path(info['checkpoint']).resolve() != checkpoint or Path(info['pool']).resolve() != pool:
        raise ValueError('結果指標中的 checkpoint 或圖片池與本次指定不同')
    stats_file = Path(info['threshold_stats'])
    stats = json.loads(stats_file.read_text(encoding='utf-8'))
    raw = stats['reference_scores']
    if not isinstance(raw, list) or not raw or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in raw):
        raise ValueError('reference_scores 必須是一維非空數值陣列')
    scores = [float(x) for x in raw]
    if not all(math.isfinite(x) for x in scores) or len(scores) != stats['sample_count']:
        raise ValueError('reference_scores 有非有限數值或 sample_count 不一致')
    if stats.get('score_mode') not in ['FILTERED_ROBUST', 'RAW_UNFILTERED'] or stats.get('std_ddof') != 0:
        raise ValueError('未知分數模式或 std_ddof，不合併不明來源')
    # 驗證非 Golden 樣本存在，避免原統計函式退回 Golden 分數來校準。
    with Path(info['report_csv']).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any('Original_Filename' not in row or 'Status' not in row for row in rows):
        raise ValueError('本次 ranking CSV 沒有有效圖片記錄')
    non_golden = [r for r in rows if not r['Status'].upper().startswith('GOLDEN')]
    preferred = [r for r in non_golden if not Path(r['Original_Filename']).name.startswith('escape_')]
    selected = preferred or non_golden
    if not selected or len(selected) != len(scores):
        raise ValueError('沒有非 Golden 參考圖片，或 ranking 與 reference_scores 樣本數不一致')
    return scores, stats, dict(report_rows=len(rows), non_golden_count=len(non_golden),
                              excluded_by_reference_selection=len(non_golden)-len(selected))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code-dir', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--backbone', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--pool', nargs=2, action='append', required=True, metavar=('NAME', 'NORMAL_IMAGE_DIR'))
    p.add_argument('--num-workers', type=int, default=1)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    try:
        code = a.code_dir.resolve(strict=True)
        checkpoint = a.checkpoint.resolve(strict=True)
        backbone = a.backbone.resolve(strict=True)
        infer = code/'run_inside_infer_eval_old.sh'
        if not checkpoint.is_file() or not checkpoint.name.endswith('.pth.tar'):
            raise ValueError('checkpoint 必須是存在的 .pth.tar 檔案')
        if not backbone.is_file() or not infer.is_file() or a.num_workers < 1:
            raise ValueError('缺 backbone/inference shell 或 num-workers 小於 1')
        pools, names, all_sources = [], set(), set()
        extensions = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
        for name, value in a.pool:
            pool = Path(value).resolve(strict=True)
            if not name or name in names or not pool.is_dir():
                raise ValueError(f'圖片池名稱重複或目錄無效：{name} / {pool}')
            if any(pool == old or pool in old.parents or old in pool.parents for _, old in pools):
                raise ValueError('圖片池相同或父子目錄重疊，會重複計入分數')
            sources = [x.resolve() for x in pool.rglob('*') if x.is_file() and x.suffix.lower() in extensions]
            if not sources or len(set(sources)) != len(sources) or all_sources.intersection(sources):
                raise ValueError(f'圖片池為空或與其他來源有重複實體路徑：{pool}')
            all_sources.update(sources)
            names.add(name)
            pools.append((name, pool))
        output = a.output_dir.resolve()/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        output.mkdir(parents=True, exist_ok=False)
        all_scores, counts, details, score_mode = [], {}, [], None
        env = os.environ.copy()
        env.update(COMPANY_DINO_CKPT=str(backbone), NUM_WORKERS=str(a.num_workers), THRESH_MODE='auto', SIGMA_K='3')
        for index, (name, pool) in enumerate(pools, 1):
            # 用編號避免模型/批次名稱被當成檔案路徑；原標籤完整記錄於報告。
            result_root = output/f'pool_{index:02d}'
            result_root.mkdir()
            pointer = result_root/'result_pointer.json'
            child = env.copy()
            child.update(OUTPUT_ROOT=str(result_root), FAB_INFERENCE_RESULT_FILE=str(pointer))
            print(f'\n========== {name} Inference ==========', flush=True)
            run_logged(['bash', infer, pool, checkpoint], child, result_root/'inference.log', cwd=code)
            info = json.loads(pointer.read_text(encoding='utf-8'))
            # 只接受本次獨立目錄內的結果，不掃歷史資料。
            for key in ['report_csv', 'threshold_stats', 'run_dir']:
                if not Path(info[key]).resolve().is_relative_to(result_root):
                    raise ValueError(f'結果指標指向本次目錄之外：{key}')
            scores, stats, selection = read_scores(info, checkpoint, pool)
            if score_mode is not None and score_mode != stats['score_mode']:
                raise ValueError('各圖片池 score_mode 不一致，不合併')
            score_mode = stats['score_mode']
            all_scores.extend(scores)
            counts[name] = len(scores)
            details.append(dict(name=name, pool=str(pool), sample_count=len(scores),
                                threshold_stats=info['threshold_stats'], report_csv=info['report_csv'],
                                reference_selection=stats.get('reference_selection'), **selection))
            print(f'[{name}] 有效校準分數：{len(scores)} 張', flush=True)
        median = float(statistics.median(all_scores))
        std = statistics.pstdev(all_scores)
        result = dict(model=a.model, checkpoint=str(checkpoint), backbone=str(backbone),
                      source_counts=counts, sources=details, total_samples=len(all_scores),
                      median=median, std=std, median_plus_2sigma=median+2*std, median_plus_3sigma=median+3*std,
                      std_ddof=0, score_mode=score_mode, aggregation='per-image pooled scores, not equal-weighted pools',
                      calculation_precision='Python float64, retaining stored reference_scores values',
                      num_workers=a.num_workers, reference_scores=all_scores)
        (output/'combined_thresholds.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        # 序號只代表各池 reference_scores 順序，不假裝能對應 ranking 排名。
        with (output/'combined_reference_scores.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['pool','reference_index','score'])
            offset=0
            for name,count in counts.items():
                for i,score in enumerate(all_scores[offset:offset+count],1):writer.writerow([name,i,repr(score)])
                offset+=count
        lines=[f'Model: {a.model}',f'Checkpoint: {checkpoint}',*[f'{name}: {count} images' for name,count in counts.items()],
               f'Total: {len(all_scores)}',f'Median = {median!r}',f'Std (ddof=0) = {std!r}',
               f'Median + 2 sigma = {median+2*std!r}',f'Median + 3 sigma = {median+3*std!r}',
               'Calibration only; subsequent inference must explicitly use the chosen fixed threshold.',f'Results: {output}']
        (output/'combined_thresholds.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('\n========== 共同校準完成 ==========\n'+'\n'.join(lines),flush=True)
    except (OSError,ValueError,KeyError,TypeError,statistics.StatisticsError) as error:
        p.exit(1,f'ERROR：{error}\n')


if __name__=='__main__':main()
