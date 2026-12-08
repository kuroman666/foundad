#!/usr/bin/env python
"""合併同一模型的多包排名，按已確認的來源類別產生標籤並評估。"""
import argparse
import csv
import math
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--normal-csv', nargs='*', default=[], type=Path)
    parser.add_argument('--anomaly-csv', nargs='*', default=[], type=Path)
    parser.add_argument('--threshold', required=True, nargs='+')
    parser.add_argument('--result-file', type=Path, help='成功後寫入本次輸出目錄供串接使用')
    parser.add_argument('--threshold-labels', nargs='+', help='各固定切點的顯示名稱，順序對應 threshold')
    parser.add_argument('--criterion', choices=['f1', 'youden'], default='f1')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    try:
        from score_evaluation_common import parse_threshold_values
        args.threshold = parse_threshold_values(args.threshold)
        import matplotlib  # 在產生輸出前確認離線環境具備畫圖套件。
        if not all(math.isfinite(value) for value in args.threshold):
            raise ValueError('threshold 必須是有限數值')
        if args.threshold_labels and len(args.threshold_labels) != len(args.threshold):
            raise ValueError('threshold-labels 數量必須與 threshold 一致')
        records, seen = [], set()
        for label, paths in [(0, args.normal_csv), (1, args.anomaly_csv)]:
            for pool_index, path in enumerate(paths, 1):
                path = path.resolve(strict=True)
                if path in seen:
                    raise ValueError(f'同一 CSV 重複指定：{path}')
                seen.add(path)
                count = 0
                names = set()
                with path.open(encoding='utf-8-sig', newline='') as handle:
                    reader = csv.DictReader(handle)
                    if not {'Original_Filename', 'Max_Score', 'Status'} <= set(reader.fieldnames or []):
                        raise ValueError(f'排名 CSV 缺少必要欄位：{path}')
                    for row in reader:
                        if row['Status'].strip().upper().startswith('GOLDEN'):
                            continue
                        name = row['Original_Filename'].strip()
                        score = float(row['Max_Score'])
                        if not name or name in names or not math.isfinite(score):
                            raise ValueError(f'圖片名空白、重複或分數無效：{path} / {name}')
                        names.add(name)
                        records.append(dict(Original_Filename=f'{label}/pool{pool_index}/{name}',
                                            Max_Score=row['Max_Score'], anomaly=label,
                                            source_filename=name, source_csv=str(path)))
                        count += 1
                if not count:
                    raise ValueError(f'此 CSV 沒有可評估的非 Golden 圖片：{path}')
        if not records:
            raise ValueError('請至少提供一份排名 CSV')
        run_dir = args.output_dir / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        run_dir.mkdir(parents=True, exist_ok=False)
        merged = run_dir / 'merged_scores_labels.csv'
        with merged.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        tool_dir = Path(__file__).resolve().parent
        subprocess.run([sys.executable, str(tool_dir / 'evaluate_best_threshold.py'), str(merged),
                        '--criterion', args.criterion, '--output-dir', str(run_dir / 'best')], check=True)
        fixed_rows = []
        samples = [dict(score=float(r['Max_Score']), label=r['anomaly']) for r in records]
        from score_evaluation_common import fixed_metrics, threshold_sweep
        thresholds = args.threshold if args.threshold_labels else list(dict.fromkeys(args.threshold))
        for index, threshold in enumerate(thresholds, 1):
            folder = 'fixed' if len(thresholds) == 1 else f'fixed_{index:02d}'
            subprocess.run([sys.executable, str(tool_dir / 'evaluate_fixed_threshold.py'), str(merged),
                            '--threshold', str(threshold), '--output-dir', str(run_dir / folder)], check=True)
            fixed_rows.append(dict(threshold_name=args.threshold_labels[index-1] if args.threshold_labels else f'Fixed {index}',
                                   output_folder=folder, **fixed_metrics(samples, threshold)))
        with (run_dir / 'fixed_thresholds.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fixed_rows[0]))
            writer.writeheader()
            writer.writerows(fixed_rows)
        best_summary = json.loads((run_dir / 'best/metrics.json').read_text())
        best = best_summary.get('best')
        if best is not None:
            import matplotlib
            matplotlib.use('Agg')
            from matplotlib import pyplot as plt
            auroc, curve = threshold_sweep(samples)
            fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')
            try:
                ax.plot([r['fpr'] for r in curve], [r['recall'] for r in curve], label=f'ROC AUROC={auroc:.4f}')
                ax.plot([0, 1], [0, 1], '--', color='gray')
                points = [('Best ' + args.criterion, best)] + [(r['threshold_name'], r) for r in fixed_rows]
                for title, point in points:
                    precision = 'N/A' if point['precision'] is None else f"{point['precision']:.4f}"
                    label = f"{title}: T={point['threshold']:.10g}, P={precision}, R={point['recall']:.4f}"
                    ax.scatter(point['fpr'], point['recall'], label=label, s=65, marker='*' if title.startswith('Best') else 'o')
                ax.set(xlabel='False Positive Rate', ylabel='Recall', title=args.model + ' / all thresholds', xlim=(-.03,1.03), ylim=(-.03,1.03))
                ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)
                ax.grid(alpha=.25)
                fig.savefig(run_dir / 'roc_all_thresholds.png', dpi=200)
                fig.savefig(run_dir / 'roc_all_thresholds.svg')
            finally:
                plt.close(fig)
        print(f'\n模型：{args.model}\n結果：{run_dir.resolve()}')
        print((run_dir / 'best/metrics.txt').read_text(encoding='utf-8'))
        for row in fixed_rows:
            print((run_dir / row['output_folder'] / 'metrics.txt').read_text(encoding='utf-8'))
        if args.result_file:
            args.result_file.write_text(str(run_dir.resolve()), encoding='utf-8')
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'ERROR：{error}\n')


if __name__ == '__main__':
    main()
