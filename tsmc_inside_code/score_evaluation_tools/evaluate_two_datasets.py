#!/usr/bin/env python
"""dataset1 選最佳切點，再將同一切點固定於全異常 dataset2。"""
import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--normal-csv', nargs='+', required=True, type=Path)
    p.add_argument('--anomaly-csv', nargs='+', required=True, type=Path)
    p.add_argument('--dataset2-csv', nargs='+', required=True, type=Path)
    p.add_argument('--threshold', nargs='+', required=True)
    p.add_argument('--threshold-labels', nargs='+')
    p.add_argument('--criterion', choices=['f1', 'youden'], default='f1')
    p.add_argument('--output-dir', required=True, type=Path)
    a = p.parse_args()
    try:
        from score_evaluation_common import parse_threshold_values
        a.threshold = parse_threshold_values(a.threshold)
        if a.threshold_labels and len(a.threshold_labels) != len(a.threshold):
            raise ValueError('threshold-labels 數量必須與 threshold 一致')
        for path in a.normal_csv + a.anomaly_csv + a.dataset2_csv:
            if not path.is_file():
                raise ValueError(f'排名 CSV 不存在，請填寫實際路徑：{path}')
        if not all(math.isfinite(t) for t in a.threshold):
            raise ValueError('threshold 必須是有限數值')
        if set(x.resolve() for x in a.dataset2_csv) & set(x.resolve() for x in a.normal_csv + a.anomaly_csv):
            raise ValueError('dataset1 與 dataset2 不可指定同一份 CSV')
        output = a.output_dir / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        output.mkdir(parents=True, exist_ok=False)
        runner = str(Path(__file__).with_name('evaluate_model_pools.py'))
        pointer1, pointer2 = output / 'dataset1_result.txt', output / 'dataset2_result.txt'
        subprocess.run([sys.executable, runner, '--model', a.model, '--normal-csv', *map(str,a.normal_csv),
                        '--anomaly-csv', *map(str,a.anomaly_csv), '--threshold', *map(str,a.threshold),
                        '--criterion', a.criterion, '--output-dir', str(output/'dataset1'), '--result-file', str(pointer1),
                        *(['--threshold-labels', *a.threshold_labels] if a.threshold_labels else [])], check=True)
        first = Path(pointer1.read_text())
        data = json.loads((first/'best/metrics.json').read_text())
        if data.get('best') is None:
            raise ValueError('dataset1 無有效最佳切點，停止 dataset2')
        threshold = data['best']['threshold']
        subprocess.run([sys.executable, runner, '--model', a.model, '--anomaly-csv', *map(str,a.dataset2_csv),
                        '--threshold', str(threshold), '--output-dir', str(output/'dataset2'), '--result-file', str(pointer2)], check=True)
        second = Path(pointer2.read_text())
        transfer = dict(model=a.model, criterion=a.criterion, threshold=threshold,
                        dataset1_best=data['best'], dataset2_fixed=json.loads((second/'fixed/metrics.json').read_text())['fixed'],
                        dataset1_result=str(first), dataset2_result=str(second))
        (output/'threshold_transfer.json').write_text(json.dumps(transfer,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'完成：{a.model}，沿用 threshold={threshold!r}；結果：{output.resolve()}')
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        p.exit(1, f'ERROR：{e}\n')


if __name__ == '__main__':
    main()
