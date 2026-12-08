#!/usr/bin/env python
"""從分數排名 CSV + 真實標籤評估人工指定 threshold 的 precision/recall。"""
import argparse
from score_evaluation_common import (EvaluationError, common_arguments, load_samples, fixed_metrics,
                                     threshold_sweep, output_folder, write_outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument('--threshold', type=float, required=True, help='人工指定固定 threshold')
    args = parser.parse_args()
    try:
        samples, info = load_samples(args)
        chosen = fixed_metrics(samples, args.threshold)
        summary = dict(info, fixed=chosen)
        curve = None
        if info['normal_count'] and info['anomaly_count']:
            summary['auroc'], curve = threshold_sweep(samples)
        else:
            summary['auroc'] = None
            summary['warning'] = '只有單一真實類別，AUROC 無法定義；仍提供可定義的固定門檻指標。'
        write_outputs(output_folder(args, 'fixed'), summary, samples, chosen, curve)
    except (EvaluationError, OSError) as error:
        parser.exit(1, f'ERROR：{error}\n')


if __name__ == '__main__':
    main()
