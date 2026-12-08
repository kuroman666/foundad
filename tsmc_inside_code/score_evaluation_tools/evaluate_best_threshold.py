#!/usr/bin/env python
"""從分數排名 CSV + 真實標籤計算 AUROC、最佳切點及 precision/recall。"""
import argparse
from score_evaluation_common import (EvaluationError, common_arguments, load_samples, threshold_sweep,
                                     choose_best, output_folder, write_outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument('--criterion', choices=['f1', 'youden'], default='f1',
                        help='最佳切點：f1=F1最大；youden=TPR-FPR最大；同分選較高threshold')
    args = parser.parse_args()
    try:
        samples, info = load_samples(args)
        if not info['normal_count'] or not info['anomaly_count']:
            summary = dict(info, auroc=None, criterion=args.criterion, best=None,
                           warning='只有單一真實類別，AUROC／最佳切點為 N/A；固定切點仍可用另一支程式評估。')
            write_outputs(output_folder(args, 'best'), summary, samples, None)
            return
        auroc, curve = threshold_sweep(samples)
        chosen = choose_best(curve, args.criterion)
        summary = dict(info, auroc=auroc, criterion=args.criterion, best=chosen)
        write_outputs(output_folder(args, 'best'), summary, samples, chosen, curve)
    except (EvaluationError, OSError) as error:
        parser.exit(1, f'ERROR：{error}\n')


if __name__ == '__main__':
    main()
