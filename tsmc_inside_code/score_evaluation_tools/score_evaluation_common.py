"""Shared image-level anomaly-score evaluation utilities; matplotlib is used only for ROC plots."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
import re
from pathlib import Path
from fractions import Fraction


class EvaluationError(ValueError):
    pass


def common_arguments(parser):
    parser.add_argument('csv', type=Path, help='分數排名 CSV')
    parser.add_argument('--score-column', default='Max_Score')
    parser.add_argument('--filename-column', default='Original_Filename')
    parser.add_argument('--label-column', default='anomaly', help='排名 CSV 自帶的真實標籤欄位（0/1）')
    parser.add_argument('--labels-csv', type=Path, help='另外提供真實標籤 CSV；預設欄位 filename,label')
    parser.add_argument('--labels-key-column', default='filename')
    parser.add_argument('--labels-value-column', default='label')
    parser.add_argument('--match', choices=['auto', 'exact', 'basename'], default='auto', help='auto 優先原名，再唯一檔名及已知 Rank 前綴；重名會報錯')
    parser.add_argument('--include-golden', action='store_true', help='預設排除 Status 以 GOLDEN 開頭的訓練參考圖')
    parser.add_argument('--output-dir', type=Path, help='輸出目錄；未指定則在 CSV 旁建立含時間戳的新目錄')
    parser.add_argument('--no-plot', action='store_true', help='不畫 ROC 圖；適用未安裝 matplotlib 的純數值環境')


def read_csv(path, columns):
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise EvaluationError(f'{path}：缺少欄位名稱或欄位重複')
            missing = set(columns) - set(reader.fieldnames)
            if missing:
                raise EvaluationError(f'{path}：缺少欄位 {", ".join(sorted(missing))}')
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise EvaluationError(f'無法讀取 {path}：{error}') from error
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise EvaluationError(f'{path}：有欄位數不符的資料列')
    return rows


def label_value(value):
    text = str(value).strip().casefold()
    if text in {'0', '0.0', 'normal', 'good', '正常'}:
        return 0
    if text in {'1', '1.0', 'anomaly', 'abnormal', 'bad', 'defective', '異常', '瑕疵'}:
        return 1
    raise EvaluationError(f'無法辨識真實標籤 {value!r}，請使用 0=正常、1=異常；不可使用模型判定 Status')


def image_key(value, mode):
    text = str(value).strip().replace('\\', '/')
    if not text:
        raise EvaluationError('檔名／匹配鍵不可為空')
    return text.rsplit('/', 1)[-1] if mode == 'basename' else text


def remove_rank_prefix(name):
    text = image_key(name, 'exact')
    parent, separator, basename = text.rpartition('/')
    # Only known prefixes, never a broad replacement of the word Rank.
    pattern = r'^Rank\d+_Score[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?_(?:Box\d+_)?(.+)$'
    match = re.fullmatch(pattern, basename, flags=re.IGNORECASE)
    if match is None:
        match = re.fullmatch(r'Rank\d+_(.+)', basename, flags=re.IGNORECASE)
    if match is None:
        return text
    return (parent + separator if separator else '') + match.group(1)


class FilenameMatcher:
    """Resolve only unique aliases, preserving an exact original name before fallbacks."""
    def __init__(self):
        self.entries = []
        self.exact = {}
        self.basenames = {}
        self.flattened = {}

    def add(self, entry, aliases):
        index = len(self.entries)
        self.entries.append(entry)
        for alias in set(image_key(a, 'exact') for a in aliases if a):
            self.exact.setdefault(alias, set()).add(index)
            self.basenames.setdefault(image_key(alias, 'basename'), set()).add(index)
            # Existing inference replaces path separators with __ for output images.
            self.flattened.setdefault(alias.replace('/', '__'), set()).add(index)
        return index

    def lookup(self, name, mode='auto'):
        key = image_key(name, 'exact')
        stripped = remove_rank_prefix(key)
        if mode == 'exact':
            attempts = [('exact', self.exact, key)]
        elif mode == 'basename':
            attempts = [('basename', self.basenames, image_key(key, 'basename'))]
        else:
            attempts = [('exact', self.exact, key),
                        ('basename', self.basenames, image_key(key, 'basename'))]
        for method, mapping, candidate in attempts:
            ids = mapping.get(candidate, set())
            if ids:
                return self.unique(name, ids, method)
        if mode == 'auto' and stripped != key:
            matches = {}
            for method, mapping, candidate in [
                ('rank_prefix+exact', self.exact, stripped),
                ('rank_prefix+basename', self.basenames, image_key(stripped, 'basename')),
                ('rank_prefix+flattened_path', self.flattened, image_key(stripped, 'basename')),
            ]:
                for index in mapping.get(candidate, set()):
                    matches.setdefault(index, method)
            if matches:
                return self.unique(name, set(matches), '+'.join(sorted(set(matches.values()))))
        raise EvaluationError(f'找不到 {name!r} 的真實標籤／來源圖片；自訂合併改名需保留原名對照')

    def unique(self, name, ids, method):
        if len(ids) > 1:
            examples = [self.entries[i].get('source_path') or self.entries[i]['filename'] for i in sorted(ids)[:5]]
            raise EvaluationError(f'檔名 {name!r} 匹配到多個來源，不能自動決定標籤：{examples}')
        index = next(iter(ids))
        return index, self.entries[index], method


def label_aliases(row, primary):
    aliases = [primary, row.get('source_path')]
    if row.get('relative_path') and row.get('pool_path'):
        pool_name = image_key(row['pool_path'], 'basename')
        aliases.append(pool_name + '/' + image_key(row['relative_path'], 'exact'))
    return [alias for alias in aliases if alias]


def load_samples(args):
    if args.labels_csv is None and args.label_column.casefold() == 'status':
        raise EvaluationError('Status 是模型推論結果，不能當作真實標籤；請提供 anomaly 或 --labels-csv')
    required = [args.filename_column, args.score_column]
    if args.labels_csv is None:
        required.append(args.label_column)
    try:
        rows = read_csv(args.csv, required)
    except EvaluationError as error:
        if args.labels_csv is None:
            raise EvaluationError(f'{error}\n排名表若沒有真實標籤，請加 --labels-csv 標籤.csv（filename,label）') from error
        raise
    excluded = 0
    samples = []
    seen = set()
    for number, row in enumerate(rows, 2):
        if not args.include_golden and row.get('Status', '').strip().upper().startswith('GOLDEN'):
            excluded += 1
            continue
        name = row[args.filename_column].strip()
        key = image_key(name, args.match)
        if key in seen:
            raise EvaluationError(f'排名 CSV 有重複匹配鍵 {key!r}，不可重複計入')
        seen.add(key)
        try:
            score = float(row[args.score_column])
        except (TypeError, ValueError) as error:
            raise EvaluationError(f'第 {number} 行分數不是數字') from error
        if not math.isfinite(score):
            raise EvaluationError(f'第 {number} 行分數不是有限數值')
        sample = {'filename': name, 'key': key, 'score': score}
        if args.labels_csv is None:
            sample.update(label=label_value(row[args.label_column]), matched_label_filename=name,
                          matched_source_path='', match_method='inline_label')
        samples.append(sample)
    if not samples:
        raise EvaluationError('沒有可評估的圖片列（CSV 為空，或全部為排除的 Golden）')
    if args.labels_csv:
        matcher = FilenameMatcher()
        label_keys = set()
        for row in read_csv(args.labels_csv, [args.labels_key_column, args.labels_value_column]):
            primary = image_key(row[args.labels_key_column], 'exact')
            duplicate_key = image_key(primary, 'basename' if args.match == 'basename' else 'exact')
            if duplicate_key in label_keys:
                raise EvaluationError(f'標籤 CSV 有重複匹配鍵 {duplicate_key!r}；請使用可區分來源的完整路徑')
            label_keys.add(duplicate_key)
            matcher.add(dict(filename=primary, label=label_value(row[args.labels_value_column]),
                             source_path=row.get('source_path', '')), label_aliases(row, primary))
        used = set()
        errors = []
        for sample in samples:
            try:
                index, entry, method = matcher.lookup(sample['filename'], args.match)
                if index in used:
                    raise EvaluationError(f'{sample["filename"]!r} 與另一列指向相同標籤來源，請檢查重複圖片或 Rank 命名')
                used.add(index)
                sample.update(label=entry['label'], matched_label_filename=entry['filename'],
                              matched_source_path=entry['source_path'], match_method=method)
            except EvaluationError as error:
                errors.append(str(error))
        if errors:
            raise EvaluationError(f'{len(errors)} 張圖片缺少真實標籤或無法唯一匹配：' + '; '.join(errors[:5]))
    return samples, {'input_csv': str(args.csv.resolve()), 'score_column': args.score_column,
                     'comparison': 'score >= threshold => anomaly', 'sample_count': len(samples),
                     'normal_count': sum(s['label'] == 0 for s in samples),
                     'anomaly_count': sum(s['label'] == 1 for s in samples),
                     'excluded_golden': excluded,
                     'labels_source': str(args.labels_csv.resolve()) if args.labels_csv else f'CSV column: {args.label_column}',
                     'match': args.match, 'plot_enabled': not getattr(args, 'no_plot', False)}


def metrics(tp, fp, fn, tn, threshold):
    def ratio(a, b):
        return a / b if b else None
    return {'threshold': threshold, 'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
            'f1': ratio(2 * tp, 2 * tp + fp + fn), 'fpr': ratio(fp, fp + tn),
            'specificity': ratio(tn, tn + fp), 'accuracy': ratio(tp + tn, tp + fp + fn + tn),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'predicted_anomaly_count': tp + fp}


def fixed_metrics(samples, threshold):
    if not math.isfinite(threshold):
        raise EvaluationError('threshold 必須是有限數值')
    tp = fp = fn = tn = 0
    for sample in samples:
        positive = sample['score'] >= threshold
        if sample['label']:
            tp += int(positive)
            fn += int(not positive)
        else:
            fp += int(positive)
            tn += int(not positive)
    return metrics(tp, fp, fn, tn, threshold)


def threshold_sweep(samples):
    ordered = sorted(samples, key=lambda s: s['score'], reverse=True)
    positives = sum(s['label'] for s in samples)
    negatives = len(samples) - positives
    if not positives or not negatives:
        raise EvaluationError('計算 AUROC／最佳切點需要同時有真實正常和異常圖片；單一類別請用固定門檻程式')
    upper = math.nextafter(ordered[0]['score'], math.inf)
    curve = [metrics(0, 0, positives, negatives, upper if math.isfinite(upper) else None)]
    tp = fp = area_twice = 0
    i = 0
    while i < len(ordered):
        j = i
        previous_tp, previous_fp = tp, fp
        while j < len(ordered) and ordered[j]['score'] == ordered[i]['score']:
            tp += ordered[j]['label']
            fp += 1 - ordered[j]['label']
            j += 1
        # ROC trapezoidal area; grouping ties avoids arbitrary tie ordering.
        area_twice += (fp - previous_fp) * (tp + previous_tp)
        curve.append(metrics(tp, fp, positives - tp, negatives - fp, ordered[i]['score']))
        i = j
    return area_twice / (2 * positives * negatives), curve


def choose_best(curve, criterion):
    if criterion not in {'f1', 'youden'}:
        raise EvaluationError(f'未知切點標準：{criterion}')
    def value(row):
        if criterion == 'f1':
            denominator = 2 * row['tp'] + row['fp'] + row['fn']
            return Fraction(2 * row['tp'], denominator) if denominator else Fraction(0)
        return Fraction(row['tp'], row['tp'] + row['fn']) - Fraction(row['fp'], row['fp'] + row['tn'])
    candidates = [row for row in curve if row['threshold'] is not None]
    # Candidates are in decreasing threshold order; equal optima keep the higher threshold.
    return max(candidates, key=value)


def decimal_text(value):
    return format(Decimal(str(value)), 'f')


def format_metric(value):
    return 'N/A（分母為 0，無法定義）' if value is None else f'{value:.6f}'


def output_folder(args, mode):
    if args.output_dir:
        folder = args.output_dir
    else:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
        folder = args.csv.resolve().parent / 'score_evaluation' / f'{args.csv.stem}_{mode}_{stamp}'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_roc_plot(folder, summary, curve, chosen):
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
    except ImportError as error:
        raise EvaluationError('畫 ROC 圖需要 matplotlib；請使用已安裝環境，或加 --no-plot 僅輸出數值') from error
    x = [row['fpr'] for row in curve]
    y = [row['recall'] for row in curve]
    figure, axis = plt.subplots(figsize=(7.5, 6.5), layout='constrained')
    try:
        axis.plot(x, y, color='#1769aa', linewidth=2, label=f"ROC (AUROC = {summary['auroc']:.4f})")
        axis.plot([0, 1], [0, 1], '--', color='#888888', linewidth=1, label='Random ranking')
        if chosen is not None:
            label = ('Best ' + summary['criterion'].upper()) if 'criterion' in summary else 'Fixed threshold'
            label += f" = {decimal_text(chosen['threshold'])}"
            label += f"\nPrecision = {format_metric(chosen['precision']).split('（')[0]}, Recall = {chosen['recall']:.4f}"
            axis.scatter([chosen['fpr']], [chosen['recall']], s=70, color='#d1495b', zorder=4, label=label)
        axis.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025), xlabel='False Positive Rate (1 - Specificity)',
                 ylabel='True Positive Rate (Recall)', title='Image-level Anomaly Detection ROC')
        axis.set_aspect('equal', adjustable='box')
        axis.grid(alpha=0.22)
        axis.legend(loc='lower right', fontsize=9)
        axis.text(0.04, 0.96, f"N = {summary['sample_count']} | Normal = {summary['normal_count']} | Anomaly = {summary['anomaly_count']}",
                  transform=axis.transAxes, fontsize=9, va='top', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        figure.savefig(folder / 'roc_curve.png', dpi=200)
        figure.savefig(folder / 'roc_curve.svg')
    finally:
        plt.close(figure)


def write_outputs(folder, summary, samples, chosen, curve=None):
    has_roc = summary.get('auroc') is not None and summary.get('plot_enabled', True)
    if not has_roc:
        for name in ['roc_curve.png', 'roc_curve.svg']:
            (folder / name).unlink(missing_ok=True)
    # An explicit output directory may be reused; do not leave stale results for an unavailable cut point.
    if chosen is None:
        (folder / 'predictions.csv').unlink(missing_ok=True)
    if curve is None:
        (folder / 'threshold_sweep.csv').unlink(missing_ok=True)
    (folder / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    lines = ['圖片級 Anomaly Score 評估', f"CSV：{summary['input_csv']}",
             f"分數欄位：{summary['score_column']}",
             f"樣本：{summary['sample_count']}（正常 {summary['normal_count']}、異常 {summary['anomaly_count']}）",
             f"排除 Golden：{summary['excluded_golden']}", '判定：score >= threshold 為異常']
    if 'auroc' in summary:
        lines.append(f"AUROC：{format_metric(summary['auroc'])}")
    lines.append('ROC 圖：roc_curve.png / roc_curve.svg' if has_roc else 'ROC 圖：未產生（單一類別或指定 --no-plot）')
    if 'criterion' in summary:
        lines.append(f"最佳標準：{summary['criterion']}；同分選較高 threshold")
        lines.append('此最佳點由本 CSV 標籤選出，屬同資料集最佳結果；應以獨立資料驗證。')
    if chosen is None:
        lines += ['最佳 Threshold：N/A（只有單一真實類別，無法選取可靠切點）',
                  'Precision／Recall：未指定切點；請使用 evaluate_fixed_threshold.py 評估固定值。']
    else:
        lines += [f"Threshold：{decimal_text(chosen['threshold'])}",
              f"Precision：{format_metric(chosen['precision'])}",
              f"Recall：{format_metric(chosen['recall'])}", f"F1：{format_metric(chosen['f1'])}",
              f"TP={chosen['tp']} FP={chosen['fp']} FN={chosen['fn']} TN={chosen['tn']}",
              '評估的是分數切點，非最後紅框／形態學過濾結果；Status 不是真實標籤。']
    if 'warning' in summary:
        lines.append(summary['warning'])
    report = '\n'.join(lines) + '\n'
    (folder / 'metrics.txt').write_text(report, encoding='utf-8')
    with (folder / 'filename_matches.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['ranking_filename', 'matched_label_filename', 'source_path', 'match_method', 'label'])
        writer.writeheader()
        for sample in samples:
            writer.writerow(dict(ranking_filename=sample['filename'], matched_label_filename=sample.get('matched_label_filename', sample['filename']),
                                 source_path=sample.get('matched_source_path', ''), match_method=sample.get('match_method', 'inline_label'), label=sample['label']))
    if chosen is not None:
        with (folder / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=['filename', 'label', 'score', 'threshold', 'predicted_anomaly', 'correct'])
            writer.writeheader()
            for sample in samples:
                predicted = int(sample['score'] >= chosen['threshold'])
                writer.writerow(dict(filename=sample['filename'], label=sample['label'], score=sample['score'],
                                     threshold=chosen['threshold'], predicted_anomaly=predicted, correct=int(predicted == sample['label'])))
    if curve is not None:
        with (folder / 'threshold_sweep.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
            writer.writeheader()
            writer.writerows(curve)
    if has_roc:
        write_roc_plot(folder, summary, curve if curve is not None else threshold_sweep(samples)[1], chosen)
    print(report, end='')
    print(f'輸出目錄：{folder.resolve()}')


def parse_threshold_values(values):
    """接受 JSON 數值陣列或舊有空白分隔參數；不執行輸入文字。"""
    import json
    if len(values) == 1 and values[0].strip().startswith('['):
        parsed = json.loads(values[0])
        if not isinstance(parsed, list) or not parsed:
            raise ValueError('threshold 陣列不可為空')
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in parsed):
            raise ValueError('threshold 陣列只能包含數值')
        result = [float(v) for v in parsed]
    else:
        result = [float(v) for v in values]
    if not result or not all(math.isfinite(v) for v in result):
        raise ValueError('threshold 必須包含至少一個有限數值')
    return result
