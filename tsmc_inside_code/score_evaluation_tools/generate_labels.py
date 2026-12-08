#!/usr/bin/env python
"""從多個已確認正常／異常圖片池生成 labels.csv，可直接對齊排名 CSV 的檔名。"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from score_evaluation_common import EvaluationError, FilenameMatcher, read_csv, image_key

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def save_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def collect_sources(normal_dirs, anomaly_dirs):
    files = {}
    aliases = {}
    pools = {0: set(), 1: set()}
    for label, folders in [(0, normal_dirs), (1, anomaly_dirs)]:
        for raw in folders:
            pool = raw.resolve()
            if not pool.is_dir():
                raise EvaluationError(f'圖片池不存在：{raw}')
            pools[label].add(str(pool))
            found = 0
            for image in sorted(pool.rglob('*')):
                if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                found += 1
                source = image.resolve()
                key = str(source)
                relative = image.relative_to(pool).as_posix()
                if key in files and files[key]['label'] != label:
                    raise EvaluationError(f'同一來源被同時指定正常和異常：{source}')
                files.setdefault(key, dict(filename=key, label=label, source_path=key,
                                           pool_path=str(pool), relative_path=relative))
                aliases.setdefault(key, set()).update([key, relative, pool.name + '/' + relative])
            if not found:
                print(f'WARNING：這包沒有支援的圖片：{pool}', file=sys.stderr)
    if not files:
        raise EvaluationError('所有圖片池合計沒有圖片；正常包與異常包不可同時為 0 或全為空')
    matcher = FilenameMatcher()
    for key, entry in files.items():
        matcher.add(entry, aliases[key])
    return matcher, pools


def generate(args):
    if args.output.suffix.lower() != '.csv':
        raise EvaluationError('--output 必須使用 .csv 副檔名，避免覆蓋原圖或其他檔案')
    if not args.normal_dirs and not args.anomaly_dirs:
        raise EvaluationError('至少指定一包正常或異常圖片；其中一類可以完全不提供')
    matcher, pools = collect_sources(args.normal_dirs, args.anomaly_dirs)
    results = []
    excluded_golden = 0
    if args.ranking_csv:
        if args.output.resolve() == args.ranking_csv.resolve():
            raise EvaluationError('--output 不可覆蓋原始排名 CSV')
        ranking = read_csv(args.ranking_csv, [args.filename_column])
        errors = []
        seen_names = set()
        seen_sources = set()
        for row in ranking:
            if not args.include_golden and row.get('Status', '').strip().upper().startswith('GOLDEN'):
                excluded_golden += 1
                continue
            name = row[args.filename_column].strip()
            try:
                key = image_key(name, 'exact')
                if key in seen_names:
                    raise EvaluationError(f'排名有重複圖片鍵：{name}')
                seen_names.add(key)
                index, entry, method = matcher.lookup(name, args.match)
                if index in seen_sources:
                    raise EvaluationError(f'多列排名對應同一張來源圖片：{name}')
                seen_sources.add(index)
                results.append(dict(filename=name, label=entry['label'], source_path=entry['source_path'],
                                    pool_path=entry['pool_path'], relative_path=entry['relative_path'], match_method=method))
            except EvaluationError as error:
                errors.append(dict(ranking_filename=name, issue=str(error)))
        if errors:
            diagnostics = args.output.with_name(args.output.stem + '.match_errors.csv')
            save_csv(diagnostics, ['ranking_filename', 'issue'], errors)
            raise EvaluationError(f'{len(errors)} 列無法唯一匹配；未寫入／覆蓋 labels.csv。請看 {diagnostics}；例如：{errors[0]["issue"]}')
    else:
        for entry in matcher.entries:
            results.append(dict(filename=entry['source_path'], label=entry['label'], source_path=entry['source_path'],
                                pool_path=entry['pool_path'], relative_path=entry['relative_path'], match_method='source_path'))
    if not results:
        raise EvaluationError('沒有要輸出的標籤列；排名可能為空或全部為排除的 Golden')
    if any(args.output.resolve() == Path(row['source_path']).resolve() for row in results):
        raise EvaluationError('--output 不可覆蓋來源圖片')
    save_csv(args.output, ['filename', 'label', 'source_path', 'pool_path', 'relative_path', 'match_method'], results)
    summary = {'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
               'normal_dirs': sorted(pools[0]), 'anomaly_dirs': sorted(pools[1]),
               'scanned_images': len(matcher.entries), 'output_labels': len(results),
               'normal_labels': sum(row['label'] == 0 for row in results),
               'anomaly_labels': sum(row['label'] == 1 for row in results),
               'ranking_csv': str(args.ranking_csv.resolve()) if args.ranking_csv else None,
               'filename_column': args.filename_column if args.ranking_csv else None,
               'excluded_golden': excluded_golden, 'output': str(args.output.resolve()),
               'match': args.match, 'labels_are_user_confirmed_pool_classes': True}
    args.output.with_name(args.output.stem + '.generation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'正常包：{len(pools[0])}；異常包：{len(pools[1])}')
    print(f"產生 {len(results)} 筆標籤：正常 {summary['normal_labels']}，異常 {summary['anomaly_labels']}")
    print(f'labels CSV：{args.output.resolve()}')
    if args.ranking_csv:
        print('filename 已照排名 CSV 原文寫入；source_path / match_method 保留來源與匹配紀錄。')
    else:
        print('未指定排名表，filename 使用來源完整路徑；評估程式 auto 模式可唯一匹配原檔名。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normal-dirs', nargs='*', action='extend', type=Path, default=[], help='零或多包已確認正常的圖片資料夾，可重複此選項')
    parser.add_argument('--anomaly-dirs', nargs='*', action='extend', type=Path, default=[], help='零或多包已確認異常的圖片資料夾，可重複此選項')
    parser.add_argument('--ranking-csv', type=Path, help='建議指定：直接對齊此排名表的檔名')
    parser.add_argument('--filename-column', default='Original_Filename', help='排名表的檔名欄，優先使用 Original_Filename')
    parser.add_argument('--match', choices=['auto', 'exact', 'basename'], default='auto')
    parser.add_argument('--include-golden', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('labels.csv'))
    args = parser.parse_args()
    try:
        generate(args)
    except (EvaluationError, OSError) as error:
        parser.exit(1, f'ERROR：{error}\n')


if __name__ == '__main__':
    main()
