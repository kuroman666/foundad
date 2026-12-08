#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FoundAD Multi-Inference Results Summary

功能：
1. 一次輸入多個 Inference 結果資料夾
2. 自動尋找 escape_ranking_report.csv
3. 統計 Golden / Normal / Anomaly 張數
4. 讀取實際 Effective Threshold
5. Terminal 印出彙整結果
6. 匯出 CSV

不修改原始推論結果，不重新計算 Threshold。
只使用 Python 標準函式庫。
"""

import argparse
import csv
import re
import sys
from pathlib import Path


REPORT_NAME = "escape_ranking_report.csv"


def find_report(folder):
    """支援直接指定時間戳記資料夾或其上一層。"""

    folder = Path(folder).expanduser()

    if folder.is_file():
        if folder.name != REPORT_NAME:
            raise ValueError(f"不是 Ranking CSV：{folder}")
        return folder.resolve()

    if not folder.is_dir():
        raise FileNotFoundError(f"找不到資料夾：{folder}")

    direct = folder / REPORT_NAME

    if direct.is_file():
        return direct.resolve()

    # 若輸入的是 inside_no_gt_old_W642_... 上層，
    # 自動選最新時間戳記的一次推論。
    reports = sorted(
        folder.glob(f"*/{REPORT_NAME}")
    )

    if reports:
        return reports[-1].resolve()

    raise FileNotFoundError(
        f"找不到 {REPORT_NAME}：{folder}"
    )


def read_threshold(report):
    """從同資料夾的 TXT 讀取實際門檻。"""

    txt = report.with_suffix(".txt")

    if not txt.is_file():
        return "N/A", "N/A"

    content = txt.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    mode_match = re.search(
        r"Threshold Mode:\s*([A-Za-z_]+)",
        content
    )

    th_match = re.search(
        r"Effective Threshold:\s*([-+]?\d*\.?\d+)",
        content
    )

    mode = mode_match.group(1) if mode_match else "N/A"

    threshold = (
        th_match.group(1)
        if th_match else "N/A"
    )

    return mode, threshold


def summarize(report):
    """依 FoundAD 原始 Status 欄位統計。"""

    with report.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames or "Status" not in reader.fieldnames:
            raise ValueError(
                f"CSV 缺少 Status 欄位：{report}"
            )

        records = list(reader)

    golden = 0
    anomaly = 0
    normal = 0
    unknown = 0

    for item in records:
        status = str(
            item.get("Status", "")
        ).strip().upper()

        if status.startswith("GOLDEN"):
            golden += 1

        elif status == "ANOMALY":
            anomaly += 1

        elif status.startswith("PASS"):
            normal += 1

        else:
            unknown += 1

    total = len(records)
    evaluated = anomaly + normal

    anomaly_rate = (
        anomaly / evaluated * 100
        if evaluated > 0 else 0.0
    )

    mode, threshold = read_threshold(report)

    # 以推論資料夾作為名稱，
    # 例如 inside_no_gt_old_W642_TMQB28_chipping
    parent = report.parent.parent

    if parent.name.startswith("inside_no_gt_old_"):
        dataset = parent.name.removeprefix(
            "inside_no_gt_old_"
        )
    else:
        dataset = report.parent.name

    return {
        "Dataset": dataset,
        "Run": report.parent.name,
        "Threshold_Mode": mode,
        "Effective_Threshold": threshold,
        "Total_Images": total,
        "Golden": golden,
        "Evaluated": evaluated,
        "Anomaly": anomaly,
        "Normal": normal,
        "Unknown": unknown,
        "Anomaly_Rate_Pct": round(anomaly_rate, 2),
        "Report_Path": str(report),
    }


def main():

    parser = argparse.ArgumentParser(
        description="FoundAD 多個 Inference 結果統計"
    )

    parser.add_argument(
        "folders",
        nargs="+",
        help="一個或多個 Inference 結果資料夾"
    )

    parser.add_argument(
        "--output",
        default="inference_summary.csv",
        help="輸出 CSV 路徑"
    )

    args = parser.parse_args()

    results = []
    seen = set()
    errors = []

    for folder in args.folders:
        try:
            report = find_report(folder)

            # 防止同一份 Ranking 被重複計算
            if report in seen:
                print(f"[SKIP] 重複資料：{report}")
                continue

            seen.add(report)
            results.append(summarize(report))

        except Exception as exc:
            errors.append(f"{folder}: {exc}")
            print(f"[ERROR] {folder}: {exc}", file=sys.stderr)

    if not results:
        print("沒有可統計的 Inference 結果")
        sys.exit(1)

    # 終端機統計
    print()
    print("=" * 95)
    print("FoundAD — Multi Inference Summary")
    print("=" * 95)

    print(
        f"{'Dataset':<38} "
        f"{'TH':>8} "
        f"{'Total':>7} "
        f"{'Golden':>7} "
        f"{'Anomaly':>8} "
        f"{'Normal':>8} "
        f"{'Rate':>8}"
    )

    print("-" * 95)

    for item in results:

        print(
            f"{item['Dataset'][:38]:<38} "
            f"{item['Effective_Threshold']:>8} "
            f"{item['Total_Images']:>7} "
            f"{item['Golden']:>7} "
            f"{item['Anomaly']:>8} "
            f"{item['Normal']:>8} "
            f"{item['Anomaly_Rate_Pct']:>7.2f}%"
        )

    sum_total = sum(x["Total_Images"] for x in results)
    sum_golden = sum(x["Golden"] for x in results)
    sum_anomaly = sum(x["Anomaly"] for x in results)
    sum_normal = sum(x["Normal"] for x in results)
    sum_unknown = sum(x["Unknown"] for x in results)

    evaluated = sum_anomaly + sum_normal

    rate = (
        100 * sum_anomaly / evaluated
        if evaluated else 0
    )

    print("-" * 95)

    print(
        f"{'TOTAL':<38} "
        f"{'-':>8} "
        f"{sum_total:>7} "
        f"{sum_golden:>7} "
        f"{sum_anomaly:>8} "
        f"{sum_normal:>8} "
        f"{rate:>7.2f}%"
    )

    print("=" * 95)

    if sum_unknown:
        print(
            f"WARNING: 有 {sum_unknown} 筆未知 Status，"
            "未列入正常或異常統計"
        )

    # 匯出 CSV
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = list(results[0].keys())

    with output.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(results)

        writer.writerow({
            "Dataset": "TOTAL",
            "Total_Images": sum_total,
            "Golden": sum_golden,
            "Evaluated": evaluated,
            "Anomaly": sum_anomaly,
            "Normal": sum_normal,
            "Unknown": sum_unknown,
            "Anomaly_Rate_Pct": round(rate, 2),
        })

    print(f"\nCSV 已輸出：{output.resolve()}")

    if errors:
        print(
            f"注意：有 {len(errors)} 個輸入路徑失敗，"
            "請檢查上方 ERROR 訊息"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()

'''
python summarize_inference_results.py \
  "./wafer_escape_results/inside_no_gt_old_W642_TMQB28_chipping" \
  "./wafer_escape_results/inside_no_gt_old_W646_TMQB28_chipping" \
  "./wafer_escape_results/inside_no_gt_old_W647_TMQB28_chipping"
'''