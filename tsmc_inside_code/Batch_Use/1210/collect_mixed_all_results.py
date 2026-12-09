#!/usr/bin/env python
"""Mixed-all 正在跑或已跑完皆可使用：收已完成結果、dataset1 六包齊就畫 ROC。"""
from pathlib import Path
import sys
import time

# ================= 廠內設定 =================
CODE_DIR=''  # Foundad-main 完整絕對路徑。
MIXEDALL_RUN_DIR=''  # 精確填原本 results_mix_all/模型_層別/run_時間；不要填上層。
MODEL='Mixed-all'
OUTPUT_ROOT=Path(__file__).resolve().parent/'results_mixedall_collection'
WATCH=False  # True：每 30 秒更新，直到全部完成；Ctrl+C 停止收集，不中止原模型。
REFRESH_SECONDS=30
# ============================================


def main():
    if not CODE_DIR or not MIXEDALL_RUN_DIR or not Path(CODE_DIR).is_absolute() or not Path(MIXEDALL_RUN_DIR).is_absolute():
        sys.exit('請填 CODE_DIR 與 MIXEDALL_RUN_DIR 的完整絕對路徑。')
    if REFRESH_SECONDS<5:sys.exit('REFRESH_SECONDS 請設為至少 5 秒。')
    sys.path.insert(0,str(Path(CODE_DIR)/'Batch_Use'))
    from collect_mix_all_completed import collect
    output=OUTPUT_ROOT/Path(MIXEDALL_RUN_DIR).name
    while True:
        try:
            records,statuses=collect(CODE_DIR,MIXEDALL_RUN_DIR,output,MODEL)
            ready=all(r['status']=='completed' for r in records) and all(v['status']=='completed' for v in statuses.values())
            if ready:return 0
        except FileNotFoundError as e:
            print(f'尚未有校準/必要結果：{e}；請查看原本 Mixed-all 的執行 log。',flush=True)
        except (OSError,ValueError,KeyError,TypeError) as e:
            print(f'收集失敗：{e}',flush=True)
            return 1
        if not WATCH:return 2
        print(f'尚未全部完成，{REFRESH_SECONDS} 秒後再查；不啟動新 inference。若原任務已失敗請查看 log。',flush=True)
        time.sleep(REFRESH_SECONDS)


if __name__=='__main__':
    try:sys.exit(main())
    except KeyboardInterrupt:print('\n已停止收集；原本 Mixed-all 任務不受影響。')
