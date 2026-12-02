"""Run the factory workflow and persist/reuse a model-bound Median + 3 Sigma threshold."""
from pathlib import Path
import argparse
import datetime as dt
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_record(record, context):
    if record.get('schema_version') != 1 or record.get('formula') != 'median + 3 * std(ddof=0)':
        raise ValueError('Unknown threshold record format; use calibrate to regenerate')
    threshold = record.get('threshold')
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Saved threshold must be a finite nonnegative number')
    if record.get('context') != context:
        raise ValueError('Model, backbone, category or scoring configuration changed; use calibrate to regenerate')
    return float(threshold)


def applied_threshold_argument(value):
    # Existing shell parser accepts decimal notation, not 1e-07.
    return format(Decimal.from_float(float(value)), 'f')


def checkpoint_for(args):
    if args.checkpoint:
        checkpoint = Path(args.checkpoint).resolve()
    else:
        meta = ROOT / 'datasets' / f'wafer_{args.dataset}_{args.layer}_4shot' / 'train_meta_wafer.json'
        data = json.loads(meta.read_text(encoding='utf-8'))
        checkpoint = Path(data['ckpt_files'][0]).resolve()
    if not checkpoint.is_file() or not re.fullmatch(r'train-step\d+\.pth\.tar', checkpoint.name):
        raise ValueError(f'Expected existing train-step*.pth.tar: {checkpoint}')
    # The inference shell derives DATA_NAME and DIY_NAME from this layout.
    if 'logs' not in checkpoint.parts:
        raise ValueError('Checkpoint must be inside logs/<DATA_NAME>/<MODEL_DIR>/')
    return checkpoint


def run_stage(command, env, log):
    print('\n[EXEC] ' + ' '.join(str(x) for x in command), flush=True)
    with log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, start_new_session=True)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                stream.write(line)
                stream.flush()
            status = process.wait()
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if status:
        raise RuntimeError(f'Stage failed (exit {status}); see {log}')


def execute(args):
    for name in [args.dataset, args.layer]:
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in {'.', '..'}:
            raise ValueError('Dataset/layer identifiers may contain letters, numbers, _, - and .')
    pool = Path(args.pool).resolve()
    if not pool.is_dir():
        raise ValueError(f'Inference/calibration pool missing: {pool}')
    if args.mode == 'all' and not Path(args.train_pool).is_dir():
        raise ValueError(f'Training pool missing: {args.train_pool}')
    backbone = Path(os.environ.get('COMPANY_DINO_CKPT') or os.environ.get('FAB_LOCAL_DINO_CKPT')
                    or '/workspace/model_weight/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth').resolve()
    if not backbone.is_file():
        raise ValueError(f'Set COMPANY_DINO_CKPT to the local DINOv3 weight: {backbone}')
    output = ROOT / 'wafer_escape_results' / args.dataset / args.layer
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another pipeline is using this training batch/layer')
        now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
        run = output / 'pipeline_runs' / now
        run.mkdir(parents=True)
        env = os.environ.copy()
        env.update(COMPANY_DINO_CKPT=str(backbone), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        if args.mode == 'all':
            for stage, script in [('golden', 'run_1_auto_golden.sh'), ('training', 'run_2_train_fab_no_gt.sh')]:
                run_stage(['bash', str(ROOT / script), args.dataset, args.layer, str(Path(args.train_pool).resolve())],
                          env, run / f'{stage}.log')
        checkpoint = checkpoint_for(args)
        category = re.sub(r'[^A-Za-z0-9_.-]', '_', pool.name)
        record_path = Path(args.threshold_file).resolve() if args.threshold_file else output / 'thresholds' / category / 'median_3sigma.json'
        code_files = ['run_inside_infer_eval_old.sh', '3_infer_fab_no_gt_old.py', 'foundad/main.py',
                      'foundad/src/AD.py', 'foundad/src/foundad.py']
        context = {
            'checkpoint_sha256': sha256(checkpoint), 'backbone_sha256': sha256(backbone),
            'scoring_code': {name: sha256(ROOT / name) for name in code_files},
            'wafer_edge_mode': env.get('WAFER_EDGE_MODE', 'auto'), 'pool_category': pool.name,
        }
        calibrate = args.mode == 'calibrate' or (args.mode == 'all' and not record_path.exists())
        if calibrate:
            value = 0.0
            env.update(THRESH_MODE='auto', SIGMA_K='3')
            print(f'Calibration: Median + 3 Sigma; pool={pool}', flush=True)
        else:
            if not record_path.is_file():
                raise ValueError(f'No saved threshold: {record_path}; first use all or calibrate')
            record = json.loads(record_path.read_text(encoding='utf-8'))
            value = validate_record(record, context)
            env.update(THRESH_MODE='fixed', SIGMA_K='3')
            print(f'Reuse fixed threshold: {value:.17g} from {record_path}', flush=True)
        pointer = run / 'inference_result.json'
        env['FAB_INFERENCE_RESULT_FILE'] = str(pointer)
        run_stage(['bash', str(ROOT / 'run_inside_infer_eval_old.sh'), str(pool), str(checkpoint),
                   applied_threshold_argument(value)], env, run / 'inference.log')
        result = json.loads(pointer.read_text(encoding='utf-8'))
        if Path(result['pool']).resolve() != pool or Path(result['checkpoint']).resolve() != checkpoint:
            raise ValueError('Inference result does not match requested pool/checkpoint')
        stats = json.loads(Path(result['threshold_stats']).read_text(encoding='utf-8'))
        actual = float(stats['effective_threshold'])
        if not math.isfinite(actual) or actual < 0:
            raise ValueError('Inference produced an invalid threshold')
        if calibrate:
            if not stats['sample_count'] or stats['threshold_mode'] != 'auto' or stats['sigma_k'] != 3:
                raise ValueError('Calibration did not use samples and Median + 3 Sigma')
            expected = stats['median'] + 3.0 * stats['std']
            if actual != expected:
                raise ValueError('Applied threshold differs from Median + 3 Sigma')
            record = {'schema_version': 1, 'formula': 'median + 3 * std(ddof=0)',
                      'threshold': actual, 'created_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
                      'context': context, 'checkpoint': str(checkpoint), 'backbone': str(backbone),
                      'calibration_pool': str(pool), 'calibration_stats': stats, 'calibration_result': result}
            if record_path.exists():
                atomic_json(record_path.with_name(f'median_3sigma.previous_{now}.json'),
                            json.loads(record_path.read_text(encoding='utf-8')))
            atomic_json(record_path, record)
        elif actual != float(applied_threshold_argument(value)) or stats['threshold_mode'] != 'fixed':
            raise ValueError('Inference did not apply the saved fixed threshold')
        atomic_json(run / 'pipeline_result.json', {'mode': args.mode, 'calibrated': calibrate,
                    'threshold': actual, 'threshold_file': str(record_path), 'checkpoint': str(checkpoint),
                    'inference': result})
        print(f'\nSUCCESS: threshold={actual:.17g}\nThreshold record: {record_path}\nInference: {result["run_dir"]}\nPipeline log: {run}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    for mode in ['all', 'infer', 'calibrate']:
        sub = subs.add_parser(mode)
        sub.add_argument('dataset', help='Training batch/model identifier (also used for later test batches)')
        sub.add_argument('layer')
        if mode == 'all':
            sub.add_argument('train_pool')
        sub.add_argument('pool', help='Calibration pool initially; future inference pool when reusing')
        sub.add_argument('--threshold-file', help='Optional explicit threshold record path')
        sub.add_argument('--checkpoint', help='Explicit model for infer/calibrate; all uses its training metadata')
    args = parser.parse_args()
    if args.mode == 'all' and args.checkpoint:
        parser.error('all selects its newly trained model; --checkpoint is for infer/calibrate')
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
