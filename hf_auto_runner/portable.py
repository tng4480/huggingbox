"""Offline entrypoint shipped with an exported HuggingBox training job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from . import classification, lab

TASKS = {'text-generation': lab, 'text-classification': classification}
PARAMS = {
    'steps', 'max_length', 'rank', 'layers', 'seed', 'split_seed', 'max_tokens',
    'batch_size', 'eval_every', 'validation_limit', 'learning_rate', 'training_method',
}


def read_job(directory):
    """Allow only data and explicit hyperparameters. Paths are CLI arguments."""
    path = directory / 'job.json'
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 18_000_000:
        raise ValueError('Expected a regular job.json file of at most 18 MB.')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    checksum = directory / 'JOB.sha256'
    if checksum.is_symlink() or not checksum.is_file() or checksum.stat().st_size > 100:
        raise ValueError('Expected JOB.sha256 alongside job.json.')
    if checksum.read_text(encoding='ascii').strip() != digest:
        raise ValueError('Job checksum differs. Restore the original job.json.')
    job = json.loads(raw)
    if job.get('schema') != 1 or job.get('task') not in TASKS:
        raise ValueError('Expected a HuggingBox text training job.')
    fields = {'schema', 'task', 'dataset', 'model_sha256', 'split_id'}
    if set(job) - PARAMS - fields:
        raise ValueError('Unexpected job fields.')
    if not isinstance(job['dataset'], str) or len(job['dataset'].encode()) > 8_000_000:
        raise ValueError('Dataset must be a JSONL string up to 8 MB.')
    return job, digest


def run(directory, model, cpu=False):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', WANDB_DISABLED='true')
    job, digest = read_job(directory)
    import torch
    if not cpu and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable. Check the PyTorch installation or pass --cpu.')
    args = {k: v for k, v in job.items() if k in PARAMS}
    config = lab.parameters(dict(args, task=job['task'], dataset=job['dataset'],
                                 model_path=str(model), backend='torch',
                                 device='cpu' if cpu else 'auto'))
    config.update(expected_model_sha256=job.get('model_sha256'),
                  expected_split_id=job.get('split_id'))
    runner = TASKS[job['task']]
    output = directory / 'output'
    output.mkdir(mode=0o700, exist_ok=False)
    started = time.monotonic()
    manifest = runner.train(config, output)['manifest']
    evaluation = runner.evaluate({'run_path': str(output), 'device': config['device'],
                                  'max_tokens': config['max_tokens']}, output)
    report = {
        'schema': 1, 'job_id': digest, 'task': job['task'],
        'model_sha256': manifest['model']['sha256'], 'split_id': manifest['split_id'],
        'device': 'cpu' if cpu else 'cuda', 'steps': config['steps'],
        'seconds': round(time.monotonic() - started, 3),
        'test_count': len(evaluation['rows']),
        'base': evaluation['scores']['base'], 'trained': evaluation['scores']['adapter'],
    }
    # Exclude local paths, prompts, outputs, weights and executable files.
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path, help='Local base checkpoint folder')
    parser.add_argument('--cpu', action='store_true', help='Allow slow CPU training instead of CUDA')
    args = parser.parse_args()
    try:
        report = run(Path(__file__).resolve().parents[1], args.model.resolve(strict=True), args.cpu)
    except FileExistsError as error:
        raise SystemExit('Output already exists. Move it before starting a new run.') from error
    print(f"Finished {report['steps']} steps. Return output/report.json to HuggingBox.")


if __name__ == '__main__':
    main()
