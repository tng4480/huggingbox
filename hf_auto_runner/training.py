"""Shared split provenance and bounded PyTorch training loop.

Keep torch imports lazy: dataset validation also runs without an ML runtime.
"""

import hashlib
import json
import math
from pathlib import Path
import random
import time


def split_metadata(splits, seed):
    """Identify the contents of each split, not its file location or row order."""

    def row_id(row):
        data = {k: v for k, v in row.items() if k != 'image' or 'sha256' not in row}
        return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).digest()

    def fingerprint(rows):
        return hashlib.sha256(b''.join(sorted(row_id(row) for row in rows))).hexdigest()

    ids = {name: fingerprint(rows) for name, rows in splits.items()}
    return {
        'split_seed': seed,
        'split_id': hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest(),
        'split_hashes': ids,
        'split_counts': {name: len(rows) for name, rows in splits.items()},
    }


def verify_inputs(config, model_id, provenance):
    dataset_id = hashlib.sha256(config['dataset'].encode()).hexdigest()
    checks = [
        ('expected_model_sha256', model_id['sha256'], 'base model'),
        ('expected_dataset_sha256', dataset_id, 'dataset'),
        ('expected_split_id', provenance['split_id'], 'dataset split'),
    ]
    for key, actual, name in checks:
        expected = config.get(key)
        if expected is not None and expected != actual:
            raise ValueError(
                f'The {name} changed since the original run. Restore it or start a new experiment.'
            )
    return dataset_id


def check_test_rows(rows, manifest):
    stored = manifest.get('split_hashes', {}).get('test')
    if stored and split_metadata({'test': rows}, None)['split_hashes']['test'] != stored:
        raise ValueError(
            'The held-out examples have changed since training. Restore the original test set.'
        )


def summary(manifest):
    keys = (
        'split_seed',
        'split_id',
        'split_counts',
        'best_step',
        'best_val_loss',
        'device',
        'selection_count',
        'full_val_loss',
        'completed_steps',
        'continuation',
    )
    return {key: manifest[key] for key in keys if key in manifest}


def torch_device(request='auto'):
    import torch

    if request == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if request == 'cpu':
        return 'cpu'
    if request == 'mps' and torch.backends.mps.is_available():
        return 'mps'
    raise ValueError('The requested device is unavailable. Select Auto or CPU.')


def batches(rows, size, seed, start):
    """Shuffle once per epoch. Derive position from completed steps on resume."""
    count = math.ceil(len(rows) / size)
    epoch, offset = divmod(start, count)
    while True:
        order = list(rows)
        random.Random(seed + epoch).shuffle(order)
        for index in range(offset * size, len(rows), size):
            yield order[index : index + size]
        epoch += 1
        offset = 0


def _save_state(folder, params, optimizer, completed, device):
    """One atomic, pickle-free snapshot. Save trainable LoRA weights only."""
    import torch
    from safetensors.torch import save_file

    tensors = {'cpu_rng': torch.get_rng_state(), 'completed': torch.tensor(completed)}
    if device != 'cpu':
        tensors['device_rng'] = getattr(torch, device).get_rng_state()
    for name, param in params.items():
        tensors['weight/' + name] = param.detach().contiguous()
        for key, value in optimizer.state[param].items():
            tensors[key + '/' + name] = value.contiguous()
    folder.mkdir(exist_ok=True)
    tmp = folder / 'last.tmp'
    save_file(tensors, str(tmp))
    tmp.replace(folder / 'last.safetensors')


def _restore_state(path, params, optimizer, device):
    import torch
    from safetensors.torch import load_file

    tensors = load_file(str(path), device='cpu')
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(tensors['weight/' + name])
            # Unused modules may have received no gradients yet.
            if 'step/' + name in tensors:
                optimizer.state[param] = {
                    'step': tensors['step/' + name],
                    'exp_avg': tensors['exp_avg/' + name].to(device),
                    'exp_avg_sq': tensors['exp_avg_sq/' + name].to(device),
                }
    torch.set_rng_state(tensors['cpu_rng'])
    if device != 'cpu':
        getattr(torch, device).set_rng_state(tensors['device_rng'])
    return int(tensors['completed'])


def memory_stats(torch, device):
    if device == 'cuda':
        return {'peak_memory': torch.cuda.max_memory_allocated() / 1e9, 'memory_source': 'CUDA allocated'}
    if device == 'mps' and hasattr(torch.mps, 'current_allocated_memory'):
        return {'current_memory': torch.mps.current_allocated_memory() / 1e9, 'memory_source': 'MPS allocated'}
    try:
        import resource
        import sys
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {'peak_memory': rss * (1 if sys.platform == 'darwin' else 1024) / 1e9, 'memory_source': 'process RSS'}
    except (ImportError, OSError):
        return {}


def optimize(model, config, splits, loss, save_best, emit, *, frozen=None, state_dir=None):
    """loss(batch) returns mean loss and its normalization count (examples or tokens)."""
    import torch

    device = str(next(model.parameters()).device).split(':')[0]
    params = {key: p for key, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=config['learning_rate'])
    offset = 0
    if state_dir and config.get('resume_path'):
        previous = Path(config['resume_path']) / 'training-state' / 'last.safetensors'
        if previous.is_file():
            offset = _restore_state(previous, params, optimizer, device)
            emit('phase', message=f'Restored optimizer, weights and data position at step {offset}.')
    size = config['batch_size']
    train = batches(splits['train'], size, config['seed'], offset)
    valid = splits['valid']
    selection = valid[: config['validation_limit']]

    best = float('inf')
    seen = 0
    started = time.perf_counter()
    for step in range(1, config['steps'] + 1):
        model.train()
        if frozen is not None:
            frozen.eval()
        batch = next(train)
        value, _ = loss(batch)
        if not torch.isfinite(value):
            raise ValueError('Training produced non-finite loss. Lower the learning rate.')
        value.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        seen += len(batch)
        elapsed = max(time.perf_counter() - started, 1e-6)
        emit(
            'metric',
            iteration=step,
            train_loss=float(value.detach()),
            examples_per_second=seen / elapsed,
            eta_seconds=elapsed / step * (config['steps'] - step),
            examples_seen=seen,
            **memory_stats(torch, device),
        )
        if step % config['eval_every'] == 0 or step == config['steps']:
            score = validation_loss(model, selection, size, loss)
            emit('validation', iteration=step, val_loss=score, examples=len(selection))
            if score < best:
                best = score
                best_step = step
                save_best()
            if state_dir:
                _save_state(state_dir, params, optimizer, offset + step, device)

    return {
        'best_step': best_step,
        'best_val_loss': best,
        'completed_steps': offset + config['steps'],
        'selection_count': len(selection),
        'device': device,
    }


def full_validation(model, config, splits, loss, stats, emit):
    """Report the selected checkpoint on all validation rows, without using test data."""
    rows = splits['valid']
    if stats['selection_count'] == len(rows):
        stats['full_val_loss'] = stats['best_val_loss']
        return
    stats['full_val_loss'] = validation_loss(model, rows, config['batch_size'], loss)
    emit(
        'full_validation', iteration=stats['best_step'], val_loss=stats['full_val_loss'], examples=len(rows)
    )


def validation_loss(model, rows, size, loss):
    import torch

    model.eval()
    total = weight = 0
    with torch.no_grad():
        for i in range(0, len(rows), size):
            value, n = loss(rows[i : i + size])
            total += float(value) * n
            weight += n
    if not math.isfinite(total) or weight <= 0:
        raise ValueError('Non-finite validation loss. Lower the learning rate.')
    return total / weight
