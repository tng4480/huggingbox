"""Task-specific text and image classification training, with frozen test splits."""

from .training import (
    check_test_rows,
    full_validation,
    optimize,
    split_metadata,
    summary,
    torch_device,
    verify_inputs,
)
import json
from pathlib import Path
import random
from .lab import save, digest, identity, emit, parameters

TASKS = ('text-classification', 'image-classification')


def split_dataset(text, task, seed=42):
    if task not in TASKS:
        raise ValueError('Unsupported classification task.')
    groups = {}
    seen = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Expected an object')
            label = row.get('label')
            if not isinstance(label, str) or not label.strip():
                raise ValueError('label must be nonempty text')
            label = label.strip()
            field = 'text' if task == 'text-classification' else 'image'
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'{field} must be nonempty text')
            if field == 'image':
                path = Path(value).expanduser()
                if not path.is_absolute() or not path.is_file():
                    raise ValueError('image must be an existing absolute local path')
                if path.stat().st_size > 30_000_000:
                    raise ValueError('Image exceeds 30 MB')
                value = str(path.resolve())
                key = digest(path)
            else:
                value = value.strip()
                key = ' '.join(value.split()).casefold()
            if key in seen:
                raise ValueError('Duplicate input, including duplicates with conflicting labels')
            seen.add(key)
            groups.setdefault(label, []).append(
                {field: value, 'label': label, **({'sha256': key} if field == 'image' else {})}
            )
        except (ValueError, TypeError, OSError) as error:
            raise ValueError(f'Line {number}: {error}') from error
    if not 2 <= len(groups) <= 100:
        raise ValueError('Provide 2–100 classes.')
    if len(seen) > 10000:
        raise ValueError('Maximum 10,000 examples.')
    splits = {'train': [], 'valid': [], 'test': []}
    rng = random.Random(seed)
    for label, rows in sorted(groups.items()):
        if len(rows) < 6:
            raise ValueError(f'Class {label!r} needs at least 6 distinct examples.')
        rng.shuffle(rows)
        n = max(1, len(rows) // 10)
        splits['test'].extend(rows[:n])
        splits['valid'].extend(rows[n : 2 * n])
        splits['train'].extend(rows[2 * n :])
    for rows in splits.values():
        rng.shuffle(rows)
    return splits, sorted(groups)


def metrics(actual, predicted, labels):
    if not actual or len(actual) != len(predicted):
        raise ValueError('Expected aligned, nonempty predictions.')
    matrix = [[0] * len(labels) for _ in labels]
    for truth, pred in zip(actual, predicted):
        matrix[labels.index(truth)][labels.index(pred)] += 1
    scores = []
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        guessed = sum(row[i] for row in matrix)
        precision = tp / guessed if guessed else 0
        recall = tp / support if support else 0
        scores.append(
            {
                'label': label,
                'support': support,
                'precision': precision,
                'recall': recall,
                'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
            }
        )
    return {
        'accuracy': sum(matrix[i][i] for i in range(len(labels))) / len(actual),
        'macro_f1': sum(s['f1'] for s in scores) / len(scores),
        'labels': labels,
        'confusion_matrix': matrix,
        'per_class': scores,
    }


def capabilities(model_path, task):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoModelForImageClassification

    source = identity(model_path)
    config = AutoConfig.from_pretrained(source['path'], local_files_only=True, trust_remote_code=False)
    cls = (
        AutoModelForSequenceClassification
        if task == 'text-classification'
        else AutoModelForImageClassification
    )
    if type(config) not in cls._model_mapping:
        raise ValueError(
            f'{config.model_type} is not supported for {task}. Select a compatible checkpoint; runnable does not imply trainable.'
        )
    if getattr(config, 'quantization_config', None):
        raise ValueError('Classification training requires non-quantized model weights.')
    return source, cls


def image(row):
    from PIL import Image, ImageOps

    path = Path(row['image'])
    if digest(path) != row['sha256']:
        raise ValueError(f'Image changed since validation: {path.name}')
    with Image.open(path) as im:
        if im.width * im.height > 40_000_000:
            raise ValueError('Image exceeds 40 megapixels')
        return ImageOps.exif_transpose(im).convert('RGB')


def processor_for(path, task):
    from transformers import AutoTokenizer, AutoImageProcessor

    if task == 'text-classification':
        return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    return AutoImageProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_fast=False
    )


def inputs_for(row, processor, task, limit, device):
    if task == 'text-classification':
        values = processor(row['text'], return_tensors='pt', truncation=False)
        if values['input_ids'].shape[1] > limit:
            raise ValueError(
                f'Example exceeds {limit} tokens. Increase the limit or shorten it; no silent truncation.'
            )
    else:
        values = processor(images=image(row), return_tensors='pt')
    return {key: value.to(device) for key, value in values.items()}


def _head_state(model):
    """A frozen backbone can be shared by the baseline and exported classifier."""
    backbone = model.base_model
    frozen = {id(t) for t in (*backbone.parameters(), *backbone.buffers())}
    return {
        name: t.detach().to('cpu', copy=True).contiguous()
        for name, t in model.state_dict(keep_vars=True).items()
        if id(t) not in frozen
    }


def _input_batches(splits, processor, config, device):
    """Bound the preprocessed CPU cache so image datasets cannot exhaust RAM."""
    import torch

    task = config['task']
    cache = {}
    remaining = 64 * 1024**2

    def process(row):
        return inputs_for(row, processor, task, config['max_length'], 'cpu')

    for split in ('valid', 'train', 'test'):
        for row in splits[split]:
            example = process(row)
            size = sum(t.numel() * t.element_size() for t in example.values())
            if split != 'test' and size <= remaining:
                cache[id(row)] = example
                remaining -= size

    def encode(batch):
        items = [cache.get(id(row)) or process(row) for row in batch]
        if len(items) == 1:
            return {k: v.to(device) for k, v in items[0].items()}
        if task == 'text-classification':
            if processor.pad_token_id is None:
                raise ValueError('This tokenizer has no pad token. Choose batch size 1.')
            rows = [{k: v[0] for k, v in item.items()} for item in items]
            return processor.pad(rows, padding=True, return_tensors='pt').to(device)
        return {k: torch.cat([item[k] for item in items]).to(device) for k in items[0]}

    return encode


def train(config, root):
    import torch

    task = config['task']
    parameters(config)
    if config['backend'] != 'torch':
        raise ValueError('Classification training uses PyTorch.')
    if config.get('resume_path'):
        raise ValueError('Classification continuation is not supported yet; start a new run.')
    method = config.get('training_method', 'head')
    if method not in ('head', 'full'):
        raise ValueError('Choose head-only or full fine-tuning.')
    splits, labels = split_dataset(config['dataset'], task, config['split_seed'])
    source, model_cls = capabilities(config['model_path'], task)
    provenance = split_metadata(splits, config['split_seed'])
    dataset_id = verify_inputs(config, source, provenance)
    torch.manual_seed(config['seed'])
    model = model_cls.from_pretrained(
        source['path'],
        local_files_only=True,
        trust_remote_code=False,
        num_labels=len(labels),
        id2label=dict(enumerate(labels)),
        label2id={v: i for i, v in enumerate(labels)},
        ignore_mismatched_sizes=True,
    )
    model.config.problem_type = "single_label_classification"
    backbone = model.base_model
    if backbone is model:
        raise ValueError('This architecture does not expose a separate classifier backbone.')
    backbone_parameters = {id(p) for p in backbone.parameters()}
    # Always initialise a new task head; an existing classifier may use unrelated labels.
    heads = [
        module
        for module in model.modules()
        if any(id(p) not in backbone_parameters for p in module.parameters(recurse=False))
    ]
    if not heads:
        raise ValueError('No trainable classification head found.')
    for module in heads:
        model._init_weights(module)
    for parameter in backbone.parameters():
        parameter.requires_grad_(method == 'full')
    device = torch_device(config['device'])
    model.to(device)
    processor = processor_for(source['path'], task)
    emit('phase', message='Checking all examples before training')
    encode = _input_batches(splits, processor, config, device)
    data = root / 'data'
    data.mkdir(exist_ok=True)
    save(data / 'test.json', splits['test'])
    from collections import Counter

    majority = Counter(row['label'] for row in splits['train']).most_common(1)[0][0]
    manifest = {
        'schema': 2,
        'majority_label': majority,
        'task': task,
        'backend': 'torch',
        'model': source,
        'labels': labels,
        'seed': config['seed'],
        'device': device,
        'training_method': method,
        'status': 'training',
        'settings': {k: v for k, v in config.items() if k != 'dataset'},
        'dataset_sha256': dataset_id,
        **provenance,
        'baseline_storage': method,
        'baseline': 'Pretrained backbone with the same freshly initialised task head, before training.',
    }
    save(root / 'manifest.json', manifest)
    if method == 'head':
        from safetensors.torch import save_file

        (root / 'baseline').mkdir(exist_ok=True)
        save_file(_head_state(model), str(root / 'baseline/model.safetensors'))
    else:
        model.save_pretrained(root / 'baseline', safe_serialization=True)
        processor.save_pretrained(root / 'baseline')
    label_ids = {label: i for i, label in enumerate(labels)}
    best_head = {}

    def loss(batch):
        targets = torch.tensor([label_ids[row['label']] for row in batch], device=device)
        return model(**encode(batch), labels=targets).loss, len(batch)

    def save_best():
        if method == 'head':
            best_head.update(_head_state(model))
        else:
            model.save_pretrained(root / 'model', safe_serialization=True)

    stats = optimize(
        model, config, splits, loss, save_best, emit, frozen=backbone if method == 'head' else None
    )
    if method == 'head':
        model.load_state_dict(best_head, strict=False)
        model.save_pretrained(root / 'model', safe_serialization=True)
    elif stats['selection_count'] < len(splits['valid']) and stats['best_step'] != config['steps']:
        # Release all references to the old backbone before loading the winner.
        del backbone, heads, parameter, module, model
        model = model_cls.from_pretrained(
            root / 'model', local_files_only=True, trust_remote_code=False
        ).to(device)
    full_validation(model, config, splits, loss, stats, emit)
    processor.save_pretrained(root / 'model')
    manifest.update(stats, status='trained')
    save(root / 'manifest.json', manifest)
    return {
        **summary(manifest),
        'task': task,
        'model_path': str(root / 'model'),
        'manifest': manifest,
        'message': 'Best validation classifier saved with labels and preprocessing. Evaluate it on held-out examples.',
    }


def evaluate(config, root):
    import torch

    source = Path(config['run_path'])
    manifest = json.loads((source / 'manifest.json').read_text())
    task = manifest['task']
    if manifest['status'] != 'trained':
        raise ValueError('Select a completed classification run.')
    labels = manifest['labels']
    rows = json.loads((source / 'data/test.json').read_text())
    check_test_rows(rows, manifest)
    _, cls = capabilities(str(source / 'model'), task)
    settings = manifest['settings']
    device = torch_device(config.get('device', settings.get('device', 'auto')))
    actual = [r['label'] for r in rows]
    result = [
        {'prompt': [{'role': 'input', 'content': r.get('text', r.get('image'))}], 'expected': r['label']}
        for r in rows
    ]
    stats = {}

    def predict(model, processor, variant):
        predicted = []
        with torch.no_grad():
            for index, row in enumerate(rows):
                values = inputs_for(row, processor, task, settings['max_length'], device)
                prediction = labels[int(model(**values).logits.argmax(-1).item())]
                predicted.append(prediction)
                result[index][variant] = {'text': prediction}
        stats[variant] = metrics(actual, predicted, labels)

    emit('phase', message='Evaluating trained classifier on the fixed held-out set')
    model = (
        cls.from_pretrained(source / 'model', local_files_only=True, trust_remote_code=False)
        .eval()
        .to(device)
    )
    processor = processor_for(str(source / 'model'), task)
    predict(model, processor, 'adapter')
    emit('phase', message='Evaluating baseline on the same examples')
    if manifest.get('baseline_storage') == 'head':
        # The backbone stayed frozen. Swap only the head for the second pass.
        from safetensors.torch import load_file

        weights = load_file(str(source / 'baseline/model.safetensors'))
        if set(weights) != set(_head_state(model)):
            raise ValueError('Baseline classifier head does not match the trained model.')
        model.load_state_dict(weights, strict=False)
    else:
        # Full fine-tuning and legacy runs preserve a standalone baseline.
        del model
        model = (
            cls.from_pretrained(source / 'baseline', local_files_only=True, trust_remote_code=False)
            .eval()
            .to(device)
        )
        processor = processor_for(str(source / 'baseline'), task)
    predict(model, processor, 'base')
    metric = 'Accuracy and macro F1 on a stratified held-out set. Baseline uses the same new task head before training.'
    if 'majority_label' in manifest:
        matches = actual.count(manifest['majority_label'])
        metric += f' Predicting the training majority class every time scores {matches}/{len(rows)} ({matches/len(rows):.1%}).'
    return {
        **summary(manifest),
        'device': device,
        'task': task,
        'rows': result,
        'scores': {v: s['accuracy'] for v, s in stats.items()},
        'classification_metrics': stats,
        'metric': metric,
    }
