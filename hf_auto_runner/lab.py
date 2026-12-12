"""Local adapter training, held-out evaluation and checkpoint-matched lens readouts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from tempfile import TemporaryDirectory

from .training import check_test_rows, full_validation, optimize, split_metadata, summary, torch_device, verify_inputs


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dataset(text, seed=42):
    rows = []
    seen = set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict): raise ValueError('expected an object')
            if 'messages' in row:
                messages = row['messages']
                if not isinstance(messages, list) or len(messages) < 2: raise ValueError('need at least user and assistant messages')
                if any(not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str) or not m['content'].strip() for m in messages): raise ValueError('messages need supported roles and nonempty text')
                if messages[-1]['role'] != 'assistant' or not any(m['role'] == 'user' for m in messages[:-1]): raise ValueError('last message must be an assistant answer to a user')
            else:
                if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('prompt','completion')): raise ValueError('need nonempty prompt and completion')
                messages = [{'role':'user','content':row['prompt']},{'role':'assistant','content':row['completion']}]
            # Group by the full input: conflicting/repeated answers must not leak across splits.
            key = json.dumps(messages[:-1], sort_keys=True, ensure_ascii=False)
            if key in seen: raise ValueError('duplicate input; remove repeated or conflicting examples')
            seen.add(key)
            rows.append({'messages': messages})
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f'Line {number}: {error}') from error
    if len(rows) < 6: raise ValueError('Provide at least 6 distinct examples for training, validation and testing.')
    if len(rows) > 10000: raise ValueError('This local workflow supports at most 10,000 examples.')
    random.Random(seed).shuffle(rows)
    count = max(1, len(rows)//10)
    return {'train':rows[2*count:], 'valid':rows[count:2*count], 'test':rows[:count]}


def identity(model_path):
    root = Path(model_path).expanduser().resolve(strict=True)
    if (root/'.weights'/'config.json').is_file(): root=(root/'.weights').resolve()
    if not root.is_dir() or not (root/'config.json').is_file(): raise ValueError('Choose a local Transformers/MLX model folder containing config.json, tokenizer and safetensors weights. GGUF is not a training format here.')
    files = sorted(p for p in root.iterdir() if p.is_file() and (p.suffix in ('.safetensors', '.jinja') or p.name in ('config.json','tokenizer.json','tokenizer_config.json')))
    if not any(p.suffix == '.safetensors' for p in files): raise ValueError('No safetensors model weights found.')
    return {'path':str(root), 'sha256': hashlib.sha256(json.dumps([(p.name,digest(p)) for p in files]).encode()).hexdigest()}


def emit(kind, **fields):
    print('HB_LAB:' + json.dumps({'kind':kind, **fields}, default=str), flush=True)


def render(tokenizer, messages, answer=False):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=not answer)


def parameters(config):
    ranges = {
        'steps': (100, 1, 10000),
        'max_length': (256, 32, 2048),
        'rank': (8, 1, 64),
        'layers': (4, 1, 32),
        'seed': (42, 0, 2147483647),
        'split_seed': (42, 0, 2147483647),
        'max_tokens': (64, 1, 256),
        'batch_size': (1, 1, 32),
        'eval_every': (10, 1, 10000),
        'validation_limit': (64, 1, 10000),
    }
    for key, (default, low, high) in ranges.items():
        value = config.setdefault(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{key} must be between {low} and {high}')
    if config.setdefault('device', 'auto') not in ('auto', 'cpu', 'mps'):
        raise ValueError('Choose Auto, CPU or MPS.')
    rate = config.get('learning_rate', 1e-4)
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 1e-7 <= rate <= 0.01:
        raise ValueError('Learning rate must be between 0.0000001 and 0.01')
    config['learning_rate'] = rate
    if config.get('backend') not in ('mlx', 'torch'):
        raise ValueError('Select MLX or PyTorch')
    return config


def check_lengths(tokenizer, splits, limit):
    lengths=[]
    for split, rows in splits.items():
        for i,row in enumerate(rows):
            size=len(tokenizer.encode(render(tokenizer,row['messages'],True),add_special_tokens=False))
            if size>limit: raise ValueError(f'{split} example {i+1} has {size} tokens, exceeding {limit}. Shorten it or raise the sequence limit; nothing was silently truncated.')
            lengths.append(size)
    return max(lengths)


def checkpoint(source, backend):
    from safetensors import safe_open
    folder=Path(source)/'adapter'
    candidates=sorted(folder.glob('*_adapters.safetensors'),reverse=True) if backend=='mlx' else []
    candidates += [folder/('adapters.safetensors' if backend=='mlx' else 'adapter_model.safetensors')]
    for path in candidates:
        try:
            with safe_open(path,framework='numpy') as weights:
                if not weights.keys():continue
                for key in weights.keys(): weights.get_tensor(key)
            return path
        except Exception:
            # A stopped write may be incomplete; try an earlier complete checkpoint.
            continue
    raise ValueError('No readable adapter checkpoint is available in this run.')


def train_mlx(config, root, splits):
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.datasets import CacheDataset, load_dataset
    from mlx_lm.tuner.trainer import evaluate as score_model
    import numpy as np
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm import load
    import types

    np.random.seed(config['seed'])
    model, tokenizer = load(config['model_path'])
    check_lengths(tokenizer, splits, config['max_length'])
    num_layers = min(config['layers'], len(model.layers))

    class Progress(TrainingCallback):
        def on_train_loss_report(self, info):
            emit('metric', **info)

        def on_val_loss_report(self, info):
            emit('validation', **info)

    args = dict(CONFIG_DEFAULTS)
    args.update(
        model=config['model_path'],
        data=str(root / 'data'),
        train=True,
        iters=config['steps'],
        batch_size=1,
        num_layers=num_layers,
        max_seq_length=config['max_length'],
        learning_rate=config['learning_rate'],
        seed=config['seed'],
        adapter_path=str(root / 'adapter'),
        steps_per_report=1,
        steps_per_eval=max(1, min(config['eval_every'], config['steps'])),
        val_batches=-1,
        save_every=max(config['eval_every'], math.ceil(config['steps'] / 4)),
        mask_prompt=True,
        grad_checkpoint=True,
        lora_parameters={'rank': config['rank'], 'scale': float(config['rank'] * 2), 'dropout': 0.0},
        report_to=None,
    )
    if config.get('resume_path'):
        args['resume_adapter_file'] = str(checkpoint(config['resume_path'], 'mlx'))
    args = types.SimpleNamespace(**args)
    fresh = not (root / 'adapter').exists()
    # Keep only the test set on disk. MLX requires train and valid files at launch.
    with TemporaryDirectory(dir=root) as directory:
        for name in ('train', 'valid'):
            write_rows(Path(directory) / (name + '.jsonl'), splits[name])
        args.data = directory
        train_set, valid_set, _ = load_dataset(args, tokenizer)
        train_model(args, model, train_set, valid_set, training_callback=Progress())
    # MLX reports validation immediately *before* its last step. Measure the exported weights.
    score = score_model(
        model, CacheDataset(valid_set), batch_size=1, num_batches=-1, max_seq_length=config['max_length']
    )
    if not math.isfinite(score):
        raise ValueError('Non-finite validation loss. Lower the learning rate.')
    emit('validation', iteration=config['steps'], val_loss=score, examples=len(splits['valid']))
    # Only the current job's generated recovery copies can be redundant.
    if fresh and (root / 'adapter/adapters.safetensors').is_file():
        for i in range(args.save_every, config['steps'] + 1, args.save_every):
            (root / 'adapter' / f'{i:07d}_adapters.safetensors').unlink(missing_ok=True)
    return {'full_val_loss': score, 'completed_steps': config['steps'], 'device': 'mlx'}


def write_rows(path, rows):
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def torch_model(path, device='auto', *, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    target = torch_device(device)
    # Let Transformers choose its supported optimized attention path for training.
    # Inspection still needs the explicit attention implementation.
    options = {} if training else {'attn_implementation': 'eager'}
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=torch.float32, **options
    )
    return model.to(target), tokenizer


def train_torch(config, root, splits):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel

    torch.manual_seed(config['seed'])
    model, tokenizer = torch_model(config['model_path'], config['device'], training=True)
    from array import array

    encoded = {}
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            messages = row['messages']
            prefix = tokenizer.encode(render(tokenizer, messages[:-1]), add_special_tokens=False)
            ids = tokenizer.encode(render(tokenizer, messages, True), add_special_tokens=False)
            if len(ids) > config['max_length']:
                raise ValueError(
                    f'{split} example {i+1} has {len(ids)} tokens. Raise the sequence limit or shorten it; nothing was silently truncated.'
                )
            if ids[: len(prefix)] != prefix:
                raise ValueError('This chat template does not support safe response masking.')
            if not prefix or len(ids) <= len(prefix):
                raise ValueError('Example has no answer tokens.')
            if split != 'test':
                encoded[id(row)] = (array('I', ids), len(prefix))

    if (
        config.get('resume_path')
        and not (Path(config['resume_path']) / 'training-state' / 'last.safetensors').is_file()
    ):
        model = PeftModel.from_pretrained(
            model, str(Path(config['resume_path']) / 'adapter'), is_trainable=True
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=config['rank'],
                lora_alpha=config['rank'] * 2,
                target_modules='all-linear',
                task_type='CAUSAL_LM',
            ),
        )
    model.config.use_cache = False

    def loss(batch):
        rows = [encoded[id(row)] for row in batch]
        width = max(len(ids) for ids, _ in rows)
        padded = []
        labels = []
        masks = []
        count = 0
        for ids, prefix in rows:
            extra = width - len(ids)
            padded.append(ids.tolist() + [tokenizer.pad_token_id or 0] * extra)
            masks.append([1] * len(ids) + [0] * extra)
            labels.append([-100] * prefix + ids[prefix:].tolist() + [-100] * extra)
            count += len(ids) - prefix
        output = model(
            input_ids=torch.tensor(padded, device=model.device),
            attention_mask=torch.tensor(masks, device=model.device),
            labels=torch.tensor(labels, device=model.device),
        )
        return output.loss, count

    def save_adapter():
        model.save_pretrained(root / 'adapter', safe_serialization=True, save_embedding_layers=False)

    stats = optimize(model, config, splits, loss, save_adapter, emit, state_dir=root / 'training-state')
    # Evaluation and export reuse the verified base tokenizer; adapters change no vocabulary.
    if stats['selection_count'] < len(splits['valid']):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(str(root / 'adapter' / 'adapter_model.safetensors'))
        set_peft_model_state_dict(model, weights)
    full_validation(model, config, splits, loss, stats, emit)
    return stats


def train(config, root):
    config = parameters(config)
    splits = dataset(config['dataset'], config['split_seed'])
    provenance = split_metadata(splits, config['split_seed'])
    continuation = None
    emit('phase', message='Verifying model identity and dataset')
    model_id = identity(config['model_path'])
    dataset_id = verify_inputs(config, model_id, provenance)
    config['model_path'] = model_id['path']
    if config.get('resume_path'):
        previous = json.loads((Path(config['resume_path']) / 'manifest.json').read_text())
        if previous['model']['sha256'] != model_id['sha256'] or previous['backend'] != config['backend']:
            raise ValueError('Adapter belongs to a different base model or backend.')
        if any(previous['settings'].get(k) != config[k] for k in ('rank', 'layers')):
            raise ValueError('Use the original adapter rank and layer count when continuing.')
        if previous['dataset_sha256'] != dataset_id or previous['seed'] != config['seed']:
            raise ValueError(
                'Continue training with the original dataset and seed to preserve held-out splits.'
            )
        if (
            previous.get('split_seed', previous['seed']) != config['split_seed']
            or previous.get('split_id', provenance['split_id']) != provenance['split_id']
        ):
            raise ValueError('Choose the original split seed to preserve the held-out examples.')
        continuation = 'Adapter weights only; optimizer restarts.'
        if (
            config['backend'] == 'torch'
            and (Path(config['resume_path']) / 'training-state' / 'last.safetensors').is_file()
        ):
            if previous.get('device') != torch_device(config['device']) or any(
                previous['settings'].get(k) != config[k]
                for k in ('batch_size', 'learning_rate', 'max_length')
            ):
                raise ValueError(
                    'Restore the same device, batch size, learning rate and token limit to resume the optimizer.'
                )
            continuation = 'Restored last adapter weights, optimizer, random state and data position.'
        else:
            checkpoint(config['resume_path'], config['backend'])
    data = root / 'data'
    data.mkdir(exist_ok=True)
    write_rows(data / 'test.jsonl', splits['test'])
    manifest = {
        'schema': 2,
        'task': 'text-generation',
        'model': model_id,
        'backend': config['backend'],
        'seed': config['seed'],
        'dataset_sha256': dataset_id,
        **provenance,
        'settings': {k: v for k, v in config.items() if k != 'dataset'},
        'status': 'training',
        'continuation': continuation,
    }
    if config['backend'] == 'torch':
        manifest['device'] = torch_device(config['device'])
    save(root / 'manifest.json', manifest)
    emit('phase', message='Training adapter; original model stays unchanged')
    stats = (train_mlx if config['backend'] == 'mlx' else train_torch)(config, root, splits)
    manifest.update(stats or {})
    manifest['status'] = 'trained'
    save(root / 'manifest.json', manifest)
    return {
        **summary(manifest),
        'adapter_path': str(root / 'adapter'),
        'manifest': manifest,
        'message': 'Adapter saved. Run held-out evaluation before judging improvement.',
    }


def evaluate(config, root):
    import gc

    source = Path(config['run_path']).resolve(strict=True)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['status'] != 'trained':
        raise ValueError('Choose a completed training run.')
    model_path = manifest['model']['path']
    if identity(model_path)['sha256'] != manifest['model']['sha256']:
        raise ValueError('Base weights changed since training.')
    rows = [json.loads(line) for line in (source / 'data/test.jsonl').read_text().splitlines()]
    check_test_rows(rows, manifest)
    max_tokens = int(config.get('max_tokens', 64))
    if not 1 <= max_tokens <= 256:
        raise ValueError('Evaluation output must be 1–256 tokens.')
    results = [{'prompt': r['messages'][:-1], 'expected': r['messages'][-1]['content']} for r in rows]
    for variant in ('base', 'adapter'):
        emit('phase', message=f'Evaluating {variant} on {len(rows)} held-out examples')
        if manifest['backend'] == 'mlx':
            from mlx_lm import load, generate
            from mlx_lm.sample_utils import make_sampler

            model, tokenizer = load(
                model_path, adapter_path=str(source / 'adapter') if variant == 'adapter' else None
            )
        else:
            import torch

            if variant == 'base':
                model, tokenizer = torch_model(
                    model_path, config.get('device', manifest['settings'].get('device', 'auto'))
                )
            else:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(source / 'adapter'))
            model.eval()
        for index, row in enumerate(rows):
            prompt = render(tokenizer, row['messages'][:-1])
            started = time.perf_counter()
            if manifest['backend'] == 'mlx':
                output = generate(
                    model,
                    tokenizer,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    sampler=make_sampler(temp=0),
                    verbose=False,
                )
            else:
                inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    tokens = model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                output = tokenizer.decode(tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            results[index][variant] = {
                'text': output,
                'exact_match': output.strip() == row['messages'][-1]['content'].strip(),
                'seconds': time.perf_counter() - started,
            }
            emit('evaluation', variant=variant, done=index + 1, total=len(rows))
        if manifest['backend'] == 'mlx':
            del model
            gc.collect()
            import mlx.core as mx

            mx.clear_cache()
    return {**summary(manifest),'training_run':str(source),'rows':results,'scores':{v:sum(r[v]['exact_match'] for r in results)/len(results) for v in ('base','adapter')},'metric':'Exact match after trimming whitespace; not a general quality score.','max_tokens':max_tokens}


def inspect(config,root):
    import torch
    import jlens
    model_id=identity(config['model_path']);model_path=model_id['path']
    model,tokenizer=torch_model(model_path)
    model.eval(); wrapped=jlens.from_hf(model,tokenizer)
    prompt=config.get('prompt','')
    if not prompt.strip():raise ValueError('Enter an inspection prompt.')
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    if len(ids)>64:raise ValueError('Inspection is limited to 64 tokens; shorten the prompt.')
    lens_path=config.get('lens_path')
    lens=None
    if lens_path:
        metadata=json.loads(Path(lens_path+'.json').read_text())
        if metadata['model_sha256']!=model_id['sha256']: raise ValueError('Lens does not match these model weights. Fit a matching lens first.')
        if digest(lens_path)!=metadata['lens_sha256']:raise ValueError('Lens file checksum does not match its manifest.')
        lens=jlens.JacobianLens.load(lens_path)
    if config.get('action')=='fit_lens':
        prompts=[p.strip() for p in config.get('calibration','').splitlines() if p.strip()]
        if not 2<=len(prompts)<=100:raise ValueError('Provide 2–100 calibration prompts, one per line. Small fits are exploratory.')
        if any(len(tokenizer.encode(p))>64 for p in prompts):raise ValueError('Calibration prompts must be at most 64 tokens.')
        layers=sorted(set([0,min(wrapped.n_layers-2,max(1,wrapped.n_layers//2))]))
        emit('phase',message='Fitting a model-specific lens. This requires backward passes and can be slow.')
        lens=jlens.fit(wrapped,prompts,source_layers=layers,max_seq_len=64,skip_first=0,checkpoint_path=str(root/'fit-checkpoint.pt'))
        lens_path=str(root/'lens.pt');lens.save(lens_path)
        save(Path(lens_path+'.json'),{'model_sha256':model_id['sha256'],'lens_sha256':digest(lens_path),'calibration_count':len(prompts),'layers':layers,'scope':'Exploratory two-layer lens; validate on independent prompts.'})
    if lens is None:
        layers=sorted(set([0,max(0,wrapped.n_layers//2-1),wrapped.n_layers-1]))
        lens=jlens.JacobianLens({},n_prompts=0,d_model=wrapped.d_model)
    else:layers=lens.source_layers
    # Keep only top-k scores in the UI, not full vocabulary/activation dumps.
    views={}
    adapter_run=config.get('inspection_run_path')
    if adapter_run:
        metadata=json.loads((Path(adapter_run)/'manifest.json').read_text())
        if metadata['backend']!='torch' or metadata['model']['sha256']!=model_id['sha256'] or metadata['status']!='trained':
            raise ValueError('Inspection adapter must be a completed PyTorch run for this exact base model.')
    for variant in (['base','adapter'] if adapter_run else ['base']):
        if variant=='adapter':
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,str(Path(adapter_run)/'adapter')).merge_and_unload()
            model.eval();wrapped=jlens.from_hf(model,tokenizer)
        for kind in (['ordinary','jacobian'] if lens_path else ['ordinary']):
            scores, final, input_ids=lens.apply(wrapped,prompt,layers=layers,max_seq_len=64,use_jacobian=kind=='jacobian')
            cells=[]
            for layer,values in scores.items():
                top, indices=values.topk(5,dim=-1)
                for position in range(len(indices)):
                    cells.append({'layer':layer,'position':position,'top':[{'token':tokenizer.decode([int(t)]),'score':float(v)} for t,v in zip(indices[position],top[position])]})
            views[f'{kind} · {variant}' if adapter_run else kind]=cells
    return {'prompt':prompt,'tokens':[tokenizer.decode([int(t)]) for t in input_ids.flatten()],'views':views,'lens_path':lens_path,'calibration_count':lens.n_prompts if lens_path else None,'model':model_id,'meaning':'Vocabulary associations, not thoughts, probabilities or causal explanations. Ordinary and Jacobian lenses use the same selected positions/layers.' + (' The base-model lens is transferred to the adapted model for comparison; its validity after fine-tuning is unverified.' if adapter_run and lens_path else '')}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');args=parser.parse_args()
    path=Path(args.config).resolve();config=json.loads(path.read_text());root=path.parent
    try:
        action=config['action']
        if action=='train' and 'dataset' not in config:
            import gzip
            with gzip.open(root/'dataset.jsonl.gz','rb') as stream:
                data=stream.read(8_000_001)
                if len(data)>8_000_000:
                    raise ValueError('Dataset exceeds 8 MB.')
                config['dataset']=data.decode('utf-8')
        task=config.get('task','text-generation')
        if task not in ('text-generation','text-classification','image-classification'):raise ValueError('Training is not implemented for this task.')
        if action=='evaluate':
            manifest=json.loads((Path(config['run_path'])/'manifest.json').read_text())
            task=manifest.get('task','text-generation')
        if task!='text-generation' and action in ('inspect','fit_lens'):raise ValueError('J-lens inspection currently supports language decoders only.')
        if task!='text-generation':
            from . import classification
            if action=='validate':
                splits,labels=classification.split_dataset(config['dataset'],task,config.get('split_seed',42))
                result={'counts':{k:len(v) for k,v in splits.items()},'preview':splits['train'][:3],'message':'Stratified split with every class represented. Labels: '+', '.join(labels)}
            elif action=='train':result=classification.train(config,root)
            elif action=='evaluate':result=classification.evaluate(config,root)
            else:raise ValueError('Unsupported classification action')
        elif action=='validate':
            splits=dataset(config['dataset'],config.get('split_seed',42))
            result={'counts':{k:len(v) for k,v in splits.items()},'preview':splits['train'][:3],'message':'Response-only training; test examples remain excluded from training and validation.'}
        elif action=='train':result=train(config,root)
        elif action=='evaluate':result=evaluate(config,root)
        elif action in ('inspect','fit_lens'):result=inspect(config,root)
        else:raise ValueError('Unsupported Lab action')
        if action=='validate':
            result.update(split_metadata(splits,config.get('split_seed',42)))
        save(root/'result.json',result);emit('complete',message='Results saved to result.json')
    except Exception as error:
        save(root/'error.json',{'message':str(error)});emit('error',message=str(error));raise

if __name__=='__main__': main()
