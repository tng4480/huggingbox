"""Local-only inference for one candidate across many prompts.

One process owns one model. The desktop sends JSON lines on stdin and reads
one JSON object per result, so prompts never enter command lines or temp files.
"""
import json
import os
import re
from pathlib import Path
import sys
import time


def _number(config, key, default, low, high):
    value = config.get(key, default)
    types = (int,) if isinstance(default, int) else (int, float)
    if type(value) not in types or not low <= value <= high:
        raise ValueError(f'{key} must be between {low} and {high}.')
    return value


def decoding(config):
    return {
        'temperature': _number(config, 'temperature', 0.0, 0, 2),
        'top_p': _number(config, 'topP', 1.0, .01, 1),
        'max_tokens': _number(config, 'maxTokens', 128, 1, 4096),
        'seed': _number(config, 'seed', 42, 0, 2147483647),
    }


def conversation(prompt, config):
    history = config.get('history', [])
    system = config.get('system', '')
    if not isinstance(history, list) or not isinstance(system, str):
        raise ValueError('Invalid chat history or system message.')
    messages = [{'role': 'system', 'content': system}] if system else []
    for message in history:
        if (not isinstance(message, dict) or message.get('role') not in ('user', 'assistant')
                or not isinstance(message.get('content'), str)):
            raise ValueError('History entries need a user or assistant role and text.')
        messages.append({'role': message['role'], 'content': message['content']})
    messages.append({'role': 'user', 'content': prompt})
    return messages


def render_prompt(tokenizer, messages):
    if getattr(tokenizer, 'chat_template', None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if len(messages) == 1:
        return messages[0]['content']
    return '\n'.join(f"{m['role']}: {m['content']}" for m in messages) + '\nassistant:'


def local_path(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Choose a local checkpoint or a completed training run.')
    path = Path(value).expanduser().resolve(strict=True)
    return path / '.weights' if (path / '.weights').is_dir() else path


def prepared_gguf(path):
    """Use the selected quantization even when other revisions remain on disk."""
    from .artifacts import MARKER, safe_path, is_ready
    marker = path / MARKER
    if not marker.is_file():
        return None
    record = json.loads(marker.read_text(encoding='utf-8'))
    if record.get('runtime') == 'diffusers_gguf':
        raise ValueError('Select a language model. Diffusion weights require the image workspace.')
    if record.get('runtime') != 'llama_cpp':
        return None
    if not is_ready(path, 'llama_cpp'):
        raise ValueError('Incomplete GGUF checkpoint. Prepare this model in Browse again.')
    first = re.sub(r'-[0-9]{5}-of-', '-00001-of-', record['gguf'])
    return safe_path(path, first)


def resolve_source(config):
    task = config.get('task', 'text-generation')
    backend = config.get('backend', 'auto')
    adapter = config.get('adapterPath')
    if config.get('runPath'):
        run = local_path(config['runPath'])
        manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('status') != 'trained':
            raise ValueError('Select a completed training run.')
        task = manifest.get('task', 'text-generation')
        backend = manifest['backend']
        if task == 'text-generation':
            from .lab import identity
            source = manifest['model']
            path = local_path(source['path'])
            if identity(str(path))['sha256'] != source['sha256']:
                raise ValueError('Base model changed since training. Restore its original revision.')
            adapter = str(run / 'adapter')
        else:
            path = local_path(str(run / 'model'))
            adapter = None
    else:
        path = local_path(config.get('modelPath'))

    if backend not in ('auto', 'mlx', 'torch', 'gguf'):
        raise ValueError('Unsupported generation backend.')
    if task not in ('text-generation', 'text-classification', 'image-classification'):
        raise ValueError('Select a supported generation or classification task.')
    if backend in ('auto', 'gguf') and path.is_dir():
        path = prepared_gguf(path) or path
    if backend == 'auto':
        if path.is_file() or not (path / 'config.json').is_file():
            backend = 'gguf'
        else:
            metadata = json.loads((path / 'config.json').read_text(encoding='utf-8'))
            backend = 'mlx' if metadata.get('quantization') or 'mlx-community' in str(path).lower() else 'torch'
    if task != 'text-generation' and (backend != 'torch' or adapter):
        raise ValueError('Use a complete PyTorch classifier for this task.')
    if backend == 'gguf':
        if adapter:
            raise ValueError('A Lab adapter requires its original PyTorch or MLX checkpoint.')
        if path.is_dir():
            files = [p for p in path.rglob('*.gguf') if not p.name.lower().startswith('mmproj')]
            if len(files) != 1:
                raise ValueError('Choose one specific GGUF file or a folder with exactly one GGUF.')
            path = files[0]
        if path.suffix.lower() != '.gguf' or not path.is_file():
            raise ValueError('Select a GGUF file or a complete model folder.')
    elif not (path / 'config.json').is_file():
        raise ValueError('Missing config.json. Select a complete local model folder.')
    return task, backend, str(path), str(local_path(adapter)) if adapter else None


def gguf_layers(path, config):
    if config.get('device') == 'cpu':
        return 0
    vram = config.get('gpuVramGb')
    if not vram:
        return -1
    weights = Path(path)
    split = re.match(r'(.+)-[0-9]{5}-of-([0-9]{5})\.gguf$', weights.name)
    size = weights.stat().st_size
    if split:
        size = sum(p.stat().st_size for p in weights.parent.iterdir()
                   if p.name.startswith(split[1] + '-') and p.name.endswith('-of-' + split[2] + '.gguf'))
    # No GGUF metadata parser is required for this conservative estimate.
    # Reserve 20% for the context, cache and runtime.
    ratio = vram * 1024**3 * .8 / max(1, size)
    return -1 if ratio >= 1 else int(32 * ratio)


class Predictor:
    """Call predict sequentially. Per-call options affect decoding only."""

    def __init__(self, config):
        self.config = {k: v for k, v in config.items() if k != 'prompts'}
        decoding(config)
        self.task, self.backend, path, adapter = resolve_source(config)
        if self.backend == 'gguf':
            from llama_cpp import Llama
            self.model = Llama(model_path=path, n_ctx=8192, verbose=False,
                               n_gpu_layers=gguf_layers(path, config))
        elif self.backend == 'mlx':
            from mlx_lm import load
            self.model, self.tokenizer = load(
                path, adapter_path=adapter, tokenizer_config={'trust_remote_code': False}
            )
        else:
            self._load_torch(path, adapter)

    def _load_torch(self, path, adapter):
        import torch
        from transformers import (AutoTokenizer, AutoModelForCausalLM,
                                  AutoModelForSequenceClassification, AutoModelForImageClassification)
        device = 'cuda' if torch.cuda.is_available() and self.config.get('device') != 'cpu' else 'cpu'
        if self.config.get('device') == 'cuda' and device != 'cuda':
            raise ValueError('CUDA is unavailable in this runtime. Choose Auto or CPU in Settings.')
        kwargs = dict(local_files_only=True, trust_remote_code=False)
        if self.task == 'text-generation':
            self.tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
            self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype='auto', **kwargs)
            if adapter:
                from peft import PeftModel
                if not (Path(adapter) / 'adapter_model.safetensors').is_file():
                    raise ValueError('Select a folder with adapter_model.safetensors.')
                self.model = PeftModel.from_pretrained(self.model, adapter, local_files_only=True)
        else:
            from .classification import processor_for
            cls = (AutoModelForSequenceClassification if self.task == 'text-classification'
                   else AutoModelForImageClassification)
            self.tokenizer = processor_for(path, self.task)
            self.model, info = cls.from_pretrained(path, output_loading_info=True, **kwargs)
            if info.get('missing_keys') or info.get('mismatched_keys'):
                raise ValueError('This model lacks a complete classification head. Train a classifier in Lab first.')
        self.model.to(device).eval()

    def _classify(self, prompt):
        import torch
        from .classification import inputs_for
        from .lab import digest
        row = {'text': prompt}
        if self.task == 'image-classification':
            path = Path(prompt).expanduser()
            if not path.is_absolute() or not path.is_file() or path.stat().st_size > 30_000_000:
                raise ValueError('Choose a local image up to 30 MB using its absolute path.')
            row = {'image': str(path), 'sha256': digest(path)}
        limit = getattr(self.model.config, 'max_position_embeddings', 4096) or 4096
        inputs = inputs_for(row, self.tokenizer, self.task, limit, self.model.device)
        with torch.inference_mode():
            choice = self.model(**inputs).logits[0].argmax().item()
        return self.model.config.id2label[choice], None

    def _generate(self, messages, params):
        if self.backend == 'gguf':
            answer = self.model.create_chat_completion(messages=messages, **params)
            return answer['choices'][0]['message']['content'] or '', answer['usage']['completion_tokens']
        prompt = render_prompt(self.tokenizer, messages)
        if self.backend == 'mlx':
            import mlx.core as mx
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler
            mx.random.seed(params['seed'])
            sampler = make_sampler(temp=params['temperature'], top_p=params['top_p'])
            parts, count = [], 0
            for response in stream_generate(self.model, self.tokenizer, prompt=prompt,
                                            max_tokens=params['max_tokens'], sampler=sampler):
                parts.append(response.text)
                count = response.generation_tokens
            return ''.join(parts), count

        import torch
        torch.manual_seed(params['seed'])
        inputs = self.tokenizer(prompt, return_tensors='pt',
                                add_special_tokens=not bool(self.tokenizer.chat_template)).to(self.model.device)
        length = inputs.input_ids.shape[1]
        limit = getattr(self.model.config, 'max_position_embeddings', None)
        if limit and length + params['max_tokens'] > limit:
            raise ValueError(f'Prompt plus output budget exceeds {limit} tokens. Shorten the input or reduce max tokens.')
        sampling = params['temperature'] > 0
        options = dict(do_sample=sampling, max_new_tokens=params['max_tokens'])
        if self.tokenizer.pad_token_id is None:
            options['pad_token_id'] = self.tokenizer.eos_token_id
        if sampling:
            options.update(temperature=params['temperature'], top_p=params['top_p'])
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, **options)[0, length:]
        return self.tokenizer.decode(tokens, skip_special_tokens=True), len(tokens)

    def predict(self, prompt, index=0, options=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Provide a nonempty prompt.')
        started = time.perf_counter()
        if self.task == 'text-generation':
            config = {**self.config, **(options or {})}
            output, count = self._generate(conversation(prompt, config), decoding(config))
        else:
            output, count = self._classify(prompt)
        row = {'index': index, 'output': output, 'seconds': time.perf_counter() - started}
        if count is not None:
            row['tokens'] = count
        return row


def run_batch(config, predictor=None):
    prompts = config.get('prompts')
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 500:
        raise ValueError('Provide 1 to 500 inputs per batch.')
    predictor = predictor or Predictor(config)
    for index, prompt in enumerate(prompts):
        try:
            yield predictor.predict(prompt, index, options=config)
        except (MemoryError, ImportError):
            raise
        except Exception as exc:
            yield {'index': index, 'output': '', 'seconds': 0, 'error': str(exc)[:2000]}


def serve_turns(lines):
    """One interactive session. History comes only from the current request."""
    predictor = None
    identity = None
    for line in lines:
        request = json.loads(line)
        if request.get('keepWarm') is not True or len(request.get('prompts', [])) != 1:
            raise ValueError('Interactive sessions require exactly one prompt.')
        key = {k: v for k, v in request.items() if k not in ('history', 'prompts')}
        if predictor is None:
            predictor = Predictor(key)
            identity = key
        elif identity != key:
            raise ValueError('The model configuration changed. Start a fresh session.')
        for row in run_batch(request, predictor):
            print('HB_ROW:' + json.dumps(row, ensure_ascii=False), flush=True)
        print('HB_DONE', flush=True)
        del request, line, row


if __name__ == '__main__':
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    try:
        if '--interactive' in sys.argv:
            serve_turns(sys.stdin)
        else:
            for result in run_batch(json.load(sys.stdin)):
                print('HB_ROW:' + json.dumps(result, ensure_ascii=False), flush=True)
    except Exception as exc:
        print('HB_ERROR:' + json.dumps(str(exc)[:2000]), flush=True)
        sys.exit(1)
