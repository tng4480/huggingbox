"""Offline embedding comparisons and single-token transformer block experiments."""
import inspect
import json
from pathlib import Path
import sys

from .lab import emit, save

MAX_ROWS = 256


def checkpoint(path):
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Select a local Transformers checkpoint.")
    root = Path(path).expanduser().resolve(strict=True)
    if (root / ".weights" / "config.json").is_file():
        root = root / ".weights"
    if not (root / "config.json").is_file() or not any(root.glob("*.safetensors")):
        raise ValueError("Choose a local Transformers folder with config.json, tokenizer and safetensors weights.")
    return str(root)


def documents(config):
    rows = config["dataset"]
    if isinstance(rows, str):
        rows = json.loads(rows)
    if not isinstance(rows, list) or not 3 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"Provide 3–{MAX_ROWS} passages.")
    query = config.get("query", "")
    for text in rows + [query]:
        if not isinstance(text, str) or len(text) > 4000:
            raise ValueError("Each passage and search query must be at most 4,000 characters.")
    if any(not text.strip() for text in rows):
        raise ValueError("Remove empty passages.")
    return rows, query.strip()


def context_limit(model, tokenizer, cap):
    limits = [cap]
    for value in (getattr(model.config, "max_position_embeddings", None),
                  getattr(tokenizer, "model_max_length", None)):
        if isinstance(value, int) and value > 0:
            limits.append(value)
    return min(limits)


def embed(config):
    import torch
    from transformers import AutoModel, AutoTokenizer

    rows, query = documents(config)
    path = checkpoint(config["model_path"])
    emit("phase", message="Loading local text encoder")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True, dtype="auto").eval()
    limit = context_limit(model, tokenizer, 256)
    texts = rows + ([query] if query else [])
    batch_size = 8 if tokenizer.pad_token_id is not None else 1
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=batch_size > 1,
                               truncation=False, return_tensors="pt", return_attention_mask=True)
            if inputs.input_ids.shape[1] > limit or inputs.input_ids.shape[1] == 0:
                raise ValueError(f"Passages and query must each contain 1–{limit} tokens. Shorten long inputs.")
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            if not torch.isfinite(pooled).all() or (pooled.norm(dim=1) < 1e-10).any():
                raise ValueError("Embedding is empty or non-finite. Check the checkpoint and input text.")
            vectors.append(torch.nn.functional.normalize(pooled, dim=1))
            emit("phase", message=f"Embedded {min(start + batch_size, len(texts))} / {len(texts)}")
    features = torch.cat(vectors, dim=0)
    # Store similarities only. Hidden vectors can contain thousands of floats per passage.
    gram = (features @ features.T).clamp(-1, 1)
    return {
        "mode": "embedding", "model": path, "documents": rows, "query": query,
        "dimensions": features.shape[1],
        "matrix": [[round(v, 6) for v in row] for row in gram[:len(rows), :len(rows)].tolist()],
        "matches": gram[-1, :-1].tolist() if query else None,
    }


def decoder_blocks(model):
    for backbone, attr in (("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers")):
        layers = getattr(getattr(model, backbone, None), attr, None)
        if layers is not None and len(layers):
            return layers
    raise ValueError("This decoder does not expose supported transformer blocks. Try Qwen2, Llama or GPT-2.")


def intervention(model, inputs, block, position, scale):
    """Change a block's residual update for one token, preserving untouched outputs."""
    import torch

    applied = False

    def adjust(_module, args, kwargs, output):
        nonlocal applied
        before = args[0] if args else kwargs.get("hidden_states")
        after = output[0] if isinstance(output, tuple) else output
        if (not torch.is_tensor(before) or not torch.is_tensor(after)
                or before.shape != after.shape or after.ndim != 3 or applied):
            raise ValueError("Unsupported decoder block layout.")
        altered = after.clone()
        altered[:, position] = torch.lerp(before[:, position], after[:, position], scale)
        applied = True
        return (altered, *output[1:]) if isinstance(output, tuple) else altered

    # Avoid allocating the full sequence × vocabulary tensor when supported.
    options = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}

    def readout():
        logits = model(**inputs, use_cache=False, **options).logits[0, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits. Try a different checkpoint.")
        return logits.softmax(dim=0)

    with torch.inference_mode():
        original = readout()
        handle = block.register_forward_hook(adjust, with_kwargs=True)
        try:
            changed = readout()
        finally:
            handle.remove()
    if not applied:
        raise ValueError("The selected decoder block was not executed.")
    return original, changed


def probe(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt = config.get("prompt", "")
    scale = config.get("scale", 0)
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("Provide a prompt of 1–4,000 characters.")
    if type(scale) not in (int, float) or not 0 <= scale <= 2:
        raise ValueError("Choose an update multiplier from 0 to 2.")
    path = checkpoint(config["model_path"])
    emit("phase", message="Loading local decoder")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, dtype="auto").eval()
    blocks = decoder_blocks(model)
    layer = config.get("layer", len(blocks) // 2)
    if type(layer) is not int or not 0 <= layer < len(blocks):
        raise ValueError(f"Select a block between 0 and {len(blocks) - 1}.")
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    ids = inputs.input_ids[0].tolist()
    limit = context_limit(model, tokenizer, 128)
    if not 1 <= len(ids) <= limit:
        raise ValueError(f"Use a prompt containing 1–{limit} tokens.")
    position = config.get("position", len(ids) - 1)
    if type(position) is not int or not 0 <= position < len(ids):
        raise ValueError(f"Select a token position between 0 and {len(ids) - 1}.")
    emit("phase", message="Reading original and modified next-token distributions")
    original, changed = intervention(model, inputs, blocks[layer], position, float(scale))
    # Include candidates that leave or enter the top five after the change.
    count = min(5, len(original))
    candidates = set(torch.topk(original, count).indices.tolist() + torch.topk(changed, count).indices.tolist())

    def token(index):
        return tokenizer.decode([index]) or f"[{index}]"

    return {
        "mode": "probe", "model": path, "prompt": prompt,
        "layers": len(blocks), "layer": layer, "scale": scale, "position": position,
        "tokens": [{"id": value, "label": token(value)} for value in ids],
        "distance": float((original - changed).abs().sum() / 2),
        "candidates": [
            {"id": i, "token": token(i), "original": float(original[i]), "changed": float(changed[i])}
            for i in sorted(candidates, key=lambda i: (-float(changed[i]), i))
        ],
    }


def main(path):
    root = path.parent
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        runner = {"embedding": embed, "probe": probe}.get(config.get("mode"))
        if runner is None:
            raise ValueError("Select an exploration mode.")
        save(root / "result.json", runner(config))
        emit("complete", message="Exploration complete")
    except Exception as error:
        message = str(error)
        if isinstance(error, ModuleNotFoundError):
            message = f"Prepare the PyTorch environment in Lab first. {message}"
        save(root / "error.json", {"message": message})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
