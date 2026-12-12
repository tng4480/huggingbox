"""Local direct preference optimization (DPO) for causal chat models."""
import argparse
from array import array
import gzip
import hashlib
import json
import math
from pathlib import Path
import random

from .lab import emit, identity, parameters, render, save, torch_model
from .training import full_validation, optimize, split_metadata, summary


def split_pairs(text, seed=42):
    """Keep each prompt in a single split, independent of training seed and file order."""
    rows = {}
    for line, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"Line {line} is not valid JSON.") from exc
        fields = ("prompt", "chosen", "rejected")
        if not isinstance(row, dict) or not all(
            isinstance(row.get(k), str) and row[k].strip() for k in fields
        ):
            raise ValueError(f"Line {line} needs prompt, chosen and rejected text.")
        if row["chosen"].strip() == row["rejected"].strip():
            raise ValueError(f"Line {line} has identical answers. Remove ties.")
        key = " ".join(row["prompt"].split()).casefold()
        if key in rows:
            raise ValueError(f"Line {line} repeats a prompt. Keep one pair per prompt.")
        rows[key] = {k: row[k] for k in fields}
        if len(rows) > 10000:
            raise ValueError("Use at most 10,000 pairs per run.")
    if len(rows) < 3:
        raise ValueError("Add at least three distinct prompts for training, validation and test.")
    pairs = [rows[k] for k in sorted(rows)]
    random.Random(seed).shuffle(pairs)
    count = max(1, len(pairs) // 10)
    return {"train": pairs[2*count:], "valid": pairs[count:2*count], "test": pairs[:count]}


def encode_pair(tokenizer, row, limit):
    messages = [{"role": "user", "content": row["prompt"]}]
    prefix = tokenizer.encode(render(tokenizer, messages), add_special_tokens=False)
    sequences = []
    for field in ("chosen", "rejected"):
        complete = messages + [{"role": "assistant", "content": row[field]}]
        ids = tokenizer.encode(render(tokenizer, complete, True), add_special_tokens=False)
        if not prefix or ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError("The model template cannot safely separate the prompt and answer.")
        if len(ids) > limit:
            raise ValueError(f"The {field} sequence has {len(ids)} tokens. Shorten it or raise the limit.")
        sequences.append(array("I", ids))
    if sequences[0] == sequences[1]:
        raise ValueError("Both answers tokenize identically. Remove the pair.")
    return len(prefix), sequences


def margin(model, encoded):
    """Chosen minus rejected log likelihood over answer tokens only, including EOS."""
    import torch
    from torch.nn.functional import cross_entropy
    start, sequences = encoded
    scores = []
    for ids in sequences:
        tokens = torch.tensor(ids.tolist(), device=model.device).unsqueeze(0)
        logits = model(input_ids=tokens[:, :-1]).logits[0, start-1:]
        scores.append(-cross_entropy(logits.float(), tokens[0, start:], reduction="sum"))
    return scores[0] - scores[1]


def train(config, root):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    config = parameters(dict(config))
    beta = config.setdefault("beta", 0.1)
    if type(beta) not in (int, float) or not 0.01 <= beta <= 1:
        raise ValueError("Beta must be between 0.01 and 1.")
    if config["backend"] != "torch" or config.get("task", "text-generation") != "text-generation":
        raise ValueError("DPO needs a PyTorch chat model.")
    if config.get("resume_path") or config["batch_size"] != 1:
        raise ValueError("Start a fresh DPO run with one preference pair per step.")
    splits = split_pairs(config["dataset"], config["split_seed"])
    emit("phase", message="Checking model weights and tokenizing preferences")
    model_id = identity(config["model_path"])
    config["model_path"] = model_id["path"]
    manifest = {
        "schema": 2, "task": "text-generation", "training_method": "dpo",
        "model": model_id, "backend": "torch", "seed": config["seed"],
        "settings": {k: v for k, v in config.items() if k != "dataset"},
        "dataset_sha256": hashlib.sha256(config["dataset"].encode()).hexdigest(),
        "status": "training", **split_metadata(splits, config["split_seed"]),
    }
    save(root / "manifest.json", manifest)
    torch.manual_seed(config["seed"])
    base, tokenizer = torch_model(model_id["path"], config["device"], training=True)
    context = getattr(base.config, "max_position_embeddings", None)
    limit = min(config["max_length"], context) if context else config["max_length"]
    encoded = {}
    for split, rows in splits.items():
        for index, row in enumerate(rows, 1):
            try:
                encoded[id(row)] = encode_pair(tokenizer, row, limit)
            except ValueError as exc:
                raise ValueError(f"{split.capitalize()} pair {index}. {exc}") from exc

    adapter = root / "adapter"
    model = get_peft_model(base, LoraConfig(
        r=config["rank"], lora_alpha=config["rank"] * 2,
        target_modules="all-linear", task_type="CAUSAL_LM",
    ))
    model.config.use_cache = False
    # DPO compares the same sequences twice. Disable stochastic layers for both passes.
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    references = {}

    def delta(row):
        key = id(row)
        if key not in references:
            # Reuse frozen weights, without loading a separate reference model.
            with torch.no_grad(), model.disable_adapter():
                references[key] = float(margin(model, encoded[key]))
        return margin(model, encoded[key]) - references[key]

    def loss(batch):
        # eval mode leaves gradients enabled and disables functional dropout.
        model.eval()
        return -torch.nn.functional.logsigmoid(beta * delta(batch[0])), 1

    def save_best():
        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)

    emit("phase", message="Optimizing chosen answers against rejected answers")
    stats = optimize(model, config, splits, loss, save_best, emit)
    set_peft_model_state_dict(model, load_file(str(adapter / "adapter_model.safetensors")))
    full_validation(model, config, splits, loss, stats, emit)
    model.eval()
    emit("phase", message="Checking untouched test pairs against the base model")
    differences = []
    with torch.no_grad():
        for row in splits["test"]:
            diff = float(delta(row))
            if not math.isfinite(diff):
                raise ValueError("Test margin was non-finite. Lower the learning rate.")
            differences.append(diff)
    manifest.update(stats, status="trained")
    save(root / "manifest.json", manifest)
    return {
        **summary(manifest), "adapter_path": str(adapter),
        "improved": sum(d > 0 for d in differences), "tested": len(differences),
        "mean_delta": sum(differences) / len(differences),
        "message": "Counts held-out pairs where the chosen answer gained log odds over the rejected answer relative to the base model.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    path = parser.parse_args().config.resolve()
    root = path.parent
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("action") != "preferences":
            raise ValueError("Expected a preferences run.")
        if "dataset" not in config:
            compressed = root / "dataset.jsonl.gz"
            if compressed.exists():
                with gzip.open(compressed, "rt", encoding="utf-8", newline="") as stream:
                    config["dataset"] = stream.read()
            else:
                config["dataset"] = (root / "dataset.jsonl").read_bytes().decode()
        result = train(config, root)
        save(root / "result.json", result)
        emit("complete", message="DPO adapter saved")
    except Exception as error:
        save(root / "error.json", {"message": str(error)})
        emit("error", message=str(error))
        raise


if __name__ == "__main__":
    main()
