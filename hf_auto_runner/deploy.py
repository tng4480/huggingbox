"""A single resident predictor. Only the desktop process may select local artifacts."""
import hmac
import json
import secrets
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MODEL = "huggingbox-local"
MAX_BODY = 256 * 1024


def generation_request(body):
    if not isinstance(body, dict) or body.get("model") != MODEL:
        raise ValueError(f"Set model to {MODEL}.")
    if body.get("stream") or body.get("n", 1) != 1 or body.get("tools"):
        raise ValueError("Only non-streaming, single-response text requests are supported.")
    allowed = {"model", "messages", "stream", "n", "max_tokens", "max_completion_tokens", "temperature", "top_p", "seed", "user"}
    if set(body) - allowed:
        raise ValueError("Unsupported request fields. Use messages and basic sampling parameters.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        raise ValueError("Provide 1–128 text messages.")
    history = []
    system = ""
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Only text messages are supported.")
        role, text = message.get("role"), message["content"]
        if i == 0 and role == "system":
            system = text
        elif role == ("assistant" if len(history) % 2 else "user"):
            history.append({"role": role, "content": text})
        else:
            raise ValueError("Use an optional system message and alternating user/assistant messages.")
    if not history or history[-1]["role"] != "user" or not history[-1]["content"].strip():
        raise ValueError("End with a user prompt.")
    options = {"system": system, "history": history[:-1]}
    for name, key, low, high in [("max_tokens", "maxTokens", 1, 1024), ("max_completion_tokens", "maxTokens", 1, 1024),
                                  ("temperature", "temperature", 0, 2), ("top_p", "topP", 0.01, 1), ("seed", "seed", 0, 2147483647)]:
        if name in body:
            value = body[name]
            types = (int,) if key in ("maxTokens", "seed") else (int, float)
            if type(value) not in types or not low <= value <= high or key in options:
                raise ValueError(f"Set {name} once to a value from {low} to {high}.")
            options[key] = value
    return history[-1]["content"], options


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        pass  # Do not log prompts, headers or request paths.

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, message):
        self.reply(code, {"error": {"message": message, "type": "invalid_request_error" if code < 500 else "server_error"}})

    def authenticated(self):
        actual = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(actual, ("Bearer " + self.server.key).encode()):
            self.error(401, "Use the session key shown in HuggingBox.")
            return False
        return True

    def do_GET(self):
        if self.authenticated():
            if self.path != "/v1/models":
                return self.error(404, "Unknown endpoint.")
            self.reply(200, {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local", "created": self.server.created}]})

    def do_POST(self):
        if not self.authenticated():
            return
        if self.path != "/v1/chat/completions":
            return self.error(404, "Unknown endpoint.")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Send application/json.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY or self.headers.get("Transfer-Encoding"):
                return self.error(413, "Provide a JSON body of at most 256 KiB.")
            prompt, options = generation_request(json.loads(self.rfile.read(size)))
        except (ValueError, RecursionError, TimeoutError) as exc:
            return self.error(400, str(exc))
        try:
            result = self.server.predictor.predict(prompt, options=options)
        except Exception:
            return self.error(500, "Local inference failed. Check the checkpoint and input length.")
        reason = "length" if result.get("tokens", 0) >= options.get("maxTokens", 128) else "stop"
        self.reply(200, {"id": "chatcmpl-" + secrets.token_hex(12), "object": "chat.completion",
                         "created": int(time.time()), "model": MODEL, "choices": [
                             {"index": 0, "message": {"role": "assistant", "content": result["output"]}, "finish_reason": reason}]})
        self.server.completed += 1
        emit("requests", count=self.server.completed)


def local_server(port, predictor):
    if predictor.task != "text-generation":
        raise ValueError("Chat serving requires a text generation checkpoint.")
    if type(port) is not int or (port != 0 and not 1024 <= port <= 65535):
        raise ValueError("Choose an available port from 1024 to 65535, or 0 for automatic.")
    server = HTTPServer(("127.0.0.1", port), Handler)
    server.key = secrets.token_urlsafe(32)
    server.predictor = predictor
    server.created = int(time.time())
    server.completed = 0
    return server


def copy_artifact(source, target, adapter):
    # Never copy workspace code, run logs, raw datasets or credentials.
    allowed = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
               "tokenizer.model", "added_tokens.json", "special_tokens_map.json", "vocab.json",
               "vocab.txt", "merges.txt", "spiece.model", "sentencepiece.bpe.model", "chat_template.jinja",
               "preprocessor_config.json", "processor_config.json", "image_processor_config.json",
               "model.safetensors.index.json", "adapter_config.json", "LICENSE", "LICENSE.txt", "NOTICE"}
    files = [p for p in source.iterdir() if p.is_file() and (p.name in allowed or
             (p.suffix == ".safetensors" and (p.stem in ("model", "adapters", "adapter_model") or p.stem.startswith("model-"))))]
    if adapter:
        # The base checkpoint already includes its tokenizer. Keep adapter bundles small.
        files = [p for p in files if p.name in {"adapter_model.safetensors", "adapters.safetensors",
                                               "adapter_config.json", "LICENSE", "LICENSE.txt", "NOTICE"}]
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("No supported safetensors weights found in this folder.")
    if adapter and not (source / "adapter_config.json").is_file():
        raise ValueError("Missing adapter configuration.")
    if shutil.disk_usage(target.parent).free < sum(p.stat().st_size for p in files):
        raise ValueError("Not enough free space for this export.")
    target.mkdir()
    for path in files:
        if adapter and path.name == "adapter_config.json":
            settings = json.loads(path.read_text(encoding="utf-8"))
            for field in ("data", "adapter_path", "resume_adapter_file", "model", "base_model_name_or_path"):
                if isinstance(settings.get(field), str) and Path(settings[field]).is_absolute():
                    settings.pop(field)
            (target / path.name).write_text(json.dumps(settings, indent=2), encoding="utf-8")
        else:
            shutil.copyfile(path, target / path.name)


def merge(base, adapter, target, backend):
    if backend == "mlx":
        from mlx.utils import tree_unflatten
        from mlx_lm.utils import load, save
        model, tokenizer, config = load(str(base), adapter_path=str(adapter), return_config=True, trust_remote_code=False)
        layers = [(name, module.fuse(dequantize=False)) for name, module in model.named_modules() if hasattr(module, "fuse")]
        if not layers:
            raise ValueError("No compatible MLX adapter layers were found.")
        model.update_modules(tree_unflatten(layers))
        save(target, str(base), model, tokenizer, config)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(str(base), local_files_only=True, trust_remote_code=False, use_safetensors=True)
        model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
        model.merge_and_unload(safe_merge=True).save_pretrained(target, safe_serialization=True)
        AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False).save_pretrained(target)


def export(config):
    action = config["action"]
    parent = Path(config["destination"]).resolve(strict=True)
    run = Path(config["runPath"]).resolve(strict=True) if config.get("runPath") else None
    adapter = False
    if run:
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest.get("status") != "trained":
            raise ValueError("Select a completed training run.")
        adapter = manifest.get("task", "text-generation") == "text-generation"
        source = run / ("adapter" if adapter else "model")
    else:
        source = Path(config["modelPath"]).resolve(strict=True)
        if (source / ".weights").is_dir():
            source = source / ".weights"
    with tempfile.TemporaryDirectory(prefix=".huggingbox-", dir=parent) as tmp:
        target = Path(tmp) / "artifact"
        if action == "export":
            copy_artifact(source, target, adapter)
        elif action == "merge" and adapter:
            from .lab import identity
            base = manifest["model"]
            if identity(base["path"])["sha256"] != base["sha256"]:
                raise ValueError("Base weights have changed since training.")
            merge(base["path"], source, target, manifest["backend"])
        elif action in ("mlx4", "mlx8") and not run:
            if not (source / "config.json").is_file():
                raise ValueError("Select a local Transformers checkpoint.")
            cfg = json.loads((source / "config.json").read_text())
            if cfg.get("quantization") or cfg.get("quantization_config"):
                raise ValueError("Use an unquantized checkpoint.")
            from mlx_lm.convert import convert
            convert(str(source), str(target), quantize=True, q_bits=int(action[-1]), trust_remote_code=False)
        else:
            raise ValueError("This operation does not support the selected artifact.")
        # MLX copies Python files from the local source. Keep only model assets.
        for generated in target.glob("*.py"):
            generated.unlink()
        final = parent / f'huggingbox-{action}-{secrets.token_hex(5)}'
        total = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
        target.rename(final)
        return {"path": str(final), "bytes": total}


def emit(event, **fields):
    print("HB_DEPLOY " + json.dumps({"event": event, **fields}), flush=True)


def main():
    config = json.loads(sys.stdin.readline())
    if config["action"] != "serve":
        emit("exported", **export(config))
        return
    from .arena import Predictor
    predictor = Predictor({**config, "maxTokens": 128})
    with local_server(config["port"], predictor) as server:
        # An unexpected desktop exit closes the pipe and shuts down the listener.
        def watch():
            sys.stdin.read()
            server.shutdown()
        threading.Thread(target=watch, daemon=True).start()
        emit("ready", port=server.server_port, key=server.key)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        emit("failed", message=str(error))
        sys.exit(1)
