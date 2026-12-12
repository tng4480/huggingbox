import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from hf_auto_runner.deploy import MODEL, export, generation_request, local_server


class DeployTests(unittest.TestCase):
    def test_chat_preserves_history_but_never_accepts_model_paths(self):
        history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        body = {"model": MODEL, "max_completion_tokens": 16,
                "messages": [{"role": "system", "content": "Be brief"}, *history,
                             {"role": "user", "content": "How are you?"}]}
        prompt, options = generation_request(body)
        self.assertEqual(prompt, "How are you?")
        self.assertEqual(options, {"system": "Be brief", "history": history, "maxTokens": 16})
        for extra in ({"modelPath": "/tmp"}, {"stream": True}, {"temperature": True},
                      {"model": "wrong"}, {"max_tokens": 5}, {"max_completion_tokens": 99999}):
            with self.assertRaises(ValueError):
                generation_request({**body, **extra})

    def test_classifier_cannot_be_served_as_chat(self):
        with self.assertRaises(ValueError):
            local_server(0, Mock(task="image-classification"))

    def test_export_is_new_and_skips_training_files(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input"
            source.mkdir()
            for name in ("model.safetensors", "config.json", "training.jsonl", "log.txt", "run.py"):
                (source / name).write_text("fixture")
            config = {"modelPath": str(source), "destination": folder, "action": "export"}
            first, second = export(config), export(config)
            self.assertNotEqual(first["path"], second["path"])
            self.assertEqual({p.name for p in Path(first["path"]).iterdir()}, {"model.safetensors", "config.json"})
            self.assertTrue((source / "training.jsonl").exists())

    def test_compact_adapter_omits_duplicate_tokenizer_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            adapter = run / "adapter"
            adapter.mkdir(parents=True)
            (run / "manifest.json").write_text(json.dumps({"status":"trained"}))
            (adapter / "tokenizer.json").write_text("fixture")
            (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(run), "rank":8}))
            (adapter / "adapter_model.safetensors").write_text("fixture")
            result = Path(export({"runPath": str(run), "destination": folder, "action": "export"})["path"])
            self.assertEqual(json.loads((result / "adapter_config.json").read_text()), {"rank":8})
            self.assertFalse((result / "tokenizer.json").exists())

    def test_failed_adapter_export_leaves_no_partial_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            (run / "adapter").mkdir(parents=True)
            (run / "manifest.json").write_text(json.dumps({"status": "trained"}))
            with self.assertRaises(ValueError):
                export({"runPath": str(run), "destination": folder, "action": "export"})
            self.assertEqual(list(Path(folder).iterdir()), [run])
