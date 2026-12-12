import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hf_auto_runner.preferences import main, split_pairs


def sample(n=10):
    return "\n".join(json.dumps({"prompt": f"color {i}", "chosen": "blue", "rejected": "red"})
                     for i in range(n))


class PreferenceTests(unittest.TestCase):
    def test_deterministic_disjoint_prompt_splits(self):
        rows = sample(100)
        splits = split_pairs(rows)
        self.assertEqual(splits, split_pairs("\n".join(reversed(rows.splitlines()))))
        self.assertEqual([len(v) for v in splits.values()], [80, 10, 10])
        self.assertEqual(len({r["prompt"] for part in splits.values() for r in part}), 100)

    def test_rejects_bad_pairs(self):
        for text in [sample(2), "{}", "[1]", "x", sample().replace("blue", "red"),
                     sample().replace("color 1", "COLOR   2")]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                split_pairs(text)

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch", "peft", "transformers", "tokenizers")),
                         "Optional local PyTorch training dependencies")
    def test_tiny_preference_run(self):
        import torch
        from hf_auto_runner.arena import Predictor
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
        from hf_auto_runner.preferences import margin, encode_pair
        from hf_auto_runner.lab import torch_model
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            words = ["unknown", "eos"] + list("abcdefghijklmnopqrstuvwxyzĠ0123456789")
            raw = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="unknown"))
            raw.pre_tokenizer = Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="unknown", eos_token="eos")
            tok.chat_template = "{{ messages[0]['content'] }} assistant {% if messages|length > 1 %}{{ messages[1]['content'] }} eos{% endif %}"
            tok.save_pretrained(model)
            torch.manual_seed(7)
            Qwen2ForCausalLM(Qwen2Config(
                vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
            )).save_pretrained(model)
            path = root / "config.json"
            config = {"action": "preferences", "backend": "torch", "device": "cpu",
                      "model_path": str(model), "steps": 4, "eval_every": 2, "rank": 2, "learning_rate": 0.005}
            path.write_text(json.dumps(config))
            with gzip.open(root / "dataset.jsonl.gz", "wt") as stream:
                stream.write(sample())
            with patch("sys.argv", ["preferences", str(path)]):
                main()
            result = json.loads((root / "result.json").read_text())
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "trained")
            self.assertNotIn("dataset", manifest["settings"])
            self.assertEqual(result["tested"], 1)
            self.assertGreater(result["mean_delta"], 0)
            base, tokenizer = torch_model(model, "cpu", training=True)
            encoded = encode_pair(tokenizer, split_pairs(sample())["test"][0], 128)
            with torch.no_grad():
                original = float(margin(base.eval(), encoded))
                predictor = Predictor({"runPath": str(root), "device": "cpu", "maxTokens": 2})
                self.assertIn("output", predictor.predict("color 5"))
                tuned = predictor.model
                self.assertAlmostEqual(float(margin(tuned, encoded)) - original, result["mean_delta"], places=5)
