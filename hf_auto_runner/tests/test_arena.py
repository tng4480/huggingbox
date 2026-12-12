"""CPU-only tests for the contracts shared by Playground, Arena and deployment."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

from hf_auto_runner.arena import Predictor, conversation, decoding, gguf_layers, render_prompt, resolve_source, run_batch, serve_turns
from hf_auto_runner.lab import identity


class ArenaTests(unittest.TestCase):
    def test_one_load_per_batch_and_row_error_recovery(self):
        with patch('hf_auto_runner.arena.Predictor') as model:
            model.return_value.predict.side_effect = [
                {'index': 0, 'output': 'hello'}, ValueError('bad input'), {'index': 2, 'output': 'ok'}
            ]
            rows = list(run_batch({'prompts': ['1', '2', '3']}))
            model.assert_called_once()
            self.assertEqual([r['index'] for r in rows], [0, 1, 2])
            self.assertEqual(rows[1]['error'], 'bad input')
            self.assertEqual(rows[2]['output'], 'ok')

    def test_interactive_reuse_is_opt_in_and_request_history_does_not_leak(self):
        first = {'keepWarm':True, 'prompts':['first'], 'history':[{'role':'user','content':'prior'}]}
        second = {'keepWarm':True, 'prompts':['second']}
        output = StringIO()
        with patch('hf_auto_runner.arena.Predictor') as model, redirect_stdout(output):
            model.return_value.predict.return_value = {'index':0, 'output':'reply'}
            serve_turns(map(json.dumps, [first, second]))
            model.assert_called_once_with({'keepWarm':True})
            calls = model.return_value.predict.call_args_list
            self.assertEqual([c.args[0] for c in calls], ['first','second'])
            self.assertNotIn('history', calls[1].kwargs['options'])
            self.assertEqual(output.getvalue().count('HB_DONE'), 2)
            with self.assertRaisesRegex(ValueError,'configuration changed'):
                serve_turns(map(json.dumps, [second, {**first,'seed':4}]))
            with self.assertRaisesRegex(ValueError,'exactly one'):
                serve_turns([json.dumps({'prompts':['no opt in']})])

    def test_invalid_request_rejected_before_loading(self):
        for prompts in ([], [''] * 501, 'not a list'):
            with self.assertRaisesRegex(ValueError, '500'):
                list(run_batch({'prompts': prompts}))
        for options in ({'temperature': float('nan')}, {'maxTokens': True}, {'maxTokens': 1.5},
                        {'seed': -1}, {'temperature': 2.1}, {'topP': 0}):
            with self.assertRaises(ValueError):
                decoding(options)

    def test_request_overrides_do_not_change_next_turn(self):
        predictor = Predictor.__new__(Predictor)
        predictor.config = {'seed': 23}
        predictor.task = 'text-generation'
        predictor._generate = Mock(return_value=('reply', 5))
        row = predictor.predict('hi', options={'system': 'short', 'seed': 45})
        self.assertEqual(row['tokens'], 5)
        self.assertEqual(predictor._generate.call_args.args[1]['seed'], 45)
        predictor.predict('again')
        messages, params = predictor._generate.call_args.args
        self.assertEqual(params['seed'], 23)
        self.assertEqual(messages, [{'role': 'user', 'content': 'again'}])

    def test_chat_template_and_fallback(self):
        messages = conversation('now', {'system': 's', 'history': [
            {'role': 'user', 'content': 'then'}, {'role': 'assistant', 'content': 'before'}
        ]})
        self.assertEqual(render_prompt(None, messages), 'system: s\nuser: then\nassistant: before\nuser: now\nassistant:')
        self.assertEqual(render_prompt(None, conversation('plain', {})), 'plain')
        with self.assertRaises(ValueError):
            conversation('now', {'history': [{'role': 'system', 'content': 'invalid'}]})

    def test_local_backend_and_gguf_selection(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory).resolve() / '.weights'
            folder.mkdir()
            request = {'modelPath': directory}
            file = folder / 'model.gguf'
            file.touch()
            self.assertEqual(resolve_source(request)[1:3], ('gguf', str(file)))
            (folder / 'alt.gguf').touch()
            with self.assertRaisesRegex(ValueError, 'one specific'):
                resolve_source(request)
            (folder / 'config.json').write_text('{"quantization":{"bits":4}}')
            self.assertEqual(resolve_source(request)[1], 'mlx')
            self.assertEqual(resolve_source({**request, 'backend':'torch'})[1], 'torch')

    def test_gguf_layer_budget_includes_all_shards(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for i in (1, 2):
                (root / f'model-{i:05}-of-00002.gguf').write_bytes(b'x' * 2048)
            first = root / 'model-00001-of-00002.gguf'
            self.assertEqual(gguf_layers(first, {'device': 'cpu'}), 0)
            self.assertEqual(gguf_layers(first, {'gpuVramGb': 4}), -1)
            self.assertEqual(gguf_layers(first, {'gpuVramGb': 2560 / 1024**3}), 16)

    def test_managed_multi_quantization_folder_uses_selected_shards(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            files = ['model-00001-of-00002.gguf', 'model-00002-of-00002.gguf']
            for name in files + ['old.gguf']:
                (root / name).touch()
            (root / '.huggingbox_complete').write_text(json.dumps({
                'schema': 1, 'runtime': 'llama_cpp', 'gguf': files[1],
                'files': [{'path': name, 'size': 0} for name in files]
            }))
            self.assertEqual(resolve_source({'modelPath': directory})[2], str(root / files[0]))
            (root / files[0]).unlink()
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                resolve_source({'modelPath': directory})

    def test_run_pins_the_base_model_and_rejects_drift(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            base = folder / 'original'
            base.mkdir()
            (base / 'config.json').write_text('{}')
            (base / 'model.safetensors').write_bytes(b'original')
            (folder / 'adapter').mkdir()
            (folder / 'manifest.json').write_text(json.dumps({
                'model': identity(str(base)), 'backend': 'torch', 'status': 'trained'
            }))
            request = {'runPath': directory, 'backend': 'mlx', 'modelPath': 'unused'}
            self.assertEqual(resolve_source(request), (
                'text-generation', 'torch', str(base), str(folder / 'adapter')
            ))
            (base / 'model.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                resolve_source(request)

    def test_classifier_uses_exported_model_without_training_data(self):
        with TemporaryDirectory() as directory:
            path = Path(directory).resolve()
            (path / 'model').mkdir()
            (path / 'model' / 'config.json').write_text('{}')
            (path / 'manifest.json').write_text(json.dumps({
                'task': 'text-classification', 'backend': 'torch', 'status': 'trained'
            }))
            self.assertEqual(resolve_source({'runPath': directory}), (
                'text-classification', 'torch', str(path / 'model'), None
            ))


if __name__ == '__main__':
    unittest.main()
