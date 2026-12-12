"""Training invariants and optional CPU-only checkpoint tests (no downloads)."""

import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hf_auto_runner import lab
from hf_auto_runner.training import (
    batches,
    check_test_rows,
    split_metadata,
    verify_inputs,
    optimize,
    full_validation,
)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.rows = '\n'.join(json.dumps({'prompt': str(i), 'completion': str(i + 1)}) for i in range(100))

    def test_train_seed_does_not_change_membership(self):
        def sample(**settings):
            config = lab.parameters({'backend': 'torch', 'dataset': self.rows, **settings})
            return split_metadata(
                lab.dataset(config['dataset'], config['split_seed']), config['split_seed']
            )

        self.assertEqual(sample(seed=42), sample(seed=43))
        self.assertNotEqual(sample(seed=42)['split_id'], sample(split_seed=43)['split_id'])

    def test_split_and_content_checks(self):
        splits = lab.dataset(self.rows)
        meta = split_metadata(splits, 42)
        check_test_rows(list(reversed(splits['test'])), meta)
        with self.assertRaisesRegex(ValueError, 'held-out'):
            check_test_rows(splits['train'], meta)
        model = {'sha256': 'm'}
        config = {
            'dataset': self.rows,
            'expected_model_sha256': 'm',
            'expected_dataset_sha256': hashlib.sha256(self.rows.encode()).hexdigest(),
            'expected_split_id': meta['split_id'],
        }
        verify_inputs(config, model, meta)
        for key in ('expected_model_sha256', 'expected_dataset_sha256', 'expected_split_id'):
            with self.assertRaisesRegex(ValueError, 'changed'):
                verify_inputs({**config, key: 'other'}, model, meta)

    def test_uneven_batches_resume_in_next_epoch(self):
        rows = list(range(10))
        uninterrupted = list(islice(batches(rows, 4, 123, 0), 10))
        self.assertEqual(sorted(sum(uninterrupted[:3], [])), rows)
        self.assertEqual(uninterrupted[4:], list(islice(batches(rows, 4, 123, 4), 6)))
        self.assertNotEqual(uninterrupted[:3], uninterrupted[3:6])

    def test_input_boundaries(self):
        for key, bad in [
            ('split_seed', -1),
            ('batch_size', 33),
            ('batch_size', False),
            ('device', 'unknown'),
            ('eval_every', 0),
            ('validation_limit', 0),
        ]:
            with self.assertRaises(ValueError):
                lab.parameters({'backend': 'torch', key: bad})

    def test_compressed_train_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lab.save(root / 'config.json', {'action': 'train'})
            (root / 'dataset.jsonl.gz').write_bytes(gzip.compress(self.rows.encode()))
            with patch('sys.argv', ['lab', str(root / 'config.json')]), patch.object(
                lab, 'train', return_value={}
            ) as train, patch.object(lab, 'emit'):
                lab.main()
            self.assertEqual(train.call_args.args[0]['dataset'], self.rows)

    def test_torch_replay_matches_full_run(self):
        try:
            import torch
            from safetensors.torch import load_file
        except ImportError:
            self.skipTest('Run in a Lab PyTorch environment to exercise checkpoint recovery.')
        splits = {'train': list(range(9)), 'valid': [10, 11, 12, 13], 'test': [99]}

        def run(directory, steps, resume=None):
            torch.manual_seed(9)
            model = torch.nn.Sequential(
                torch.nn.Linear(1, 4), torch.nn.Dropout(p=0.2), torch.nn.Linear(4, 1)
            )
            config = lab.parameters(
                {
                    'backend': 'torch',
                    'steps': steps,
                    'batch_size': 3,
                    'validation_limit': 2,
                    'eval_every': 2,
                    'resume_path': resume,
                }
            )
            events = []
            best = {}

            def loss(batch):
                self.assertNotIn(99, batch)
                return model(torch.tensor(batch, dtype=torch.float).reshape(-1, 1)).square().mean(), len(
                    batch
                )

            def save():
                best.update({k: v.clone() for k, v in model.state_dict().items()})

            def emit(kind, **fields):
                events.append((kind, fields))

            directory.mkdir()
            stats = optimize(
                model, config, splits, loss, save, emit, state_dir=directory / 'training-state'
            )
            model.load_state_dict(best)
            full_validation(model, config, splits, loss, stats, emit)
            self.assertEqual(
                stats['best_val_loss'], min(d['val_loss'] for k, d in events if k == 'validation')
            )
            self.assertEqual(stats['selection_count'], 2)
            self.assertEqual(events[-1][1]['examples'], 4)
            return load_file(str(directory / 'training-state/last.safetensors'))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = run(root / 'full', 8)
            run(root / 'half', 4)
            replay = run(root / 'replay', 4, root / 'half')
            self.assertEqual(set(full), set(replay))
            for key in full:
                self.assertTrue(torch.equal(full[key], replay[key]), key)


if __name__ == '__main__':
    unittest.main()
