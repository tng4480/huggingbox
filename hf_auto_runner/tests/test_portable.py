import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from hf_auto_runner import portable


class PortableTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.job = {
            'schema': 1, 'task': 'text-generation', 'dataset': 'private sample',
            'steps': 10, 'model_sha256': '1' * 64, 'split_id': '2' * 64,
        }
        self.write()

    def write(self):
        raw = json.dumps(self.job).encode()
        (self.root / 'job.json').write_bytes(raw)
        self.checksum = hashlib.sha256(raw).hexdigest()
        (self.root / 'JOB.sha256').write_text(self.checksum)

    def test_checksum_and_no_injected_paths(self):
        job, digest = portable.read_job(self.root)
        self.assertEqual(job, self.job)
        self.assertEqual(digest, self.checksum)
        (self.root / 'job.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            portable.read_job(self.root)
        self.job['resume_path'] = '/unexpected'
        self.write()
        with self.assertRaisesRegex(ValueError, 'Unexpected job fields'):
            portable.read_job(self.root)

    def test_held_out_metrics_only_and_no_overwrite(self):
        runner = mock.Mock()
        runner.train.return_value = {'manifest': {
            'model': {'sha256': self.job['model_sha256']}, 'split_id': self.job['split_id'],
        }}
        runner.evaluate.return_value = {
            'rows': [{'prompt': 'private sample'}],
            'scores': {'base': 0.0, 'adapter': 1.0},
        }
        with mock.patch.dict(portable.TASKS, {'text-generation': runner}), \
                mock.patch.dict('sys.modules', {'torch': mock.Mock()}), \
                mock.patch.dict('os.environ'):
            report = portable.run(self.root, '/private/path', cpu=True)
            with self.assertRaises(FileExistsError):
                portable.run(self.root, '/private/path', cpu=True)
        runner.train.assert_called_once()
        config = runner.train.call_args.args[0]
        self.assertEqual(config['expected_model_sha256'], self.job['model_sha256'])
        self.assertEqual(config['expected_split_id'], self.job['split_id'])
        self.assertEqual(report['job_id'], self.checksum)
        self.assertEqual(report['trained'], 1)
        self.assertNotIn('private', (self.root / 'output' / 'report.json').read_text())
