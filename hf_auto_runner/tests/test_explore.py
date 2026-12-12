import importlib.util
import unittest
from hf_auto_runner.explore import documents, intervention


class ExplorationTests(unittest.TestCase):
    def test_bounded_input(self):
        self.assertEqual(documents({'dataset': '["a", "b", "c"]', 'query': ' hey '}), (['a','b','c'], 'hey'))
        for data in (['a'], ['x'] * 257, ['a', 'b', '  '], [1,2,3]):
            with self.assertRaises(ValueError):
                documents({'dataset': data})

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'needs PyTorch')
    def test_block_hook_is_temporary_and_identity_is_a_control(self):
        import torch
        from types import SimpleNamespace

        class Tiny(torch.nn.Module):
            def forward(self, x, use_cache):
                return SimpleNamespace(logits=self.block(x))

        model = Tiny()
        model.block = torch.nn.ReLU()
        inputs = {'x': torch.tensor([[[-1., 1.], [-1., 1.]]])}
        original, changed = intervention(model, inputs, model.block, 1, 0.)
        self.assertFalse(torch.equal(original, changed))
        for position, scale in [(0, 0.), (1, 1.)]:
            original, changed = intervention(model, inputs, model.block, position, scale)
            self.assertTrue(torch.equal(original, changed))
        self.assertFalse(model.block._forward_hooks)
