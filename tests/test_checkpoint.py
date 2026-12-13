import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from utils.checkpoint import read_checkpoint, load_model_state


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.source = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
        self.target = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))

    def assert_equal_state(self):
        for k, v in self.source.state_dict().items():
            torch.testing.assert_close(v, self.target.state_dict()[k])

    def test_original_checkpoint_format(self):
        optimizer = torch.optim.AdamW(self.source.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'best_model.pth'
            torch.save({'state_dict': self.source.state_dict(), 'epoch': 12,
                        'best_iou': 0.7, 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(), 'scaler': {}}, path)
            checkpoint = read_checkpoint(path)
            self.assertEqual(checkpoint['epoch'], 12)
            load_model_state(self.target, checkpoint)
            self.assert_equal_state()

    def test_raw_state_dict(self):
        load_model_state(self.target, self.source.state_dict())
        self.assert_equal_state()

    def test_ddp_prefix(self):
        state = {'module.' + k: v for k, v in self.source.state_dict().items()}
        load_model_state(self.target, {'model': state})
        self.assert_equal_state()

    def test_wrapped_target(self):
        load_model_state(nn.DataParallel(self.target), self.source.state_dict())
        self.assert_equal_state()

    def test_missing_key_rejected(self):
        state = self.source.state_dict()
        state.pop('0.weight')
        with self.assertRaises(RuntimeError):
            load_model_state(self.target, state)

    def test_shape_mismatch_rejected(self):
        state = self.source.state_dict()
        state['0.weight'] = torch.zeros(1, 1)
        with self.assertRaises(RuntimeError):
            load_model_state(self.target, state)

    def test_safetensors(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.safetensors'
            save_file(dict(self.source.state_dict()), str(path))
            load_model_state(self.target, read_checkpoint(path))
            self.assert_equal_state()


if __name__ == '__main__':
    unittest.main()
