"""Numerical and temporal invariants of the accelerated TrackNet worker."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from backend import fast_track


class FastTrackTest(unittest.TestCase):
    def test_non_background_and_compactness(self):
        mask = np.zeros((16, 32), dtype=np.uint8)
        self.assertIsNone(fast_track._position(mask))
        mask[4, 1] = 255
        self.assertIsNone(fast_track._position(mask))
        mask[4, 2] = 1
        self.assertEqual(fast_track._position(mask), [1.5, 4.0, 2])
        mask[4, 2] = 0
        mask[4, 13] = 2
        self.assertIsNone(fast_track._position(mask))  # median radius is exactly six

    def test_disabled_and_custom_probes_fall_back_before_loading_torch(self):
        with patch.dict(os.environ, RALLY_FAST_TRACK="0"):
            self.assertFalse(fast_track.track(None, None))
        with patch.dict(os.environ, RALLY_FAST_TRACK="1"):
            self.assertFalse(fast_track.track(None, SimpleNamespace(__file__=__file__)))

    def test_history_frames_progress_and_single_frame_tail(self):
        blocks = []
        n = 2 * fast_track._BLOCK + 3
        frames = np.arange(n, dtype=np.uint8)[:, None, None, None]
        net = object()
        fake = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
            inference_mode=nullcontext,
            from_numpy=lambda data: SimpleNamespace(to=lambda device: data),
        )

        def masks(model, block):
            self.assertIs(model, net)
            blocks.append(block[:, 0, 0, 0].tolist())
            result = np.zeros((len(block) - 2, 1, n + 1), dtype=np.uint8)
            for i, x in enumerate(blocks[-1][2:]):
                result[i, 0, x:x + 2] = 1
            return result

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.save(work / "frames.npy", frames)
            with (patch.dict(sys.modules, {"torch": fake}),
                  patch.object(fast_track, "supported", return_value=True),
                  patch.object(fast_track, "_masks", masks)):
                self.assertTrue(fast_track.track(work, None, model=net))
            self.assertEqual(blocks, [list(range(i, min(n, i + fast_track._BLOCK + 2)))
                                      for i in (0, fast_track._BLOCK, 2 * fast_track._BLOCK)])
            self.assertEqual((work / "completed").read_bytes(), b"." * (n - 2))
            self.assertEqual(json.loads((work / "track.json").read_bytes()),
                             [None, None] + [[i + .5, 0., 2] for i in range(2, n)])
            self.assertFalse(list(work.glob("part*")))
            np.testing.assert_array_equal(np.load(work / "frames.npy"), frames)

    def test_single_input_shape_channel_order_normalization_and_ties(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Run in the TrackNet interpreter for the tensor check")
        frames = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)
        seen = []

        def model(x):
            i = len(seen) + 2
            expected = np.concatenate([frames[i], frames[i - 1], frames[i - 2]], axis=-1)
            ref = torch.from_numpy(expected).to(dtype=torch.float32)
            self.assertTrue(torch.equal(x, ref.permute(2, 0, 1).unsqueeze(0) / 255.))
            seen.append(i)
            logits = torch.zeros((1, 256, 2, 3))
            logits[0, 255, 0, 1] = 2
            logits[0, 0, 0, 0] = logits[0, 13, 0, 0] = 3
            return logits

        result = fast_track._masks(model, torch.from_numpy(frames))
        self.assertEqual(seen, [2, 3])
        self.assertEqual(result.tolist(), [[[0, 255, 0], [0, 0, 0]]] * 2)
