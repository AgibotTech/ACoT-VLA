import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np

from examples.aloha_real import convert_aloha_data_to_lerobot as converter


class EpisodeFrameTests(unittest.TestCase):
    def test_misaligned_data_fails_before_adding_frames(self):
        fields = ["action", "observations/qpos", "observations/qvel", "observations/effort"]
        cameras = [f"observations/images/{cam}" for cam in
                   ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode_0.hdf5"
            for mismatch in fields + cameras:
                for count in (1, 3):
                    with self.subTest(mismatch=mismatch, count=count):
                        with h5py.File(path, "w") as ep:
                            for name in fields + cameras:
                                shape = (4, 4, 3) if name in cameras else (14,)
                                ep[name] = np.zeros((count if name == mismatch else 2, *shape))
                        dataset = Mock()
                        with self.assertRaisesRegex(ValueError, "episode_0.hdf5"):
                            converter.populate_dataset(dataset, [path], "demo")
                        dataset.add_frame.assert_not_called()
                        dataset.save_episode.assert_not_called()

            with h5py.File(path, "w") as ep:
                for name in ("action", "observations/qpos"):
                    ep[name] = np.zeros((2, 14))
                for name in cameras:
                    ep[name] = np.zeros((2, 4, 4, 3), dtype=np.uint8)
            dataset = Mock()
            converter.populate_dataset(dataset, [path], "demo")
            self.assertEqual(dataset.add_frame.call_count, 2)
            dataset.save_episode.assert_called_once_with(task="demo")
