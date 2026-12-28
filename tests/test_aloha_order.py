import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np

from examples.aloha_real import convert_aloha_data_to_lerobot as converter


class EpisodeOrderTests(unittest.TestCase):
    def test_episode_selection_after_nine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index in range(12):
                with h5py.File(root / f"episode_{index}.hdf5", "w") as episode:
                    episode["action"] = np.full((1, 14), index)
                    episode["observations/qpos"] = np.zeros((1, 14))
                    for camera in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"):
                        episode["observations/images/" + camera] = np.zeros((1, 4, 4, 3), dtype=np.uint8)

            dataset = Mock()
            with patch.object(converter, "LEROBOT_HOME", root / "cache"), patch.object(
                converter, "create_empty_dataset", return_value=dataset
            ):
                converter.port_aloha(root, "demo", episodes=[2, 10, 1], push_to_hub=False)
            actions = [call.args[0]["action"][0].item() for call in dataset.add_frame.call_args_list]
            self.assertEqual(actions, [2, 10, 1])
            self.assertEqual(dataset.save_episode.call_count, 3)
