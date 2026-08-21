from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.data.daisee_dataset import (
    DAiSEECropDataset,
    _clean_clip_id,
    _initialize_dataloader_worker,
    build_dataloader,
    load_crop_cache_manifest,
)
from src.data.frame_sampling import sample_segment_indices
from src.data.transforms import ImageNetNormalize
from src.paths import ProjectPaths


class DataLoaderContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        clip_id = "5000441001"
        cache_root = root / "daisee_crop_cache_v1"
        person_dir = cache_root / "Validation" / "500044"
        person_dir.mkdir(parents=True)
        self.expected_archive = person_dir / f"{clip_id}.npz"
        num_available = 30
        images = np.zeros((num_available, 224, 224, 3), dtype=np.uint8)
        images[:, 52:172, 88:136, :] = 225
        images[:, 92:132, 48:176, :] = 120
        np.savez_compressed(
            self.expected_archive,
            frame_ids=np.arange(num_available, dtype=np.int64),
            geometry=np.zeros((num_available, 3, 7), dtype=np.float32),
            view_mask=np.ones((num_available, 3), dtype=np.bool_),
            view_order=np.asarray(["global", "face", "eyes"]),
            **{"global": images, "face": images.copy(), "eyes": images.copy()},
        )
        (cache_root / "crop_cache_manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "clips_total": 1,
                    "valid_existing": 1,
                    "cached_views": ["global", "face", "eyes"],
                    "requested_views": ["global", "face"],
                    "missing": 0,
                    "failed": 0,
                    "stale": 0,
                }
            ),
            encoding="utf-8",
        )

        labels_dir = root / "Labels"
        labels_dir.mkdir()
        with (labels_dir / "ValidationLabels.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["ClipID", "Boredom", "Engagement", "Confusion", "Frustration "])
            writer.writerow([f"{clip_id}.avi", 1, 2, 3, 0])
        self.paths = ProjectPaths.from_root(root)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_validation_sampling_uses_segment_centres(self) -> None:
        self.assertEqual(
            sample_segment_indices(50, 10, training=False).tolist(),
            [2, 7, 12, 17, 22, 27, 32, 37, 42, 47],
        )

    def test_video_filename_suffixes_are_removed_from_clip_ids(self) -> None:
        self.assertEqual(_clean_clip_id("2026140111.mp4"), "2026140111")
        self.assertEqual(_clean_clip_id("1100011002.avi"), "1100011002")
        self.assertEqual(_clean_clip_id(" 2026140111.MP4 "), "2026140111")

    def test_manifest_is_loaded_from_the_copied_cache_location(self) -> None:
        manifest = load_crop_cache_manifest(self.paths)
        self.assertEqual(manifest.schema_version, 1)
        self.assertEqual(manifest.clips_total, 1)
        self.assertEqual(manifest.cached_views, ("global", "face", "eyes"))

    def test_label_without_cache_archive_is_explicitly_skipped(self) -> None:
        with (self.paths.labels / "ValidationLabels.csv").open(
            "a", newline="", encoding="utf-8"
        ) as handle:
            csv.writer(handle).writerow(["5000441999.mp4", 0, 0, 0, 0])

        with self.assertWarnsRegex(RuntimeWarning, "cannot be sampled"):
            dataset = DAiSEECropDataset(
                split="validation", experiment="b1", paths=self.paths, num_frames=10
            )
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset.pairing.label_count, 2)
        self.assertEqual(dataset.pairing.archive_count, 1)
        self.assertEqual(dataset.pairing.labels_without_archives, ("5000441999",))

    def test_all_experiment_view_contracts(self) -> None:
        expected_views = {
            "b1": {"global"},
            "a1": {"global"},
            "a2": {"global", "face"},
            "a3": {"global", "face", "eyes"},
        }
        for experiment, views in expected_views.items():
            with self.subTest(experiment=experiment):
                dataset = DAiSEECropDataset(
                    split="validation", experiment=experiment, paths=self.paths, num_frames=10
                )
                self.assertEqual(dataset.records[0].archive_path, self.expected_archive)
                sample = dataset[0]
                present = {view for view in ("global", "face", "eyes") if view in sample}
                self.assertEqual(present, views)
                self.assertEqual(sample["global"].shape, (10, 3, 224, 224))
                self.assertEqual(sample["global"].dtype, torch.uint8)
                self.assertEqual(sample["geometry"].shape, (10, 3, 7))
                self.assertEqual(sample["geometry"].dtype, torch.float32)
                self.assertEqual(sample["view_mask"].shape, (10, 3))
                self.assertEqual(sample["view_mask"].dtype, torch.bool)
                self.assertEqual(sample["frame_ids"].shape, (10,))
                self.assertEqual(sample["targets"].tolist(), [2, 1, 3, 0])

    def test_dataloader_and_accelerator_transform(self) -> None:
        dataset = DAiSEECropDataset(
            split="validation", experiment="a3", paths=self.paths
        )
        batch = next(iter(build_dataloader(dataset, batch_size=1, num_workers=0)))
        self.assertEqual(batch["global"].shape, (1, 10, 3, 224, 224))
        normalized = ImageNetNormalize()(batch["global"])
        self.assertEqual(normalized.shape, batch["global"].shape)
        self.assertEqual(normalized.dtype, torch.float32)

    def test_worker_loader_uses_spawn_timeout_and_single_thread_initializer(self) -> None:
        dataset = DAiSEECropDataset(
            split="validation", experiment="a1", paths=self.paths
        )
        loader = build_dataloader(
            dataset,
            batch_size=1,
            num_workers=1,
            persistent_workers=False,
            multiprocessing_context="spawn",
            timeout_seconds=7.0,
        )
        assert loader.multiprocessing_context is not None
        self.assertEqual(loader.multiprocessing_context.get_start_method(), "spawn")
        self.assertEqual(loader.timeout, 7.0)
        self.assertIs(loader.worker_init_fn, _initialize_dataloader_worker)

    def test_unsafe_fork_context_is_rejected(self) -> None:
        dataset = DAiSEECropDataset(
            split="validation", experiment="a1", paths=self.paths
        )
        with self.assertRaisesRegex(ValueError, "multiprocessing_context"):
            build_dataloader(
                dataset,
                batch_size=1,
                num_workers=1,
                multiprocessing_context="fork",
            )

    def test_rotation_uses_one_angle_for_all_frames_and_views(self) -> None:
        unrotated = DAiSEECropDataset(
            split="validation",
            experiment="a3",
            paths=self.paths,
            num_frames=10,
            rotation_degrees=0.0,
        )[0]
        augmented_dataset = DAiSEECropDataset(
            split="validation",
            experiment="a3",
            paths=self.paths,
            num_frames=10,
            rotation_degrees=10.0,
        )
        with patch.object(
            augmented_dataset,
            "_worker_rng",
            return_value=np.random.default_rng(7),
        ):
            augmented = augmented_dataset[0]

        self.assertFalse(torch.equal(augmented["global"], unrotated["global"]))
        self.assertTrue(torch.equal(augmented["global"], augmented["face"]))
        self.assertTrue(torch.equal(augmented["face"], augmented["eyes"]))


if __name__ == "__main__":
    unittest.main()
