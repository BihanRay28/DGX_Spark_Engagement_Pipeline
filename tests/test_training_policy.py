from __future__ import annotations

import re
import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.engine.trainer import TrainerConfig, _update_early_stopping_counter
from src.experiment_configs import ExperimentPreset, default_experiment_preset
from src.train import (
    _build_model,
    _build_optimizer,
    _default_run_name,
    _resolve_pin_memory,
    build_parser,
)


class RegularizedAblationPolicyTests(unittest.TestCase):
    def test_a1_a2_a3_share_the_supervisor_requested_defaults(self) -> None:
        for experiment in ("a1", "a2", "a3"):
            with self.subTest(experiment=experiment):
                preset = default_experiment_preset(experiment)
                self.assertEqual(preset.num_frames, 10)
                self.assertEqual(preset.minimum_epochs, 150)
                self.assertEqual(preset.epochs, 300)
                self.assertEqual(preset.early_stopping_patience, 10)
                self.assertGreaterEqual(preset.dropout, 0.5)
                self.assertLessEqual(preset.dropout, 0.6)
                self.assertGreater(preset.rotation_degrees, 0.0)
                self.assertGreater(preset.weight_decay, 0.0)

    def test_early_stopping_patience_starts_after_epoch_150(self) -> None:
        count = 0
        for epoch in range(1, 151):
            count = _update_early_stopping_counter(
                epoch=epoch,
                minimum_epochs=150,
                improved=False,
                current_count=count,
            )
        self.assertEqual(count, 0)

        for epoch in range(151, 161):
            count = _update_early_stopping_counter(
                epoch=epoch,
                minimum_epochs=150,
                improved=False,
                current_count=count,
            )
        self.assertEqual(count, 10)

        count = _update_early_stopping_counter(
            epoch=161,
            minimum_epochs=150,
            improved=True,
            current_count=count,
        )
        self.assertEqual(count, 0)

    def test_trainer_rejects_a_minimum_larger_than_the_maximum(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            TrainerConfig(
                experiment="a1",
                output_dir="unused",
                epochs=149,
                minimum_epochs=150,
            )

    def test_training_assembly_passes_shared_dropout_to_every_crop_stage(self) -> None:
        replacement = nn.Identity()
        with patch("src.train.CropAblationModel", return_value=replacement) as factory:
            model = _build_model("a3", use_imagenet_weights=False, dropout=0.5)
        self.assertIs(model, replacement)
        factory.assert_called_once_with(
            active_views=("global", "face", "eyes"),
            use_imagenet_weights=False,
            seca_dropout=0.5,
            bilstm_dropout=0.5,
            temporal_attention_dropout=0.5,
        )

    def test_optimizer_is_adam_with_coupled_l2_weight_decay(self) -> None:
        model = nn.Linear(4, 2)
        preset = default_experiment_preset("a1")
        optimizer = _build_optimizer(model, preset)
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertEqual(optimizer.defaults["weight_decay"], preset.weight_decay)

    def test_fresh_runs_are_the_cli_default_and_names_are_unique_style(self) -> None:
        args = build_parser().parse_args(["--experiment", "a1"])
        self.assertEqual(args.resume, "none")
        self.assertEqual(args.worker_start_method, "spawn")
        self.assertEqual(args.loader_timeout_seconds, 120.0)
        self.assertRegex(
            _default_run_name("a1"),
            re.compile(r"^a1_regularized_10f_\d{8}_\d{6}_\d{6}$"),
        )

    def test_preset_validation_rejects_invalid_epoch_contract(self) -> None:
        values = default_experiment_preset("a1").to_dict()
        values["epochs"] = 100
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            ExperimentPreset(**values)

    def test_gb10_unified_memory_disables_pinned_loader_buffers(self) -> None:
        with patch("src.train.torch.cuda.get_device_name", return_value="NVIDIA GB10"):
            self.assertFalse(
                _resolve_pin_memory(
                    torch.device("cuda"),
                    explicitly_disabled=False,
                )
            )

        with patch("src.train.torch.cuda.get_device_name", return_value="NVIDIA H100"):
            self.assertTrue(
                _resolve_pin_memory(
                    torch.device("cuda"),
                    explicitly_disabled=False,
                )
            )


if __name__ == "__main__":
    unittest.main()
