from __future__ import annotations

import unittest

import torch

from src.data.daisee_dataset import TARGET_ORDER
from src.models.classification_heads import (
    ClassificationHeadsOutput,
    FourTaskClassificationHeads,
)
from src.models.temporal_attention import TemporalAttentionOutput


class FourTaskClassificationHeadsContractTests(unittest.TestCase):
    BATCH_SIZE = 3

    def setUp(self) -> None:
        torch.manual_seed(19)
        self.model = FourTaskClassificationHeads(input_dim=256).eval()

    def _clip_features(self, width: int = 256) -> torch.Tensor:
        return torch.randn(self.BATCH_SIZE, width, dtype=torch.float32)

    def test_returns_four_independent_four_class_logits_in_loader_order(self) -> None:
        with torch.inference_mode():
            output = self.model(self._clip_features())

        self.assertIsInstance(output, ClassificationHeadsOutput)
        self.assertEqual(output.logits.shape, (self.BATCH_SIZE, 4, 4))
        self.assertEqual(output.logits.dtype, torch.float32)
        self.assertEqual(output.task_order, TARGET_ORDER)
        self.assertEqual(output.logits_for("Engagement").shape, (self.BATCH_SIZE, 4))
        self.assertEqual(output.logits_for("Frustration").shape, (self.BATCH_SIZE, 4))
        self.assertEqual(self.model.output_shape_per_clip, (4, 4))

        parameter_ids = {id(head.weight) for head in self.model.heads.values()}
        self.assertEqual(len(parameter_ids), 4)

    def test_accepts_the_typed_temporal_attention_result(self) -> None:
        clip_features = self._clip_features()
        temporal_output = TemporalAttentionOutput(
            clip_features=clip_features,
            attention_weights=torch.full((self.BATCH_SIZE, 5), 0.2, dtype=torch.float32),
            sequence_mask=torch.ones(self.BATCH_SIZE, 5, dtype=torch.bool),
        )
        with torch.inference_mode():
            direct = self.model(clip_features)
            typed = self.model(temporal_output)
        torch.testing.assert_close(direct.logits, typed.logits)

    def test_supports_the_1024d_baseline_clip_vector_when_configured_explicitly(self) -> None:
        baseline_heads = FourTaskClassificationHeads(input_dim=1024).eval()
        with torch.inference_mode():
            output = baseline_heads(self._clip_features(width=1024))
        self.assertEqual(output.logits.shape, (self.BATCH_SIZE, 4, 4))

    def test_rejects_wrong_feature_shape_or_dtype_before_linear_layers(self) -> None:
        with self.assertRaisesRegex(ValueError, "feature width"):
            self.model(self._clip_features(width=255))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model(torch.randn(self.BATCH_SIZE, 1, 256, dtype=torch.float32))
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            self.model(torch.zeros(self.BATCH_SIZE, 256, dtype=torch.uint8))
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            self.model(torch.zeros(self.BATCH_SIZE, 256, dtype=torch.float64))

    def test_rejects_non_four_class_configuration_and_unknown_task_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly four"):
            FourTaskClassificationHeads(num_classes=3)
        with torch.inference_mode():
            output = self.model(self._clip_features())
        with self.assertRaisesRegex(ValueError, "Unknown DAiSEE task"):
            output.logits_for("Mood")


if __name__ == "__main__":
    unittest.main()
