from __future__ import annotations

import unittest

import torch

from src.models.bilstm import BiLSTMOutput
from src.models.temporal_attention import (
    TemporalAttentionOutput,
    TemporalAttentionPooler,
)


class TemporalAttentionPoolerContractTests(unittest.TestCase):
    BATCH_SIZE = 2
    NUM_FRAMES = 5

    def _baseline_features(self) -> torch.Tensor:
        return torch.randn(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            1024,
            dtype=torch.float32,
        )

    def _bilstm_output(self) -> BiLSTMOutput:
        mask = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]],
            dtype=torch.bool,
        )
        return BiLSTMOutput(
            contextualized_frames=torch.randn(
                self.BATCH_SIZE,
                self.NUM_FRAMES,
                256,
                dtype=torch.float32,
            ),
            sequence_mask=mask,
            lengths=torch.tensor([3, 5], dtype=torch.int64),
        )

    def test_baseline_pools_direct_1024d_densenet_features(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=1024, dropout=0.0).eval()
        with torch.inference_mode():
            output = pooler(self._baseline_features())

        self.assertIsInstance(output, TemporalAttentionOutput)
        self.assertEqual(output.clip_features.shape, (2, 1024))
        self.assertEqual(output.clip_features.dtype, torch.float32)
        self.assertEqual(output.attention_weights.shape, (2, 5))
        self.assertTrue(
            torch.allclose(
                output.attention_weights.sum(dim=1),
                torch.ones(2, dtype=torch.float32),
            )
        )
        self.assertTrue(torch.equal(output.sequence_mask, torch.ones(2, 5, dtype=torch.bool)))

    def test_ablation_pools_typed_bilstm_output_and_masks_padding(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=256, dropout=0.0).eval()
        bilstm_output = self._bilstm_output()
        with torch.inference_mode():
            output = pooler(bilstm_output)

        self.assertEqual(output.clip_features.shape, (2, 256))
        self.assertEqual(output.attention_weights.shape, (2, 5))
        self.assertTrue(torch.equal(output.sequence_mask, bilstm_output.sequence_mask))
        self.assertTrue(torch.equal(output.attention_weights[0, 3:], torch.zeros(2)))
        self.assertTrue(torch.allclose(output.attention_weights.sum(dim=1), torch.ones(2)))

    def test_masked_padding_cannot_change_the_baseline_clip_vector(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=1024, dropout=0.0).eval()
        features = self._baseline_features()
        mask = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]],
            dtype=torch.bool,
        )
        changed_padding = features.clone()
        changed_padding[0, 3:] = torch.randn_like(changed_padding[0, 3:]) * 1_000_000

        with torch.inference_mode():
            original = pooler(features, mask)
            changed = pooler(changed_padding, mask)

        torch.testing.assert_close(original.clip_features[0], changed.clip_features[0])
        self.assertTrue(torch.equal(original.attention_weights[0, 3:], torch.zeros(2)))
        self.assertTrue(torch.equal(changed.attention_weights[0, 3:], torch.zeros(2)))

    def test_accepts_bfloat16_direct_features_at_the_precision_boundary(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=1024, dropout=0.0).eval()
        with torch.inference_mode():
            output = pooler(self._baseline_features().to(torch.bfloat16))

        # Outside autocast, the pooler uses its float32 learned parameters.
        self.assertEqual(output.clip_features.dtype, torch.float32)
        self.assertEqual(output.attention_weights.dtype, torch.float32)

    def test_rejects_nonfloating_and_wrong_width_sequences(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=1024)
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            pooler(torch.zeros(2, 5, 1024, dtype=torch.uint8))
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            pooler(torch.zeros(2, 5, 1024, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "feature width"):
            pooler(torch.randn(2, 5, 256, dtype=torch.float32))

    def test_rejects_malformed_masks_and_empty_clips(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=1024)
        features = self._baseline_features()
        with self.assertRaisesRegex(TypeError, "torch.bool"):
            pooler(features, torch.ones(2, 5, dtype=torch.int64))
        with self.assertRaisesRegex(ValueError, "right-padded"):
            pooler(
                features,
                torch.tensor(
                    [[True, False, True, False, False], [True, True, True, True, True]],
                    dtype=torch.bool,
                ),
            )
        with self.assertRaisesRegex(ValueError, "at least one valid frame"):
            pooler(
                features,
                torch.tensor(
                    [[False, False, False, False, False], [True, True, True, True, True]],
                    dtype=torch.bool,
                ),
            )

    def test_rejects_inconsistent_typed_bilstm_output(self) -> None:
        pooler = TemporalAttentionPooler(input_dim=256)
        bilstm_output = self._bilstm_output()
        wrong_lengths = BiLSTMOutput(
            contextualized_frames=bilstm_output.contextualized_frames,
            sequence_mask=bilstm_output.sequence_mask,
            lengths=torch.tensor([4, 5], dtype=torch.int64),
        )
        with self.assertRaisesRegex(ValueError, "internally inconsistent"):
            pooler(wrong_lengths)
        with self.assertRaisesRegex(ValueError, "Do not pass sequence_mask"):
            pooler(bilstm_output, bilstm_output.sequence_mask)


if __name__ == "__main__":
    unittest.main()
