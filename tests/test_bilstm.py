from __future__ import annotations

import unittest

import torch

from src.models.bilstm import BiLSTMOutput, TwoLayerBiLSTM


class TwoLayerBiLSTMContractTests(unittest.TestCase):
    BATCH_SIZE = 2
    NUM_FRAMES = 5
    INPUT_DIM = 128

    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = TwoLayerBiLSTM(dropout=0.20).eval()

    def _frames(self) -> torch.Tensor:
        return torch.randn(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            self.INPUT_DIM,
            dtype=torch.float32,
        )

    def test_returns_a_contextualized_256d_feature_per_frame(self) -> None:
        with torch.inference_mode():
            output = self.model(self._frames())

        self.assertIsInstance(output, BiLSTMOutput)
        self.assertEqual(output.contextualized_frames.shape, (2, 5, 256))
        self.assertEqual(output.contextualized_frames.dtype, torch.float32)
        self.assertTrue(torch.equal(output.sequence_mask, torch.ones(2, 5, dtype=torch.bool)))
        self.assertTrue(torch.equal(output.lengths, torch.tensor([5, 5], dtype=torch.int64)))
        self.assertEqual(self.model.output_dim, 256)

    def test_uses_exactly_two_vertically_stacked_bidirectional_layers(self) -> None:
        lstm = self.model.lstm
        self.assertEqual(lstm.num_layers, 2)
        self.assertTrue(lstm.bidirectional)
        self.assertEqual(lstm.hidden_size, 128)
        self.assertEqual(lstm.input_size, 128)
        self.assertEqual(lstm.dropout, 0.20)
        for parameter_name in (
            "weight_ih_l0",
            "weight_ih_l0_reverse",
            "weight_ih_l1",
            "weight_ih_l1_reverse",
        ):
            self.assertIn(parameter_name, dict(lstm.named_parameters()))

    def test_packed_sequences_exclude_right_padding_from_both_directions(self) -> None:
        frames = self._frames()
        mask = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]],
            dtype=torch.bool,
        )
        changed_padding = frames.clone()
        changed_padding[0, 3:] = torch.randn_like(changed_padding[0, 3:]) * 1_000_000

        with torch.inference_mode():
            original = self.model(frames, mask)
            changed = self.model(changed_padding, mask)

        torch.testing.assert_close(
            original.contextualized_frames[0, :3],
            changed.contextualized_frames[0, :3],
        )
        self.assertTrue(torch.equal(original.contextualized_frames[0, 3:], torch.zeros(2, 256)))
        self.assertTrue(torch.equal(changed.contextualized_frames[0, 3:], torch.zeros(2, 256)))
        self.assertTrue(torch.equal(original.lengths, torch.tensor([3, 5], dtype=torch.int64)))

    def test_accepts_bfloat16_at_the_precision_boundary(self) -> None:
        with torch.inference_mode():
            output = self.model(self._frames().to(torch.bfloat16))

        # Direct CPU inference converts to the float32 LSTM parameter dtype.
        self.assertEqual(output.contextualized_frames.dtype, torch.float32)

    def test_rejects_non_floating_and_float64_frame_sequences(self) -> None:
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            self.model(torch.zeros(2, 5, 128, dtype=torch.uint8))
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            self.model(torch.zeros(2, 5, 128, dtype=torch.float64))

    def test_rejects_misaligned_or_non_boolean_masks(self) -> None:
        frames = self._frames()
        with self.assertRaisesRegex(ValueError, "align exactly"):
            self.model(frames, torch.ones(2, 4, dtype=torch.bool))
        with self.assertRaisesRegex(TypeError, "torch.bool"):
            self.model(frames, torch.ones(2, 5, dtype=torch.int64))

    def test_rejects_non_right_padded_and_empty_sequences(self) -> None:
        frames = self._frames()
        non_right_padded = torch.tensor(
            [[True, False, True, False, False], [True, True, True, True, True]],
            dtype=torch.bool,
        )
        with self.assertRaisesRegex(ValueError, "right-padded"):
            self.model(frames, non_right_padded)

        empty_sequence = torch.tensor(
            [[False, False, False, False, False], [True, True, True, True, True]],
            dtype=torch.bool,
        )
        with self.assertRaisesRegex(ValueError, "at least one valid frame"):
            self.model(frames, empty_sequence)

    def test_rejects_wrong_temporal_feature_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model(torch.randn(2, 128, dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "feature width"):
            self.model(torch.randn(2, 5, 127, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
