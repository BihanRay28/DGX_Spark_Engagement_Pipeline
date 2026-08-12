from __future__ import annotations

import unittest

import torch

from src.models.seca import MaskedSECA, SECAOutput
from src.models.token_encoder import TokenEncoderOutput


class MaskedSECAContractTests(unittest.TestCase):
    BATCH_SIZE = 2
    NUM_FRAMES = 3
    TOKEN_DIM = 128

    def _token_output(
        self,
        view_names: tuple[str, ...] = ("global", "face", "eyes"),
    ) -> TokenEncoderOutput:
        tokens = torch.randn(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            len(view_names),
            self.TOKEN_DIM,
            dtype=torch.float32,
        )
        view_mask = torch.ones(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            len(view_names),
            dtype=torch.bool,
        )
        return TokenEncoderOutput(
            tokens=tokens,
            view_mask=view_mask,
            view_names=view_names,
        )

    def test_a2_returns_one_fused_128d_token_per_frame(self) -> None:
        module = MaskedSECA(dropout=0.0).eval()
        token_output = self._token_output(("global", "face"))
        token_output.view_mask[0, 1, 1] = False

        with torch.inference_mode():
            output = module(token_output)

        self.assertIsInstance(output, SECAOutput)
        self.assertEqual(output.fused_frames.shape, (2, 3, 128))
        self.assertEqual(output.fused_frames.dtype, torch.float32)
        self.assertEqual(output.pooling_weights.shape, (2, 3, 2))
        self.assertEqual(output.view_names, ("global", "face"))
        self.assertIsNone(output.cross_view_attention)
        self.assertEqual(output.pooling_weights[0, 1, 1].item(), 0.0)
        self.assertTrue(
            torch.allclose(
                output.pooling_weights.sum(dim=-1),
                torch.ones(2, 3, dtype=torch.float32),
            )
        )

    def test_missing_localized_views_do_not_change_global_fallback(self) -> None:
        module = MaskedSECA(dropout=0.0).eval()
        token_output = self._token_output()
        token_output.view_mask[:, :, 1:] = False

        changed_tokens = token_output.tokens.clone()
        changed_tokens[:, :, 1:, :] = torch.randn_like(changed_tokens[:, :, 1:, :]) * 1_000_000
        changed_output = TokenEncoderOutput(
            tokens=changed_tokens,
            view_mask=token_output.view_mask,
            view_names=token_output.view_names,
        )

        with torch.inference_mode():
            original = module(token_output)
            changed = module(changed_output)

        torch.testing.assert_close(original.fused_frames, changed.fused_frames)
        self.assertTrue(torch.equal(original.pooling_weights[:, :, 1:], torch.zeros(2, 3, 2)))

    def test_return_attention_preserves_head_and_view_axes(self) -> None:
        module = MaskedSECA(dropout=0.0).eval()
        token_output = self._token_output()
        token_output.view_mask[0, 2, 2] = False

        with torch.inference_mode():
            output = module(token_output, return_attention=True)

        self.assertIsNotNone(output.cross_view_attention)
        assert output.cross_view_attention is not None
        self.assertEqual(output.cross_view_attention.shape, (2, 3, 4, 3, 3))
        self.assertTrue(
            torch.allclose(
                output.cross_view_attention[0, 2, :, :, 2],
                torch.zeros(4, 3),
            )
        )

    def test_rejects_a1_so_the_ablation_cannot_accidentally_use_seca(self) -> None:
        module = MaskedSECA()
        with self.assertRaisesRegex(ValueError, "A1.*bypass"):
            module(self._token_output(("global",)))

    def test_rejects_non_boolean_mask(self) -> None:
        module = MaskedSECA()
        token_output = self._token_output(("global", "face"))
        invalid_output = TokenEncoderOutput(
            tokens=token_output.tokens,
            view_mask=token_output.view_mask.to(torch.int64),
            view_names=token_output.view_names,
        )
        with self.assertRaisesRegex(TypeError, "torch.bool"):
            module(invalid_output)

    def test_rejects_float64_tokens(self) -> None:
        module = MaskedSECA()
        token_output = self._token_output(("global", "face"))
        invalid_output = TokenEncoderOutput(
            tokens=token_output.tokens.to(torch.float64),
            view_mask=token_output.view_mask,
            view_names=token_output.view_names,
        )
        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            module(invalid_output)

    def test_rejects_invalid_global_fallback(self) -> None:
        module = MaskedSECA()
        token_output = self._token_output(("global", "face"))
        token_output.view_mask[1, 0, 0] = False
        with self.assertRaisesRegex(ValueError, "global view.*valid"):
            module(token_output)


if __name__ == "__main__":
    unittest.main()
