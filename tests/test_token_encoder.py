from __future__ import annotations

import unittest

import torch

from src.models.token_encoder import CropTokenEncoder, TokenEncoderOutput


class CropTokenEncoderContractTests(unittest.TestCase):
    BATCH_SIZE = 2
    NUM_FRAMES = 3
    FEATURE_DIM = 1024

    def _inputs(self, *views: str) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        features = {
            view_name: torch.randn(
                self.BATCH_SIZE, self.NUM_FRAMES, self.FEATURE_DIM, dtype=torch.float32
            )
            for view_name in views
        }
        geometry = torch.randn(
            self.BATCH_SIZE, self.NUM_FRAMES, 3, 7, dtype=torch.float32
        )
        view_mask = torch.ones(self.BATCH_SIZE, self.NUM_FRAMES, 3, dtype=torch.bool)
        view_mask[0, 1, 2] = False
        return features, geometry, view_mask

    def test_a3_outputs_one_128d_token_for_each_view(self) -> None:
        encoder = CropTokenEncoder(active_views=("global", "face", "eyes")).eval()
        features, geometry, view_mask = self._inputs("global", "face", "eyes")

        with torch.inference_mode():
            output = encoder(features, geometry, view_mask)

        self.assertIsInstance(output, TokenEncoderOutput)
        self.assertEqual(output.tokens.shape, (2, 3, 3, 128))
        self.assertEqual(output.tokens.dtype, torch.float32)
        self.assertEqual(output.view_names, ("global", "face", "eyes"))
        self.assertTrue(torch.equal(output.view_mask, view_mask))

    def test_a2_selects_only_global_and_face_metadata(self) -> None:
        encoder = CropTokenEncoder(active_views=("global", "face")).eval()
        features, geometry, view_mask = self._inputs("global", "face")

        with torch.inference_mode():
            output = encoder(features, geometry, view_mask)

        self.assertEqual(output.tokens.shape, (2, 3, 2, 128))
        self.assertEqual(output.view_names, ("global", "face"))
        self.assertTrue(torch.equal(output.view_mask, view_mask[:, :, :2]))

    def test_active_views_have_independent_visual_projections(self) -> None:
        encoder = CropTokenEncoder(active_views=("global", "face", "eyes"))
        global_projection = encoder.visual_projections["global"]
        face_projection = encoder.visual_projections["face"]
        eyes_projection = encoder.visual_projections["eyes"]

        self.assertIsNot(global_projection, face_projection)
        self.assertIsNot(face_projection, eyes_projection)
        self.assertNotEqual(global_projection.weight.data_ptr(), face_projection.weight.data_ptr())
        self.assertNotEqual(face_projection.weight.data_ptr(), eyes_projection.weight.data_ptr())

    def test_accepts_bfloat16_cnn_features_at_the_precision_boundary(self) -> None:
        encoder = CropTokenEncoder(active_views=("global",)).eval()
        features, geometry, view_mask = self._inputs("global")
        features["global"] = features["global"].to(torch.bfloat16)

        with torch.inference_mode():
            output = encoder(features, geometry, view_mask)

        # Outside autocast, the Linear layers use their float32 parameters.
        self.assertEqual(output.tokens.dtype, torch.float32)

    def test_rejects_non_floating_visual_features(self) -> None:
        encoder = CropTokenEncoder(active_views=("global",))
        features, geometry, view_mask = self._inputs("global")
        features["global"] = torch.zeros(2, 3, 1024, dtype=torch.uint8)

        with self.assertRaisesRegex(TypeError, "AMP-compatible"):
            encoder(features, geometry, view_mask)

    def test_rejects_float64_geometry(self) -> None:
        encoder = CropTokenEncoder(active_views=("global",))
        features, geometry, view_mask = self._inputs("global")

        with self.assertRaisesRegex(TypeError, "float32"):
            encoder(features, geometry.to(torch.float64), view_mask)

    def test_rejects_wrong_feature_keys_before_forward(self) -> None:
        encoder = CropTokenEncoder(active_views=("global", "face"))
        features, geometry, view_mask = self._inputs("global", "face")
        features["eyes"] = features.pop("face")

        with self.assertRaisesRegex(ValueError, "keys must exactly match"):
            encoder(features, geometry, view_mask)

    def test_rejects_noncanonical_view_order_at_construction(self) -> None:
        with self.assertRaisesRegex(ValueError, "canonical order"):
            CropTokenEncoder(active_views=("face", "global"))


if __name__ == "__main__":
    unittest.main()
