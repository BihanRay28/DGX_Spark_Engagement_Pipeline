from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from torch import Tensor, nn

from src.models.crop_model import CropAblationModel, CropModelOutput


class _TinyDenseNetReplacement(nn.Module):
    """Fast test double preserving the production DenseNet output contract."""

    FEATURE_DIM = 1024

    def __init__(self, *, use_imagenet_weights: bool = True) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, kernel_size=1), nn.ReLU())
        self.projection = nn.Linear(8, self.FEATURE_DIM)
        self.use_imagenet_weights = use_imagenet_weights

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.dtype != torch.float32:
            raise AssertionError("test replacement received an invalid normalized image tensor")
        pooled = self.features(images).mean(dim=(2, 3))
        return self.projection(pooled)


class CropAblationModelContractTests(unittest.TestCase):
    BATCH_SIZE = 2
    NUM_FRAMES = 15

    def _build_model(self, active_views: tuple[str, ...]) -> CropAblationModel:
        # Replacing only the heavyweight visual branch keeps this integration
        # test fast while exercising the real token, SECA, BiLSTM, attention,
        # classification, masks, and dtype boundaries.
        with patch("src.models.crop_model.DenseNet121Backbone", _TinyDenseNetReplacement):
            return CropAblationModel(
                active_views=active_views,
                use_imagenet_weights=False,
                seca_dropout=0.0,
                bilstm_dropout=0.0,
                temporal_attention_dropout=0.0,
            ).eval()

    def _batch(self, active_views: tuple[str, ...]) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        images = {
            view_name: torch.randn(
                self.BATCH_SIZE,
                self.NUM_FRAMES,
                3,
                16,
                16,
                dtype=torch.float32,
            )
            for view_name in active_views
        }
        geometry = torch.randn(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            3,
            7,
            dtype=torch.float32,
        )
        view_mask = torch.ones(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            3,
            dtype=torch.bool,
        )
        return images, geometry, view_mask

    def test_a1_is_a_true_seca_bypass_with_ordered_logits(self) -> None:
        model = self._build_model(("global",))
        images, geometry, view_mask = self._batch(("global",))
        with torch.inference_mode():
            output = model(images, geometry, view_mask)

        self.assertEqual(model.experiment_name, "a1")
        self.assertFalse(model.uses_seca)
        self.assertIsNone(model.seca)
        self.assertIsInstance(output, CropModelOutput)
        self.assertEqual(output.logits.shape, (self.BATCH_SIZE, 4, 4))
        self.assertEqual(output.task_order, ("Engagement", "Boredom", "Confusion", "Frustration"))
        self.assertIsNone(output.seca_output)
        self.assertEqual(
            output.temporal_attention.attention_weights.shape,
            (self.BATCH_SIZE, self.NUM_FRAMES),
        )

    def test_a2_masks_missing_face_crop_and_runs_masked_seca(self) -> None:
        model = self._build_model(("global", "face"))
        images, geometry, view_mask = self._batch(("global", "face"))
        view_mask[0, 1, 1] = False
        with torch.inference_mode():
            output = model(images, geometry, view_mask, return_cross_view_attention=True)

        self.assertEqual(model.experiment_name, "a2")
        self.assertTrue(model.uses_seca)
        self.assertIsNotNone(output.seca_output)
        assert output.seca_output is not None
        self.assertEqual(
            output.seca_output.pooling_weights.shape,
            (self.BATCH_SIZE, self.NUM_FRAMES, 2),
        )
        self.assertEqual(output.seca_output.pooling_weights[0, 1, 1].item(), 0.0)
        self.assertIsNotNone(output.seca_output.cross_view_attention)
        self.assertEqual(output.logits.shape, (2, 4, 4))

    def test_a3_has_three_independent_visual_branches(self) -> None:
        model = self._build_model(("global", "face", "eyes"))
        images, geometry, view_mask = self._batch(("global", "face", "eyes"))
        with torch.inference_mode():
            output = model(images, geometry, view_mask)

        self.assertEqual(model.experiment_name, "a3")
        self.assertEqual(tuple(model.backbones.keys()), ("global", "face", "eyes"))
        self.assertEqual(len({id(branch) for branch in model.backbones.values()}), 3)
        self.assertIsNotNone(output.seca_output)
        assert output.seca_output is not None
        self.assertEqual(
            output.seca_output.pooling_weights.shape,
            (self.BATCH_SIZE, self.NUM_FRAMES, 3),
        )
        self.assertEqual(output.logits.shape, (2, 4, 4))

    def test_a3_15_frame_graph_supports_backward(self) -> None:
        model = self._build_model(("global", "face", "eyes")).train()
        images, geometry, view_mask = self._batch(("global", "face", "eyes"))
        output = model(images, geometry, view_mask)
        output.logits.square().mean().backward()

        for view_name, backbone in model.backbones.items():
            with self.subTest(view=view_name):
                self.assertTrue(
                    any(
                        parameter.grad is not None
                        for parameter in backbone.parameters()
                        if parameter.requires_grad
                    )
                )
        self.assertTrue(
            any(
                parameter.grad is not None
                for parameter in model.bilstm.parameters()
                if parameter.requires_grad
            )
        )

    def test_rejects_raw_uint8_images_before_any_cnn_or_token_cast(self) -> None:
        model = self._build_model(("global",))
        images, geometry, view_mask = self._batch(("global",))
        images["global"] = torch.zeros(
            self.BATCH_SIZE,
            self.NUM_FRAMES,
            3,
            16,
            16,
            dtype=torch.uint8,
        )
        with self.assertRaisesRegex(TypeError, "normalized torch.float32"):
            model(images, geometry, view_mask)

    def test_rejects_mismatched_active_views_invalid_global_and_wrong_metadata_dtype(self) -> None:
        model = self._build_model(("global", "face"))
        images, geometry, view_mask = self._batch(("global", "face"))
        with self.assertRaisesRegex(ValueError, "exactly match active_views"):
            model({"global": images["global"]}, geometry, view_mask)

        view_mask[:, :, 0] = False
        with self.assertRaisesRegex(ValueError, "global view to be valid"):
            model(images, geometry, view_mask)

        images, geometry, view_mask = self._batch(("global", "face"))
        with self.assertRaisesRegex(TypeError, "geometry must be torch.float32"):
            model(images, geometry.to(torch.float64), view_mask)

    def test_rejects_cross_view_attention_request_for_a1(self) -> None:
        model = self._build_model(("global",))
        images, geometry, view_mask = self._batch(("global",))
        with self.assertRaisesRegex(ValueError, "only for A2/A3"):
            model(images, geometry, view_mask, return_cross_view_attention=True)


if __name__ == "__main__":
    unittest.main()
