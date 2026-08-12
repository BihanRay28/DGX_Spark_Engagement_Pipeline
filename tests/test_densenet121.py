from __future__ import annotations

import unittest

import torch

from src.models.densenet121 import DenseNet121Backbone


class DenseNet121BackboneContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Tests must not download ImageNet weights or depend on network access.
        cls.model = DenseNet121Backbone(use_imagenet_weights=False).eval()

    def test_returns_a_1024d_feature_for_each_image(self) -> None:
        images = torch.randn(2, 3, 64, 128, dtype=torch.float32)
        with torch.inference_mode():
            features = self.model(images)

        self.assertEqual(features.shape, (2, 1024))
        self.assertEqual(features.dtype, torch.float32)
        self.assertEqual(self.model.feature_dim, 1024)

    def test_rejects_unprocessed_uint8_images(self) -> None:
        images = torch.zeros(2, 3, 64, 128, dtype=torch.uint8)
        with self.assertRaisesRegex(TypeError, "ImageNetNormalize"):
            self.model(images)

    def test_rejects_unflattened_temporal_batches(self) -> None:
        images = torch.zeros(2, 10, 3, 64, 128, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "Flatten"):
            self.model(images)

    def test_rejects_float64_images(self) -> None:
        images = torch.zeros(2, 3, 64, 128, dtype=torch.float64)
        with self.assertRaisesRegex(TypeError, "torch.float32"):
            self.model(images)


if __name__ == "__main__":
    unittest.main()
