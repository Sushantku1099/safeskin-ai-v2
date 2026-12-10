import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from backend.image_gate import ImageGate


class ImageGateTests(unittest.TestCase):
    def setUp(self):
        self.features_model = Mock(return_value=(np.array([[1.0, 0.0]]), np.array([[0.95]])))
        self.screen = ImageGate(self.features_model, np.array([0.5, 0.0]), 0.0)

    def test_uniform_image_never_reaches_the_models(self):
        image = Image.new("RGB", (224, 224), (170, 130, 110))

        self.assertEqual(self.screen.rejection_reason(image), "uniform")
        self.features_model.assert_not_called()

    def test_random_noise_never_reaches_the_models(self):
        rng = np.random.default_rng(52)
        for size in (64, 224, 600):
            with self.subTest(size=size):
                image = Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))

                self.assertEqual(self.screen.rejection_reason(image), "noise")
        self.features_model.assert_not_called()

    def test_supplementary_screen_can_reject_a_high_gatekeeper_score(self):
        image = Image.linear_gradient("L").convert("RGB")
        self.features_model.return_value = (np.array([[-1.0, 0.0]]), np.array([[0.99]]))

        self.assertEqual(self.screen.rejection_reason(image), "screen")

    def test_low_or_nonfinite_gatekeeper_scores_fail_closed(self):
        image = Image.linear_gradient("L").convert("RGB")
        for score in (0.16, np.nan):
            with self.subTest(score=score):
                self.features_model.return_value = (np.array([[1.0, 0.0]]), np.array([[score]]))

                self.assertEqual(self.screen.rejection_reason(image), "gatekeeper")

    def test_both_classifiers_can_accept_a_structured_image(self):
        image = Image.linear_gradient("L").convert("RGB")

        self.assertIsNone(self.screen.rejection_reason(image))


if __name__ == "__main__":
    unittest.main()
