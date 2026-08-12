import unittest
import numpy as np
from mri_admm_reconstruction import fft2c, ifft2c, soft_threshold, create_random_mask, create_adaptive_mask

class TestMriReconstruction(unittest.TestCase):
    def test_fft_operators(self):
        # Create a sample 16x16 grid
        img = np.random.rand(16, 16)
        kspace = fft2c(img)
        self.assertEqual(kspace.shape, (16, 16))
        
        # Test reconstruction inverse
        recon = ifft2c(kspace)
        self.assertTrue(np.allclose(img, np.real(recon), atol=1e-10))

    def test_soft_threshold(self):
        # Verify soft thresholding formula
        self.assertEqual(soft_threshold(5.0, 2.0), 3.0)
        self.assertEqual(soft_threshold(-5.0, 2.0), -3.0)
        self.assertEqual(soft_threshold(1.0, 2.0), 0.0)
        self.assertEqual(soft_threshold(-1.0, 2.0), 0.0)

    def test_create_random_mask(self):
        shape = (64, 64)
        mask = create_random_mask(shape, sampling_rate=0.3, keep_center_fraction=0.1)
        self.assertEqual(mask.shape, shape)
        # Center should be fully 1s
        center_y, center_x = 32, 32
        self.assertEqual(mask[center_y, center_x], 1.0)
        # Average density should be roughly 0.3
        self.assertTrue(0.2 < np.mean(mask) < 0.45)

    def test_create_adaptive_mask(self):
        shape = (64, 64)
        mask, prob_map = create_adaptive_mask(shape, sampling_rate=0.3, keep_center_fraction=0.1)
        self.assertEqual(mask.shape, shape)
        self.assertEqual(prob_map.shape, shape)
        # Center should be fully 1s
        center_y, center_x = 32, 32
        self.assertEqual(mask[center_y, center_x], 1.0)
        # Probabilities should decrease away from the center
        self.assertTrue(prob_map[32, 32] > prob_map[0, 0])

if __name__ == '__main__':
    unittest.main()
