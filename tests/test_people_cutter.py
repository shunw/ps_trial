import unittest
import os
import cv2
import shutil
import numpy as np
from unittest.mock import MagicMock, patch
import sys

# Add src to path so we can import PeopleCutter
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import people_cutter # Import module to patch YOLO

from people_cutter import PeopleCutter

class TestPeopleCutter(unittest.TestCase):
    def setUp(self):
        self.test_dir = 'test_output'
        os.makedirs(self.test_dir, exist_ok=True)
        self.dummy_image_path = os.path.join(self.test_dir, 'dummy.jpg')
        # Create a dummy image (black square)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Add a white square where the person would be (10:50, 10:50)
        img[10:50, 10:50] = 255
        cv2.imwrite(self.dummy_image_path, img)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    @patch('people_cutter.YOLO')
    def test_process_image_no_detection(self, mock_yolo_class):
        """Test processing an image where no people are detected."""
        # Setup mock for YOLO instance
        mock_yolo_instance = mock_yolo_class.return_value
        
        # Mock result with no boxes and no masks
        mock_results = MagicMock()
        mock_results.boxes = [] 
        mock_results.masks = None
        
        # Configure model call to return our mock results
        mock_yolo_instance.return_value = [mock_results]

        cutter = PeopleCutter() 
        # Note: cutter.model is now the mock_yolo_instance

        saved_files = cutter.process_image(self.dummy_image_path, output_dir=self.test_dir)
        self.assertEqual(saved_files, [])

    @patch('people_cutter.YOLO')
    def test_process_image_with_detection(self, mock_yolo_class):
        """Test processing an image where a person is detected and segmented."""
        # Setup mock for YOLO instance
        mock_yolo_instance = mock_yolo_class.return_value
        
        # Mock the YOLO model's output
        # Create a mock result object
        mock_box = MagicMock()
        mock_box.cls = [0.0]  # Class 0 is person
        
        # Mock coordinates with cpu().tolist() chain
        # Box coordinates: x1=10, y1=10, x2=50, y2=50
        mock_coords = MagicMock()
        mock_coords.cpu.return_value.tolist.return_value = [10, 10, 50, 50]
        mock_box.xyxy = [mock_coords]
        
        # Mock Masks
        # Create a mask that matches the image size (100x100) or network size.
        # Let's say it returns a mask of size (1, 100, 100) for simplicity as if it was resized.
        # Or (1, H, W) where H,W match image.
        mask_data = np.zeros((1, 100, 100), dtype=np.float32)
        # Set the mask area for the person to 1.0
        mask_data[0, 10:50, 10:50] = 1.0
        
        mock_masks = MagicMock()
        # Mock the chain: r.masks.data.cpu().numpy()
        mock_masks.data.cpu.return_value.numpy.return_value = mask_data
        
        mock_result = MagicMock()
        mock_result.boxes = [mock_box]
        mock_result.masks = mock_masks
        
        mock_yolo_instance.return_value = [mock_result]

        cutter = PeopleCutter()
        
        saved_files = cutter.process_image(self.dummy_image_path, output_dir=self.test_dir)
        
        # Check if a file was saved
        self.assertEqual(len(saved_files), 1)
        output_file = saved_files[0]
        self.assertTrue(os.path.exists(output_file))
        self.assertTrue(output_file.endswith('.png'))
        
        # Verify the output image has transparency (4 channels)
        out_img = cv2.imread(output_file, cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(out_img)
        self.assertEqual(out_img.shape[2], 4) # BGRA
        
        # Check if alpha channel is correct (should be 255 in the box area)
        # Since we cropped 10:50, 10:50, the crop size is 40x40.
        # The mask was 1.0 in that area, so alpha should be 255.
        alpha_channel = out_img[:, :, 3]
        # Allow some flexibility due to resizing interpolation, but here we used exact coordinates and mask.
        # However, we mocked the mask as 100x100 and resizing 100x100 to 100x100 (in code) keeps it same.
        # Crop is 40x40.
        self.assertTrue(np.all(alpha_channel > 200), "Alpha channel should be opaque for the person")

if __name__ == '__main__':
    unittest.main()