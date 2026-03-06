# /// script
# dependencies = [
#     "ultralytics",
#     "opencv-python",
#     "numpy",
# ]
# ///

import cv2
import os
import argparse
from ultralytics import YOLO
import logging
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class PeopleCutter:
    def __init__(self, model_name='yolov8n-seg.pt'):
        """
        Initialize the PeopleCutter with a YOLO segmentation model.
        
        Args:
            model_name (str): The name of the YOLO model to use. Defaults to 'yolov8n-seg.pt'.
        """
        self.model = YOLO(model_name)
        # Class ID for 'person' in COCO dataset is 0
        self.person_class_id = 0

    def process_image(self, image_path, output_dir=None):
        """
        Detects people in an image, cuts them out (removing background), and saves them as separate PNG files.

        Args:
            image_path (str): Path to the input image.
            output_dir (str, optional): Directory to save crops. If None, saves in a 'results' folder next to original.
        
        Returns:
            list: List of paths to the saved crop files.
        """
        if not os.path.exists(image_path):
            logging.error(f"Image not found: {image_path}")
            return []

        # Read image
        img = cv2.imread(image_path)
        if img is None:
            logging.error(f"Could not read image: {image_path}")
            return []

        # Run detection with segmentation
        results = self.model(image_path, verbose=False)
        
        saved_files = []
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        else:
            # Default to a specific results folder if none provided, or just next to image
            output_dir = os.path.join(os.path.dirname(image_path), 'results')
            os.makedirs(output_dir, exist_ok=True)

        # Process results
        for r in results:
            if r.masks is None:
                continue
            
            # Get all masks and boxes
            masks = r.masks.data.cpu().numpy()
            boxes = r.boxes
            
            # Resize masks to original image size if necessary
            # Ultralytics masks might be smaller size. We need to scale them.
            # However, r.masks.data is usually (N, H, W) where H,W might be smaller than original image.
            # A better way is using r.masks.xy which gives polygon points, or resizing the mask.
            # But simpler: let's use the provided utility or manual resize.
            
            # Actually, `r.masks.data` contains masks of size (H_mask, W_mask).
            # We need to resize them to the original image size (img.shape[0], img.shape[1]).
            
            for i, box in enumerate(boxes):
                # Check if the detected object is a person
                if int(box.cls[0]) == self.person_class_id:
                    # Get coordinates
                    coords = box.xyxy[0].cpu().tolist()
                    x1, y1, x2, y2 = map(int, coords)
                    
                    # Ensure coordinates are within image bounds
                    h, w = img.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    if x1 >= x2 or y1 >= y2:
                        continue

                    # Get the mask for this object
                    # The masks are in the same order as boxes
                    # We need to resize the mask to the original image size
                    raw_mask = masks[i]
                    
                    # Resize mask to original image dimensions
                    # raw_mask is float32 usually, we need to resize it
                    resized_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_LINEAR)
                    
                    # Create a binary mask (0 or 1)
                    binary_mask = (resized_mask > 0.5).astype(np.uint8)
                    
                    # Crop the mask to the bounding box
                    crop_mask = binary_mask[y1:y2, x1:x2]
                    
                    # Crop the image
                    crop_img = img[y1:y2, x1:x2]
                    
                    # Create 4-channel image (BGRA)
                    # Split original crop into channels
                    b, g, r_channel = cv2.split(crop_img)
                    
                    # Create alpha channel based on the mask
                    # 255 where mask is 1, 0 where mask is 0
                    alpha = (crop_mask * 255).astype(np.uint8)
                    
                    # Merge channels
                    bgra = cv2.merge([b, g, r_channel, alpha])
                    
                    # Save the crop
                    output_filename = f"{base_name}_person_{i+1}.png"
                    output_path = os.path.join(output_dir, output_filename)
                    
                    cv2.imwrite(output_path, bgra)
                    logging.info(f"Saved cut-out to: {output_path}")
                    saved_files.append(output_path)
        
        if not saved_files:
            logging.info("No people detected in the image.")
            
        return saved_files

def main():
    parser = argparse.ArgumentParser(description="Detect and cut out people from an image.")
    parser.add_argument("image_path", help="Path to the source image.")
    parser.add_argument("--output-dir", "-o", help="Directory to save the output crops.", default=None)
    
    args = parser.parse_args()
    
    cutter = PeopleCutter()
    cutter.process_image(args.image_path, args.output_dir)

if __name__ == "__main__":
    main()
