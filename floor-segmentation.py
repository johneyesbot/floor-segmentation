#
# Licensed under the MIT license. 
#
# This is free software: you can redistribute it and/or modify
# it under the terms of the MIT license.
#
# This code is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. 
# 
# Written by John Keogh, 2026
#

"""
Floor Segmentation using Ultralytics YOLOv8
Detects floor pixels in an image and turns them solid red in the output.

Usage:
    python floor_segmentation.py --image path/to/your/image.jpg
    python floor_segmentation.py --image path/to/your/image.jpg --output result.jpg

Requirements:
    pip install ultralytics opencv-python numpy
"""

import argparse
import sys
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO

# Class names that relate to floor surfaces
FLOOR_RELATED_CLASSES = {
    "floor", "carpet", "rug", "ground", "road", "pavement",
    "dirt", "grass", "sidewalk", "path", "tile", "wood",
}


def load_model(model_name: str = "yolov8n-seg.pt") -> YOLO:
    """Load the YOLOv8 segmentation model."""
    print(f"Loading model: {model_name}")
    return YOLO(model_name)


def find_floor_mask(results, image_shape: tuple, class_names: dict) -> np.ndarray:
    """
    Extract a boolean floor mask from segmentation results.

    Strategy:
    1. Look for segments whose class name matches a known floor-related word.
    2. If none found, fall back to a geometric heuristic: pick the largest
       segment whose centroid sits in the lower 60% of the image.

    Returns:
        Boolean H×W numpy array — True where floor pixels were detected.
    """
    h, w = image_shape[:2]
    floor_mask = np.zeros((h, w), dtype=bool)

    if results[0].masks is None:
        return floor_mask

    masks = results[0].masks.data.cpu().numpy()          # (N, H, W)
    class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

    def resize_mask(m):
        return cv2.resize(m.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    # Pass 1: explicit class name match
    matched = False
    for mask, cls_id in zip(masks, class_ids):
        label = class_names[cls_id].lower()
        if any(word in label for word in FLOOR_RELATED_CLASSES):
            floor_mask |= resize_mask(mask)
            matched = True

    if matched:
        return floor_mask

    # Pass 2: geometric heuristic
    print("No explicit floor class found — using geometric heuristic.")
    best_score, best_mask = -1, None
    for mask, cls_id in zip(masks, class_ids):
        resized = resize_mask(mask)
        ys = np.where(resized)[0]
        if len(ys) == 0:
            continue
        centroid_y = ys.mean() / h          # 0 = top, 1 = bottom
        area_ratio = len(ys) / (h * w)
        if centroid_y > 0.4:
            score = centroid_y * area_ratio
            if score > best_score:
                best_score = score
                best_mask = resized

    if best_mask is not None:
        floor_mask |= best_mask

    return floor_mask


def process_image(image_path: str, output_path: str, model_name: str) -> None:
    """Load image → segment → paint floor red → save."""

    # Load image
    img_path = Path(image_path)
    if not img_path.exists():
        print(f"Error: image not found at '{image_path}'")
        sys.exit(1)

    image = cv2.imread(str(img_path))
    if image is None:
        print(f"Error: could not read image '{image_path}'")
        sys.exit(1)

    print(f"Image loaded: {image.shape[1]}×{image.shape[0]} px")

    # Run segmentation
    model = load_model(model_name)
    print("Running segmentation…")
    results = model(image, verbose=False)

    # Find floor pixels
    floor_mask = find_floor_mask(results, image.shape, model.names)

    pixel_count = int(floor_mask.sum())
    total_pixels = image.shape[0] * image.shape[1]

    if pixel_count == 0:
        print("No floor region detected. Output image will be unchanged.")
    else:
        pct = 100.0 * pixel_count / total_pixels
        print(f"Floor detected: {pixel_count:,} px ({pct:.1f}% of image)")

    # Paint floor pixels red (BGR: 0, 0, 255)
    output = image.copy()
    output[floor_mask] = [0, 0, 255]

    # Save
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), output)
    print(f"Result saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Turn floor pixels red using Ultralytics YOLOv8 segmentation."
    )
    parser.add_argument("--image", required=True,
                        help="Path to the input image (jpg, png, etc.)")
    parser.add_argument("--output", default="floor_detected.jpg",
                        help="Path for the output image (default: floor_detected.jpg)")
    parser.add_argument(
        "--model", default="yolov8n-seg.pt",
        choices=["yolov8n-seg.pt", "yolov8s-seg.pt", "yolov8m-seg.pt",
                 "yolov8l-seg.pt", "yolov8x-seg.pt"],
        help="YOLOv8 segmentation model (default: yolov8n-seg.pt)"
    )
    args = parser.parse_args()
    process_image(args.image, args.output, args.model)


if __name__ == "__main__":
    main()

