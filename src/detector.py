from ultralytics import YOLO
import cv2
import os


class ProductDetector:

    def __init__(self):

        # BETTER GENERALIZATION
        self.model = YOLO("yolov8l-world.pt")

    def load_image(self, image_path):

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        return image

    def detect_products(self, image_path):

        image = self.load_image(image_path)

        # LOWER CONFIDENCE FOR DENSE SHELF PRODUCTS
        results = self.model.predict(
            source=image,
            conf=0.10,
            iou=0.30,
            verbose=False
        )

        detections = []

        result = results[0]

        boxes = result.boxes

        for box in boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            confidence = float(box.conf[0])

            width = x2 - x1
            height = y2 - y1

            area = width * height

            # RELAXED FILTERS
            if area < 500:
                continue

            if width < 15 or height < 15:
                continue

            # REMOVE EXTREME BOXES
            aspect_ratio = width / (height + 1e-6)

            if aspect_ratio > 5 or aspect_ratio < 0.15:
                continue

            detections.append({

                "bbox": [x1, y1, x2, y2],

                "confidence": round(
                    confidence,
                    4
                ),

                "area": area
            })

        return image, detections

    def save_crops(
        self,
        image,
        detections,
        output_dir
    ):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        crop_paths = []

        for idx, det in enumerate(detections):

            x1, y1, x2, y2 = det["bbox"]

            crop = image[y1:y2, x1:x2]

            crop_path = os.path.join(
                output_dir,
                f"crop_{idx}.jpg"
            )

            cv2.imwrite(
                crop_path,
                crop
            )

            crop_paths.append(crop_path)

        return crop_paths