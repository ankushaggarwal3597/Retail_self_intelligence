import os
import json
import cv2

from src.detector import ProductDetector
from src.classifier import BrandClassifier
from src.ocr import OCRExtractor
from src.metrics import ShelfMetrics
from src.visualize import ShelfVisualizer
from src.segmentation import ShelfSegmenter


# =====================================
# INITIALIZE MODULES
# =====================================

print("\nInitializing modules...\n")

detector = ProductDetector()

classifier = BrandClassifier()

ocr_engine = OCRExtractor()

metrics_engine = ShelfMetrics()

visualizer = ShelfVisualizer()

segmenter = ShelfSegmenter()


# =====================================
# PATHS
# =====================================

INPUT_DIR = "data/input"

OUTPUT_DIR = "data/output"

ANNOTATED_DIR = os.path.join(
    OUTPUT_DIR,
    "annotated"
)

OCR_DIR = os.path.join(
    OUTPUT_DIR,
    "ocr"
)

JSON_DIR = os.path.join(
    OUTPUT_DIR,
    "json"
)

CROP_DIR = os.path.join(
    OUTPUT_DIR,
    "crops"
)

os.makedirs(
    ANNOTATED_DIR,
    exist_ok=True
)

os.makedirs(
    OCR_DIR,
    exist_ok=True
)

os.makedirs(
    JSON_DIR,
    exist_ok=True
)

os.makedirs(
    CROP_DIR,
    exist_ok=True
)


# =====================================
# GET ALL IMAGES
# =====================================

images = [

    f for f in os.listdir(INPUT_DIR)

    if f.endswith(
        (".jpg", ".png", ".jpeg")
    )
]


# =====================================
# PROCESS EACH IMAGE
# =====================================

for image_name in images:

    print(
        f"\n================================="
    )

    print(
        f"PROCESSING: {image_name}"
    )

    print(
        f"=================================\n"
    )

    image_path = os.path.join(
        INPUT_DIR,
        image_name
    )

    # =====================================
    # DETECTION
    # =====================================

    image, detections = detector.detect_products(
        image_path
    )

    print(
        f"Detected Products: "
        f"{len(detections)}"
    )

    if len(detections) == 0:

        print(
            f"No detections found "
            f"for {image_name}"
        )

        continue

    # =====================================
    # SAVE CROPS
    # =====================================

    crop_paths = detector.save_crops(
        image,
        detections,
        CROP_DIR
    )

    # =====================================
    # CLASSIFICATION
    # =====================================

    final_detections = []

    for det, crop_path in zip(
        detections,
        crop_paths
    ):

        result = classifier.classify_crop(
            crop_path
        )

        det["brand"] = result[
            "brand"
        ]

        det["label"] = result[
            "label"
        ]

        det["confidence"] = result[
            "confidence"
        ]

        final_detections.append(det)

    print(
        f"Classified Products: "
        f"{len(final_detections)}"
    )

    # =====================================
    # OCR
    # =====================================

    ocr_labels, detailed_results = (
        ocr_engine.extract_text(
            image_path
        )
    )

    # =====================================
    # OCR VISUALIZATION
    # =====================================

    ocr_image = visualizer.draw_ocr(
        image,
        detailed_results
    )

    ocr_output_path = os.path.join(
        OCR_DIR,
        f"ocr_{image_name}"
    )

    visualizer.save_final_output(
        ocr_image,
        ocr_output_path
    )

    # =====================================
    # SHELF SEGMENTATION
    # =====================================

    shelf_lines = (
        segmenter.detect_shelf_rows(
            image
        )
    )

    # =====================================
    # BUSINESS METRICS
    # =====================================

    brand_counts = (
        metrics_engine.count_brands(
            final_detections
        )
    )

    share_of_shelf = (
        metrics_engine.calculate_shelf_share(
            final_detections
        )
    )

    total_products = (
        metrics_engine.total_products(
            final_detections
        )
    )

    # =====================================
    # FINAL VISUALIZATION
    # =====================================

    vis_image = (
        visualizer.draw_detections(
            image,
            final_detections
        )
    )

    vis_image = (
        visualizer.draw_shelf_lines(
            vis_image,
            shelf_lines
        )
    )

    annotated_output_path = os.path.join(
        ANNOTATED_DIR,
        f"annotated_{image_name}"
    )

    visualizer.save_final_output(
        vis_image,
        annotated_output_path
    )

    # =====================================
    # FINAL JSON OUTPUT
    # =====================================

    final_output = {

        "image_name": image_name,

        "total_products": total_products,

        "brands": brand_counts,

        "share_of_shelf": share_of_shelf,

        "ocr_labels": ocr_labels
    }

    json_output_path = os.path.join(
        JSON_DIR,
        image_name.replace(
            ".jpg",
            ".json"
        ).replace(
            ".png",
            ".json"
        )
    )

    with open(
        json_output_path,
        "w"
    ) as f:

        json.dump(
            final_output,
            f,
            indent=4
        )

    print(
        "\n========== FINAL OUTPUT ==========\n"
    )

    print(
        json.dumps(
            final_output,
            indent=4
        )
    )

print(
    "\nALL IMAGES PROCESSED SUCCESSFULLY."
)