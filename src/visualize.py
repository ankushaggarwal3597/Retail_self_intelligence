import cv2
import os


class ShelfVisualizer:

    def __init__(self):

        self.brand_colors = {

            "Coca-Cola": (0, 0, 255),
            "Pepsi": (255, 0, 0),
            "Sprite": (0, 255, 0),
            "Fanta": (0, 165, 255),
            "Thumbs Up": (128, 0, 128),
            "7UP": (0, 200, 0),
            "Mountain Dew": (50, 255, 50),

            "Lay's": (0, 255, 255),
            "Doritos": (255, 0, 255),
            "Cheetos": (0, 140, 255),
            "Pringles": (180, 180, 255),

            "Tropicana": (0, 255, 200),
            "Real": (255, 200, 0),
            "Minute Maid": (100, 255, 255),

            "Red Bull": (255, 100, 100),

            "Nescafe": (100, 100, 255),

            "Dairy": (255, 255, 100),

            "Other": (200, 200, 200)
        }

    # =====================================
    # DRAW PRODUCT DETECTIONS
    # =====================================

    def draw_detections(
        self,
        image,
        detections
    ):

        output = image.copy()

        for det in detections:

            x1, y1, x2, y2 = det["bbox"]

            brand = det.get(
                "brand",
                "Other"
            )

            confidence = det.get(
                "confidence",
                0
            )

            color = self.brand_colors.get(
                brand,
                (255, 255, 255)
            )

            # DRAW BOUNDING BOX
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # LABEL
            label = (
                f"{brand} "
                f"{confidence:.2f}"
            )

            # LABEL BACKGROUND
            cv2.rectangle(
                output,
                (x1, y1 - 25),
                (x1 + 160, y1),
                color,
                -1
            )

            # LABEL TEXT
            cv2.putText(
                output,
                label,
                (x1 + 5, y1 - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )

        return output

    # =====================================
    # DRAW OCR RESULTS
    # =====================================

    def draw_ocr(
        self,
        image,
        detailed_results
    ):

        output = image.copy()

        for item in detailed_results:

            bbox = item["bbox"]

            text = item["text"]

            confidence = item.get(
                "confidence",
                0
            )

            top_left = tuple(
                map(int, bbox[0])
            )

            bottom_right = tuple(
                map(int, bbox[2])
            )

            # OCR BOX
            cv2.rectangle(
                output,
                top_left,
                bottom_right,
                (255, 255, 0),
                2
            )

            label = (
                f"{text} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                output,
                label,
                (
                    top_left[0],
                    top_left[1] - 5
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2
            )

        return output

    # =====================================
    # DRAW SHELF ROWS
    # =====================================

    def draw_shelf_lines(
        self,
        image,
        shelf_lines
    ):

        output = image.copy()

        for y in shelf_lines:

            cv2.line(
                output,
                (0, y),
                (output.shape[1], y),
                (0, 255, 255),
                2
            )

        return output

    # =====================================
    # SAVE OUTPUT IMAGE
    # =====================================

    def save_final_output(
        self,
        image,
        output_path
    ):

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        cv2.imwrite(
            output_path,
            image
        )

        print(
            f"\nVisualization saved:"
            f" {output_path}"
        )