from collections import defaultdict


class ShelfMetrics:

    def __init__(self):
        pass

    # =====================================
    # SHARE OF SHELF
    # =====================================

    def calculate_shelf_share(
        self,
        detections
    ):

        brand_area = defaultdict(int)

        total_area = 0

        for det in detections:

            x1, y1, x2, y2 = det["bbox"]

            brand = det.get(
                "brand",
                "Other"
            )

            width = x2 - x1

            height = y2 - y1

            area = width * height

            brand_area[brand] += area

            total_area += area

        share_of_shelf = {}

        if total_area == 0:
            return share_of_shelf

        for brand, area in brand_area.items():

            percentage = (
                area / total_area
            ) * 100

            share_of_shelf[brand] = round(
                percentage,
                2
            )

        return share_of_shelf

    # =====================================
    # BRAND COUNTS
    # =====================================

    def count_brands(
        self,
        detections
    ):

        brand_counts = defaultdict(int)

        for det in detections:

            brand = det.get(
                "brand",
                "Other"
            )

            brand_counts[brand] += 1

        return dict(brand_counts)

    # =====================================
    # TOTAL PRODUCTS
    # =====================================

    def total_products(
        self,
        detections
    ):

        return len(detections)