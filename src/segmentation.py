import cv2
import numpy as np


class ShelfSegmenter:

    def detect_shelf_rows(
        self,
        image
    ):

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, thresh = cv2.threshold(
            blur,
            180,
            255,
            cv2.THRESH_BINARY
        )

        horizontal_projection = np.sum(
            thresh,
            axis=1
        )

        shelf_lines = []

        threshold = horizontal_projection.mean()

        for i in range(
            1,
            len(horizontal_projection) - 1
        ):

            if horizontal_projection[i] > threshold:

                shelf_lines.append(i)

        filtered = []

        prev = -100

        for y in shelf_lines:

            if y - prev > 80:
                filtered.append(y)
                prev = y

        return filtered