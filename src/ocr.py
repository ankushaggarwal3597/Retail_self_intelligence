import easyocr
import cv2


class OCRExtractor:

    def __init__(self):

        self.reader = easyocr.Reader(['en'])

    def extract_text(self, image_path):

        image = cv2.imread(image_path)

        h, w, _ = image.shape

        # ONLY LOWER SHELF REGION
        roi = image[int(h * 0.75):h, :]

        results = self.reader.readtext(roi)

        extracted = []

        detailed = []

        for r in results:

            bbox, text, conf = r

            if conf < 0.5:
                continue

            if len(text.strip()) < 2:
                continue

            extracted.append(text)

            detailed.append({

                "text": text,

                "confidence": round(conf, 4),

                "bbox": bbox
            })

        extracted = list(set(extracted))

        return extracted, detailed