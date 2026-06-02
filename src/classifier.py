from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch


class BrandClassifier:

    def __init__(self):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)

        self.processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        # =====================================
        # RETAIL-SPECIFIC PROMPTS
        # =====================================

        self.labels = [

            # SOFT DRINKS
            "a supermarket shelf photo of Coca Cola bottle",
            "a supermarket shelf photo of Pepsi bottle",
            "a supermarket shelf photo of Sprite bottle",
            "a supermarket shelf photo of Fanta bottle",
            "a supermarket shelf photo of Thumbs Up bottle",
            "a supermarket shelf photo of 7UP bottle",
            "a supermarket shelf photo of Mountain Dew bottle",

            # CHIPS
            "a supermarket shelf photo of Lay's chips packet",
            "a supermarket shelf photo of Doritos chips packet",
            "a supermarket shelf photo of Cheetos chips packet",
            "a supermarket shelf photo of Pringles chips can",

            # JUICES
            "a supermarket shelf photo of Tropicana juice carton",
            "a supermarket shelf photo of Real juice carton",
            "a supermarket shelf photo of Minute Maid juice carton",

            # ENERGY DRINKS
            "a supermarket shelf photo of Red Bull can",

            # DAIRY PRODUCTS
            "a supermarket shelf photo of milk bottle",
            "a supermarket shelf photo of yogurt cup",
            "a supermarket shelf photo of butter package",
            "a supermarket shelf photo of cheese package",
            "a supermarket shelf photo of dairy beverage",
            "a supermarket shelf photo of milkshake bottle",

            # OTHER
            "other product"
        ]

        # =====================================
        # BRAND MAPPING
        # =====================================

        self.brand_mapping = {

            # SOFT DRINKS
            "a supermarket shelf photo of Coca Cola bottle": "Coca-Cola",
            "a supermarket shelf photo of Pepsi bottle": "Pepsi",
            "a supermarket shelf photo of Sprite bottle": "Sprite",
            "a supermarket shelf photo of Fanta bottle": "Fanta",
            "a supermarket shelf photo of Thumbs Up bottle": "Thumbs Up",
            "a supermarket shelf photo of 7UP bottle": "7UP",
            "a supermarket shelf photo of Mountain Dew bottle": "Mountain Dew",

            # CHIPS
            "a supermarket shelf photo of Lay's chips packet": "Lay's",
            "a supermarket shelf photo of Doritos chips packet": "Doritos",
            "a supermarket shelf photo of Cheetos chips packet": "Cheetos",
            "a supermarket shelf photo of Pringles chips can": "Pringles",

            # JUICES
            "a supermarket shelf photo of Tropicana juice carton": "Tropicana",
            "a supermarket shelf photo of Real juice carton": "Real",
            "a supermarket shelf photo of Minute Maid juice carton": "Minute Maid",

            # ENERGY
            "a supermarket shelf photo of Red Bull can": "Red Bull",

            # DAIRY
            "a supermarket shelf photo of milk bottle": "Dairy",
            "a supermarket shelf photo of yogurt cup": "Dairy",
            "a supermarket shelf photo of butter package": "Dairy",
            "a supermarket shelf photo of cheese package": "Dairy",
            "a supermarket shelf photo of dairy beverage": "Dairy",
            "a supermarket shelf photo of milkshake bottle": "Dairy",

            # OTHER
            "other product": "Other"
        }

    def classify_crop(self, crop_path):

        image = Image.open(
            crop_path
        ).convert("RGB")

        inputs = self.processor(
            text=self.labels,
            images=image,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model(**inputs)

            logits = outputs.logits_per_image

            probs = logits.softmax(dim=1)

        best_idx = probs.argmax().item()

        label = self.labels[best_idx]

        confidence = probs[0][best_idx].item()

        # =====================================
        # DYNAMIC CONFIDENCE HANDLING
        # =====================================

        dairy_keywords = [
            "milk",
            "yogurt",
            "butter",
            "cheese",
            "dairy"
        ]

        is_dairy = any(
            k in label.lower()
            for k in dairy_keywords
        )

        threshold = 0.28 if is_dairy else 0.40

        if confidence < threshold:
            label = "other product"

        brand = self.brand_mapping.get(
            label,
            "Other"
        )

        return {

            "label": label,

            "brand": brand,

            "confidence": round(
                confidence,
                4
            )
        }