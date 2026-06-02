Retail Shelf Intelligence Pipeline
Overview

This project implements a retail shelf intelligence pipeline for analyzing supermarket shelf images using computer vision and machine learning techniques.

The system performs:

Product Detection
Brand Classification
OCR Extraction
Shelf Row Segmentation
Business Metrics Generation
Visualization and Annotation

The pipeline is designed as a modular inference system suitable for retail analytics applications.

Features
Product Detection

Detects visible products on retail shelves using YOLOv8 World.

Brand Classification

Classifies detected products into retail brand categories using CLIP.

Supported brands include:

Coca-Cola
Pepsi
Sprite
Fanta
Thumbs Up
Lay’s
Doritos
Cheetos
Pringles
Tropicana
Real
Minute Maid
Dairy Products
Other
OCR Extraction

Extracts shelf labels and price tags using EasyOCR.

Shelf Segmentation

Estimates shelf row locations using image projection techniques.

Business Metrics

Generates:

Total product count
Brand-wise counts
Share of shelf
OCR extracted labels



Model Choices
Component	Model Used	Purpose
Detection	YOLOv8 World	Product detection
Classification	OpenAI CLIP	Zero-shot brand classification
OCR	EasyOCR	Price tag extraction
Segmentation	OpenCV Projection Analysis	Shelf row estimation
Installation
Clone Repository
git clone <repository_link>
cd RETAIL_SHELF_INTELLIGENCE
Create Virtual Environment
python -m venv venv
Windows
venv\Scripts\activate
Linux/Mac
source venv/bin/activate
Install Dependencies
pip install -r requirements.txt
Run the Project

Place input images inside:

data/input/

Run:

python main.py
Output Structure
data/output/
│
├── annotated/
│   └── annotated images
│
├── crops/
│   └── detected product crops
│
├── json/
│   └── final business metrics
│
└── ocr/
    └── OCR visualizations

Model Selection Justification
1. YOLOv8 World for Detection
Why Chosen
Strong real-time object detection performance
Good generalization on unseen retail products
No custom training required
Fast inference speed
Tradeoff
Slightly lower accuracy than fully fine-tuned retail detectors
Much faster and easier to deploy
2. CLIP for Brand Classification
Why Chosen
Zero-shot image classification capability
No retail dataset collection required
Strong semantic understanding of products
Tradeoff
Fine-grained brand classification may have lower confidence
Practical for rapid prototyping
3. EasyOCR for Text Extraction
Why Chosen
Lightweight OCR engine
Easy integration
Good performance on retail labels
Tradeoff
OCR quality depends on image resolution and shelf visibility
Accuracy vs Speed Tradeoff
Model	Accuracy	Speed
YOLOv8 World	High	Fast
CLIP	Moderate-High	Moderate
EasyOCR	Moderate	Moderate

The pipeline prioritizes:

Practical deployment
Simplicity
Fast experimentation
Minimal training requirements

instead of heavy custom model training.

CPU vs GPU Considerations
GPU

Recommended for:

Faster inference
Batch processing
Large-scale deployment

The pipeline automatically uses CUDA if available.

CPU

Supported for:

Small-scale testing
Development
Lightweight deployments

Inference will be slower but functional.

Deployment Practicality

The system is designed for practical deployment because:

Uses pretrained open-source models
Requires no custom training
Modular architecture
Easily extensible
Lightweight enough for edge/cloud inference

Potential deployment targets:

Retail analytics dashboards
Edge AI devices
Cloud inference APIs
Smart shelf monitoring systems

Assumptions
Products are mostly front-facing
Shelf labels are visible
Images are reasonably well-lit
Shelf rows are approximately horizontal

Limitations
Dense occlusions may reduce detection quality
Zero-shot classification is less accurate than fine-tuned models
OCR performance depends on image clarity
Shelf segmentation is heuristic-based

Future Improvements
Fine-tuned retail product detector
SKU-level classification
Deep learning segmentation
Planogram compliance analysis
Multi-camera shelf tracking
Real-time inference optimization