"""
Project 4 — Computer Vision Recognition Pipeline
=================================================
DecodeLabs | Industrial Training Kit (Batch 2026)

Mission Parameters
------------------
Objective   : Engineer a Python script that ingests raw visual data (images)
              and extracts accurate, machine-readable intelligence.
Toolkit     : pytesseract (OCR Engine), OpenCV (Computer Vision),
              MobileNet-SSD (Deep Learning object detection).
Deliverable : A fully functioning recognition pipeline proving the machine can
              SEE text or objects with validated confidence.

Pipeline (IPO Model)
--------------------
INPUT   -> Load an image with OpenCV + preprocess (grayscale / threshold)
PROCESS -> (a) OCR  : pytesseract reads text + per-word confidence
           (b) DETECT: MobileNet-SSD finds objects + confidence scores
OUTPUT  -> Printed intelligence + an annotated image with boxes/labels

Usage
-----
    python recognition_pipeline.py --ocr     path/to/image.png
    python recognition_pipeline.py --detect  path/to/image.jpg
    python recognition_pipeline.py --all     path/to/image.jpg

Requirements
------------
    pip install -r requirements.txt
    # System OCR engine (one-time):
    #   Windows : install Tesseract-OCR and add it to PATH
    #   macOS   : brew install tesseract
    #   Linux   : sudo apt install tesseract-ocr
    # Object-detection model files (place next to this script):
    #   MobileNetSSD_deploy.prototxt
    #   MobileNetSSD_deploy.caffemodel
"""

import argparse
import os
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# MobileNet-SSD configuration (trained on the PASCAL VOC 20-class dataset)
# ---------------------------------------------------------------------------
PROTOTXT = "MobileNetSSD_deploy.prototxt"
MODEL = "MobileNetSSD_deploy.caffemodel"
CONFIDENCE_THRESHOLD = 0.40

CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor",
]
# Deterministic colour per class for the bounding boxes
rng = np.random.default_rng(42)
COLORS = rng.uniform(0, 255, size=(len(CLASSES), 3))


# ===========================================================================
# PART A — OCR (Text Recognition) with pytesseract
# ===========================================================================
def preprocess_for_ocr(image):
    """Improve OCR accuracy: grayscale + Otsu threshold (OpenCV)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def run_ocr(image_path):
    """Extract text + average confidence from an image."""
    try:
        import pytesseract
    except ImportError:
        print("[ERROR] pytesseract not installed. Run: pip install pytesseract")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return

    processed = preprocess_for_ocr(image)

    try:
        data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractNotFoundError:
        print("[ERROR] Tesseract engine not found. Install it and add to PATH.")
        return

    print("\n" + "=" * 60)
    print("OCR RESULT  (Text Recognition)")
    print("=" * 60)

    words, confidences = [], []
    for text, conf in zip(data["text"], data["conf"]):
        text = text.strip()
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = -1
        if text and conf > 0:
            words.append(text)
            confidences.append(conf)

    full_text = " ".join(words)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0
    print(f"Extracted text : {full_text if full_text else '(none detected)'}")
    print(f"Words found    : {len(words)}")
    print(f"Avg confidence : {avg_conf:.1f}%")
    return full_text


# ===========================================================================
# PART B — Object Detection with OpenCV DNN + MobileNet-SSD
# ===========================================================================
def run_detection(image_path, output_path="detection_output.jpg"):
    """Detect objects + confidence, draw boxes, save the annotated image."""
    if not (os.path.exists(PROTOTXT) and os.path.exists(MODEL)):
        print("[ERROR] MobileNet-SSD model files not found.")
        print(f"        Expected: {PROTOTXT} and {MODEL} (see README).")
        return

    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return

    (h, w) = image.shape[:2]
    # MobileNet-SSD expects a 300x300 blob, mean=127.5, scale=1/127.5
    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)), 0.007843, (300, 300), 127.5
    )

    net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
    net.setInput(blob)
    detections = net.forward()

    print("\n" + "=" * 60)
    print("OBJECT DETECTION RESULT  (MobileNet-SSD)")
    print("=" * 60)

    found = 0
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < CONFIDENCE_THRESHOLD:
            continue
        found += 1
        idx = int(detections[0, 0, i, 1])
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        label = f"{CLASSES[idx]}: {confidence * 100:.1f}%"
        color = COLORS[idx]
        cv2.rectangle(image, (startX, startY), (endX, endY), color, 2)
        y = startY - 10 if startY - 10 > 10 else startY + 20
        cv2.putText(image, label, (startX, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        print(f"  [{found}] {label}")

    if found == 0:
        print("  No objects above the confidence threshold.")
    else:
        cv2.imwrite(output_path, image)
        print(f"\nAnnotated image saved -> {output_path}")


# ===========================================================================
# CLI
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="DecodeLabs Project 4 — Computer Vision Recognition Pipeline"
    )
    parser.add_argument("--ocr", metavar="IMAGE", help="Run text recognition (OCR)")
    parser.add_argument("--detect", metavar="IMAGE", help="Run object detection")
    parser.add_argument("--all", metavar="IMAGE", help="Run both OCR and detection")
    args = parser.parse_args()

    if args.ocr:
        run_ocr(args.ocr)
    elif args.detect:
        run_detection(args.detect)
    elif args.all:
        run_ocr(args.all)
        run_detection(args.all)
    else:
        parser.print_help()
        print("\nExample: python recognition_pipeline.py --all sample.jpg")


if __name__ == "__main__":
    main()
