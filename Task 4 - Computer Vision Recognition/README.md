# Project 4 — Computer Vision Recognition Pipeline 👁️

**DecodeLabs Industrial Training Kit | Batch 2026**

## Mission Parameters
| | |
|---|---|
| **Objective** | Engineer a Python script capable of ingesting raw visual data and extracting accurate, machine-readable intelligence. |
| **The Toolkit** | `pytesseract` (Google's OCR Engine) · `OpenCV` (Computer Vision) · `MobileNet-SSD` (Deep Learning architecture) |
| **The Deliverable** | A fully functioning recognition pipeline that proves the machine can *see* text or objects with **validated confidence**. |

## What it does
The pipeline has two recognition engines:

1. **Text Recognition (OCR)** — `pytesseract`
   - Loads an image with OpenCV, preprocesses it (grayscale + Otsu threshold).
   - Extracts text and reports **per-word + average confidence**.

2. **Object Detection** — `OpenCV DNN` + `MobileNet-SSD`
   - Runs a 300×300 blob through the pre-trained Caffe model.
   - Detects 20 object classes (person, car, dog, bottle…) with **confidence scores**.
   - Draws labelled bounding boxes and saves an annotated image.

## Pipeline (IPO Model)
```
INPUT   -> Load image (OpenCV) + preprocess
PROCESS -> (a) OCR     : pytesseract reads text + confidence
           (b) DETECT  : MobileNet-SSD finds objects + confidence
OUTPUT  -> Printed intelligence + annotated image with boxes & labels
```

## Setup
```bash
pip install -r requirements.txt
```

**1. Install the Tesseract OCR engine** (one-time, system level):
- Windows: install *Tesseract-OCR* and add it to PATH
- macOS: `brew install tesseract`
- Linux: `sudo apt install tesseract-ocr`

**2. Download the MobileNet-SSD model files** and place them next to the script:
- `MobileNetSSD_deploy.prototxt`
- `MobileNetSSD_deploy.caffemodel`

(These are the standard PASCAL-VOC MobileNet-SSD Caffe files, widely mirrored on GitHub.)

## How to Run
```bash
python recognition_pipeline.py --ocr     sample_text.png   # text only
python recognition_pipeline.py --detect  sample_photo.jpg  # objects only
python recognition_pipeline.py --all     sample_photo.jpg  # both
```

## Example Output
```
============================================================
OBJECT DETECTION RESULT  (MobileNet-SSD)
============================================================
  [1] person: 99.2%
  [2] dog: 87.4%
Annotated image saved -> detection_output.jpg
```

## Note
This script is the full deliverable. The OCR step needs the **Tesseract binary**
installed, and detection needs the **two model files** present — both are
lightweight, one-time setup steps on your own machine.
