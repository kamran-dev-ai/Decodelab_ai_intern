# DecodeLabs AI Internship — Project Portfolio 🤖

**Intern:** Kamran Baloch  
**Program:** DecodeLabs Industrial Training Kit — Batch 2026  
**Track:** Artificial Intelligence (Week 1 → Week 4)

This repository contains all four weekly AI projects, organised in sequence.
Each task lives in its own folder with source code and a dedicated README.

---

## 📁 Folder Structure
```
DecodeLabs AI Internship/
│
├── README.md                         <- you are here (master overview)
│
├── Task 1 - Rule-Based Chatbot/
│   ├── chatbot.py
│   └── README.md
│
├── Task 2 - Data Classification/
│   ├── iris_classification.py
│   ├── requirements.txt
│   └── README.md
│
├── Task 3 - Recommendation Logic/
│   ├── recommendation_system.py
│   ├── movies.csv
│   └── README.md
│
└── Task 4 - Computer Vision Recognition/
    ├── recognition_pipeline.py
    ├── requirements.txt
    └── README.md
```

---

## 🗓️ Week-by-Week Summary

### Week 1 — Task 1: Rule-Based AI Chatbot
**Goal:** Build a chatbot that responds to predefined inputs using pure control
flow and logic (no ML).
- **Core idea:** A *dictionary* knowledge base (5+ intents) for `O(1)` lookup
  instead of a slow `if-elif` ladder.
- **Key concepts:** `while` input loop, `lower().strip()` sanitization,
  `dict.get(key, default)` fallback, clean `break` exit command.
- **Run:** `python chatbot.py`

### Week 2 — Task 2: Data Classification (Supervised Learning)
**Goal:** Train a model to classify the Iris flower dataset by species.
- **Core idea:** Supervised learning with **K-Nearest Neighbors (KNN)**.
- **Key concepts:** train/test split (80/20, stratified), `StandardScaler`
  feature scaling, the *elbow method* to choose K, confusion matrix & F1-score
  for evaluation.
- **Stack:** scikit-learn, pandas, numpy, matplotlib, seaborn.
- **Run:** `pip install -r requirements.txt` then `python iris_classification.py`

### Week 3 — Task 3: AI Recommendation Logic
**Goal:** Recommend movies based on a user's genre preferences.
- **Core idea:** Content-based filtering using **similarity matching**.
- **Key concepts:** Jaccard similarity & cosine similarity, vectorising genres,
  ranking the top-N matches.
- **Stack:** pure Python (no external libraries needed).
- **Run:** `python recommendation_system.py --demo`

### Week 4 — Task 4: Computer Vision Recognition Pipeline
**Goal:** Engineer a script that ingests raw visual data and extracts
accurate, machine-readable intelligence (text + objects) with validated
confidence.
- **Core idea:** A two-engine recognition pipeline.
  - **OCR** with `pytesseract` — reads text + confidence.
  - **Object Detection** with `OpenCV DNN` + `MobileNet-SSD` — detects objects
    + confidence, draws labelled boxes.
- **Key concepts:** image preprocessing, OCR confidence, deep-learning
  inference via a pre-trained Caffe model, bounding-box visualisation.
- **Stack:** OpenCV, pytesseract, numpy (+ Tesseract engine & MobileNet-SSD
  model files — see the Task 4 README).
- **Run:** `python recognition_pipeline.py --all sample.jpg`

---

## ⚙️ General Setup
Each task is self-contained. Where a `requirements.txt` is present:
```bash
cd "Task N - ..."
pip install -r requirements.txt
python <script>.py
```
Tasks 1 and 3 run on a standard Python install with no extra packages.

---

## 📚 Skills Demonstrated Across the Program
| Week | Project | AI Concept |
|------|---------|------------|
| 1 | Rule-Based Chatbot | Control flow, logic, hash-map design |
| 2 | Data Classification | Supervised learning, model evaluation |
| 3 | Recommendation Logic | Similarity matching, content-based filtering |
| 4 | Computer Vision | OCR, deep-learning object detection |

*Built as part of the DecodeLabs AI internship — www.decodelabs.tech*
