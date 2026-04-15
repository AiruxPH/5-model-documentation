# YOLOv11n — Model Evaluation Report

**Training Platform:** Google Colab (T4 GPU — NVIDIA Tesla T4, 14913MiB, CUDA:0)
**Framework:** Ultralytics 8.4.34
**Base Model:** yolo11n.pt (COCO pretrained)
**Dataset:** Hand_Project/data.yaml (v4 — 630 train, 60 val)
**Training Time:** **0.117 hours** (~7.02 min on T4 GPU)
**Model Size:** 5.4MB (best.pt)
**Save Path:** `/content/runs/detect/train`

---

## 📊 Final Metrics (best.pt Validation — 60 images, 131 instances)

| Metric | Score |
| :--- | :---: |
| **mAP@50** | **94.8%** |
| **mAP@50-95** | **67.5%** |
| **Precision** | **97.7%** |
| **Recall** | **88.6%** |

---

## 📐 Per-Class Breakdown

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | 60 | 131 | 0.977 | 0.886 | **0.948** | 0.675 |
| **hand** | 60 | 71 | 0.954 | 0.859 | 0.939 | 0.708 |
| **palm** | 60 | 60 | 1.0 (100%) | 0.913 | 0.958 | 0.642 |

> **Notable:** Just like YOLOv8n, Palm Precision = **100%** — perfectly certain on every palm detection. Hand recall dipped slightly compared to YOLOv8n, landing at 85.9%.

---

## 📈 Precision-Recall Curve

![YOLOv11 PR Curve](./YOLOv11_precision_recall_curve.png)

---

## 📉 Confusion Matrix

![YOLOv11 Confusion Matrix](./YOLOv11_confusion_matrix_normalized.png)

---

## 🖼️ Live Test Predictions

![YOLOv11 Live Test Prediction](./YOLOv11_live_prediction_testing.jpg)

---

## 📉 Training Loss over Epochs

![YOLOv11 Training Loss Curve](./YOLOv11_training_loss_over_epoch.png)

---

## ⚙️ Architecture Details

| Property | Value |
| :--- | :--- |
| **Architecture** | YOLOv11n (Nano) |
| **Layers** | 101 (fused) |
| **Parameters** | 2,582,542 |
| **GFLOPs** | 6.3 |
| **Detection Head** | Standard NMS (Decoupled, Anchor-free) |
| **Key Backbone** | CSP-inspired dynamic structures |
| **Optimizer** | AdamW (lr=0.001667, momentum=0.9) |
| **Pretrained** | yolo11n.pt (COCO) |
| **Transferred** | 448 / 499 items |

---

## ⚡ Inference Speed (T4 GPU)

| Stage | Time |
| :--- | :---: |
| Preprocess | 0.1ms |
| **Inference** | **1.2ms** |
| Loss | 0.0ms |
| Postprocess | 3.4ms |
| **Total per image** | **~4.7ms** |

> **Performance:** The pure inference speed actually clocked extremely fast (1.2ms), slightly edging out YOLOv8n on the T4 hardware, although post-processing bumped the total up slightly.

---

## 🏁 Research Verdict

| Category | Verdict |
| :--- | :--- |
| **Accuracy** | ✅ Great (94.8%) — Solid performer but slightly undercut by YOLOv8n on this specific dataset |
| **Precision** | ✅ Excellent (97.7%) |
| **Recall** | ✅ Moderate (88.6%) |
| **Speed** | ✅ Extremely Fast (1.2ms inference) |
| **Model Size** | ✅ Smallest of all (5.4MB) |
| **Flask Deployment** | ✅ Excellent viable hot-swappable alternative |
