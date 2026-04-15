# Model #1b: YOLOv8n — Colab Re-training Record (T4 GPU)

> **Note:** This is a **separate evaluation** from `model_01_yolov8.md` (Roboflow 3.0 Fast).
> The original Roboflow training used the YOLOv8 backbone but via Roboflow's cloud UI (weights not exportable).
> This record documents a **self-trained YOLOv8n** on Google Colab T4 GPU for the Flask application.

**Training Platform:** Google Colab (T4 GPU — NVIDIA Tesla T4, 14913MiB, CUDA:0)
**Framework:** Ultralytics 8.4.33
**Base Model:** yolov8n.pt (COCO pretrained)
**Dataset:** Hand_Project/data.yaml (v4 — 630 train, 60 val)
**Training Time:** **0.096 hours** (~5.8 min on T4 GPU)
**Model Size:** 6.2MB (best.pt)
**Save Path:** `/content/runs/detect/Model_1_YOLOv8n`

---

## 📊 Final Metrics (best.pt Validation — 60 images, 131 instances)

| Metric | Score |
| :--- | :---: |
| **mAP@50** | **96.8%** |
| **mAP@50-95** | **69.2%** |
| **Precision** | **99.1%** |
| **Recall** | **91.3%** |

---

## 📐 Per-Class Breakdown

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **all** | 60 | 131 | 0.991 | 0.913 | **0.968** | 0.692 |
| **hand** | 60 | 71 | 0.981 | 0.915 | 0.954 | 0.744 |
| **palm** | 60 | 60 | 1.0 (100%) | 0.910 | 0.983 | 0.640 |

> **Notable:** Palm Precision = **100%** — perfectly certain on every palm detection. Hand class remains the harder class at 95.4% mAP.

---

## 📈 Precision-Recall Curve

![YOLOv8 PR Curve](./YOLOv8_precision_recall_curve.png)

---

## 📉 Confusion Matrix

![YOLOv8 Confusion Matrix](./YOLOv8_confusion_matrix_normalized.png)

---

## 🖼️ Live Test Predictions

![YOLOv8 Live Test Prediction](./YOLOv8_live_prediction_testing.jpg)

---

## 📉 Training Loss over Epochs

![YOLOv8 Training Loss Curve](./YOLOv8_training_loss_over_epoch.png)

---

## ⚙️ Architecture Details

| Property | Value |
| :--- | :--- |
| **Architecture** | YOLOv8n (Nano) |
| **Layers** | 73 (fused) |
| **Parameters** | 3,006,038 |
| **GFLOPs** | 8.1 |
| **Detection Head** | Standard NMS (Decoupled) |
| **Key Backbone** | C2f blocks (CSP-inspired) |
| **Optimizer** | AdamW (lr=0.001667, momentum=0.9) |
| **Pretrained** | yolov8n.pt (COCO) |
| **Transferred** | 319 / 355 items |

---

## ⚡ Inference Speed (T4 GPU)

| Stage | Time |
| :--- | :---: |
| Preprocess | 0.1ms |
| **Inference** | **1.3ms** |
| Loss | 0.0ms |
| Postprocess | 1.7ms |
| **Total per image** | **~3.1ms** |

> **Fastest model in the Colab batch.** 1.3ms inference — the best GPU inference speed of all 5 Colab-trained models.

---

## 🆚 Comparison: Roboflow YOLOv8 vs Colab YOLOv8n

| Metric | Roboflow 3.0 (original) | Colab T4 (this record) |
| :--- | :---: | :---: |
| **mAP@50** | 95.5% | **96.8%** ⬆️ |
| **Precision** | 98.6% | **99.1%** ⬆️ |
| **Recall** | 95.9% | 91.3% ⬇️ |
| **Inference** | Cloud API | **1.3ms** (local) |
| **Weights** | ❌ Not exportable | ✅ `yolov8n_best.pt` |

> **Key Insight:** Colab re-training achieved **higher mAP and Precision** but lower Recall vs the Roboflow run.
> The Roboflow version was trained on a different (optimized) dataset version and configuration.
> Both are valid representations of YOLOv8 capability on this dataset.

---

## 🏁 Research Verdict

| Category | Verdict |
| :--- | :--- |
| **Accuracy** | ✅ Excellent (96.8%) — 3rd best overall Colab model |
| **Precision** | ✅ Excellent (99.1%) — Palm: perfect 100% |
| **Recall** | ✅ Good (91.3%) |
| **Speed** | ✅ Fastest in Colab batch (1.3ms inference) |
| **Model Size** | ✅ Compact (6.2MB) |
| **Flask Deployment** | ✅ Primary model for Flask App |
