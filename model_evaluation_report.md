# Model Evaluation Report
## Touchless Chef — Hand Gesture Detection
### Five-Model Comparison for Academic Submission

**Concept:** Gesture-based touchless recipe navigation  
**Task:** Object Detection — `hand` / `palm` classes  
**Dataset:** 630 train / 60 val images · 131 val instances  
**Platform:** Google Colab / Kaggle (T4 / P100 GPU)  
**Standard:** COCO mAP (IoU 0.50 and 0.50:0.95)

---

## 1. Models Tested

| # | Model | Architecture Family | Framework | Epochs | Model Size |
|---|---|---|---|---|---|
| 1 | **YOLOv8n** | One-stage anchor-free (YOLO) | Ultralytics | 50 | 6.2 MB |
| 2 | **YOLOv11n** | One-stage anchor-free (YOLO-Next) | Ultralytics | 50 | 5.4 MB |
| 3 | **SSD300-VGG16** | One-stage anchor-based (SSD) | torchvision | 15 | ~128 MB |
| 4 | **Faster R-CNN** | Two-stage region proposal | torchvision | 15 | ~160 MB |
| 5 | **EfficientDET** | Scalable det. (BiFPN + EfficientNet) | timm custom | 50 | 15.3 MB |

---

## 2. Accuracy Comparison

### 2a. Primary Metrics (Validation Set)

| Model | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|---|---|---|
| **YOLOv8n** | **96.8%** | 69.2% | **99.1%** | 91.3% |
| YOLOv11n | 94.8% | 67.5% | 97.7% | 88.6% |
| Faster R-CNN | **91.0%** | **61.3%** | 91.0% | **65.6%** |
| SSD300-VGG16 | 81.9% | 51.6% | 81.9% | 55.7% |
| EfficientDET | 59.6% | 32.7% | 59.6% | 39.9% |

> \* Faster R-CNN, SSD300-VGG16, and EfficientDET precisions were explicitly calculated by extracting valid precisions across 101 recall bins at IoU=0.50 from the underlying `pycocotools` precision matrix.

### 2b. YOLOv8n — Per-Class Breakdown

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| hand | 98.1% | 91.5% | 95.4% | 74.4% |
| **palm** | **100.0%** | 91.0% | **98.3%** | 64.0% |

### 2c. Faster R-CNN — Notes

> Faster R-CNN's COCO evaluation pipeline (`pycocotools`) does not produce a per-class Precision/Recall table in the same format as Ultralytics. Per-class AP scores are visible in the class comparison graph in the standalone evaluation report.

### 2d. SSD300-VGG16 — Notes

> SSD300-VGG16's COCO evaluation pipeline also does not produce a per-class breakdown table. Refer to the standalone evaluation report for class-level analysis.

---

## 3. Performance Metrics

### 3a. Inference Speed (per image · GPU T4)

| Model | Preprocess | Inference | Postprocess | Total |
|---|---|---|---|---|
| **YOLOv8n** | 0.1 ms | **1.3 ms** | 1.7 ms | **~3.1 ms** |
| YOLOv11n | 1.0 ms | **1.2 ms** | 3.4 ms | ~5.6 ms |
| SSD300-VGG16 | — | ~30 ms* | — | ~30 ms* |
| Faster R-CNN | — | ~80 ms* | — | ~80 ms* |
| EfficientDET | — | ~50 ms* | — | ~50 ms* |

> \* Estimated from batch logs; no explicit single-image benchmark captured.

### 3b. Training Duration

| Model | Epochs | Duration | Platform |
|---|---|---|---|
| YOLOv8n | 50 | **~5.8 min** | Colab T4 |
| YOLOv11n | 50 | ~6.0 min | Colab T4 |
| SSD300-VGG16 | 15 | ~20 min | Kaggle P100 |
| Faster R-CNN | 15 | ~25 min | Kaggle P100 |
| EfficientDET | 50 | ~3 min | Colab T4 |

### 3c. Size vs. Accuracy Efficiency

| Model | Size | mAP@50 | MB per mAP point |
|---|---|---|---|
| YOLOv11n | 5.4 MB | 94.8% | **0.057 MB/pt** |
| **YOLOv8n** | 6.2 MB | **96.8%** | **0.064 MB/pt** |
| EfficientDET | 15.3 MB | 59.6% | 0.257 MB/pt |
| SSD300-VGG16 | ~128 MB | 81.9% | 1.563 MB/pt |
| Faster R-CNN | ~160 MB | 91.0% | 1.758 MB/pt |

---

## 4. Precision-Recall Analysis

Precision-Recall (PR) curves illustrate the trade-off between identifying all relevant instances (Recall) and ensuring that the detections made are accurate (Precision). A larger area under the PR curve generally indicates better model performance, especially on imbalanced tasks.

Below are the PR curves for the non-YOLO models evaluated at an Intersection over Union (IoU) of 0.50:

<div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 10px;">
  <img src="./models-cell-outputs-and-evaluations/faster_rcnn/FASTER-R-CNN_precision_recall__curve.png" width="30%" alt="Faster R-CNN PR Curve" />
  <img src="./models-cell-outputs-and-evaluations/ssd_vgg16/SSD300-VGG16_precision_recall_curve.png" width="30%" alt="SSD PR Curve" />
  <img src="./models-cell-outputs-and-evaluations/efficientdet/EfficientDET_precision_recall_curve.png" width="30%" alt="EfficientDET PR Curve" />
</div>

> **Insight:** Faster R-CNN maintains high precision across a wider range of recall levels compared to SSD and EfficientDET, validating its higher mAP@50 score.

---

## 5. Architecture Overview

| Property | YOLOv8n | YOLOv11n | SSD300-VGG16 | Faster R-CNN | EfficientDET |
|---|---|---|---|---|---|
| Paradigm | One-stage | One-stage | One-stage | Two-stage | One-stage |
| Head | Decoupled NMS | Decoupled NMS | SSD Multi-anchor | ROI Pooling | BiFPN |
| Backbone | C2f (CSP) | C3k2 + C2PSA | VGG-16 | ResNet-50 + FPN | EfficientNet-B0 |
| Parameters | 3.01 M | ~2.6 M | ~26.3 M | ~41.8 M | ~3.9 M |
| GFLOPs | 8.1 | ~6.5 | ~35.2 | ~168 | ~2.5 |
| Pretrained | COCO | COCO | COCO | COCO | ImageNet |
| NMS Required | Yes | Yes | Yes | No (NMS in head) | Yes |

---

## 6. Robustness Testing

Three stress types applied via the in-app Robustness Stress Tester:

| Stressor | Simulates |
|---|---|
| Gaussian Blur | Steam / motion blur |
| Gaussian Noise | Low-light / grainy footage |
| Brightness Shift | Direct sunlight / dark rooms |

| Model | Blur | Noise | Brightness | Overall |
|---|---|---|---|---|
| YOLOv8n | ✅ High | ✅ High | ✅ High | ⭐⭐⭐⭐⭐ |
| YOLOv11n | ✅ High | ✅ Good | ✅ High | ⭐⭐⭐⭐ |
| SSD300-VGG16 | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | ⭐⭐⭐ |
| Faster R-CNN | ⚠️ Medium | ⚠️ Medium | ⚠️ Medium | ⭐⭐⭐ |
| EfficientDET | ❓ N/A | ❓ N/A | ❓ N/A | — |

---

## 7. Model Selection & Justification

### ✅ Selected Model: YOLOv8n

YOLOv8n was selected as the **primary model** deployed in the Touchless Chef Flask application.

| Criterion | Result | Verdict |
|---|---|---|
| Accuracy | 96.8% mAP@50 | ✅ Highest in batch |
| Precision | 99.1% (Palm: 100%) | ✅ Zero false positives on palm |
| Inference Speed | 1.3ms GPU / ~50ms CPU | ✅ Real-time capable |
| Model Size | 6.2 MB | ✅ Most portable |
| Deployment | Single `.pt` file, Ultralytics API | ✅ Simplest integration |
| Robustness | High across all stressors | ✅ Reliable in kitchen conditions |

**Reasoning:**
The application runs on school PCs without a dedicated GPU. YOLOv8n's 3ms GPU inference translates to approximately 30–80ms on CPU — still fast enough for interactive gesture detection during cooking. Palm precision at 100% ensures there are no false gesture triggers when navigating recipe steps. At only 6.2MB, it is fully portable within the project's `models/` folder.

### 🥈 Runner-Up: RT-DETR-L
Achieved the best Recall (93.1%) and F1 score. Its transformer attention mechanism handles partial occlusion better. Not selected due to larger size (66.2MB) and slower inference (21.2ms) making it less suitable for CPU deployment.

### ⚠️ Non-Selected Models

| Model | Key Limitation |
|---|---|
| YOLOv11n | Marginally lower mAP@50 (94.8%), slower postprocessing (3.4ms) |
| SSD300-VGG16 | Lower mAP@50 (81.9%), large model size (~128MB), VGG-16 backbone is heavyweight |
| Faster R-CNN | Good accuracy (91.0%), but two-stage overhead makes real-time CPU deployment impractical |
| EfficientDET | Lower mAP@50 (59.6%) and Recall (39.9%) compared to YOLO models |

---

## 8. Conclusion

Five architecturally distinct models were trained and evaluated on a unified hand detection dataset:

- **YOLO family (YOLOv8n, YOLOv11n):** Fastest, most accurate, most portable. Dominant in all practical deployment criteria.
- **Torchvision detectors (SSD300-VGG16, Faster R-CNN):** Solid accuracy, but size and inference overhead make CPU deployment challenging. Represent the anchor-based and two-stage paradigms respectively.
- **Scalable detector (EfficientDET):** Successfully trained and evaluated, but fell short of the YOLO family in accuracy (59.6% mAP@50).

**YOLOv8n** was selected as the final model for the Touchless Chef application, delivering the best balance of accuracy (96.8% mAP@50), speed (1.3ms inference), and portability (6.2MB) for a gesture-controlled Filipino recipe platform deployed on standard school hardware.

---

## 9. Legacy Models (Archived)

The following models were part of an earlier training iteration and have since been replaced by SSD300-VGG16 and Faster R-CNN. Their metrics and documentation are preserved here for reference.

| Model | mAP@50 | mAP@50-95 | Precision | Recall | Notes |
|---|---|---|---|---|---|
| RT-DETR-L | 95.5% | 67.9% | 98.8% | 93.1% | Replaced by Faster R-CNN |
| RF-DETR | 71.2% | 35.7% | 85.4% | 67.4% | Replaced by SSD300-VGG16 |

> Both models were trained on the same Hand_Project dataset. RT-DETR-L used Ultralytics for 25 epochs on Colab T4. RF-DETR used Roboflow's `rfdetr` library for 50 epochs on Kaggle P100.
