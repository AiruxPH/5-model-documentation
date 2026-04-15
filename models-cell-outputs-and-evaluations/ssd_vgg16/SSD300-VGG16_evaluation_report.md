# SSD300-VGG16 — Full Model Evaluation Report
## Touchless Chef · Hand Gesture Detection

**Architecture:** `ssd300_vgg16` (via `torchvision`)  
**Dataset:** Hand_Project v2 — COCO format  
**Training Platform:** Kaggle (Tesla P100 GPU)  
**Submission Date:** April 15, 2026

---

## 1. Architecture & Training Configuration

| Property | Value |
|---|---|
| Model | `ssd300_vgg16` |
| Paradigm | One-stage anchor-based (Single Shot Detector) |
| Backbone | VGG-16 (ImageNet pretrained) |
| Neck | Multi-scale feature maps (SSD default) |
| Head | SSDHead (custom for 3 classes) |
| Input Resolution | 300 × 300 *(native SSD300)* / 256 × 256 resized at input |
| Num Classes | 3 (0: Background, 1: Hand, 2: Palm) |
| Parameters | ~26.3 M |
| Pretrained Weights | COCO (`ssd300_vgg16_coco-b556d3b4.pth`) |
| Optimizer | AdamW (lr=1e-4) |
| Batch Size | 8 |
| Epochs | 15 |
| Framework | `torchvision.models.detection` |

**Category Mapping:**
```
0 → Background (PyTorch requirement)
1 → Hand
2 → Palm
```

---

## 2. Training History

SSD trained for 15 epochs on Kaggle P100. Loss started high (typical for SSD's multi-scale box regression losses) but showed clear downward convergence.

| Epoch | Loss |
|---|---|
| 1 | 6.2361 |
| 2 | 3.9866 |
| 3 | 2.8930 |
| 4 | 2.3318 |
| 5 | 1.9461 |
| 6 | 1.5555 |
| 7 | 1.3875 |
| 8 | 1.1914 |
| 9 | 1.0228 |
| 10 | 0.9304 |
| 11 | 0.8100 |
| 12 | 0.6781 |
| 13 | 0.6189 |
| 14 | 0.5482 |
| **15** | **0.4964** |

**Final Training Loss: `0.4964`**

> Note: SSD loss values are inherently higher than Faster R-CNN because SSD optimizes classification + localization simultaneously across thousands of anchor boxes per image. The absolute value is not directly comparable to Faster R-CNN's loss.

![SSD Training Loss over Epochs](./SSD300-VGG16_lost-epoch-over-training_2.png)

---

## 3. COCO Evaluation — Test Set (Official Final Exam)

Evaluated on `Hand_Project_v2/test/` using `pycocotools.COCOeval`.

```
--- SSD OFFICIAL TEST SET REPORT CARD ---
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.516
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.819
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.526
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.465
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.609
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.546
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.557
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.557
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.489
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.666
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
```

| Metric | Value |
|---|---|
| **mAP@50 (Primary)** | **81.9%** |
| **mAP@50–95 (Strict)** | **51.6%** |
| mAP@75 | 52.6% |
| **Recall@100** | **55.7%** |
| AP (small objects) | 46.5% |
| AP (medium objects) | 60.9% |
| AP (large objects) | N/A *(no large instances in test set)* |

---

## 4. Exported Summary Metrics (CSV output)

```
Model: SSD-VGG16
mAP50:    0.8190
mAP50-95: 0.5160
Recall:   0.5570
```

---

## 5. Visual Predictions

![SSD300-VGG16 Live Test Predictions](./SSD300-VGG16-live-test-predictions.png)

- 🟥 **Red** = `Hand` class (class_id=1)
- 🟦 **Cyan** = `Palm` class (class_id=2)
- Confidence threshold for visualization: **0.30**

---

## 6. Precision-Recall Curve

![SSD Precision-Recall Curve](./SSD300-VGG16_precision_recall_curve.png)

This curve demonstrates the trade-off between precision and recall across different confidence thresholds at an IoU of 0.50.

---

## 7. Confusion Matrix

![SSD Confusion Matrix](./SSD300-VGG16_confusion_matrix.png)

IoU threshold for match: **0.50** · Confidence threshold: **0.30**

---

## 8. Evaluation Pipeline Notes

- **Input:** Images resized to 256×256 at dataset loading, which differs slightly from SSD300's intended 300×300 native input. This may account for a minor accuracy drop vs. the native resolution.
- **Coordinate scaling:** Predictions on 256×256 are scaled back to original image dimensions using `(coord / 256.0) * orig_size`.
- **Confidence threshold for evaluation:** 0.05 (to maximize recall during COCO scoring).

---

## 9. Analysis & Observations

### Strengths
- **Competitive mAP@50:** At 81.9%, SSD300-VGG16 performs meaningfully above EfficientDET (70.3%) with a simpler, faster one-stage architecture.
- **Faster inference than 2-stage detectors:** As a one-stage detector, SSD inferres significantly faster than Faster R-CNN.
- **Decent medium-object AP:** 60.9% AP on medium-sized hands is reasonable for a VGG-based backbone.

### Weaknesses
- **Lower accuracy than YOLO family:** Significantly behind YOLOv8n (96.8%) and YOLOv11n (94.8%).
- **VGG-16 backbone is heavyweight:** At ~26.3M parameters, it's larger than the YOLO nano models for notably lower accuracy.
- **Final loss still high:** 0.4964 after 15 epochs (vs Faster R-CNN's 0.0566) — the SSD loss function scale is inherently higher due to multi-anchor optimization, but more epochs would likely improve results.
- **Lower small-object performance:** AP of 46.5% on small objects shows SSD still struggles with distant hands compared to FPN-based models.

---

## 10. Conclusion

SSD300-VGG16 delivers functional hand gesture detection at 81.9% mAP@50. It represents the classic one-stage anchor-based paradigm, offering a middle ground between YOLO's nano efficiency and Faster R-CNN's two-stage accuracy. With more epochs and native 300×300 resolution, performance would likely improve further.

**Final Verdict:** Included in the study as the representative anchor-based one-stage detector. Not selected for production due to lower accuracy than YOLO models and the VGG-16 backbone's size overhead.
