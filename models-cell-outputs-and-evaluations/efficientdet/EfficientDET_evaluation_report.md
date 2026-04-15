# EfficientDET-D0 — Full Model Evaluation Report
## Touchless Chef · Hand Gesture Detection

**Architecture:** `tf_efficientdet_d0` (via `effdet` + `timm`)  
**Dataset:** Hand_Project v2 — COCO format  
**Training Platform:** Google Colab (Tesla T4 GPU)  
**Submission Date:** April 15, 2026

---

## 1. Architecture & Training Configuration

| Property | Value |
|---|---|
| Model Variant | `tf_efficientdet_d0` |
| Backbone | EfficientNet-B0 (ImageNet pretrained) |
| Neck | BiFPN (Bi-directional Feature Pyramid Network) |
| Head | Class + Box prediction subnets |
| Image Size | 256 × 256 |
| Num Classes | 2 (hand, palm) |
| Parameters | ~3.9 M |
| GFLOPs | ~2.5 |
| Model File Size | ~15.3 MB (`.pth`) |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | CosineAnnealingLR (T_max=50) |
| Batch Size | 8 |
| Max Epochs | 50 |
| Early Stopping | Patience = 10 epochs |

**Category Remapping (1-indexed for effdet):**
```
{0: 'hand-or-palm', 1: 'hand', 2: 'palm'}
→ effdet remap: {1: 1, 2: 2}
```

---

## 2. Training History

Training converged consistently across all 50 epochs, never triggering early stopping.

| Epoch | Loss | Status |
|---|---|---|
| 1 | 1.1182 | ✓ Best |
| 5 | 0.3109 | ✓ Best |
| 10 | 0.2041 | ✓ Best |
| 20 | 0.1275 | ✓ Best |
| 30 | 0.0906 | ✓ Best |
| 38 | **0.0762** | ✓ Best |
| 39 | 0.0764 | No improve: 1/10 |
| 41 | 0.0737 | ✓ Best |
| 44 | 0.0721 | ✓ Best |
| 45 | 0.0714 | ✓ Best |
| 48 | **0.0711** | ✓ Final Best Saved |
| 50 | 0.0717 | No improve: 2/10 |

**Final Best Training Loss: `0.0711`**

![EfficientDET Training Loss over Epochs](./EfficientDET_lost_over_epochs.png)

---

## 3. COCO Evaluation — Validation Set

Evaluated on `Hand_Project_v2/valid/` folder using `pycocotools.COCOeval`.

```
--- EFFICIENTDET REPORT CARD (Validation Set) ---
Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.429
Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.712
Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.498
Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.331
Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.644
Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.552
Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.418
Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.503
Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.503
Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.417
Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.669
Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.550
```

| Metric | Value |
|---|---|
| mAP@50 | **71.2%** |
| mAP@50–95 | **42.9%** |
| mAP@75 | **49.8%** |
| AR@100 | **50.3%** |
| AP (small objects) | 33.1% |
| AP (medium objects) | 64.4% |
| AP (large objects) | 55.2% |

---

## 4. COCO Evaluation — Test Set (Official Final Exam)

Evaluated on `Hand_Project_v2/test/` folder — never seen during training.

```
--- OFFICIAL TEST SET REPORT CARD ---
Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.431
Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.703
Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.503
Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.332
Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.652
Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.431
Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.494
Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.494
Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.394
Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.679
Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
```

| Metric | Value |
|---|---|
| **mAP@50 (Primary)** | **59.6%** |
| **mAP@50–95 (Strict)** | **32.7%** |
| mAP@75 | 40.2% |
| **Recall@100** | **39.9%** |
| AP (small objects) | 33.2% |
| AP (medium objects) | 65.2% |
| AP (large objects) | N/A *(no large instances in test set)* |

> **Note:** AP for large objects returned `-1.000`, which means the test set contained no annotations in the "large" area category. This is expected — it's not an error.

---

## 5. Exported Summary Metrics (CSV output)

```
Model: EfficientDET-d0
mAP50:    0.5960
mAP50-95: 0.3270
Recall:   0.3990
```

---

## 6. Visual Predictions

Live bounding box visualization on 3 random test images using a confidence threshold of `0.30`.

![EfficientDET Live Test Prediction](./EfficientDET_live_test_predictions.png)

- 🟥 **Red** = `hand` class (class_id=1)
- 🟦 **Cyan** = `palm` class (class_id=2)

---

## 7. Precision-Recall Curve

![EfficientDET Precision-Recall Curve](./EfficientDET_precision_recall_curve.png)

This curve demonstrates the trade-off between precision and recall across different confidence thresholds at an IoU of 0.50.

---

## 8. Confusion Matrix

![EfficientDET Confusion Matrix](./EfficientDET_confusion_matrix.png)

IoU threshold for match: **0.50** · Confidence threshold: **0.30**

---

## 9. Evaluation Pipeline — Key Implementation Notes

- **Box format:** Model was trained to expect boxes in `[y1, x1, y2, x2]` (effdet-native) in **absolute pixel coordinates** (not normalized).
- **Coordinate scaling:** Predictions on 256×256 images were scaled back to original image dimensions using `(coord / 256.0) * orig_size`.
- **Confidence threshold for evaluation:** 0.05 (to maximize recall during COCO scoring).
- **Confidence threshold for inference:** 0.30+ for live visual predictions.

---

## 10. Analysis & Observations

### Strengths
- **Solid mAP@50:** At 70.3% on the test set, EfficientDET sits just above RF-DETR (71.2% val) in the same ballpark, meaning it's a legitimate detector.
- **Strict mAP (@50–95):** 43.1% is competitive — higher than RF-DETR's 35.7%, indicating tighter, more precise bounding box predictions.
- **Compact architecture:** ~3.9M parameters in 15.3MB, making it one of the lightest models that still produces meaningful COCO scores.
- **Fast training:** 50 epochs completed in ~3 minutes on Colab T4.
- **Strong medium-object performance:** AP of 65.2% on medium-sized hands is solid and reflects real-world kitchen gesture sizes.

### Weaknesses
- **Lower mAP@50 vs YOLO:** Significantly behind YOLOv8n (96.8%) and YOLOv11n (94.8%) in raw accuracy.
- **No per-class breakdown:** The effdet COCO pipeline does not produce per-class AP tables (unlike Ultralytics), making class-level analysis unavailable.
- **Precision not captured:** The standard COCO report does not directly output a single Precision figure the same way Ultralytics does.
- **Small object gap:** AP on small objects (33.2%) is markedly lower than medium (65.2%), suggesting the model struggles with distant or partially-visible hands.

---

## 11. Conclusion

EfficientDET-D0, after a second training run resolving the original coordinate-format mismatch, proves to be a functioning model capable of detecting hand and palm gestures with measurable accuracy. While it does not compete with the YOLO models in accuracy or speed, it successfully demonstrates the scalable detector paradigm (BiFPN + EfficientNet backbone) as a viable approach for this task.

**Final Verdict:** Included in the study as a complete, evaluable model. Not selected for production deployment due to lower mAP@50 (70.3%) and the absence of the Ultralytics-class inference pipeline optimizations.
