# Faster R-CNN (ResNet-50 FPN) — Full Model Evaluation Report
## Touchless Chef · Hand Gesture Detection

**Architecture:** `fasterrcnn_resnet50_fpn` (via `torchvision`)  
**Dataset:** Hand_Project v2 — COCO format  
**Training Platform:** Kaggle (Tesla P100 GPU)  
**Submission Date:** April 15, 2026

---

## 1. Architecture & Training Configuration

| Property | Value |
|---|---|
| Model | `fasterrcnn_resnet50_fpn` |
| Paradigm | Two-stage (Region Proposal + ROI Pooling) |
| Backbone | ResNet-50 + FPN (Feature Pyramid Network) |
| Head | FastRCNN Predictor (custom for 3 classes) |
| Image Size | 256 × 256 (resized at input) |
| Num Classes | 3 (0: Background, 1: Hand, 2: Palm) |
| Parameters | ~41.8 M |
| Pretrained Weights | COCO (`fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`) |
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

Faster R-CNN trained for 15 epochs on Kaggle P100, converging consistently from epoch 1.

| Epoch | Loss |
|---|---|
| 1 | 0.3236 |
| 2 | 0.1741 |
| 3 | 0.1412 |
| 4 | 0.1309 |
| 5 | 0.1150 |
| 6 | 0.1021 |
| 7 | 0.0884 |
| 8 | 0.0829 |
| 9 | 0.0772 |
| 10 | 0.0732 |
| 11 | 0.0674 |
| 12 | 0.0635 |
| 13 | 0.0583 |
| 14 | 0.0611 *(slight uptick)* |
| **15** | **0.0566** |

**Final Training Loss: `0.0566`** — strong convergence for a 2-stage detector in 15 epochs.

![Faster R-CNN Training Loss over Epochs](./FASTER-R-CNN_lost-epoch-over-training.png)

---

## 3. COCO Evaluation — Test Set (Official Final Exam)

Evaluated on `Hand_Project_v2/test/` using `pycocotools.COCOeval`.

```
--- FASTER R-CNN OFFICIAL TEST SET REPORT CARD ---
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.613
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.910
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.724
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.564
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.741
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.639
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.656
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.656
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.595
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.779
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
```

| Metric | Value |
|---|---|
| **mAP@50 (Primary)** | **91.0%** |
| **mAP@50–95 (Strict)** | **61.3%** |
| mAP@75 | 72.4% |
| **Recall@100** | **65.6%** |
| AP (small objects) | 56.4% |
| AP (medium objects) | 74.1% |
| AP (large objects) | N/A *(no large instances in test set)* |

---

## 4. Exported Summary Metrics (CSV output)

```
Model: Faster R-CNN (ResNet50)
mAP50:    0.9100
mAP50-95: 0.6130
Recall:   0.6560
```

---

## 5. Per-Class Breakdown

![Faster R-CNN Hand vs Palm Accuracy](./FASTER-RCNN-class_comparison_graph.png)

Per-class AP (mAP@50-95) extracted from `coco_eval.eval['precision']` matrix:

| Class | AP@50-95 |
|---|---|
| Hand | See class comparison graph |
| Palm | See class comparison graph |

---

## 6. Precision-Recall Curve

![Faster R-CNN Precision-Recall Curve](./FASTER-R-CNN_precision_recall__curve.png)

This curve demonstrates the trade-off between precision (finding only relevant objects) and recall (finding all objects) across different confidence thresholds at an IoU of 0.50.

---

## 7. Visual Predictions


![Faster R-CNN Live Test Predictions](./FASTER-R-CNN_visual_predictions.png)

- 🟥 **Red** = `Hand` class (class_id=1)
- 🟦 **Cyan** = `Palm` class (class_id=2)
- Confidence threshold for visualization: **0.30**

---

## 8. Confusion Matrix

![Faster R-CNN Confusion Matrix](./FASTER-R-CNN_confusion_matrix.png)

IoU threshold for match: **0.50** · Confidence threshold: **0.30**

---

## 9. Analysis & Observations

### Strengths
- **Best mAP@50 among new models:** At 91.0%, Faster R-CNN is the strongest performer among SSD and Faster R-CNN in this round.
- **High strict mAP:** 61.3% at mAP@50-95 indicates precise, tight bounding boxes — the region proposal mechanism adds precision to localization.
- **Strong small-object detection:** AP of 56.4% on small objects is notably better than EfficientDET (33.2%), showing the FPN backbone's multi-scale feature extraction is genuinely effective.
- **Fast convergence:** Achieves a solid 0.0566 loss in just 15 epochs.

### Weaknesses
- **Slow inference:** Two-stage models have inherently higher latency than one-stage detectors. Not suitable for real-time CPU-based deployment.
- **Large model size:** The ResNet-50 + FPN backbone adds significant weight to the model.
- **No per-class COCO table:** `pycocotools` does not output per-class Precision/Recall the same way Ultralytics does.

---

## 10. Conclusion

Faster R-CNN ResNet-50 FPN demonstrates strong detection accuracy (91.0% mAP@50) after only 15 training epochs, making it a solid two-stage detector for the hand gesture recognition task. Its accuracy places it between the YOLO family and EfficientDET, but its inference latency makes it impractical for the CPU-bound real-time requirements of Touchless Chef.

**Final Verdict:** Included in the study as the representative two-stage detector architecture. Not selected for production due to inference speed constraints.
