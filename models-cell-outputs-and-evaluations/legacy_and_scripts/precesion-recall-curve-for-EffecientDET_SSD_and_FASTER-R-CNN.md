## Precision-Recall Curve for EffecientDET, SSD, and FASTER-R-CNN

```python
import matplotlib.pyplot as plt
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 1. Load the Official Answer Key
ann_file = '/kaggle/input/datasets/randycalunodjr/hand-project/Hand_Project_v2/test/_annotations.coco.json'
coco_gt = COCO(ann_file)

# 2. Define our models and their specific styles
model_files = {
    "Faster R-CNN": {
        "path": "temp_frcnn_results.json",
        "color": "#007bff", # Blue
        "filename": "faster_rcnn_pr_curve.png"
    },
    "SSD300": {
        "path": "/kaggle/input/datasets/randycalunodjr/ssd-test-results/temp_test_results.json",
        "color": "#ff7f0e", # Orange
        "filename": "ssd_pr_curve.png"
    },
    "EfficientDET": {
        "path": "temp_effdet_results.json",
        "color": "#6f42c1", # Purple
        "filename": "efficientdet_pr_curve.png"
    }
}

print("Generating individual PR Curves...")

for name, info in model_files.items():
    try:
        # Grade the model's test sheet
        coco_dt = coco_gt.loadRes(info['path'])
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        
        # Pull the precision data (IoU=0.50, All areas, 100 Detections)
        # This gives us 101 points (0% to 100% recall)
        precisions = coco_eval.eval['precision'][0, :, :, 0, 2]
        avg_precision = np.mean(precisions, axis=1) # Average Hand and Palm
        recall_levels = np.linspace(0, 1, 101)
        
        # --- Create a Fresh, Separate Plot ---
        plt.figure(figsize=(8, 6))
        plt.plot(recall_levels, avg_precision, color=info['color'], linewidth=3, label=f'{name} (mAP@.50)')
        
        # Fill the area under the curve to make it look professional
        plt.fill_between(recall_levels, avg_precision, color=info['color'], alpha=0.1)

        # Labels and Style
        plt.title(f'{name}: Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.xlabel('Recall (How many hands it found)', fontsize=12)
        plt.ylabel('Precision (How often it was right)', fontsize=12)
        plt.xlim(0, 1.0)
        plt.ylim(0, 1.05)
        plt.grid(linestyle='--', alpha=0.5)
        plt.legend(loc='lower left')
        
        # Save each one as its own file
        plt.savefig(f'/kaggle/working/{info["filename"]}', bbox_inches='tight')
        plt.show()
        print(f"✅ Successfully saved: {info['filename']}")
        
    except Exception as e:
        print(f"⚠️ Could not process {name}. Check if the JSON file exists!")

print("\nDone! All three separate graphs are now in your Output folder.")
```

OUTPUT:

loading annotations into memory...
Done (t=0.01s)
creating index...
index created!
Generating individual PR Curves...
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.02s).
Accumulating evaluation results...
DONE (t=0.01s).

FILES:

![SSD PR CURVE](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\ssd_pr_curve.png)

![Faster R-CNN PR CURVE](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\faster_rcnn_pr_curve.png)

![EfficientDET PR CURVE](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\efficientdet_pr_curve.png)
