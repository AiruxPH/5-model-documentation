## Precision scores for EfficientDET, SSD300-VGG16, and Faster R-CNN

```python
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np

# 1. Load the Official Answer Key (Ground Truth)
ann_file = '/kaggle/input/datasets/randycalunodjr/hand-project/Hand_Project_v2/test/_annotations.coco.json'
print("Loading the Teacher's Answer Key...\n")
coco_gt = COCO(ann_file)

# 2. Your exact JSON paths
model_results = {
    "Faster R-CNN": "temp_frcnn_results.json",
    "SSD": "/kaggle/input/datasets/randycalunodjr/ssd-test-results/temp_test_results.json",
    "EfficientDET": "temp_effdet_results.json"  # Uncomment later when ready!
}

for model_name, json_path in model_results.items():
    print(f"==========================================")
    print(f"📊 Calculating Precision for: {model_name}")
    print(f"==========================================")
    try:
        # Load the student's test sheet
        coco_dt = coco_gt.loadRes(json_path)
        
        # Grade the exam silently in the background
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        
        # --- YOUR FRIEND's HACKER MATH ---
        raw_precisions = coco_eval.eval['precision']
        p_data = raw_precisions[0, :, :, 0, 2]
        valid_p = p_data[p_data > -1]
        
        if len(valid_p) > 0:
            global_precision = np.mean(valid_p)
            print(f"✅ Global Precision (IoU=0.50): {global_precision * 100:.2f}%\n")
        else:
            print("❌ Could not calculate precision.\n")
            
    except Exception as e:
        print(f"⚠️ Uh oh! Couldn't read {json_path}.")
        print(f"Error details: {e}\n")
```

OUTPUT:

Loading the Teacher's Answer Key...

loading annotations into memory...
Done (t=0.02s)
creating index...
index created!
==========================================
📊 Calculating Precision for: Faster R-CNN
==========================================
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.02s).
Accumulating evaluation results...
DONE (t=0.01s).
✅ Global Precision (IoU=0.50): 91.00%

==========================================
📊 Calculating Precision for: SSD
==========================================
Loading and preparing results...
DONE (t=0.01s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.02s).
Accumulating evaluation results...
DONE (t=0.01s).
✅ Global Precision (IoU=0.50): 81.88%

==========================================
📊 Calculating Precision for: EfficientDET
==========================================
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.02s).
Accumulating evaluation results...
DONE (t=0.01s).
✅ Global Precision (IoU=0.50): 59.59%