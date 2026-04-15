# FASTER-R-CNN-CELL-CODE-AND-OUTPUTS

## CELL 1

```python
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssd import SSDHead
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import json, os

# --- CHOOSE YOUR FIGHTER ---
# MODEL_CHOICE = "SSD" 
MODEL_CHOICE = "FASTER_RCNN"
# ---------------------------

# Pointing to Kaggle's input directory instead of Google Drive!
DATASET_DIR = "/kaggle/input/datasets/randycalunodjr/hand-project/Hand_Project_v2"

class TorchvisionHandDataset(Dataset):
    def __init__(self, img_dir, ann_file, img_size=256):
        with open(ann_file) as f:
            self.coco = json.load(f)

        self.img_dir  = img_dir
        self.images   = self.coco['images']

        # PyTorch REQUIRES Class 0 to be "Background". Hand=1, Palm=2.
        used_ids = sorted(set(a['category_id'] for a in self.coco['annotations']))
        self.cat_remap = {old: new for new, old in enumerate(used_ids, start=1)}

        self.img_id_to_anns = {}
        for a in self.coco['annotations']:
            self.img_id_to_anns.setdefault(a['image_id'], []).append(a)

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img = Image.open(os.path.join(self.img_dir, info['file_name'])).convert('RGB')
        
        anns = self.img_id_to_anns.get(info['id'], [])
        boxes, labels = [], []
        
        for a in anns:
            x, y, bw, bh = a['bbox']
            # Standard [x_min, y_min, x_max, y_max] format
            boxes.append([float(x), float(y), float(x + bw), float(y + bh)])
            labels.append(self.cat_remap[a['category_id']])

        img_t = self.transform(img)
        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        labels = torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)

        return img_t, {'boxes': boxes, 'labels': labels}

def collate_fn(batch):
    return tuple(zip(*batch))

# 1. Hardware Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_classes = 3 # 0: Background, 1: Hand, 2: Palm
print(f"Loading up {MODEL_CHOICE} on {device}...")

# 2. Build the model
if MODEL_CHOICE == "FASTER_RCNN":
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
elif MODEL_CHOICE == "SSD":
    model = torchvision.models.detection.ssd300_vgg16(weights="DEFAULT")
    in_channels = torchvision.models.detection._utils.retrieve_out_channels(model.backbone, (300, 300))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    model.head = SSDHead(in_channels, num_anchors, num_classes)

model = model.to(device)

# 3. Load the Data
train_ds = TorchvisionHandDataset(f"{DATASET_DIR}/train", f"{DATASET_DIR}/train/_annotations.coco.json")
train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_fn)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# 4. Train it!
print("Starting the engine...")
for epoch in range(15): 
    model.train()
    total_loss = 0
    
    for imgs, targets in train_loader:
        imgs = list(img.to(device) for img in imgs)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        optimizer.zero_grad()
        loss_dict = model(imgs, targets)
        loss = sum(loss for loss in loss_dict.values())
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/15 — Loss: {avg_loss:.4f}")

# 5. Save locally in Kaggle
save_path = f'/kaggle/working/{MODEL_CHOICE.lower()}_best.pth'
torch.save(model.state_dict(), save_path)
print(f"Training Done! Model saved securely to: {save_path}")
```

OUTPUT:

Loading up FASTER_RCNN on cuda...
Downloading: "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth" to /root/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
100%|██████████| 160M/160M [00:00<00:00, 199MB/s]
Starting the engine...
Epoch 1/15 — Loss: 0.3236
Epoch 2/15 — Loss: 0.1741
Epoch 3/15 — Loss: 0.1412
Epoch 4/15 — Loss: 0.1309
Epoch 5/15 — Loss: 0.1150
Epoch 6/15 — Loss: 0.1021
Epoch 7/15 — Loss: 0.0884
Epoch 8/15 — Loss: 0.0829
Epoch 9/15 — Loss: 0.0772
Epoch 10/15 — Loss: 0.0732
Epoch 11/15 — Loss: 0.0674
Epoch 12/15 — Loss: 0.0635
Epoch 13/15 — Loss: 0.0583
Epoch 14/15 — Loss: 0.0611
Epoch 15/15 — Loss: 0.0566
Training Done! Model saved securely to: /kaggle/working/faster_rcnn_best.pth

## CELL 2 - GRADER

```python
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torchvision.transforms as T
from PIL import Image
import json
import csv

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Your Dataset and Answer Key
DATASET_DIR = "/kaggle/input/datasets/randycalunodjr/hand-project/Hand_Project_v2"
TEST_ANN    = f"{DATASET_DIR}/test/_annotations.coco.json"
TEST_IMG    = f"{DATASET_DIR}/test"

print("Prepping the COCO Grader for the Heavyweight Champ...")
coco_gt = COCO(TEST_ANN)

# 2. Build the Faster R-CNN Model
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3) # 3 Classes: BG, Hand, Palm

# 3. Load your exact linked weights!
model.load_state_dict(torch.load('/kaggle/input/notebooks/randycalunodjr/faster-r-cnn/faster_rcnn_best.pth'))
model = model.to(device)
model.eval()

# Same resizing used in training
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

results = []
print("Taking the test exam. Please wait a minute...")

with torch.no_grad():
    for img_id in coco_gt.getImgIds():
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = f"{TEST_IMG}/{img_info['file_name']}"
        
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        preds = model(img_tensor)[0]
        boxes = preds['boxes'].cpu().numpy()
        scores = preds['scores'].cpu().numpy()
        labels = preds['labels'].cpu().numpy()
        
        for i in range(len(scores)):
            if scores[i] > 0.05:
                x_min, y_min, x_max, y_max = boxes[i]
                
                # Scale the coordinates back to normal
                x_min = (x_min / 256.0) * orig_w
                x_max = (x_max / 256.0) * orig_w
                y_min = (y_min / 256.0) * orig_h
                y_max = (y_max / 256.0) * orig_h
                
                width = x_max - x_min
                height = y_max - y_min
                
                results.append({
                    "image_id": img_id,
                    "category_id": int(labels[i]), 
                    "bbox": [float(x_min), float(y_min), float(width), float(height)],
                    "score": float(scores[i])
                })

# 4. Grade it!
if len(results) > 0:
    with open('/kaggle/working/temp_frcnn_results.json', 'w') as f:
        json.dump(results, f)
        
    coco_dt = coco_gt.loadRes('/kaggle/working/temp_frcnn_results.json')
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    print("\n--- FASTER R-CNN OFFICIAL TEST SET REPORT CARD ---")
    coco_eval.summarize()
    
    # Export Data for your Docs
    metrics = {
        "Model": "Faster R-CNN (ResNet50)",
        "mAP50": round(coco_eval.stats[1], 4),     
        "mAP50-95": round(coco_eval.stats[0], 4),  
        "Recall": round(coco_eval.stats[8], 4)     
    }
    
    csv_file = '/kaggle/working/faster_rcnn_test_data.csv'
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
    print(f"\nBoom! Data saved to {csv_file} in the Kaggle Output folder!")
else:
    print("Uh oh, the model didn't make any confident predictions!")
```

OUTPUT:

Prepping the COCO Grader for the Heavyweight Champ...
loading annotations into memory...
Done (t=0.02s)
creating index...
index created!
Downloading: "https://download.pytorch.org/models/resnet50-0676ba61.pth" to /root/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth
100%|██████████| 97.8M/97.8M [00:00<00:00, 206MB/s] 
Taking the test exam. Please wait a minute...
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.03s).
Accumulating evaluation results...
DONE (t=0.02s).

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

Boom! Data saved to /kaggle/working/faster_rcnn_test_data.csv in the Kaggle Output folder!

### FILES OF CELL 2:

1. D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\faster_rcnn_test_data.csv
2. D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\temp_faster_r-cnn_results.json

## CELL 3

```python
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random

sample_ids = random.sample(coco_gt.getImgIds(), 3)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Faster R-CNN Live Test Predictions', fontsize=16)

with torch.no_grad():
    for i, img_id in enumerate(sample_ids):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = f"{TEST_IMG}/{img_info['file_name']}"
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        
        img_tensor = transform(img).unsqueeze(0).to(device)
        preds = model(img_tensor)[0]
        
        ax = axes[i]
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(f"Image: {img_info['file_name']}", fontsize=10)
        
        boxes = preds['boxes'].cpu().numpy()
        scores = preds['scores'].cpu().numpy()
        labels = preds['labels'].cpu().numpy()
        
        for j in range(len(scores)):
            if scores[j] > 0.30: # Only show boxes with > 30% confidence
                x_min, y_min, x_max, y_max = boxes[j]
                
                x_min = (x_min / 256.0) * orig_w
                y_min = (y_min / 256.0) * orig_h
                width = ((x_max - x_min) / 256.0) * orig_w
                height = ((y_max - y_min) / 256.0) * orig_h
                
                # Class 1 = Hand, Class 2 = Palm
                cls_id = int(labels[j])
                color = 'red' if cls_id == 1 else 'cyan'
                label_text = 'Hand' if cls_id == 1 else 'Palm'
                
                rect = patches.Rectangle((x_min, y_min), width, height, 
                                         linewidth=2, edgecolor=color, facecolor='none')
                ax.add_patch(rect)
                ax.text(x_min, y_min - 5, f'{label_text}: {scores[j]:.2f}', 
                        color='white', fontsize=10, weight='bold', 
                        bbox=dict(facecolor=color, alpha=0.5, pad=1, edgecolor='none'))

plt.tight_layout()
plt.savefig('/kaggle/working/faster_rcnn_visual_predictions.png', bbox_inches='tight')
plt.show()
```

OUTPUT:

![FASTER_CNN_VISUAL_PREDICTIONS](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\faster_rcnn_visual_predictions.png)

## CELL 4

```python
import matplotlib.pyplot as plt

# 1. Just copy and paste the printed text from your training cell right here!
# It doesn't matter if it has the "saved best model" text, the code will clean it.
logs = """
Epoch 1/15 — Loss: 0.3236
Epoch 2/15 — Loss: 0.1741
Epoch 3/15 — Loss: 0.1412
Epoch 4/15 — Loss: 0.1309
Epoch 5/15 — Loss: 0.1150
Epoch 6/15 — Loss: 0.1021
Epoch 7/15 — Loss: 0.0884
Epoch 8/15 — Loss: 0.0829
Epoch 9/15 — Loss: 0.0772
Epoch 10/15 — Loss: 0.0732
Epoch 11/15 — Loss: 0.0674
Epoch 12/15 — Loss: 0.0635
Epoch 13/15 — Loss: 0.0583
Epoch 14/15 — Loss: 0.0611
Epoch 15/15 — Loss: 0.0566
"""

epochs = []
losses = []

# 2. A quick back-end parser to extract the numbers
for line in logs.strip().split('\n'):
    if "Epoch" in line and "Loss" in line:
        # Extract the epoch number
        epoch_str = line.split('/')[0].replace("Epoch", "").strip()
        # Extract the loss number
        loss_str = line.split('Loss:')[1].split()[0].strip()
        
        epochs.append(int(epoch_str))
        losses.append(float(loss_str))

# 3. Draw the graph!
plt.figure(figsize=(10, 5))
plt.plot(epochs, losses, marker='o', linestyle='-', color='b', linewidth=2)
plt.title('EfficientDET Training Loss over Epochs', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (Error Rate)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(epochs) 

# Save it as an image for your documentation
plt.savefig('/kaggle/working/faster_rcnn_lost-epoch-over-training.png', bbox_inches='tight')
plt.show()
```

OUTPUT:

![FASTER_CNN_LOSS_EPOCH_OVER_TRAINING](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\faster_rcnn_lost-epoch-over-training.png)

## CELL 5 - class comparison

```python
import numpy as np
import matplotlib.pyplot as plt

# Pull the raw scores matrix and the category IDs from active memory
precisions = coco_eval.eval['precision']
cat_ids = coco_eval.params.catIds

class_names = []
class_scores = []

# We literally just tell it exactly what the classes are, bypassing the COCO JSON
known_classes = {1: 'Hand', 2: 'Palm'}

for idx, cat_id in enumerate(cat_ids):
    # Only grab the classes if they are 1 or 2 (Ignore 0!)
    if cat_id in known_classes:
        class_names.append(known_classes[cat_id])
        
        # Dig out the strict accuracy score for this specific class
        class_precision = precisions[:, :, idx, 0, 2]
        valid_precisions = class_precision[class_precision > -1]
        ap_score = np.mean(valid_precisions) if len(valid_precisions) > 0 else 0.0
        class_scores.append(ap_score)

# --- DRAW THE GRAPH ---
plt.figure(figsize=(8, 6))
colors = ['#FF4C4C', '#00D4FF'] 

bars = plt.bar(class_names, class_scores, color=colors[:len(class_names)], edgecolor='black', linewidth=1.5, width=0.5)

plt.title('Faster R-CNN: Hand vs. Palm Accuracy Breakdown', fontsize=16, fontweight='bold')
plt.ylabel('Accuracy Score (mAP 50-95)', fontsize=12)
plt.ylim(0, max(class_scores) + 0.1) 

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.3f}', 
             ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.7)
graph_path = '/kaggle/working/class_comparison_graph.png'
plt.savefig(graph_path, bbox_inches='tight')
plt.show()

print(f"Boom! Graph cleanly saved to {graph_path}")
```

OUTPUT:

![FASTER_CNN_CLASS_COMPARISON](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\FASTER-RCNN-class_comparison_graph.png)

## CELL 6 - CONFUSION MATRIX

```python
import torch
import json
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from torchvision.ops import box_iou

# 1. Load the Ground Truth and Predictions we just saved
with open('/kaggle/input/datasets/randycalunodjr/hand-project/Hand_Project_v2/test/_annotations.coco.json') as f:
    gt_data = json.load(f)
    
with open('/kaggle/working/temp_frcnn_results.json') as f:
    pred_data = json.load(f)

# Classes: 0: Background, 1: Hand, 2: Palm
num_classes = 3
conf_matrix = np.zeros((num_classes, num_classes), dtype=int)

# Group data by image ID for easy matching
gt_by_img = {}
for ann in gt_data['annotations']:
    img_id = ann['image_id']
    if img_id not in gt_by_img:
        gt_by_img[img_id] = {'boxes': [], 'labels': []}
    # Convert [x, y, width, height] to standard [x1, y1, x2, y2]
    x, y, w, h = ann['bbox']
    gt_by_img[img_id]['boxes'].append([x, y, x + w, y + h])
    gt_by_img[img_id]['labels'].append(ann['category_id'])

pred_by_img = {}
for ann in pred_data:
    if ann['score'] < 0.30: continue # Only count confident guesses (>30%)
    img_id = ann['image_id']
    if img_id not in pred_by_img:
        pred_by_img[img_id] = {'boxes': [], 'labels': []}
    x, y, w, h = ann['bbox']
    pred_by_img[img_id]['boxes'].append([x, y, x + w, y + h])
    pred_by_img[img_id]['labels'].append(ann['category_id'])

print("Calculating overlaps (IoU)...")

# 2. Match them up!
for img_id in gt_by_img.keys():
    gt_boxes = torch.tensor(gt_by_img[img_id]['boxes'])
    gt_labels = torch.tensor(gt_by_img[img_id]['labels'])
    
    if img_id in pred_by_img:
        pred_boxes = torch.tensor(pred_by_img[img_id]['boxes'])
        pred_labels = torch.tensor(pred_by_img[img_id]['labels'])
    else:
        pred_boxes = torch.tensor([])
        pred_labels = torch.tensor([])
        
    if len(pred_boxes) == 0:
        # Missed everything (False Negatives)
        for label in gt_labels:
            conf_matrix[label, 0] += 1
        continue
        
    if len(gt_boxes) == 0:
        # Hallucinated everything (False Positives)
        for label in pred_labels:
            conf_matrix[0, label] += 1
        continue

    # Calculate Intersection over Union (IoU) mathematically
    ious = box_iou(gt_boxes, pred_boxes)
    
    # For each ground truth, find the best prediction
    for i, gt_label in enumerate(gt_labels):
        if ious.numel() == 0: continue
        
        best_pred_idx = torch.argmax(ious[i]).item()
        best_iou = ious[i][best_pred_idx].item()
        
        if best_iou > 0.5: # 50% overlap is a solid match!
            pred_label = pred_labels[best_pred_idx].item()
            conf_matrix[gt_label, pred_label] += 1
            ious[:, best_pred_idx] = -1 # Cross it off so we don't use it twice
        else:
            # Missed Opportunity (False Negative)
            conf_matrix[gt_label, 0] += 1
            
    # Any predictions left over with no GT match are Hallucinations (False Positives)
    for j, pred_label in enumerate(pred_labels):
        if ious.numel() > 0 and torch.max(ious[:, j]) != -1: 
            conf_matrix[0, pred_label] += 1

# 3. Draw the Heatmap
plt.figure(figsize=(8, 6))
class_names = ['Background', 'Hand', 'Palm']

# Use Seaborn to make it look incredibly professional for the docs
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names, 
            annot_kws={"size": 14, "weight": "bold"},
            linewidths=1, linecolor='black')

plt.title('Faster R-CNN: Confusion Matrix', fontsize=16, fontweight='bold')
plt.xlabel('What the Model GUESSED (Predicted)', fontsize=12, fontweight='bold')
plt.ylabel('What was ACTUALLY there (True)', fontsize=12, fontweight='bold')

# Save it!
save_path = '/kaggle/working/faster_rcnn_confusion_matrix.png'
plt.savefig(save_path, bbox_inches='tight')
plt.show()

print(f"Boom! Matrix successfully generated and saved to {save_path}")
```

OUTPUT:

![FASTER_CNN_CONFUSION_MATRIX](D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\faster_rcnn_confusion_matrix.png)


