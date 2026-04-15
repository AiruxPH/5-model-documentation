#EffecientDET cell codes and outputs

## CELL 1

```python
!pip install effdet timm pycocotools
```

## CELL 2

```python
from google.colab import drive
drive.mount('/content/drive')

import json, os

DATASET_DIR = "/content/drive/MyDrive/Itel03/Hand_Project_v2"
TRAIN_IMG   = f"{DATASET_DIR}/train"
VALID_IMG   = f"{DATASET_DIR}/valid"
TRAIN_ANN   = f"{DATASET_DIR}/train/_annotations.coco.json"
VALID_ANN   = f"{DATASET_DIR}/valid/_annotations.coco.json"

# Verify
for path in [TRAIN_ANN, VALID_ANN]:
    print(path, "→", os.path.exists(path))

with open(TRAIN_ANN) as f:
    ann = json.load(f)
print("Categories:", [(c['id'], c['name']) for c in ann['categories']])
```

OUTPUT:

Mounted at /content/drive
/content/drive/MyDrive/Itel03/Hand_Project_v2/train/_annotations.coco.json → True
/content/drive/MyDrive/Itel03/Hand_Project_v2/valid/_annotations.coco.json → True
Categories: [(0, 'hand-or-palm'), (1, 'hand'), (2, 'palm')]

## CELL 3

```python
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import json, os

class CocoHandDataset(Dataset):
    def __init__(self, img_dir, ann_file, img_size=256):
        with open(ann_file) as f:
            self.coco = json.load(f)

        self.img_dir  = img_dir
        self.img_size = img_size
        self.images   = self.coco['images']

        # Remap only categories that have annotations
        used_ids = sorted(set(
            a['category_id'] for a in self.coco['annotations']
        ))
        # effdet expects 1-indexed classes
        self.cat_remap = {old: new for new, old in enumerate(used_ids, start=1)}
        print("Class remap:", self.cat_remap)

        self.img_id_to_anns = {}
        for a in self.coco['annotations']:
            self.img_id_to_anns.setdefault(a['image_id'], []).append(a)

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info    = self.images[idx]
        img     = Image.open(os.path.join(self.img_dir, info['file_name'])).convert('RGB')

        anns    = self.img_id_to_anns.get(info['id'], [])

        boxes, labels = [], []
        for a in anns:
            x, y, bw, bh = a['bbox']

            # ✅ effdet expects [y1, x1, y2, x2] but in ABSOLUTE pixels!
            # We removed the division so the boxes stay full size.
            boxes.append([
                float(y),
                float(x),
                float(y + bh),
                float(x + bw)
            ])
            labels.append(self.cat_remap[a['category_id']])

        img_t  = self.transform(img)
        boxes  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4))
        labels = torch.tensor(labels, dtype=torch.float32) if labels else torch.zeros((0,))

        return img_t, {'bbox': boxes, 'cls': labels}
```

## CELL 4

```python
def collate_fn(batch):
    imgs, targets = zip(*batch)
    imgs = torch.stack(imgs)
    return imgs, list(targets)
```

## CELL 5

```python
from effdet import create_model
from effdet.anchors import Anchors, AnchorLabeler
from torch.utils.data import DataLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using:", device)

NUM_CLASSES = 2

train_ds = CocoHandDataset(TRAIN_IMG, TRAIN_ANN)
valid_ds = CocoHandDataset(VALID_IMG, VALID_ANN)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True,  collate_fn=collate_fn)
valid_loader = DataLoader(valid_ds, batch_size=8, shuffle=False, collate_fn=collate_fn)

model = create_model(
    'tf_efficientdet_d0',
    pretrained=True,
    num_classes=NUM_CLASSES,
    image_size=(256, 256),
    bench_task='train'
)
model = model.to(device)

anchors = Anchors.from_config(model.config)
anchor_labeler = AnchorLabeler(anchors, NUM_CLASSES, match_threshold=0.5)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

# Early stopping config
PATIENCE    = 10   # stop if no improvement for 10 epochs
best_loss   = float('inf')
no_improve  = 0

def prepare_batch_targets(targets, anchor_labeler, device):
    all_cls, all_box, all_pos = [], [], []
    for t in targets:
        cls_t, box_t, num_pos = anchor_labeler.batch_label_anchors(
            t['bbox'].unsqueeze(0),
            t['cls'].unsqueeze(0)
        )
        all_cls.append(cls_t)
        all_box.append(box_t)
        all_pos.append(num_pos)

    num_levels = len(all_cls[0])
    tgts = {'label_num_positives': torch.cat(all_pos).to(device)}
    for l in range(num_levels):
        tgts[f'label_cls_{l}']  = torch.cat([c[l] for c in all_cls]).to(device)
        tgts[f'label_bbox_{l}'] = torch.cat([b[l] for b in all_box]).to(device)
    return tgts

for epoch in range(50):
    model.train()
    total_loss = 0

    for imgs, targets in train_loader:
        imgs = imgs.to(device)
        try:
            tgts   = prepare_batch_targets(targets, anchor_labeler, device)
            optimizer.zero_grad()
            output = model(imgs, tgts)
            loss   = output['loss']

            if torch.isnan(loss):
                print(f"NaN at epoch {epoch+1}, skipping batch")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        except Exception as e:
            print(f"Batch error: {e}")
            continue

    scheduler.step()
    avg_loss = total_loss / len(train_loader)

    # Early stopping check
    if avg_loss < best_loss:
        best_loss  = avg_loss
        no_improve = 0
        torch.save(model.state_dict(), '/content/efficientdet_best.pth')
        print(f"Epoch {epoch+1}/50 — Loss: {avg_loss:.4f} ✓ saved best model")
    else:
        no_improve += 1
        print(f"Epoch {epoch+1}/50 — Loss: {avg_loss:.4f} | No improve: {no_improve}/{PATIENCE}")

    if no_improve >= PATIENCE:
        print(f"\nEarly stopping at epoch {epoch+1} — no improvement for {PATIENCE} epochs")
        break

print(f"Training done! Best loss: {best_loss:.4f}")
```

OUTPUT:

Using: cuda
Class remap: {1: 1, 2: 2}
Class remap: {1: 1, 2: 2}
Epoch 1/50 — Loss: 1.1182 ✓ saved best model
Epoch 2/50 — Loss: 0.6289 ✓ saved best model
Epoch 3/50 — Loss: 0.4415 ✓ saved best model
Epoch 4/50 — Loss: 0.3530 ✓ saved best model
Epoch 5/50 — Loss: 0.3109 ✓ saved best model
Epoch 6/50 — Loss: 0.2736 ✓ saved best model
Epoch 7/50 — Loss: 0.2563 ✓ saved best model
Epoch 8/50 — Loss: 0.2365 ✓ saved best model
Epoch 9/50 — Loss: 0.2187 ✓ saved best model
Epoch 10/50 — Loss: 0.2041 ✓ saved best model
Epoch 11/50 — Loss: 0.1969 ✓ saved best model
Epoch 12/50 — Loss: 0.1823 ✓ saved best model
Epoch 13/50 — Loss: 0.1753 ✓ saved best model
Epoch 14/50 — Loss: 0.1715 ✓ saved best model
Epoch 15/50 — Loss: 0.1597 ✓ saved best model
Epoch 16/50 — Loss: 0.1523 ✓ saved best model
Epoch 17/50 — Loss: 0.1450 ✓ saved best model
Epoch 18/50 — Loss: 0.1364 ✓ saved best model
Epoch 19/50 — Loss: 0.1310 ✓ saved best model
Epoch 20/50 — Loss: 0.1275 ✓ saved best model
Epoch 21/50 — Loss: 0.1235 ✓ saved best model
Epoch 22/50 — Loss: 0.1179 ✓ saved best model
Epoch 23/50 — Loss: 0.1139 ✓ saved best model
Epoch 24/50 — Loss: 0.1089 ✓ saved best model
Epoch 25/50 — Loss: 0.1053 ✓ saved best model
Epoch 26/50 — Loss: 0.1016 ✓ saved best model
Epoch 27/50 — Loss: 0.0994 ✓ saved best model
Epoch 28/50 — Loss: 0.0945 ✓ saved best model
Epoch 29/50 — Loss: 0.0930 ✓ saved best model
Epoch 30/50 — Loss: 0.0906 ✓ saved best model
Epoch 31/50 — Loss: 0.0878 ✓ saved best model
Epoch 32/50 — Loss: 0.0871 ✓ saved best model
Epoch 33/50 — Loss: 0.0838 ✓ saved best model
Epoch 34/50 — Loss: 0.0823 ✓ saved best model
Epoch 35/50 — Loss: 0.0806 ✓ saved best model
Epoch 36/50 — Loss: 0.0796 ✓ saved best model
Epoch 37/50 — Loss: 0.0782 ✓ saved best model
Epoch 38/50 — Loss: 0.0762 ✓ saved best model
Epoch 39/50 — Loss: 0.0764 | No improve: 1/10
Epoch 40/50 — Loss: 0.0768 | No improve: 2/10
Epoch 41/50 — Loss: 0.0737 ✓ saved best model
Epoch 42/50 — Loss: 0.0759 | No improve: 1/10
Epoch 43/50 — Loss: 0.0745 | No improve: 2/10
Epoch 44/50 — Loss: 0.0721 ✓ saved best model
Epoch 45/50 — Loss: 0.0714 ✓ saved best model
Epoch 46/50 — Loss: 0.0733 | No improve: 1/10
Epoch 47/50 — Loss: 0.0730 | No improve: 2/10
Epoch 48/50 — Loss: 0.0711 ✓ saved best model
Epoch 49/50 — Loss: 0.0731 | No improve: 1/10
Epoch 50/50 — Loss: 0.0717 | No improve: 2/10
Training done! Best loss: 0.0711

## CELL 6 - COCOGRADER - validation folder

```python
import torch
import json
from PIL import Image
import torchvision.transforms as T
from effdet import create_model
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 1. Point it to your Google Drive dataset
DATASET_DIR = "/content/drive/MyDrive/Itel03/Hand_Project_v2"
VALID_ANN   = f"{DATASET_DIR}/valid/_annotations.coco.json"
VALID_IMG   = f"{DATASET_DIR}/valid"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Prepping the COCO Grader...")

# Load the answer key
coco_gt = COCO(VALID_ANN)

# 2. Spin up the model in "Test Mode"
eval_model = create_model(
    'tf_efficientdet_d0',
    pretrained=False,
    num_classes=2,
    image_size=(256, 256),
    bench_task='predict' # Telling it we are testing, not training!
)

# Load your rescued weights!
eval_model.load_state_dict(torch.load('/content/efficientdet_best.pth'))
eval_model = eval_model.to(device)
eval_model.eval() # Lock the model so it doesn't learn anymore

# The exact same image resizing you used during training
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

results = []
print("Taking the final exam. This might take a minute...")

# 3. Test on every single image in the validation folder
with torch.no_grad():
    for img_id in coco_gt.getImgIds():
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = f"{VALID_IMG}/{img_info['file_name']}"

        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Get the model's guesses
        preds = eval_model(img_tensor)[0].cpu().numpy()

        for box in preds:
            x_min, y_min, x_max, y_max, score, cls_id = box

            # The model predicts on a tiny 256x256 square.
            # We have to scale those coordinates back up to fit the real image size.
            x_min = (x_min / 256.0) * orig_w
            x_max = (x_max / 256.0) * orig_w
            y_min = (y_min / 256.0) * orig_h
            y_max = (y_max / 256.0) * orig_h

            width = x_max - x_min
            height = y_max - y_min

            # Only record guesses it is at least 5% confident about
            if score > 0.05:
                results.append({
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [float(x_min), float(y_min), float(width), float(height)],
                    "score": float(score)
                })

# 4. Hand the test into the grader
if len(results) > 0:
    # Save guesses to a temp file
    with open('/content/temp_results.json', 'w') as f:
        json.dump(results, f)

    # Compare guesses (dt) to the answer key (gt)
    coco_dt = coco_gt.loadRes('/content/temp_results.json')
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    print("\n--- EFFICIENTDET REPORT CARD ---")
    coco_eval.summarize()
else:
    print("Uh oh, the model didn't make any confident predictions!")
```

OUTPUT:

Prepping the COCO Grader...
loading annotations into memory...
Done (t=0.00s)
creating index...
index created!
WARNING:timm.models._builder:Unexpected keys (bn2.num_batches_tracked, bn2.bias, bn2.running_mean, bn2.running_var, bn2.weight, classifier.bias, classifier.weight, conv_head.weight) found while loading pretrained weights. This may be expected if model is being adapted.
Taking the final exam. This might take a minute...
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.04s).
Accumulating evaluation results...
DONE (t=0.02s).

--- EFFICIENTDET REPORT CARD ---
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


## CELL 7 - COCOGRADER - test folder

```python
import torch
import json
from PIL import Image
import torchvision.transforms as T
from effdet import create_model
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 1. Point it to the TEST folder this time
DATASET_DIR = "/content/drive/MyDrive/Itel03/Hand_Project_v2"
TEST_ANN    = f"{DATASET_DIR}/test/_annotations.coco.json"
TEST_IMG    = f"{DATASET_DIR}/test"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Prepping the COCO Grader for the TRUE Final Exam...")

# Load the test answer key
coco_gt = COCO(TEST_ANN)

# 2. Spin up the model in "Test Mode"
eval_model = create_model(
    'tf_efficientdet_d0',
    pretrained=False,
    num_classes=2,
    image_size=(256, 256),
    bench_task='predict'
)

# Load your rescued weights!
eval_model.load_state_dict(torch.load('/content/efficientdet_best.pth'))
eval_model = eval_model.to(device)
eval_model.eval()

# The exact same image resizing
transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

results = []
print("Taking the test exam. Please wait a minute...")

# 3. Test on every single image in the TEST folder
with torch.no_grad():
    for img_id in coco_gt.getImgIds():
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = f"{TEST_IMG}/{img_info['file_name']}"

        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Get the model's guesses
        preds = eval_model(img_tensor)[0].cpu().numpy()

        for box in preds:
            x_min, y_min, x_max, y_max, score, cls_id = box

            # Scale coordinates back up
            x_min = (x_min / 256.0) * orig_w
            x_max = (x_max / 256.0) * orig_w
            y_min = (y_min / 256.0) * orig_h
            y_max = (y_max / 256.0) * orig_h

            width = x_max - x_min
            height = y_max - y_min

            if score > 0.05:
                results.append({
                    "image_id": img_id,
                    "category_id": int(cls_id),
                    "bbox": [float(x_min), float(y_min), float(width), float(height)],
                    "score": float(score)
                })

# 4. Hand the test into the grader
if len(results) > 0:
    with open('/content/temp_test_results.json', 'w') as f:
        json.dump(results, f)

    coco_dt = coco_gt.loadRes('/content/temp_test_results.json')
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    print("\n--- OFFICIAL TEST SET REPORT CARD ---")
    coco_eval.summarize()
else:
    print("Uh oh, the model didn't make any confident predictions!")
```

OUTPUT:

Prepping the COCO Grader for the TRUE Final Exam...
loading annotations into memory...
Done (t=0.44s)
creating index...
index created!
WARNING:timm.models._builder:Unexpected keys (bn2.num_batches_tracked, bn2.bias, bn2.running_mean, bn2.running_var, bn2.weight, classifier.bias, classifier.weight, conv_head.weight) found while loading pretrained weights. This may be expected if model is being adapted.
Taking the test exam. Please wait a minute...
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.02s).
Accumulating evaluation results...
DONE (t=0.01s).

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

## CELL 8 - graph for loss over epoch

```python
import matplotlib.pyplot as plt

# 1. Just copy and paste the printed text from your training cell right here!
# It doesn't matter if it has the "saved best model" text, the code will clean it.
logs = """
Epoch 1/50 — Loss: 1.1182 ✓ saved best model
Epoch 2/50 — Loss: 0.6289 ✓ saved best model
Epoch 3/50 — Loss: 0.4415 ✓ saved best model
Epoch 4/50 — Loss: 0.3530 ✓ saved best model
Epoch 5/50 — Loss: 0.3109 ✓ saved best model
Epoch 6/50 — Loss: 0.2736 ✓ saved best model
Epoch 7/50 — Loss: 0.2563 ✓ saved best model
Epoch 8/50 — Loss: 0.2365 ✓ saved best model
Epoch 9/50 — Loss: 0.2187 ✓ saved best model
Epoch 10/50 — Loss: 0.2041 ✓ saved best model
Epoch 11/50 — Loss: 0.1969 ✓ saved best model
Epoch 12/50 — Loss: 0.1823 ✓ saved best model
Epoch 13/50 — Loss: 0.1753 ✓ saved best model
Epoch 14/50 — Loss: 0.1715 ✓ saved best model
Epoch 15/50 — Loss: 0.1597 ✓ saved best model
Epoch 16/50 — Loss: 0.1523 ✓ saved best model
Epoch 17/50 — Loss: 0.1450 ✓ saved best model
Epoch 18/50 — Loss: 0.1364 ✓ saved best model
Epoch 19/50 — Loss: 0.1310 ✓ saved best model
Epoch 20/50 — Loss: 0.1275 ✓ saved best model
Epoch 21/50 — Loss: 0.1235 ✓ saved best model
Epoch 22/50 — Loss: 0.1179 ✓ saved best model
Epoch 23/50 — Loss: 0.1139 ✓ saved best model
Epoch 24/50 — Loss: 0.1089 ✓ saved best model
Epoch 25/50 — Loss: 0.1053 ✓ saved best model
Epoch 26/50 — Loss: 0.1016 ✓ saved best model
Epoch 27/50 — Loss: 0.0994 ✓ saved best model
Epoch 28/50 — Loss: 0.0945 ✓ saved best model
Epoch 29/50 — Loss: 0.0930 ✓ saved best model
Epoch 30/50 — Loss: 0.0906 ✓ saved best model
Epoch 31/50 — Loss: 0.0878 ✓ saved best model
Epoch 32/50 — Loss: 0.0871 ✓ saved best model
Epoch 33/50 — Loss: 0.0838 ✓ saved best model
Epoch 34/50 — Loss: 0.0823 ✓ saved best model
Epoch 35/50 — Loss: 0.0806 ✓ saved best model
Epoch 36/50 — Loss: 0.0796 ✓ saved best model
Epoch 37/50 — Loss: 0.0782 ✓ saved best model
Epoch 38/50 — Loss: 0.0762 ✓ saved best model
Epoch 39/50 — Loss: 0.0764 | No improve: 1/10
Epoch 40/50 — Loss: 0.0768 | No improve: 2/10
Epoch 41/50 — Loss: 0.0737 ✓ saved best model
Epoch 42/50 — Loss: 0.0759 | No improve: 1/10
Epoch 43/50 — Loss: 0.0745 | No improve: 2/10
Epoch 44/50 — Loss: 0.0721 ✓ saved best model
Epoch 45/50 — Loss: 0.0714 ✓ saved best model
Epoch 46/50 — Loss: 0.0733 | No improve: 1/10
Epoch 47/50 — Loss: 0.0730 | No improve: 2/10
Epoch 48/50 — Loss: 0.0711 ✓ saved best model
Epoch 49/50 — Loss: 0.0731 | No improve: 1/10
Epoch 50/50 — Loss: 0.0717 | No improve: 2/10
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
plt.savefig('/content/training_loss_graph.png', bbox_inches='tight')
plt.show()
```

OUTPUT:

![EffecientDET Training Loss over Epochs](models-cell-outputs-and-evaluations\[NEW]_effDET_lostoverepochs.png)

## CELL 9 - EffecientDET Live Test Prediction

```python
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random

# Grab 3 random images from your test answer key
sample_ids = random.sample(coco_gt.getImgIds(), 3)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('EfficientDET Live Test Predictions', fontsize=16)

with torch.no_grad():
    for i, img_id in enumerate(sample_ids):
        # Load the image
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = f"{TEST_IMG}/{img_info['file_name']}"
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size

        # Prep the image for the model
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Get predictions
        preds = eval_model(img_tensor)[0].cpu().numpy()

        # Draw the image
        ax = axes[i]
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(f"Image: {img_info['file_name']}", fontsize=10)

        # Draw the boxes!
        for box in preds:
            x_min, y_min, x_max, y_max, score, cls_id = box

            if score > 0.30: # Only draw if it's 30% confident or higher
                # Scale the box back to normal size
                x_min = (x_min / 256.0) * orig_w
                y_min = (y_min / 256.0) * orig_h
                width = ((x_max - x_min) / 256.0) * orig_w
                height = ((y_max - y_min) / 256.0) * orig_h

                # Pick a color (Red for hand, Blue for palm, etc)
                color = 'red' if int(cls_id) == 1 else 'cyan'
                label = 'Hand' if int(cls_id) == 1 else 'Palm'

                # Draw the rectangle
                rect = patches.Rectangle((x_min, y_min), width, height,
                                         linewidth=2, edgecolor=color, facecolor='none')
                ax.add_patch(rect)

                # Add the label and score
                ax.text(x_min, y_min - 5, f'{label}: {score:.2f}',
                        color='white', fontsize=10, weight='bold',
                        bbox=dict(facecolor=color, alpha=0.5, pad=1, edgecolor='none'))

plt.tight_layout()
plt.savefig('/content/visual_predictions.png', bbox_inches='tight')
plt.show()
```

OUTPUT:

![EffecientDET Live Test Prediction](models-cell-outputs-and-evaluations\[NEW]_effDET_live_test_predictions.png)

## CELL 10 - 

```python
import csv

# We are pulling the exact grades out of the hidden 'stats' list inside the grader
# stats[1] is your mAP50 score
# stats[0] is your strict mAP50-95 score
# stats[8] is your overall Recall score
metrics = {
    "Model": "EfficientDET-d0",
    "mAP50": round(coco_eval.stats[1], 4),
    "mAP50-95": round(coco_eval.stats[0], 4),
    "Recall": round(coco_eval.stats[8], 4)
}

# Dump these numbers into a CSV file so you can open it in Excel or Google Sheets
csv_file = '/content/efficientdet_test_data.csv'
with open(csv_file, mode='w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=metrics.keys())
    writer.writeheader()
    writer.writerow(metrics)

print(f"Boom! Data saved to {csv_file}")
print("-" * 40)
print("Here are your exact comparison numbers to put next to YOLO:")
for key, value in metrics.items():
    print(f"{key}: {value}")
```

OUTPUT:

Boom! Data saved to /content/efficientdet_test_data.csv
----------------------------------------
Here are your exact comparison numbers to put next to YOLO:
Model: EfficientDET-d0
mAP50: 0.7033
mAP50-95: 0.4313
Recall: 0.4938

## CELL 11 - TEST DATA, CLASS COMPARISON, and CONFUSION MATRIX

```python
import torch
import json
import csv
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torchvision.transforms as T
from torchvision.ops import box_iou
from PIL import Image

# Just in case Kaggle forgot what effdet is!
try:
    from effdet import create_model_from_config, get_efficientdet_config
except ImportError:
    import os
    os.system('pip install effdet')
    from effdet import create_model_from_config, get_efficientdet_config

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Your Dataset and Answer Key
DATASET_DIR = "/kaggle/input/datasets/randycalunodjr/hand-project/Hand_Project_v2"
TEST_ANN    = f"{DATASET_DIR}/test/_annotations.coco.json"
TEST_IMG    = f"{DATASET_DIR}/test"

print("Prepping the COCO Grader for EfficientDET...")
coco_gt = COCO(TEST_ANN)

# =====================================================================
# 2. BUILD YOUR EFFICIENTDET MODEL
# Using the exact code from your screenshot!
config = get_efficientdet_config('tf_efficientdet_d0')
config.num_classes = 2 # Hand and Palm
config.image_size = [256, 256]

model = create_model_from_config(config, bench_task='predict', num_classes=2)
# =====================================================================

# 3. Load your saved weights from your new Kaggle Model path!
model_path = '/kaggle/input/models/randycalunodjr/effecientdet/pytorch/default/1/efficientdet_best.pth'
model.load_state_dict(torch.load(model_path))
model = model.to(device)
model.eval()

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

results = []
print("Taking the test exam. Please wait...")

with torch.no_grad():
    for img_id in coco_gt.getImgIds():
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = f"{TEST_IMG}/{img_info['file_name']}"
        
        img = Image.open(img_path).convert('RGB')
        orig_w, orig_h = img.size
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # EfficientDET outputs a single tensor of numbers
        # Format: [x_min, y_min, x_max, y_max, score, class_label]
        preds = model(img_tensor)[0] 
        
        boxes = preds[:, 0:4].cpu().numpy()
        scores = preds[:, 4].cpu().numpy()
        labels = preds[:, 5].cpu().numpy()
        
        for i in range(len(scores)):
            if scores[i] > 0.05:
                x_min, y_min, x_max, y_max = boxes[i]
                
                # Scale the coordinates back to the real image size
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

# 4. Grade it and Graph it!
if len(results) > 0:
    with open('/kaggle/working/temp_effdet_results.json', 'w') as f:
        json.dump(results, f)
        
    coco_dt = coco_gt.loadRes('/kaggle/working/temp_effdet_results.json')
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    print("\n--- EFFICIENTDET OFFICIAL TEST SET REPORT CARD ---")
    coco_eval.summarize()
    
    metrics = {
        "Model": "EfficientDET-D0",
        "mAP50": round(coco_eval.stats[1], 4),     
        "mAP50-95": round(coco_eval.stats[0], 4),  
        "Recall": round(coco_eval.stats[8], 4)     
    }
    
    csv_file = '/kaggle/working/efficientdet_test_data.csv'
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
    
    # --- DRAW THE BAR CHART ---
    precisions = coco_eval.eval['precision']
    cat_ids = coco_eval.params.catIds
    class_names_bar = []
    class_scores_bar = []
    known_classes = {1: 'Hand', 2: 'Palm'}

    for idx, cat_id in enumerate(cat_ids):
        if cat_id in known_classes:
            class_names_bar.append(known_classes[cat_id])
            class_precision = precisions[:, :, idx, 0, 2]
            valid_precisions = class_precision[class_precision > -1]
            ap_score = np.mean(valid_precisions) if len(valid_precisions) > 0 else 0.0
            class_scores_bar.append(ap_score)

    plt.figure(figsize=(8, 6))
    colors = ['#FF4C4C', '#00D4FF'] 
    bars = plt.bar(class_names_bar, class_scores_bar, color=colors[:len(class_names_bar)], edgecolor='black', linewidth=1.5, width=0.5)
    plt.title('EfficientDET: Hand vs. Palm Accuracy Breakdown', fontsize=16, fontweight='bold')
    plt.ylabel('Accuracy Score (mAP 50-95)', fontsize=12)
    plt.ylim(0, max(class_scores_bar) + 0.1 if class_scores_bar else 1.0) 
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig('/kaggle/working/efficientdet_class_comparison.png', bbox_inches='tight')
    plt.show()

    # --- DRAW THE CONFUSION MATRIX ---
    conf_matrix = np.zeros((3, 3), dtype=int)
    gt_by_img = {}
    for ann in coco_gt.dataset['annotations']:
        img_id = ann['image_id']
        if img_id not in gt_by_img: gt_by_img[img_id] = {'boxes': [], 'labels': []}
        x, y, w, h = ann['bbox']
        gt_by_img[img_id]['boxes'].append([x, y, x + w, y + h])
        gt_by_img[img_id]['labels'].append(ann['category_id'])

    pred_by_img = {}
    for ann in results:
        if ann['score'] < 0.30: continue 
        img_id = ann['image_id']
        if img_id not in pred_by_img: pred_by_img[img_id] = {'boxes': [], 'labels': []}
        x, y, w, h = ann['bbox']
        pred_by_img[img_id]['boxes'].append([x, y, x + w, y + h])
        pred_by_img[img_id]['labels'].append(ann['category_id'])

    for img_id in gt_by_img.keys():
        gt_boxes = torch.tensor(gt_by_img[img_id]['boxes'])
        gt_labels = torch.tensor(gt_by_img[img_id]['labels'])
        pred_boxes = torch.tensor(pred_by_img.get(img_id, {}).get('boxes', []))
        pred_labels = torch.tensor(pred_by_img.get(img_id, {}).get('labels', []))
        
        if len(pred_boxes) == 0:
            for label in gt_labels: conf_matrix[label, 0] += 1
            continue
        if len(gt_boxes) == 0:
            for label in pred_labels: conf_matrix[0, label] += 1
            continue

        ious = box_iou(gt_boxes, pred_boxes)
        for i, gt_label in enumerate(gt_labels):
            if ious.numel() == 0: continue
            best_pred_idx = torch.argmax(ious[i]).item()
            best_iou = ious[i][best_pred_idx].item()
            if best_iou > 0.5:
                pred_label = int(pred_labels[best_pred_idx].item())
                if pred_label > 2: pred_label = 0 
                conf_matrix[gt_label, pred_label] += 1
                ious[:, best_pred_idx] = -1 
            else:
                conf_matrix[gt_label, 0] += 1
        for j, pred_label in enumerate(pred_labels):
            if ious.numel() > 0 and torch.max(ious[:, j]) != -1: 
                pred_label = int(pred_label.item())
                if pred_label > 2: pred_label = 0
                conf_matrix[0, pred_label] += 1

    plt.figure(figsize=(8, 6))
    class_names = ['Background', 'Hand', 'Palm']
    # Let's use a purple theme for EffDet so you can easily tell the matrices apart in your docs!
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Purples', xticklabels=class_names, yticklabels=class_names, annot_kws={"size": 14, "weight": "bold"}, linewidths=1, linecolor='black')
    plt.title('EfficientDET: Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('What the Model GUESSED (Predicted)', fontsize=12, fontweight='bold')
    plt.ylabel('What was ACTUALLY there (True)', fontsize=12, fontweight='bold')
    plt.savefig('/kaggle/working/efficientdet_confusion_matrix.png', bbox_inches='tight')
    plt.show()

    print("\nBoom! All data and graphs successfully saved to your Kaggle Output folder!")
else:
    print("Uh oh, the model didn't make any confident predictions!")
```

OUTPUT:

Collecting effdet
  Downloading effdet-0.4.1-py3-none-any.whl.metadata (33 kB)
Requirement already satisfied: torch>=1.12.1 in /usr/local/lib/python3.12/dist-packages (from effdet) (2.10.0+cu128)
Requirement already satisfied: torchvision in /usr/local/lib/python3.12/dist-packages (from effdet) (0.25.0+cu128)
Requirement already satisfied: timm>=0.9.2 in /usr/local/lib/python3.12/dist-packages (from effdet) (1.0.25)
Requirement already satisfied: pycocotools>=2.0.2 in /usr/local/lib/python3.12/dist-packages (from effdet) (2.0.11)
Requirement already satisfied: omegaconf>=2.0 in /usr/local/lib/python3.12/dist-packages (from effdet) (2.3.0)
Requirement already satisfied: antlr4-python3-runtime==4.9.* in /usr/local/lib/python3.12/dist-packages (from omegaconf>=2.0->effdet) (4.9.3)
Requirement already satisfied: PyYAML>=5.1.0 in /usr/local/lib/python3.12/dist-packages (from omegaconf>=2.0->effdet) (6.0.3)
Requirement already satisfied: numpy in /usr/local/lib/python3.12/dist-packages (from pycocotools>=2.0.2->effdet) (2.0.2)
Requirement already satisfied: huggingface_hub in /usr/local/lib/python3.12/dist-packages (from timm>=0.9.2->effdet) (1.4.1)
Requirement already satisfied: safetensors in /usr/local/lib/python3.12/dist-packages (from timm>=0.9.2->effdet) (0.7.0)
Requirement already satisfied: filelock in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (3.24.3)
Requirement already satisfied: typing-extensions>=4.10.0 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (4.15.0)
Requirement already satisfied: setuptools in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (75.2.0)
Requirement already satisfied: sympy>=1.13.3 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (1.14.0)
Requirement already satisfied: networkx>=2.5.1 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (3.6.1)
Requirement already satisfied: jinja2 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (3.1.6)
Requirement already satisfied: fsspec>=0.8.5 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (2026.2.0)
Requirement already satisfied: cuda-bindings==12.9.4 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.9.4)
Requirement already satisfied: nvidia-cuda-nvrtc-cu12==12.8.93 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.8.93)
Requirement already satisfied: nvidia-cuda-runtime-cu12==12.8.90 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.8.90)
Requirement already satisfied: nvidia-cuda-cupti-cu12==12.8.90 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.8.90)
Requirement already satisfied: nvidia-cudnn-cu12==9.10.2.21 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (9.10.2.21)
Requirement already satisfied: nvidia-cublas-cu12==12.8.4.1 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.8.4.1)
Requirement already satisfied: nvidia-cufft-cu12==11.3.3.83 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (11.3.3.83)
Requirement already satisfied: nvidia-curand-cu12==10.3.9.90 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (10.3.9.90)
Requirement already satisfied: nvidia-cusolver-cu12==11.7.3.90 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (11.7.3.90)
Requirement already satisfied: nvidia-cusparse-cu12==12.5.8.93 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.5.8.93)
Requirement already satisfied: nvidia-cusparselt-cu12==0.7.1 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (0.7.1)
Requirement already satisfied: nvidia-nccl-cu12==2.27.5 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (2.27.5)
Requirement already satisfied: nvidia-nvshmem-cu12==3.4.5 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (3.4.5)
Requirement already satisfied: nvidia-nvtx-cu12==12.8.90 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.8.90)
Requirement already satisfied: nvidia-nvjitlink-cu12==12.8.93 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (12.8.93)
Requirement already satisfied: nvidia-cufile-cu12==1.13.1.3 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (1.13.1.3)
Requirement already satisfied: triton==3.6.0 in /usr/local/lib/python3.12/dist-packages (from torch>=1.12.1->effdet) (3.6.0)
Requirement already satisfied: cuda-pathfinder~=1.1 in /usr/local/lib/python3.12/dist-packages (from cuda-bindings==12.9.4->torch>=1.12.1->effdet) (1.3.5)
Requirement already satisfied: pillow!=8.3.*,>=5.3.0 in /usr/local/lib/python3.12/dist-packages (from torchvision->effdet) (11.3.0)
Requirement already satisfied: mpmath<1.4,>=1.1.0 in /usr/local/lib/python3.12/dist-packages (from sympy>=1.13.3->torch>=1.12.1->effdet) (1.3.0)
Requirement already satisfied: hf-xet<2.0.0,>=1.2.0 in /usr/local/lib/python3.12/dist-packages (from huggingface_hub->timm>=0.9.2->effdet) (1.3.0)
Requirement already satisfied: httpx<1,>=0.23.0 in /usr/local/lib/python3.12/dist-packages (from huggingface_hub->timm>=0.9.2->effdet) (0.28.1)
Requirement already satisfied: packaging>=20.9 in /usr/local/lib/python3.12/dist-packages (from huggingface_hub->timm>=0.9.2->effdet) (26.0)
Requirement already satisfied: shellingham in /usr/local/lib/python3.12/dist-packages (from huggingface_hub->timm>=0.9.2->effdet) (1.5.4)
Requirement already satisfied: tqdm>=4.42.1 in /usr/local/lib/python3.12/dist-packages (from huggingface_hub->timm>=0.9.2->effdet) (4.67.3)
Requirement already satisfied: typer-slim in /usr/local/lib/python3.12/dist-packages (from huggingface_hub->timm>=0.9.2->effdet) (0.24.0)
Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->torch>=1.12.1->effdet) (3.0.3)
Requirement already satisfied: anyio in /usr/local/lib/python3.12/dist-packages (from httpx<1,>=0.23.0->huggingface_hub->timm>=0.9.2->effdet) (4.12.1)
Requirement already satisfied: certifi in /usr/local/lib/python3.12/dist-packages (from httpx<1,>=0.23.0->huggingface_hub->timm>=0.9.2->effdet) (2026.1.4)
Requirement already satisfied: httpcore==1.* in /usr/local/lib/python3.12/dist-packages (from httpx<1,>=0.23.0->huggingface_hub->timm>=0.9.2->effdet) (1.0.9)
Requirement already satisfied: idna in /usr/local/lib/python3.12/dist-packages (from httpx<1,>=0.23.0->huggingface_hub->timm>=0.9.2->effdet) (3.11)
Requirement already satisfied: h11>=0.16 in /usr/local/lib/python3.12/dist-packages (from httpcore==1.*->httpx<1,>=0.23.0->huggingface_hub->timm>=0.9.2->effdet) (0.16.0)
Requirement already satisfied: typer>=0.24.0 in /usr/local/lib/python3.12/dist-packages (from typer-slim->huggingface_hub->timm>=0.9.2->effdet) (0.24.1)
Requirement already satisfied: click>=8.2.1 in /usr/local/lib/python3.12/dist-packages (from typer>=0.24.0->typer-slim->huggingface_hub->timm>=0.9.2->effdet) (8.3.1)
Requirement already satisfied: rich>=12.3.0 in /usr/local/lib/python3.12/dist-packages (from typer>=0.24.0->typer-slim->huggingface_hub->timm>=0.9.2->effdet) (13.9.4)
Requirement already satisfied: annotated-doc>=0.0.2 in /usr/local/lib/python3.12/dist-packages (from typer>=0.24.0->typer-slim->huggingface_hub->timm>=0.9.2->effdet) (0.0.4)
Requirement already satisfied: markdown-it-py>=2.2.0 in /usr/local/lib/python3.12/dist-packages (from rich>=12.3.0->typer>=0.24.0->typer-slim->huggingface_hub->timm>=0.9.2->effdet) (4.0.0)
Requirement already satisfied: pygments<3.0.0,>=2.13.0 in /usr/local/lib/python3.12/dist-packages (from rich>=12.3.0->typer>=0.24.0->typer-slim->huggingface_hub->timm>=0.9.2->effdet) (2.19.2)
Requirement already satisfied: mdurl~=0.1 in /usr/local/lib/python3.12/dist-packages (from markdown-it-py>=2.2.0->rich>=12.3.0->typer>=0.24.0->typer-slim->huggingface_hub->timm>=0.9.2->effdet) (0.1.2)
Downloading effdet-0.4.1-py3-none-any.whl (112 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 112.5/112.5 kB 3.3 MB/s eta 0:00:00
Installing collected packages: effdet
Successfully installed effdet-0.4.1
Prepping the COCO Grader for EfficientDET...
loading annotations into memory...
Done (t=0.02s)
creating index...
index created!
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
model.safetensors: 100%
 21.4M/21.4M [00:01<00:00, 70.5MB/s]
Unexpected keys (bn2.num_batches_tracked, bn2.bias, bn2.running_mean, bn2.running_var, bn2.weight, classifier.bias, classifier.weight, conv_head.weight) found while loading pretrained weights. This may be expected if model is being adapted.
Taking the test exam. Please wait...
Loading and preparing results...
DONE (t=0.00s)
creating index...
index created!
Running per image evaluation...
Evaluate annotation type *bbox*
DONE (t=0.03s).
Accumulating evaluation results...
DONE (t=0.02s).

--- EFFICIENTDET OFFICIAL TEST SET REPORT CARD ---
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.327
 Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.596
 Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.320
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.282
 Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.423
 Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=  1 ] = 0.338
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets= 10 ] = 0.399
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.399
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.341
 Average Recall     (AR) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.469
 Average Recall     (AR) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = -1.000

FILES:

1. D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\efficientdet_class_comparison.png
2. D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\efficientdet_confusion_matrix.png
3. D:\Program Files\websites\new_model_documentation\models-cell-outputs-and-evaluations\efficientdet_test_data.csv



