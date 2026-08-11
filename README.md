# YOLOv8n Pretrained Baseline Evaluation on a Custom Truck Dataset

This project evaluates the **pretrained YOLOv8n model** on a custom single-class truck dataset before performing any fine-tuning. The goal is to establish a baseline and measure how well a YOLOv8n model pretrained on COCO can detect the truck images in the custom dataset.

## Workflow

The notebook performs the following steps:

1. Automatically finds and extracts the uploaded dataset ZIP file.
2. Inspects the dataset directory structure.
3. Displays sample training images for visual inspection.
4. Splits the dataset into **train, validation, and test sets** while keeping similarity groups together.
5. Loads the pretrained **YOLOv8n** model.
6. Selects the COCO `truck` class from the pretrained model.
7. Runs inference on the custom test set.
8. Reads YOLO-format ground-truth annotations.
9. Matches predictions with ground-truth bounding boxes using **Intersection over Union (IoU)**.
10. Calculates evaluation metrics including:
   - Precision
   - Recall
   - F1 Score
   - Best confidence threshold
   - mAP@0.50
   - mAP@0.50:0.95
   - AP at individual IoU thresholds
11. Visualizes ground-truth and predicted bounding boxes for qualitative comparison.

## Dataset Structure

The notebook expects a YOLO-style dataset structure similar to:

```text
truck_dataset/
├── train/
│   ├── images/
│   └── labels/
```

After splitting, the generated dataset structure is:

```text
truck_dataset_split/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

The dataset uses a single custom class:

```text
0 = truck
```

## Dataset Split

The notebook targets approximately:

- **70%** training data
- **20%** validation data
- **10%** test data

Similarity groups are shuffled and assigned as groups instead of splitting individual images. This helps reduce the risk of highly similar images appearing in different dataset subsets.

## Model

The baseline model is:

```python
YOLO("yolov8n.pt")
```

This is the pretrained YOLOv8 Nano model. No fine-tuning is performed in this notebook.

The COCO `truck` class ID is automatically retrieved from the model's class names.

## Inference Settings

Baseline inference is performed using:

```python
results = model.predict(
    source=test_images,
    classes=[truck_id],
    conf=0.001,
    iou=0.7,
    save=False,
    verbose=False
)
```

A very low confidence threshold is intentionally used during evaluation so that the full prediction ranking can be used when calculating AP and selecting the confidence threshold that produces the best F1 score.

## Evaluation Metrics

### Precision

Precision measures how many detected trucks are actually correct:

```text
Precision = TP / (TP + FP)
```

Higher precision means fewer false-positive detections.

### Recall

Recall measures how many ground-truth trucks are successfully detected:

```text
Recall = TP / (TP + FN)
```

Higher recall means fewer trucks are missed.

### F1 Score

F1 combines precision and recall:

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

The notebook searches the ranked predictions and reports the confidence threshold that gives the best F1 score.

### IoU

Intersection over Union measures the overlap between a predicted bounding box and its corresponding ground-truth box:

```text
IoU = Intersection Area / Union Area
```

### mAP@0.50

This is the Average Precision calculated using an IoU threshold of 0.50.

### mAP@0.50:0.95

This metric averages AP across the following IoU thresholds:

```text
0.50, 0.55, 0.60, ..., 0.95
```

It provides a stricter evaluation of both detection and bounding-box localization quality.

## Baseline Results

The evaluated notebook produced the following pretrained YOLOv8n baseline:

| Metric | Result |
|---|---:|
| Test Images | 51 |
| Ground Truth Boxes | 53 |
| Predicted Boxes | 376 |
| Precision | 0.9091 |
| Recall | 0.5660 |
| F1 Score | 0.6977 |
| Best Confidence | 0.1914 |
| mAP@0.50 | 0.6585 |
| mAP@0.50:0.95 | 0.4287 |

### AP by IoU Threshold

| IoU | AP |
|---:|---:|
| 0.50 | 0.6585 |
| 0.55 | 0.6585 |
| 0.60 | 0.6534 |
| 0.65 | 0.6444 |
| 0.70 | 0.6444 |
| 0.75 | 0.5388 |
| 0.80 | 0.3792 |
| 0.85 | 0.0908 |
| 0.90 | 0.0189 |
| 0.95 | 0.0000 |

These results provide the baseline against which a later trained or fine-tuned model can be compared.

## Visualization

The notebook randomly selects test images and displays:

- **Green bounding boxes:** Ground-truth annotations
- **Red bounding boxes:** YOLOv8n predictions
- Prediction confidence scores

Only predictions with confidence greater than or equal to `0.15` are displayed in the visualization.

## Requirements

The main Python packages used are:

```text
ultralytics
numpy
matplotlib
Pillow
imagehash
```

Install the required packages in Google Colab with:

```bash
pip install ultralytics imagehash
```

## Running the Notebook

1. Open `Dataset_CheckYOLOv8n.ipynb` in Google Colab.
2. Upload the dataset as a ZIP file to `/content`.
3. Run the cells in order.
4. Inspect the extracted dataset and sample images.
5. Create the train/validation/test split.
6. Load the pretrained YOLOv8n model.
7. Run inference on the test set.
8. Calculate the baseline metrics.
9. Inspect the ground-truth vs. prediction visualizations.

## Purpose

The main purpose of this notebook is **baseline evaluation**, not model training.

The pretrained YOLOv8n results can later be compared with a model trained or fine-tuned on the custom truck dataset to determine whether custom training improves detection performance.
