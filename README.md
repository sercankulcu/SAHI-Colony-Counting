# SAHI Colony Counting

[![check](https://github.com/sercankulcu/SAHI-Colony-Counting/actions/workflows/check.yml/badge.svg)](https://github.com/sercankulcu/SAHI-Colony-Counting/actions/workflows/check.yml)
[![paper](https://img.shields.io/badge/Scientific%20Reports-2026-blue)](https://doi.org/10.1038/s41598-026-55724-1)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv5n%20%7C%20v8n%20%7C%2011n-purple)

Code for the paper **"Overcoming resolution constraints in automated colony counting via a
high-performance deep learning framework using SAHI"**, *Scientific Reports* 16, 24516 (2026).
[doi:10.1038/s41598-026-55724-1](https://doi.org/10.1038/s41598-026-55724-1) ·
[interactive slides](https://sercankulcu.github.io/files/presentations/slides/Overcoming_Resolution_Constraints_Presentation.html)

Bacterial colonies on a Petri dish photo are small and dense. When a high-resolution plate image
is shrunk to the 640 × 640 input of a YOLO detector, the smallest colonies disappear. This
pipeline keeps the full resolution instead: the detector is trained on overlapping 640 × 640
tiles, and at inference time [SAHI](https://github.com/obss/sahi) (Slicing Aided Hyper Inference)
runs it tile by tile over the whole plate and merges the detections.

## Results

24 bacterial species, test split:

| Model | Params (M) | GFLOPs | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLOv5n, tiled training + SAHI | 2.5 | 7.2 | 0.954 | 0.554 |
| YOLOv8n, tiled training + SAHI | 3.0 | 8.2 | 0.968 | 0.584 |
| YOLO11n, tiled training + SAHI | 2.6 | 6.5 | **0.969** | 0.582 |

The same three models trained and tested on plates resized to 640 × 640 reach only 0.449–0.663
mAP@0.5 (0.237–0.341 mAP@0.5:0.95): keeping the pixels adds 31 to 51 percentage points. In
plate-grouped fivefold cross-validation with YOLO11n, tiling wins every fold (0.967 ± 0.004 against
0.663 ± 0.009). The nano models need no test-time augmentation, ensembling or TensorRT. Timing,
overlap sensitivity and comparisons with earlier methods are in the paper.

## Dataset

The data set is not included. It is the public annotated colony data set of Makrai et al.:

> Makrai, L. et al. Annotated dataset for deep-learning-based bacterial colony detection.
> *Scientific Data* 10, 497 (2023). Data: [doi:10.6084/m9.figshare.22022540.v3](https://doi.org/10.6084/m9.figshare.22022540.v3)

369 Petri dish images of 24 veterinary bacterial species (11 Gram-positive, 13 Gram-negative),
56,865 colonies with bounding boxes, photographed with three smartphones. The class list is in
[`configs/data.yaml`](configs/data.yaml). Convert the annotations to YOLO format
(`class x_center y_center width height`, normalized) and place them as shown below.

## Installation

Python 3.9 or later:

```bash
pip install -r requirements.txt
```

A CUDA GPU is recommended for training (the paper used an RTX 3050 Laptop GPU with 6 GB).

## Pipeline

Run the commands from the repository root. The data set folders are expected under `dataset/`:

```text
dataset/raw/{images,labels}/                       original full-plate images and YOLO labels
dataset/original/{images,labels}/{train,val,test}  after step 1
dataset/parts/{images,labels}/{train,val,test}     640 x 640 tiles, after step 2
```

The `path:` fields in `configs/data.yaml` and `configs/data_original.yaml` point to these folders
relative to the repository root; change them to absolute paths if your data lives elsewhere.

### 1. Split at plate level

Splitting whole plates (not tiles) keeps tiles of one plate from landing in both train and test.

```bash
python scripts/split_yolo_dataset_by_image.py \
  --images-dir dataset/raw/images \
  --labels-dir dataset/raw/labels \
  --output-dir dataset/original \
  --test-ratio 0.20 \
  --val-ratio 0.16 \
  --seed 42
```

### 2. Cut 640 × 640 overlapping tiles

```bash
python scripts/create_sliced_yolo_dataset.py \
  --input-root dataset/original \
  --output-root dataset/parts \
  --tile-size 640 \
  --overlap 0.20
```

Tiles are named `<plate>_slice_0001.jpg`, and their labels are clipped and renormalized to the
tile.

### 3. Train

Tiled model:

```bash
python scripts/train_yolo_model.py \
  --model yolo11n.pt \
  --data configs/data.yaml \
  --epochs 50 \
  --imgsz 640 \
  --batch 4 \
  --device 0 \
  --name yolov11n_tiled
```

Resized full-plate baseline: the same command with `--data configs/data_original.yaml` and
`--name yolov11n_original`. For the other models use `--model yolov5n.pt` or `--model yolov8n.pt`.

### 4. Evaluate

```bash
python scripts/evaluate_yolo_model.py \
  --weights runs/detect/yolov11n_tiled/weights/best.pt \
  --data configs/data.yaml \
  --split test \
  --imgsz 640 \
  --device 0
```

### 5. Count colonies on a full plate with SAHI

```bash
python scripts/run_sahi_inference.py \
  --weights runs/detect/yolov11n_tiled/weights/best.pt \
  --image dataset/original/images/test/example.jpg \
  --slice-size 640 \
  --overlap 0.20 \
  --conf 0.50 \
  --device cuda:0 \
  --output-dir outputs/sahi \
  --name example_sahi
```

### 6. Cross-validation without tile leakage

Five folds over the training tiles, grouped by plate so that no plate is split across folds:

```bash
python scripts/run_cross_validation_original_level.py \
  --images-dir dataset/parts/images/train \
  --labels-dir dataset/parts/labels/train \
  --model yolo11n.pt \
  --folds 5 \
  --epochs 50 \
  --imgsz 640 \
  --batch 8 \
  --device 0
```

## Scripts

| Script | Purpose |
|---|---|
| `split_yolo_dataset_by_image.py` | Split full plates into train/val/test |
| `create_sliced_yolo_dataset.py` | Cut overlapping tiles and convert their labels |
| `calculate_tile_counts.py` | Expected number of tiles for several overlap ratios |
| `train_yolo_model.py` | Train YOLOv5n, YOLOv8n or YOLO11n with Ultralytics |
| `train_yolov5n_sliced.py`, `train_yolov5n_original.py` | Fixed-setting YOLOv5n runs |
| `evaluate_yolo_model.py` | Evaluate a checkpoint on the val or test split |
| `run_sahi_inference.py` | Tiled inference on a full plate, with visualization |
| `run_overlap_sensitivity.py` | Detection counts and timing for several overlap ratios |
| `run_cross_validation_original_level.py` | Plate-grouped 5-fold cross-validation |
| `create_detection_heatmap.py` | Colony density heatmap from SAHI detections |
| `visualize_sahi_bboxes.py` | Draw only the SAHI boxes on an image |
| `draw_ground_truth_boxes.py` | Draw the ground-truth boxes on an image |
| `plot_validation_metrics.py` | Precision, recall and mAP curves from `results.csv` |
| `plot_confusion_matrix.py`, `plot_confusion_matrix_from_values.py` | Normalized confusion matrix figures |

All SAHI scripts load the weights as Ultralytics models; `--model-type` only records which family
was used.

`legacy_detectron2/` and `archive/detectron2_experiments/` hold early Mask R-CNN (Detectron2)
experiments. They are not part of the YOLO + SAHI pipeline or the reported results.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{kulcu2026colony,
  author  = {K{\"u}lc{\"u}, Sercan and Balpetek K{\"u}lc{\"u}, Duygu},
  title   = {Overcoming resolution constraints in automated colony counting via a
             high-performance deep learning framework using {SAHI}},
  journal = {Scientific Reports},
  volume  = {16},
  pages   = {24516},
  year    = {2026},
  doi     = {10.1038/s41598-026-55724-1}
}
```

## License

The code is released under the [MIT License](LICENSE). The data set belongs to its authors (Makrai et al.) and is distributed under its own terms.
