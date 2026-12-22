# Facade window segmentation

[![CI](https://github.com/tonytyper/yolo-window-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/tonytyper/yolo-window-segmentation/actions/workflows/ci.yml)

Instance segmentation of windows in building facade photos with YOLO26n-seg, a 2.7M-parameter model small enough for onboard computers. Trained on the public [HZNU facade dataset](https://doi.org/10.17632/k387xkyc5f.1), it reaches **0.874 mask mAP50** on held-out photos and runs in about 3 ms per 640 px crop on an RTX 2080.

The source photos are around 4,000 px wide with about 70 windows each, so most of the work is in the data handling and evaluation: photos are tiled into crops, split by photo so overlapping crops can't leak between train and test, and scored with a per-window recall breakdown that shows which windows the model misses.

## Demo

![Windows tracked on drone footage](https://github.com/user-attachments/assets/8c243c41-c804-410d-9621-43fb3d08df4c)

Drone footage the model never saw in training: baseline with ByteTrack, 1920 × 1080. Full 30 seconds:

https://github.com/user-attachments/assets/b47f4518-5598-4fa7-b3bd-80c5da181973

## Results

| Run | Test set | Images | Windows | Precision | Recall | Mask mAP50 | Mask mAP50-95 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| imgsz800 | HZNU test | 2572 | 15819 | 0.870 | 0.795 | 0.871 | 0.634 | 800 px input, batch 12 |
| baseline | HZNU test | 2572 | 15819 | 0.871 | 0.812 | 0.874 | 0.626 | 640 px input |

**Recall by window type** (HZNU test, mask IoU of at least 0.5)

| Windows | Total | `baseline` | `imgsz800` |
|---|---:|---:|---:|
| small (under 0.5%) | 1950 | 48.6% | 43.6% |
| medium (0.5 to 2%) | 5982 | 85.0% | 82.1% |
| large (over 2%) | 7887 | 94.0% | 93.4% |
| fully in view | 8388 | 82.5% | 79.8% |
| cut off by the image edge | 7431 | 87.8% | 86.6% |

Images are 800 px crops. Precision and recall are taken at the confidence threshold that maximizes F1. The recall breakdown matches each prediction to at most one labeled window at mask IoU 0.5 or higher, with confidence fixed at 0.25 (85.0% overall for `baseline` at that threshold). Window size is mask area as a share of the image.

**Recall by size at two match thresholds** (`baseline`)

| Windows | Total | IoU 0.5 | IoU 0.3 |
|---|---:|---:|---:|
| small (under 0.5%) | 1950 | 48.6% | 51.6% |
| medium (0.5 to 2%) | 5982 | 85.0% | 87.7% |
| large (over 2%) | 7887 | 94.0% | 95.8% |

**Recall by size and edge clipping** (`baseline`, IoU 0.5)

| Windows | fully in view | cut off by the image edge |
|---|---:|---:|
| small (under 0.5%) | 36.9% of 1080 | 63.2% of 870 |
| medium (0.5 to 2%) | 82.8% of 3392 | 88.0% of 2590 |
| large (over 2%) | 94.8% of 3916 | 93.2% of 3971 |

![Labels and predictions for baseline](docs/images/baseline.jpg)

Labels on the left, `baseline` predictions on the right. Rows are the photos with the worst, middle and best recall. Photos: Hznu Facade Dataset, CC BY 4.0, cropped, with outlines added.

### Reading the results

**Small windows account for most of the misses, and the model misses them outright.** Windows under 0.5% of the crop, about 2,000 px² or roughly 45 × 45 px at the 640 px input, make up 12% of the test windows and 42% of the misses. Their recall is 48.6%, against 94.0% for windows over 2%. Loosening the match from IoU 0.5 to 0.3 only raises it to 51.6%, so these are missed detections, not loosely outlined ones.

**Genuinely small windows score lower than that.** Size is measured on the visible part of a window, so a large window mostly cut off by the crop edge counts as small. Split by clipping, small windows fully in view have 36.9% recall (1,080 windows), while clipped ones have 63.2% (870). The clipped group is likely made up largely of fragments of bigger windows, whose frames and glass are still drawn at a large scale.

**Clipping is not a weakness, and size doesn't explain why.** Clipped windows score higher than fully visible ones within the small group (63.2% against 36.9%) and the medium group (88.0% against 82.8%), and about the same within the large group (93.2% against 94.8%). The fragment effect above is the likely cause, which measuring size on the full, unclipped window would confirm.

**Validation and test agree.** Training selected the epoch 26 checkpoint on validation (mask mAP50 0.858, mAP50-95 0.637). The test split, never used during training or selection, scores 0.874 and 0.626, so the result is not an artifact of checkpoint selection.

**Masks add little over boxes here.** Box and mask mAP differ by at most 0.003 (box mAP50-95 0.629, mask 0.626). Most windows are close to rectangular, so once a window is found its box is nearly its mask. The drop from mAP50 to mAP50-95 comes from outline placement, which affects boxes equally.

**Precision is probably understated.** Spot checks of the labels found unlabeled windows, and a few vents and glass railings labeled as windows. Some predictions counted as false positives are correct.

### Experiment: 800 px input

Training at the crops' native 800 px instead of downscaling them to 640 gives a window at the small threshold about 56 px across instead of 45. The aim was to raise small-window recall. It went down instead.

| Test set | `baseline` (640 px) | `imgsz800` (800 px) |
|---|---:|---:|
| Mask mAP50 | **0.874** | 0.871 |
| Mask mAP50-95 | 0.626 | **0.634** |
| Recall, small windows | **48.6%** | 43.6% |
| Recall, all windows | **85.0%** | 83.0% |
| Inference per crop | **3.1 ms** | 4.7 ms |
| Training time | **2.6 h** | 3.7 h |

Outlines fit slightly tighter at 800 px, which lifts mAP50-95, but recall falls in every size group and falls most for small windows. Each setting was trained once, and the 800 px run used batch 12 instead of 16 to fit in 8 GB, so differences under 0.01 mAP may be run-to-run noise. Even allowing for that, more input pixels didn't help small windows, and rescoring at IoU 0.3 rules out loose outlines as the cause. One explanation that fits both results is the training labels: if many small windows are left unlabeled, the model learns to treat them as background.

`baseline` stays the reference model: higher recall, faster inference and cheaper training.

### Training (`baseline`)

| Setting | Value |
|---|---|
| Starting weights | YOLO26n-seg pretrained on COCO |
| Input size, batch | 640 px, 16 |
| Epochs | 46, stopped early (patience 20), best at epoch 26 |
| Augmentation | Ultralytics defaults including mosaic, plus scale ±50%, rotation ±5°, slight perspective, brightness and horizontal flips |
| Hardware and time | One RTX 2080 (8 GB), 2.6 hours |
| Inference | 3.1 ms per crop in batched validation, plus 1.1 ms preprocessing and 0.7 ms postprocessing |

## Method

| Step | Choice | Reason |
|---|---|---|
| Data | 624 photos from handheld cameras (380) and DJI drones (244), about 43,500 window outlines | High resolution, per-window polygons, CC BY 4.0 |
| Filtering | Original photos only. Drone photos the dataset paper flags as distorted are dropped | The perspective-corrected copies show the same buildings again and would leak across splits |
| Crops | 800 px with 20% overlap. Windows less than 15% visible in a crop are dropped | At full size, the median window is 132 px wide in a 4,000 px photo and would shrink to about 20 px at 640 |
| Splits | 70% train, 15% validation, 15% test, assigned by photo | Overlapping crops of one photo never land on both sides of a split |
| Scoring | Test split only, with recall broken down by window size and by edge clipping | Validation picks the checkpoint, and an overall mAP hides where the errors are |

## Next experiments

- **Small-window labels:** check a sample of training crops for unlabeled small windows, to test whether the model is being taught to ignore them.
- **Size by full window:** measure size on the unclipped outline in the original photo, so fragments of large windows stop counting as small.
- **Run-to-run variance:** repeat `baseline` and `imgsz800` with three seeds each, so differences under 0.01 mAP can be judged.
- **Crop size:** compare 600 and 1,600 px crops with everything else fixed, to see how much facade context matters.
- **Label noise:** audit a random sample of false positives to estimate how much precision is understated.
- **Deployment:** export to TensorRT FP16 and measure latency on an embedded GPU.

## Reproduce it

Needs Python 3.10 or newer. Training is practical only with a GPU.

```bash
git clone https://github.com/tonytyper/yolo-window-segmentation
cd yolo-window-segmentation
pip install -e ".[train,dev]"
```

Download the [dataset](https://data.mendeley.com/datasets/k387xkyc5f/1) and extract `hznu_facade_dataset_original.zip` into `data/hznu/original`. Then:

```bash
facade-windows inspect --source data/hznu/original               # label summary and previews
facade-windows prepare --source data/hznu/original --crop 800    # crops, splits, YOLO labels
yolo cfg=configs/baseline.yaml                                   # train
facade-windows evaluate --run runs/segment/baseline --data data/hznu_yolo/data.yaml
facade-windows report --featured baseline                        # rebuild the Results section
```

To score images that can't be published, start from [`configs/private_test.example.yaml`](configs/private_test.example.yaml). Only the scores are saved.

## Layout

```
configs/               training and test set settings
src/facade_windows/    label reading, cropping, evaluation, reporting
results/               one JSON file per evaluation
tests/                 unit tests, run in CI on every push
```

## Limitations

- All photos come from one city, Hangzhou, so other architectural styles may score lower.
- Splits are by photo. The dataset doesn't identify buildings, so two photos of the same building could land in different splits.
- Some windows in the dataset are unlabeled, and a few vents and railings are labeled as windows.
- The model finds windows only. It doesn't detect dirt, damage or open windows.
- Trained weights are not published. The steps above reproduce them from scratch.

## License

Code is [AGPL-3.0](LICENSE), matching [Ultralytics](https://github.com/ultralytics/ultralytics). Dataset credits are in [DATA.md](DATA.md).
