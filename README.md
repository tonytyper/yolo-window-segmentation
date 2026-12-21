# Facade window segmentation

[![CI](https://github.com/tonytyper/yolo-window-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/tonytyper/yolo-window-segmentation/actions/workflows/ci.yml)

Finds and outlines windows in photos of buildings with YOLO26 nano, a model sized for onboard computers.

Windows are awkward to segment. Glass has no texture of its own, it reflects whatever is across the street, and one photo can hold dozens of small, nearly identical windows. This project trains on public facade photos and measures where the model fails as well as how it scores.

## Results

<!-- results:start -->
No runs recorded yet.
<!-- results:end -->

Precision and recall are at the confidence threshold that gives the best F1 score. The breakdown by window type uses a fixed confidence of 0.25.

## Method

| Step | Choice | Reason |
|---|---|---|
| Data | [Hznu Facade Dataset](https://doi.org/10.17632/k387xkyc5f.1): 624 photos from handheld cameras and drones | High resolution, outlined windows, CC BY 4.0 license |
| Crops | 800 px crops with 20% overlap | Shrinking a whole 4000 px photo to 640 px makes the windows very small |
| Splits | 70% train, 15% validation, 15% test, split by photo | Crops of the same building never appear on both sides |
| Model | YOLO26n-seg, started from COCO weights | 2.7M parameters |
| Scoring | Final scores use the test photos only | Validation photos choose the checkpoint, so scoring on them would look too good |

Recall is also broken down by window size, and by whether the image edge cuts the window off. An overall mAP hides both.

## Reproduce it

You need Python 3.10 or newer. Training is practical only with a GPU.

```bash
git clone https://github.com/tonytyper/yolo-window-segmentation
cd yolo-window-segmentation
pip install -e ".[train,dev]"
```

Download the [dataset](https://data.mendeley.com/datasets/k387xkyc5f/1) and put the contents of its `original` folder in `data/hznu/original`. Then:

```bash
facade-windows inspect --source data/hznu/original    # check the labels, save previews
facade-windows prepare --source data/hznu/original    # build the YOLO dataset
yolo cfg=configs/baseline.yaml                        # train
facade-windows evaluate --run runs/segment/baseline --data data/hznu_yolo/data.yaml
facade-windows report                                 # update the table above
```

To score images you can't publish, start from [`configs/private_test.example.yaml`](configs/private_test.example.yaml). Only the scores are saved.

## Layout

```
configs/               training and test set settings
src/facade_windows/    label reading, cropping, evaluation, reporting
results/               one JSON file per evaluation
tests/                 unit tests, run on every push
```

## Limitations

- All training photos come from one city, so other building styles may score lower.
- It finds windows, not dirt, damage or whether a window is open.
- Trained weights are not published. The steps above train a model from scratch.
- Some windows in the dataset are unlabeled, and a few vents and railings are labeled as windows, so precision is likely understated.

## License

Code is [AGPL-3.0](LICENSE), the same as [Ultralytics](https://github.com/ultralytics/ultralytics). Data credits are in [DATA.md](DATA.md).
