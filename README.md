# Computer vision mini projects

Four small projects I built to practise core computer-vision techniques: tracking, instance segmentation,
classification with deep-feature embeddings, and classic machine learning with careful validation.

They were my training ground for a bigger project, **[Lost & Found](https://github.com/nadashaker/lost_and_found)**,
which searches CCTV footage for lost items and people from a text description or a photo. YOLO detection,
tracking and segmentation, and working with CNN image embeddings, all practised here, became its building blocks.

| Project | What it does | Techniques |
|---|---|---|
| [object-tracking](object-tracking) | Tracks people and objects in a video and draws boxes with track IDs | YOLOv8 detection + multi-object tracking (Ultralytics) |
| [image-segmentation](image-segmentation) | Builds a duck segmentation dataset from Open Images and fine-tunes a model on it | YOLOv8-seg fine-tuning; mask-to-polygon conversion; HTTP range requests to pull single masks from remote zips |
| [weather-classification](weather-classification) | Classifies weather photos as cloudy, rain, shine or sunrise | Pretrained CNN embeddings (ResNet-18 via img2vec) + random forest |
| [parking-spot-classifier](parking-spot-classifier) | Classifies parking-spot crops as empty or occupied | SVM with grid search; train/test split and cross-validation grouped by parking spot to avoid leakage |

Datasets, videos and trained weights are not stored in this repository; each project's README says how to get them.

## Setup

Python 3.10 was used.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` installs one environment that runs all four projects, with the exact versions they were tested with.
Each project folder also has its own `requirements.txt` if you only want that project.
For a GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) first.

Then follow the README in each project folder.
