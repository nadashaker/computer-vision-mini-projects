# Computer vision mini projects

Six small projects I built to practice core computer-vision techniques: tracking, instance segmentation (offline and live),
text-to-image search, classification with deep-feature embeddings, and classic machine learning with careful validation.

They were my training ground for a bigger project, **[Lost & Found](https://github.com/nadashaker/lost_and_found)**,
which searches CCTV footage for lost items and people from a text description or a photo. YOLO detection,
tracking and segmentation, sampling frames from video, searching images by text with CLIP, and working with CNN
image embeddings, all practiced here, became its building blocks.

| Project | What it does | Techniques |
|---|---|---|
| [object-tracking](object-tracking) | Tracks people and objects in a video and draws boxes with track IDs | YOLOv8 detection + multi-object tracking (Ultralytics) |
| [image-segmentation](image-segmentation) | Builds a duck segmentation dataset from Open Images and fine-tunes a model on it | YOLOv8-seg fine-tuning; mask-to-polygon conversion; HTTP range requests to pull single masks from remote zips |
| [live-segmentation](live-segmentation) | Segments a webcam or video in real time and saves an annotated frame every few seconds | YOLOv8-seg inference on a live stream; frame sampling |
| [visual-search](visual-search) | Samples frames from a video and finds them by text description in a browser page | CLIP text-to-image retrieval (Ultralytics semantic search), cosine similarity, Flask |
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

`requirements.txt` installs one environment that runs all six projects, with the exact versions they were tested with.
Each project folder also has its own `requirements.txt` if you only want that project.
For a GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) first.

Then follow the README in each project folder.
