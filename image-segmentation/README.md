# Instance segmentation: fine-tuning YOLOv8-seg on ducks

1. **Build the dataset** from the "Duck" class of Open Images V7:

   ```bash
   python download_ducks.py --val-ratio 0.2
   ```

   The script avoids downloading the multi-gigabyte annotation files and mask archives:
   - it streams the segmentation CSVs and keeps only the Duck rows;
   - it reads each remote mask zip's central directory and fetches single mask PNGs with HTTP range requests;
   - it converts each mask to a YOLO polygon (OpenCV contours, merged when a duck is split into parts);
   - it downloads only the matching images and writes `dataset/` with a train/val split and `data.yaml`.

2. **Fine-tune** a pretrained YOLOv8n-seg model on it:

   ```bash
   python train.py --epochs 50
   ```

   Results (metrics, plots, weights) are written to `runs/segment/` by Ultralytics.

Install: `pip install -r requirements.txt` (in this folder), or the repository's top-level `requirements.txt`.
