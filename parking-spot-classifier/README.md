# Parking-spot classifier (empty / occupied)

Classifies small crops of parking spots as `empty` or `not_empty`.
Each crop is resized to 15×15 pixels and flattened; a standard-scaler + SVM pipeline is tuned with
grid search over `C` and `gamma`.

**Avoiding leakage:** crops of the same parking spot look almost identical, so a random split would put
near-copies in both training and test sets and overstate accuracy. The split (`GroupShuffleSplit`) and the
cross-validation folds (`GroupKFold`) are grouped by parking-spot id, taken from the file name.

```bash
python train.py path/to/clf-data      # folder with empty/ and not_empty/
```

It prints the best parameters, a classification report and the confusion matrix, and saves `model.p`.

Install: `pip install -r requirements.txt` (in this folder), or the repository's top-level `requirements.txt`.
