# Weather image classification

Classifies photos into four weather classes: cloudy, rain, shine and sunrise.
Each image is turned into a 512-dimensional feature vector by an ImageNet-pretrained ResNet-18
(`img2vec_pytorch`), and a random forest is trained on those vectors.

Dataset: the Multi-class Weather Dataset (images named like `cloudy12.jpg`, `rain3.jpg`), in one folder.

```bash
python split_dataset.py path/to/images        # creates train/<class> and val/<class> (80/20)
python train.py path/to/images                # prints a classification report, saves model.pkl
python infer.py path/to/some_photo.jpg        # predicts the class of one image
```

Install: `pip install -r requirements.txt` (in this folder), or the repository's top-level `requirements.txt`.
