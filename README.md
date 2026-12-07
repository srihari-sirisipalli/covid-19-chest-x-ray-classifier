# COVID-19 Chest X-ray Classifier

A Jupyter notebook that trains a small convolutional neural network in Keras to classify chest X-ray images as COVID-19 or normal. It evaluates the model on a validation set and plots a confusion matrix.

## Contents

| File | Description |
|------|-------------|
| `covid19_Detection (1).ipynb` | Notebook: data loading, model definition, training, evaluation and single-image prediction |
| `model.h5` | Trained Keras model (about 22 MB) |

## Model

- Input: 224 x 224 RGB images, pixel values scaled to 0 to 1.
- Three convolution blocks (32, 64, 64 and 128 filters) with max pooling and dropout, then a 64-unit dense layer and a single sigmoid output.
- Loss: binary cross-entropy. Optimizer: Adam.
- Training augmentation: shear, zoom and horizontal flip.
- Class indices follow Keras `flow_from_directory` alphabetical order: `Covid` = 0, `Normal` = 1.

## Dataset

Download the dataset from [Dropbox](https://www.dropbox.com/s/7rjw6oet4za01op/CovidDataset-20200427T133042Z-001.zip?dl=0) and extract it so the folders sit under `data/` next to the notebook:

```
data/
  Train/
    Covid/
    Normal/
  Val/
    Covid/
    Normal/
```

## How to run

1. Install Python 3 with Jupyter, Keras (with a TensorFlow backend), NumPy, Matplotlib, scikit-learn and Seaborn. The notebook was last run on Python 3.6 and uses older Keras calls (`fit_generator`, `evaluate_generator`, `predict_classes`), so a Keras 2.x / TensorFlow 2.x release before 2.6 is needed to run it unchanged.
2. Place the dataset in `data/` as shown above.
3. Open the notebook and run the cells in order. Training saves the model as `model_hdv.h5`.
4. To skip training, load the included model instead: `model = load_model('model.h5')`.
5. The last cell asks for the path of an image and prints the predicted class (0 = COVID-19, 1 = normal).

This is a learning project. It is not a medical diagnostic tool.
