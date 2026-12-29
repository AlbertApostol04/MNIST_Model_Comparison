# MNIST Model Comparison

Comparison of three classical Machine Learning models on the MNIST handwritten-digit dataset, using a clean train / validation / test workflow in scikit-learn.

**Goal:** classify 28x28 grayscale images into one of 10 classes (digits 0-9) and find out which model generalizes best.

## Models compared

| Model | Scaler | Hyperparameter grid (GridSearchCV, 2-fold CV) |
|-------|--------|-----------------------------------------------|
| K-Nearest Neighbors (KNN) | MinMaxScaler | `n_neighbors` in {3, 5, 7, 9}, `weights` in {uniform, distance}, `metric` in {euclidean, manhattan} |
| Multi-Layer Perceptron (MLP) | StandardScaler | `hidden_layer_sizes` in {(64,), (128,), (64, 32)}, `alpha` in {1e-4, 1e-3, 1e-2}, `activation` in {relu, tanh} |
| Support Vector Machine (SVM) | StandardScaler | `kernel` = linear, `C` in {1, 10} |

## Methodology

1. Load MNIST with `fetch_openml` (70,000 images, 784 features each), with pixel values scaled to [0, 1].
2. For speed (`FAST = True`), take a stratified subset of **10,000 images**, then split it into **train (5,040) / validation (1,960) / test (3,000)** sets, stratified by digit.
3. Scale the features inside a scikit-learn **Pipeline** (see the table above), so no information from the validation or test data leaks into training.
4. Tune each model's hyperparameters with **GridSearchCV**.
5. Compare the tuned models on the **validation set** and pick the best one.
6. Retrain the chosen model on train + validation and report its final performance once, on the **test set**.

## Results

| Model | Best hyperparameters | Validation accuracy |
|-------|----------------------|--------------------:|
| KNN   | k = 3, distance weighting, euclidean | **94.14%** |
| MLP   | one hidden layer of 128 units, relu, alpha = 0.01 | 93.88% |
| SVM   | linear kernel, C = 1 | 91.28% |

**Selected model: KNN**, with **94.57% accuracy on the held-out test set** (3,000 images). Only the selected model is evaluated on the test set, so the test data never influences model selection.

Per-digit results on the test set:
- Easiest digits: **0** (F1 0.980) and **6** (F1 0.972).
- Hardest digits: **9** (F1 0.907) and **8** (F1 0.920; recall 0.884).
- Most common confusions: **4 predicted as 9** (15 cases), **9 as 7** (9 cases), **8 as 5** (8 cases) and **8 as 1 or 9** (7 cases each).

The full classification report and confusion matrix are printed by `main.py`.

**Takeaways:**
- KNN and MLP are within 0.3 percentage points of each other on validation, so with this subset size the choice between them is not decisive.
- The linear SVM is clearly behind (about 3 points). This suggests the digit classes are not linearly separable in pixel space. A non-linear kernel (RBF) is the obvious next experiment.
- The errors are the visually similar pairs (4/9, 3/5/8, 7/9), as expected for handwritten digits.
- Results use a 10,000-image subset (`FAST = True`). Setting `FAST = False` trains on all 70,000 images and should improve the numbers, at the cost of a much longer run.

## Dataset

MNIST, loaded with `sklearn.datasets.fetch_openml`. Each image is 28x28 pixels, i.e. 784 numeric features, with a label from 0 to 9.

## How to run

```bash
git clone https://github.com/AlbertApostol04/MNIST_Model_Comparison.git
cd MNIST_Model_Comparison
pip install -r requirements.txt
python main.py
```

The first run downloads the dataset, and the grid search can take several minutes.

## Project structure

```
MNIST_Model_Comparison/
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Tech stack

Python, scikit-learn, NumPy, Matplotlib
