# MNIST Model Comparison

Comparison of three classical Machine Learning models on the MNIST handwritten-digit dataset, using a clean train / validation / test workflow in scikit-learn.

**Goal:** classify 28x28 grayscale images into one of 10 classes (digits 0-9) and find out which model generalizes best.

## Models compared

| Model | Tuned hyperparameters |
|-------|-----------------------|
| K-Nearest Neighbors (KNN) | number of neighbors, weighting |
| Multi-Layer Perceptron (MLP) | hidden layer sizes, learning rate, regularization |
| Support Vector Machine (SVM) | kernel, C, gamma |

*(Adjust the hyperparameter column to match what you pass to GridSearchCV in `main.py`.)*

## Methodology

1. Load MNIST with `fetch_openml` (70,000 images, 784 features each).
2. Split the data into **train / validation / test** sets.
3. Scale the features (`StandardScaler`) inside a scikit-learn **Pipeline**, so no information from the validation or test data leaks into training.
4. Tune each model's hyperparameters with **GridSearchCV**.
5. Compare the tuned models on the **validation set** and pick the best one.
6. Report the final performance of the chosen model once, on the **test set**.

## Results

| Model | Validation accuracy | Test accuracy |
|-------|--------------------:|--------------:|
| KNN   | XX.X% | XX.X% |
| MLP   | XX.X% | XX.X% |
| SVM   | XX.X% | XX.X% |

**Best model:** XXX, with XX.X% test accuracy.

The final model is also evaluated with a classification report (precision, recall, F1 per digit) and a confusion matrix.

**Takeaways:** *(write 2-3 sentences, for example: which digits were confused most often, how the models differ in training time, and what trade-off you would make in practice.)*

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
