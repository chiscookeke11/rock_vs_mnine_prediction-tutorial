# Rock vs. Mine Prediction Tutorial

A beginner-friendly machine learning tutorial that predicts whether a sonar return is from a **rock** (`R`) or a **mine** (`M`). The project uses the classic Sonar dataset, where each example contains 60 numeric signal-energy features collected at different frequency bands.

## Project Overview

This repository demonstrates an end-to-end binary classification workflow:

1. Load sonar signal data from a CSV file.
2. Separate the 60 numeric feature columns from the target label.
3. Train a scikit-learn `LogisticRegression` classifier.
4. Save the trained model for reuse.
5. Save the feature-column order needed at prediction time.

The implementation is intentionally compact so it can be used as a tutorial for learning the basic structure of a supervised machine learning project.

## Repository Contents

| Path | Description |
| --- | --- |
| `sample_data/Copy of sonar data.csv` | The Sonar dataset used for training and evaluation. It contains 208 rows, 60 numeric feature columns, and one label column. |
| `rock_vs_mine_prediction.pkl` | Serialized scikit-learn `LogisticRegression` model artifact. |
| `rock_vs_mine_prediction.json` | Serialized list of feature column indexes (`0` through `59`) used to keep prediction input ordered correctly. |
| `rock_vs_mine_prediction.ipynb` | Serialized feature-column list currently stored with an `.ipynb` extension. Despite the filename, this file is not a standard Jupyter notebook JSON document in the current repository state. |
| `README.md` | Project documentation. |

## Dataset

The dataset has the following structure:

- **Rows:** 208 sonar observations
- **Feature columns:** 60 numeric columns
- **Target column:** final column
- **Labels:**
  - `R` = rock
  - `M` = mine
- **Class distribution in the included CSV:**
  - `M`: 111 examples
  - `R`: 97 examples

Each feature is a floating-point value representing sonar signal energy in a frequency band. The goal is to learn a mapping from the 60-dimensional signal vector to one of the two labels.

## Implementation Details

The saved model artifact indicates that the implementation uses:

- **Model type:** `sklearn.linear_model.LogisticRegression`
- **Penalty:** L2 regularization
- **Solver:** `lbfgs`
- **Maximum iterations:** 100
- **Number of input features:** 60
- **Classes:** `M`, `R`

Logistic regression is a good tutorial model because it is simple, fast, and interpretable. For this binary classification problem, it learns a weighted combination of the 60 sonar features and converts that score into class probabilities.

## Recommended Environment

Use Python 3.10+ with the following packages:

```bash
pip install numpy pandas scikit-learn joblib jupyter
```

If you only want to load the saved model and make predictions, the core dependencies are:

```bash
pip install numpy scikit-learn joblib
```

## How to Use the Dataset

Example code for loading the CSV:

```python
import pandas as pd

sonar_data = pd.read_csv("sample_data/Copy of sonar data.csv", header=None)

X = sonar_data.drop(columns=60, axis=1)
y = sonar_data[60]

print(X.shape)  # (208, 60)
print(y.value_counts())
```

## Example Training Workflow

The following script shows the expected training flow for this project:

```python
import json
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Load data
sonar_data = pd.read_csv("sample_data/Copy of sonar data.csv", header=None)

# Split features and labels
X = sonar_data.drop(columns=60, axis=1)
y = sonar_data[60]

# Create a reproducible train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.1,
    stratify=y,
    random_state=1,
)

# Train model
model = LogisticRegression(max_iter=100)
model.fit(X_train, y_train)

# Evaluate model
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

print("Training accuracy:", accuracy_score(y_train, train_predictions))
print("Test accuracy:", accuracy_score(y_test, test_predictions))
print(classification_report(y_test, test_predictions))

# Save model and feature order
joblib.dump(model, "rock_vs_mine_prediction.pkl")
with open("rock_vs_mine_prediction.json", "w", encoding="utf-8") as file:
    json.dump(list(X.columns), file)
```

## Making Predictions with the Saved Model

Use the saved `.pkl` model and the saved feature-column list to make predictions from a new 60-value sonar input. The `feature_columns` value is loaded to document the expected order and can be used for validation in a larger prediction function:

```python
import joblib
import numpy as np
import pickle

model = joblib.load("rock_vs_mine_prediction.pkl")

# In the current repository state, this file is a pickled Python list
# even though it has a .json extension.
with open("rock_vs_mine_prediction.json", "rb") as file:
    feature_columns = pickle.load(file)

sample_input = [
    0.0200, 0.0371, 0.0428, 0.0207, 0.0954, 0.0986, 0.1539, 0.1601,
    0.3109, 0.2111, 0.1609, 0.1582, 0.2238, 0.0645, 0.0660, 0.2273,
    0.3100, 0.2999, 0.5078, 0.4797, 0.5783, 0.5071, 0.4328, 0.5550,
    0.6711, 0.6415, 0.7104, 0.8080, 0.6791, 0.3857, 0.1307, 0.2604,
    0.5121, 0.7547, 0.8537, 0.8507, 0.6692, 0.6097, 0.4943, 0.2744,
    0.0510, 0.2834, 0.2825, 0.4256, 0.2641, 0.1386, 0.1051, 0.1343,
    0.0383, 0.0324, 0.0232, 0.0027, 0.0065, 0.0159, 0.0072, 0.0167,
    0.0180, 0.0084, 0.0090, 0.0032,
]

input_array = np.asarray(sample_input).reshape(1, -1)
prediction = model.predict(input_array)[0]

if prediction == "R":
    print("The object is likely a rock.")
else:
    print("The object is likely a mine.")
```

> **Important:** the model expects exactly 60 numeric values in the same order as the training columns. Passing fewer values, extra values, strings, or values in a different order can produce errors or unreliable predictions.

## Suggested Project Workflow

For learners extending this tutorial, a clear workflow is:

1. Inspect the dataset with `.head()`, `.shape`, `.describe()`, and `.value_counts()`.
2. Split the data into features (`X`) and labels (`y`).
3. Use `train_test_split` with a fixed `random_state` for reproducibility.
4. Train `LogisticRegression`.
5. Evaluate on both training and test data.
6. Save the model with `joblib.dump`.
7. Load the model and test prediction on a single sonar sample.

## Possible Improvements

This tutorial can be expanded with:

- A standard Jupyter notebook saved as valid notebook JSON.
- A `requirements.txt` or `pyproject.toml` file for reproducible installation.
- A training script such as `train.py`.
- A prediction script or small web app.
- Cross-validation for more reliable metrics on the small dataset.
- Feature scaling with `StandardScaler`.
- Model comparison against SVM, random forest, k-nearest neighbors, or gradient boosting.
- Confusion matrix and ROC-AUC evaluation.
- Automated tests for model loading and input validation.

## Notes About the Current Artifacts

Two files in this repository are binary serialized Python objects:

- `rock_vs_mine_prediction.pkl`
- `rock_vs_mine_prediction.json`

Although the second file uses a `.json` extension, it is currently stored as a pickled Python list rather than plain JSON text. If you want it to be human-readable JSON, regenerate it with `json.dump(list(X.columns), file)` as shown above.

Similarly, `rock_vs_mine_prediction.ipynb` is currently a pickled list of feature indexes rather than a standard notebook document. To make it usable in Jupyter, recreate or resave it as a real `.ipynb` notebook.

## Disclaimer

This project is for educational purposes. It should not be used as a real-world mine-detection system without rigorous validation, calibration, operational testing, and domain expert review.
