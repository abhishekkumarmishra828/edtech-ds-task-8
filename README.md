# Edutech Solution Data Science Internship - Task 8

## Task

Task 8 ka topic hai **Random Forest**. PDF ke according Breast Cancer Dataset par ye steps complete karne the:

- Ensemble of trees implement karna
- Random Forest vs Decision Tree performance compare karna
- Feature importance analyze karna
- Ensemble model submit karna
- Accuracy comparison report submit karna

## Dataset

Dataset file:

```text
data/breast_cancer.csv
```

Target column:

```text
diagnosis
```

Class labels:

- `B` = benign
- `M` = malignant

Model ke liye target encoding:

- benign = `0`
- malignant = `1`

## Files

```text
README.md
random_forest_breast_cancer.py
requirements.txt
data/breast_cancer.csv
outputs/ensemble_model_summary.json
outputs/accuracy_comparison_report.csv
outputs/accuracy_comparison_report.txt
outputs/feature_importance.csv
outputs/feature_importance.svg
outputs/random_forest_predictions.csv
outputs/task8_random_forest_report.txt
```

## How I Completed The Task

### 1. Loaded Dataset

```python
df = pd.read_csv("data/breast_cancer.csv")
```

### 2. Encoded Target

```python
df["diagnosis_binary"] = df["diagnosis"].map({"B": 0, "M": 1})
```

### 3. Selected Features And Target

Features:

```text
radius_mean
texture_mean
perimeter_mean
area_mean
smoothness_mean
compactness_mean
concavity_mean
```

Target:

```text
diagnosis_binary
```

### 4. Checked Missing Values

```python
df.isnull().sum()
```

The dataset has no missing values.

### 5. Split Data Into Train And Test Sets

The dataset was split into:

- 80% training data
- 20% testing data

### 6. Built Baseline Decision Tree

A single Gini-based decision tree was trained as the baseline model.

This gives a comparison point for Random Forest.

### 7. Built Random Forest Ensemble

Random Forest was implemented as an ensemble of many decision trees.

Important settings:

```text
n_trees = 25
max_depth = 4
max_features_per_split = sqrt(number_of_features)
```

Each tree was trained on a bootstrap sample. At each split, only a random subset of features was considered.

### 8. Compared Random Forest Vs Decision Tree

Comparison output:

```text
outputs/accuracy_comparison_report.csv
outputs/accuracy_comparison_report.txt
```

Metrics include:

- accuracy
- precision
- recall
- F1-score

### 9. Analyzed Feature Importance

Feature importance output:

```text
outputs/feature_importance.csv
outputs/feature_importance.svg
```

Feature importance was calculated using impurity reduction from tree splits across the forest.

### 10. Saved Ensemble Model

Model summary:

```text
outputs/ensemble_model_summary.json
```

This file includes:

- number of trees
- features used
- target column
- model metrics
- feature importance
- tree structures

## Key Analysis Summary

- Random Forest is an ensemble learning algorithm.
- It builds multiple decision trees and combines their predictions.
- Bagging reduces variance by training trees on bootstrap samples.
- Random feature selection makes trees less similar to each other.
- Feature importance helps identify which measurements contribute most to prediction.
- The comparison report shows Decision Tree and Random Forest performance side by side.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python random_forest_breast_cancer.py
```

Generated outputs:

```text
outputs/ensemble_model_summary.json
outputs/accuracy_comparison_report.csv
outputs/accuracy_comparison_report.txt
outputs/feature_importance.csv
outputs/feature_importance.svg
outputs/random_forest_predictions.csv
outputs/task8_random_forest_report.txt
```

## Interview Questions And Answers

### 1. What is Bagging?

Bagging stands for Bootstrap Aggregating.

It is an ensemble technique where multiple models are trained on different bootstrap samples of the training dataset.

A bootstrap sample is created by randomly sampling rows with replacement.

In classification, predictions from multiple models are combined using majority voting.

Benefits of bagging:

- reduces variance
- makes model more stable
- reduces overfitting compared with a single decision tree
- improves generalization

Random Forest uses bagging by training many decision trees on different bootstrap samples.

### 2. How does Random Forest select features?

Random Forest does not consider all features at every split.

At each split, it randomly selects a subset of features and finds the best split only from that subset.

This is important because:

- it makes trees less correlated
- it increases diversity among trees
- it improves ensemble performance
- it helps reduce overfitting

For classification, a common choice is:

```text
max_features = sqrt(total number of features)
```

In this task, only a subset of features was considered at each split.

### 3. What is Random Forest?

Random Forest is an ensemble machine learning algorithm made of many decision trees.

Each tree gives a prediction. For classification, the final prediction is selected by majority vote.

It is called a forest because it contains many trees.

### 4. Why is Random Forest better than a single Decision Tree?

A single decision tree can overfit the training data.

Random Forest reduces overfitting by:

- training many trees
- using bootstrap samples
- using random feature selection
- averaging or voting predictions

This usually improves stability and accuracy.

### 5. What is feature importance?

Feature importance tells how useful each feature was for making predictions.

In tree-based models, feature importance can be calculated from the impurity reduction caused by splits.

A feature with high importance helped the model separate classes more effectively.

## Submission Notes

Create a new GitHub repository for Task 8 and upload:

- `README.md`
- `random_forest_breast_cancer.py`
- `requirements.txt`
- `data/breast_cancer.csv`
- `outputs/ensemble_model_summary.json`
- `outputs/accuracy_comparison_report.csv`
- `outputs/accuracy_comparison_report.txt`
- `outputs/feature_importance.csv`
- `outputs/feature_importance.svg`
- `outputs/random_forest_predictions.csv`
- `outputs/task8_random_forest_report.txt`

Then paste the GitHub repository link in the given Google Form.
