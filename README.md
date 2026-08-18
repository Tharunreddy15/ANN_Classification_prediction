# Customer Churn Prediction using Artificial Neural Networks

A binary classification model built with TensorFlow/Keras to predict customer churn for a retail bank, using structured customer attributes such as credit score, geography, age, balance, and account activity.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Future Improvements](#future-improvements)

## Overview

Customer churn is a major cost driver for subscription-based and banking businesses. This project trains a feedforward Artificial Neural Network to classify whether a customer is likely to leave the bank (`Exited`), based on 10,000 customer records and 13 features. The notebook covers the full pipeline from raw data to a trained, evaluated, and serialized model.

## Dataset

The project uses the widely-used [Churn Modelling dataset](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling) (10,000 rows, 14 columns).

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| Geography | Country (France, Spain, Germany) |
| Gender | Customer gender |
| Age | Customer age |
| Tenure | Years with the bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products held |
| HasCrCard | Whether the customer holds a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Estimated annual salary |
| **Exited** | **Target** — 1 if the customer churned, 0 otherwise |

> The raw CSV is not included in this repository. Download it from Kaggle and place it in the project root before running the notebook.

## Methodology

1. **Data preparation** — dropped non-predictive identifier columns (`RowNumber`, `CustomerId`, `Surname`); one-hot encoded `Geography` and `Gender`.
2. **Train/test split** — 80/20 split with a fixed random seed for reproducibility.
3. **Feature scaling** — standardized all features using `StandardScaler`, fit on the training set only.
4. **Model training** — trained the network with the Adam optimizer and early stopping on validation loss to prevent overfitting.
5. **Evaluation** — assessed performance on the held-out test set using a confusion matrix and accuracy score.

## Model Architecture

A fully connected feedforward network implemented in Keras:

| Layer | Units | Activation |
|---|---|---|
| Input | 11 | ReLU |
| Hidden 1 | 7 | ReLU |
| Hidden 2 | 6 | ReLU |
| Output | 1 | Sigmoid |

**Training configuration:**
- Optimizer: Adam (learning rate = 0.01)
- Loss: Binary cross-entropy
- Batch size: 10
- Epochs: up to 1000, with early stopping (monitor = `val_loss`, patience = 20)

## Results

| Metric | Value |
|---|---|
| Test accuracy | **84.5%** |
| Confusion matrix | `[[1476, 119], [191, 214]]` |

Training/validation accuracy and loss curves across epochs are plotted in the notebook to check for overfitting.

## Tech Stack

- **Language:** Python 3.12
- **Modeling:** TensorFlow / Keras
- **Data handling:** Pandas, NumPy
- **Preprocessing & metrics:** scikit-learn
- **Visualization:** Matplotlib

## Project Structure

```
.
├── ANN_Classification.ipynb   # Full pipeline: preprocessing → model → training → evaluation
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## Getting Started

```bash
# Clone the repository
git clone https://github.com/Tharunreddy15/customer-churn-ann.git
cd customer-churn-ann

# Install dependencies
pip install -r requirements.txt

# Add the dataset (download from Kaggle, see Dataset section above)
# then place Churn_Modelling.csv in the project root

# Launch the notebook
jupyter notebook ANN_Classification.ipynb
```

## Future Improvements

- Save the trained model with `model.save()` (Keras native format) instead of `pickle`, for better portability across TensorFlow versions.
- Add hyperparameter tuning (e.g. Keras Tuner or Optuna) for layer sizes, learning rate, and batch size.
- Address class imbalance in the target variable (e.g. class weighting or SMOTE).
- Add ROC-AUC and precision/recall reporting alongside accuracy.
- Wrap the trained model in a simple Streamlit or FastAPI interface for interactive predictions.
