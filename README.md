# Why do telecom customers leave?

ISD211 Final Project: from raw data to predictive insights.

**Student:** Osama Adel Saber (20233772)

**Google Colab notebook:** https://colab.research.google.com/drive/1pStGUbqzilwWYZwK_hmWzCAK-j9SRWEu

**GitHub repository:** https://github.com/OsNamkey/telecom-churn-prediction

## The data
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data): 7,043 customers, 21 columns.
The notebook loads it from IBM's public GitHub copy.

## What we built
| Problem | Lecture model | Self-study model | Better one |
|---|---|---|---|
| Will the customer leave? | Logistic Regression (recall 0.80) | Random Forest (recall 0.74) | Very close; Logistic Regression for recall |
| Customer groups (4) | K-Means (silhouette 0.42) | Gaussian Mixture (silhouette 0.29) | K-Means |

## Folders
| Folder | Content |
|---|---|
| `Dataset/` | original, modified (with added errors), cleaned data and the error log |
| `Notebook/` | `project.ipynb` with all parts and outputs |
| `Models/` | four saved models and the preprocessing objects |
| `GUI/` | Streamlit app |
| `Prediction/` | `predict.py`, shared code and a sample input file |
| `Screenshots/` | charts, model evaluation, predictions |
| `Report.docx` | written report |

## How to run

**Notebook (Google Colab):** open `Notebook/project.ipynb` in Colab and choose *Runtime → Run all*. No local files are needed.

**On your computer** (Python 3.11), from the project folder:

```
pip install -r requirements.txt
streamlit run GUI/app.py
```

Predict with the saved models (no training):

```
python Prediction/predict.py                                  # type the values
python Prediction/predict.py Prediction/new_customers.csv     # use a file
```

To rebuild the models, run the whole notebook from inside `Notebook/`.
