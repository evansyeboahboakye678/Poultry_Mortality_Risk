# Poultry Mortality Risk Prediction

## Project Overview

This project develops a machine learning model that estimates the likelihood of **high mortality** in poultry houses. The model uses each house's daily records (flock age, deaths, weather, feed, water, egg production, vaccination and health observations) to predict whether a high number of birds will die in the **next 7 days**.

The aim is to help poultry farm managers spot health risks early and act before losses become severe.

## Problem Statement

Poultry farms in Ghana lose birds to disease outbreaks (such as Newcastle disease, Gumboro and coccidiosis), heat stress and poor management. Many farms record daily data but only react after deaths have already risen.

This project explores how machine learning can turn routine farm records into an early warning of high mortality risk.

## Project Objective

**Predict mortality risk:** use machine learning to estimate the likelihood of high mortality in poultry houses and help managers identify potential health risks early.

Supporting objectives:

- Explore and understand daily poultry farm records.
- Identify patterns that come before high mortality.
- Engineer features that capture each flock's recent history.
- Develop and compare classification models.
- Address class imbalance during model training.
- Select and save the best model.

## Dataset Description

`Smart_Poultry_Farm_Daily_Records_-_CSV.csv` contains **1,420 daily records**: four poultry houses (A–D) of a layer farm in Greater Accra, from 1 December 2025 to 30 November 2026. The data is **simulated** but follows realistic Ghanaian seasons, breeds, prices and disease patterns.

The target variable is:

| Column | Description |
|---|---|
| `High Mortality` | 1 = high mortality in the next 7 days (0.75% or more of the flock dies, the "High" level of `Mortality Risk Next 7 Days`); 0 = not high. |

Other relevant original features include:

- `Age (weeks)`, `Stage`, `Breed`, `Opening Birds`
- `Mortality` (deaths today)
- `Temperature (°C)`, `Humidity (%)`, `Heat Index`, `Rainfall (mm)`, `Forecast Max Temperature Next 3 Days (°C)`, `Season`
- `Feed per Bird (g)`, `Water per Bird (ml)`, `Hen-Day Production (%)`
- `Days Since Last Vaccination`, `Health Observation`

## Data Preprocessing and Feature Engineering

- Missing values in `Deaths Next 7 Days` were filled with **0**, and missing values in `Mortality Risk Next 7 Days` with **"Low"**. These are the last 7 days of each flock, where the next 7 days were not yet recorded.
- The date column was converted to a date type, and the records were sorted in time order.
- Duplicates were checked: there is one record per house per day.

Feature engineering captured each flock's recent history, using only **previous** days so that no future information is used.

| Feature | Description |
|---|---|
| `Deaths Last 7 Days per 1,000 Birds` | Deaths in the last 7 days for every 1,000 birds. Shows whether deaths are already rising. |
| `Feed Ratio` | Today's feed per bird ÷ the average of the previous 7 days. Below 1 means the birds are eating less than usual. |
| `Water Ratio` | Today's water per bird ÷ the average of the previous 7 days. |
| `Is New Max Temperature` | 1 if today is hotter than any day of the previous week (a heat spike). |
| `Is Vaccination Overdue` | 1 if a scheduled vaccine has not yet been given. |
| `Disease Signs Seen` | 1 if the attendant reported disease signs (anything other than normal or heat stress). |
| `Is Young Chick` | 1 if the flock is under 4 weeks old. |

Missing values created by the history features (the first days of each flock) were filled with 0.

**Columns removed to prevent data leakage:** `Deaths Next 7 Days` and `Mortality Risk Next 7 Days` are calculated from the future deaths we are predicting. Identifiers (`House`, `Flock ID`), money columns and repeated columns were also removed.

## Model Development

The project follows a machine learning classification workflow:

1. Feature engineering and selection.
2. Identification of numerical and categorical features.
3. Exploratory data analysis (correlation matrix, histograms, box plots, IQR outlier check, target distribution).
4. Chronological splitting of the dataset: the first 80% of the timeline for training, the last 20% for testing.
5. Preprocessing: **MinMaxScaler** for numerical features (linear algorithms), **passthrough** for tree algorithms, and **One-Hot Encoding** for categorical features.
6. Handling class imbalance with **SMOTE** inside the training pipeline (training data only).
7. Training and evaluation of five classification algorithms from our class files: Logistic Regression, SGD Classifier, Decision Tree, Random Forest and LightGBM.
8. An overfitting check (training score vs test score), followed by a simplified Decision Tree (`max_depth=4`, `min_samples_leaf=20`).

## Model Evaluation

Only about **8%** of house-days are high mortality, so the models were judged mainly on **how many outbreaks they caught (recall)**, together with precision and F1-score for the high-mortality class, not on accuracy alone.

- **Recall:** of all the real high-mortality weeks, how many did the model catch? (Like a smoke alarm: how many real fires did it ring for?)
- **Precision:** of all the model's alarms, how many were right?
- **F1-score:** one number that balances recall and precision.
- **Confusion Matrix:** outbreaks caught, outbreaks missed, false alarms and correct "normal" calls.

Results on the test months (19 Sep – 30 Nov 2026, never seen in training; 25 high-mortality days):

| Algorithm | Outbreaks caught (of 25) | False alarms | Recall | Precision | F1-score | Training F1 |
|---|---|---|---|---|---|---|
| Logistic Regression | 20 | 17 | 0.80 | 0.54 | 0.65 | 0.67 |
| SGD Classifier | 20 | 18 | 0.80 | 0.53 | 0.63 | 0.48 |
| Decision Tree | 20 | 14 | 0.80 | 0.59 | 0.68 | 1.00 (memorises) |
| Random Forest | 18 | 11 | 0.72 | 0.62 | 0.67 | 1.00 (memorises) |
| LightGBM | 18 | 11 | 0.72 | 0.62 | 0.67 | 1.00 (memorises) |
| **Decision Tree (simplified)** | **22** | 25 | **0.88** | 0.47 | 0.61 | 0.73 |

## Selected Model: Decision Tree (simplified)

Missing a real outbreak (birds die, eggs drop, disease spreads) costs far more than a false alarm (a quick check by the attendant or vet). Recall was therefore the first priority:

- It catches **22 of the 25 high-mortality days (88%)**, the most of all the models, and misses only 3.
- It **does not memorise** the training data: its training and test scores are close, while the full Decision Tree, Random Forest and LightGBM scored a perfect 1.00 on training data.
- It is the **easiest to explain**: it is just four levels of yes/no questions, drawn as a picture in the notebook. Its most important features are **disease signs seen** (about half of the decision), **flock age** and **days since the last vaccination**.
- The trade-off is more false alarms: about 1 in 2 alerts is a real outbreak.

The model is saved as `model_poultry.joblib` (the whole pipeline: preprocessing, SMOTE and the classifier).

## Streamlit Application

`app.py` is an interactive web app built on the saved model, in the same orange and nude colour theme as the notebook.

| Page | What it shows |
|---|---|
| **Overview** | KPIs (birds alive, deaths, death rate, days flagged HIGH RISK), daily deaths with a 7-day average, death rate by house, causes of death, HIGH-RISK days per month, and warning signs vs the model's alerts |
| **Risk Alerts** | A card for every house on the latest day (HIGH RISK or Not high, the chance, why, and what to do), plus a downloadable table of every HIGH-RISK alert |
| **House Monitor** | One house: deaths per day coloured by the model's alert, feed and water compared with last week, and the last 14 records |
| **Check a House** | A form to type in one house's records (with ready-made examples) and get an instant risk check |
| **Model Performance** | Outbreaks caught, recall, precision and false alarms on the test months, a confusion matrix, feature importance and the decision tree drawn in plain words |

**Filters (sidebar):** date range, house, model alert (all / HIGH RISK only / Not high only), breed, stage and season, plus an **alert threshold** slider. You can also upload your own daily records (CSV or Excel).

Run it from the project folder (conda environment active):

```bash
python -m pip install streamlit streamlit-option-menu altair openpyxl
python -m streamlit run app.py
```

## Limitations and Recommendations

- The data is simulated. Retrain the model on real farm records before use.
- The test period contains only 25 high-mortality days, so the scores can change noticeably with more data.
- Keep accurate daily records of health observations, vaccination dates, feed and water. These are the model's strongest signals.

## Technologies Used

- **Python** – Programming language.
- **Pandas** – Data manipulation and analysis.
- **Matplotlib** – Data visualisation.
- **Seaborn** – Exploratory data visualisation.
- **Scikit-learn** – Machine learning and preprocessing.
- **Imbalanced-learn** – Handling class imbalance using SMOTE.
- **LightGBM** – Gradient boosting algorithm (compared).
- All charts use one warm orange and nude colour theme, with a plain-language explanation under each chart.
- **Joblib** – Saving and loading the model.
- **Jupyter Notebook / VS Code** – Development environment (conda environment).

## How to Run

```bash
conda activate go8
python -m pip install pandas matplotlib seaborn scikit-learn imbalanced-learn lightgbm joblib
```

Open `Poultry Mortality Risk Model.ipynb`, select the conda environment as the kernel, and run all cells. The notebook saves `model_poultry.joblib` in the project folder.

## Project Structure

```text
poultry-mortality-risk/

├── .streamlit/
│   └── config.toml                      (app colour theme)
├── Smart_Poultry_Farm_Daily_Records_-_CSV.csv
├── Poultry Mortality Risk Model.ipynb
├── model_poultry.joblib                 (created by the notebook)
├── app.py
├── requirements.txt
└── README.md
```
