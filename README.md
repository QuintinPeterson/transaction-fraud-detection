# Transaction fraud detection

Flags fraudulent credit card transactions and picks the cutoff that costs a bank the least.

![Dashboard](docs/dashboard.png)

## The problem

Only about 0.17% of the transactions are fraud, so a model can be 99.9% accurate and still miss a large share of it. Accuracy doesn't say much here. This project judges models by what their mistakes would cost instead:

- Missed fraud: $10,000
- False alarm: $50

These are assumptions, not real bank figures. You can change both in the dashboard.

## Results

Measured on 56,746 test transactions, 95 of them fraud:

| Model | Cutoff | Fraud caught | False alarms | Estimated loss |
|---|---|---|---|---|
| Logistic regression (starting point) | 0.5 | 55 of 95 | 10 | $400,500 |
| Logistic regression, tuned cutoff | 0.007 | 76 of 95 | 123 | $196,150 |
| Logistic regression + SMOTE | 0.5 | 83 of 95 | 1,482 | $194,100 |
| **Logistic regression + SMOTE, tuned cutoff** | **0.85** | **81 of 95** | **417** | **$160,850** |
| Random forest | 0.5 | 70 of 95 | 7 | $250,350 |
| Random forest, tuned cutoff | 0.03 | 79 of 95 | 230 | $171,500 |

The final model cuts the estimated loss by 60% compared with the starting point.

Moving the cutoff matters as much as SMOTE does. Plain logistic regression with a tuned cutoff costs about the same as SMOTE at the default 0.5.

## How it works

1. **Clean:** drop 1,081 duplicate rows, so the same transaction can't be in both training and test data.
2. **Split:** hold out 20% as a test set, keeping the fraud rate the same.
3. **Tune:** use 5-fold cross-validation on the training data to find each model's cheapest cutoff. Scaling and SMOTE happen inside each fold.
4. **Choose:** keep the model with the lowest cross-validation cost.
5. **Test:** measure on the test set, which isn't used to pick the cutoff or the model.

## Limits

- The test set has 95 frauds, so each extra miss adds $10,000. The gap between the top two models is only two missed frauds, which is too small to say one is clearly better.
- The best choice depends on the cost assumptions. If a missed fraud costs far less than $10,000, the cutoff and the ranking change.
- The data covers two days in 2013, and most features are anonymized, so it's hard to explain why a transaction was flagged.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py           # dashboard, works without the dataset
python -m pytest               # tests
```

To retrain, download the [dataset from Kaggle](https://www.kaggle.com/datasets/gzdekzlkaya/credit-card-fraud-detection-dataset), save it as `data/creditcard_fraud_detection.csv`, and run `python main.py`. It takes a few minutes.

## Files

```
main.py                      trains and compares the models, writes reports/
app.py                       Streamlit dashboard
src/preprocessing/clean.py   load data, drop duplicates
src/preprocessing/split.py   train/test split
src/models/build_models.py   the three models
src/models/cost.py           cost and cutoff calculations
tests/test_cost.py           tests for the cost calculations
reports/                     results the dashboard reads
```
