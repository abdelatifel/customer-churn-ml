# Customer Churn Prediction

[![tests](https://github.com/abdelatifel/customer-churn-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/abdelatifel/customer-churn-ml/actions/workflows/tests.yml)

Which customers of a telecom company are about to cancel their contract? I used the public IBM Telco dataset (7,043 customers, about 26.5% of them left) to find out, and to see how much a fancy model actually helps compared to a simple one.

Short answer: not much. The interesting part turned out to be *why* people leave, not which algorithm wins.

## What I did

1. **Cleaned the data.** `TotalCharges` is stored as text and is empty for 11 customers who joined that month. They haven't paid anything yet, so I set it to 0 instead of dropping them.
2. **Added a few features** that make sense for a phone/internet bill: number of add-on services, average monthly spend so far, whether the price went up compared to that average, and whether the customer is in their first year.
3. **Compared three models** with 5-fold cross-validation on the training set: logistic regression, random forest and XGBoost. Class weights handle the imbalance.
4. **Tuned XGBoost** with a 40-trial random search, still only on the training set.
5. **Evaluated once on a held-out 20% test set** (1,409 customers) that wasn't touched before this step.
6. **Explained the model with SHAP** to see which features push a prediction towards "will leave".

## Results

Test set, 1,409 customers:

| Model | ROC-AUC | PR-AUC | Recall | Precision | Churners in top 20% |
|---|---|---|---|---|---|
| Logistic regression | 0.841 | 0.627 | 0.791 | 0.499 | 48.9% |
| Random forest | 0.840 | 0.646 | 0.725 | 0.563 | 49.5% |
| XGBoost | 0.843 | 0.653 | 0.770 | 0.527 | 50.3% |
| XGBoost, tuned | **0.845** | **0.663** | **0.799** | 0.508 | **50.8%** |

The last column is the one I'd show a business person: if the company only calls the 20% of customers the model thinks are most at risk, it reaches about half of everyone who would actually leave. Calling people at random would reach 20%.

![ROC curves](reports/roc_curves.png)

### What I learned

- **The models are basically tied.** Tuned XGBoost is best, but only by 0.004 ROC-AUC over plain logistic regression, which is smaller than the spread between cross-validation folds (about ±0.01). With this kind of tabular data, I'd ship the logistic regression: it's just as good and much easier to explain.
- **The contract is everything.** Month-to-month customers are by far the most likely to leave, and customers on two-year contracts rarely do.
- **The first months are the risky ones.** Low tenure pushes the prediction strongly towards churn.
- **Fiber-optic customers leave more often**, and so do people paying by electronic check. Customers without online security or tech support also leave more. That looks like an opening for a retention offer.

![SHAP summary](reports/shap_summary.png)

Each dot is a customer. Red means a high value of that feature, and dots to the right push the prediction towards "will leave".

## Run it yourself

Everything runs on a normal laptop CPU in about 4 minutes.

```bash
git clone https://github.com/abdelatifel/customer-churn-ml.git
cd customer-churn-ml
pip install -e ".[dev]"
python -m churn.train      # downloads the data, trains, writes reports/
pytest                     # unit tests for cleaning and features
```

## Files

```
src/churn/data.py       download, cleaning, stratified split
src/churn/features.py   feature engineering + preprocessing pipeline
src/churn/train.py      cross-validation, tuning, test evaluation, plots, SHAP
reports/                metrics.json, ROC curves, SHAP plot, top features
tests/                  unit tests
```

## Limitations

This is one public dataset from one company, and a single train/test split. The 0.5 decision threshold isn't tuned to any real cost of losing a customer vs. the cost of a retention call. In practice you'd pick the threshold from those costs.
