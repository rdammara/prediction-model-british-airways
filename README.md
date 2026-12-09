# Predicting customer booking completion

A predictive model built for the British Airways Data Science job simulation on Forage (Task 2). It asks whether booking data can predict which customers complete a booking, and which variables drive that.

> Independent work on a job simulation. Not affiliated with or endorsed by British Airways.

## Result in brief

| | |
|---|---|
| Data | about 50,000 booking attempts, 14 columns, 15% completed |
| Main model | Random forest (300 trees, class-weighted) |
| ROC AUC, held-out test set | **0.77** |
| ROC AUC, 5-fold cross-validation (training set) | **0.78** (+/- 0.002) |
| Baseline (logistic regression) | 0.75 |
| Precision / recall at a 0.5 cutoff | 0.32 / 0.61 |
| Top-scored 10% of attempts complete | **42%** (vs 15% average) |
| Lowest-scored 10% complete | 1.5% |

**Booking country dominates.** Shuffling it cuts test AUC by 0.18, about ten times any other variable. Australia-origin attempts complete 5% of the time; Malaysia-origin attempts complete 34%.

![Completion rate by booking country](figures/completion_by_origin.png)
![Variable importance](figures/importance.png)

The model **ranks** attempts well but is not precise enough to call individual customers. Accuracy is a poor score here: always predicting "no" would be 85% accurate, so models are compared on ROC AUC, precision and recall.

## Method

1. **Explore:** class balance, category sizes, outliers, completion rate by variable.
2. **Prepare:** drop 719 exact duplicate rows; stratified 80/20 train/test split; cap `purchase_lead` and `length_of_stay` at the training 99th percentile; group origins and routes with under 300 training rows into "Other"; one-hot encode categories. All of this is learned from the training set only.
3. **Train:** logistic regression baseline and a random forest, both class-weighted.
4. **Evaluate:** test-set metrics, 5-fold cross-validation, precision/recall by cutoff, completion rate by score decile.
5. **Explain:** permutation importance on the test set (drop in ROC AUC when a variable is shuffled), plus a check of how much signal remains without country and route (AUC 0.69).

## Limitations

- Importance shows what the model relies on, not what causes a booking. Country probably stands in for things the data does not hold, such as price, currency or how well a market is served.
- The data does not say how attempts were sampled, so the 15% completion rate may not match real traffic.
- One-way and circle trips are about 1% of rows, so conclusions about them are weak.
- Suggested next step: add price and fare data to test whether country is a proxy for them, then pilot targeting with an A/B test.

## Run it

The dataset is not included in this repository. Download `customer_booking.csv` from the Forage British Airways Data Science simulation and put it in `data/`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab customer_booking_model.ipynb
```

The notebook runs top to bottom in a few minutes (the cross-validation and permutation importance steps take the longest). It uses a fixed random seed, so results should match the ones shown. Built with Python 3.13, pandas 3.0, scikit-learn 1.9.

## Files

```
customer_booking_model.ipynb   full analysis with outputs and charts
figures/                       charts used in this README
requirements.txt
data/                          put customer_booking.csv here (not committed)
```
