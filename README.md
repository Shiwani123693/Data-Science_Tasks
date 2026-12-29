# Data Science Projects: Slab 2 (Intermediate)
 
Three end-to-end machine learning projects covering classification, time-series forecasting and fraud detection.
 

 
## Task 1: E-Commerce Customer Churn Prediction
 
**Objective:** Predict which customers are likely to churn and identify the factors associated with churn.
 
**Data:** 5,630 customers and 20 columns, with a churn rate of 16.84%.
 
### Workflow
1. Checked duplicates, missing values and data types.
2. Explored churn across numerical and categorical features.
3. Engineered `OrdersPerTenure`, `SpendPerOrderProxy`, `HasComplaint` and `HasCouponUsed`.
4. Used a stratified 80/20 split, with imputation, scaling and encoding inside a pipeline.
5. Handled class imbalance with balanced class weights (Logistic Regression, Random Forest, Extra Trees).
6. Compared four models, then tuned Random Forest with 5-fold cross-validation.
 
### Model comparison (before tuning)
 
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Extra Trees | 0.979 | 0.983 | 0.889 | 0.934 | 0.997 |
| Random Forest | 0.979 | 0.988 | 0.884 | 0.933 | 0.998 |
| Gradient Boosting | 0.912 | 0.801 | 0.637 | 0.710 | 0.946 |
| Logistic Regression | 0.798 | 0.447 | 0.847 | 0.585 | 0.888 |
 
### Tuned Random Forest
 
Accuracy 0.965, precision 0.927, recall 0.863, F1 0.894, ROC-AUC 0.995. On 1,126 test customers it produced 164 true positives, 923 true negatives, 13 false positives and 26 false negatives.
 
The tuned model scored lower on the test set than the untuned Random Forest (F1 0.894 vs. 0.933).
 
### Key churn factors
Permutation importance ranked `Tenure` first, followed by `OrdersPerTenure`, `MaritalStatus`, `CashbackAmount`, `DaySinceLastOrder` and `Complain`.
 
### Recommendations
- Improve onboarding and offers for new customers.
- Resolve complaints quickly and collect regular feedback.
- Encourage repeat orders through loyalty programmes and personalised cashback.
- Monitor churn and test whether retention campaigns work.
 
### Limitations
- Results come from a single train-test split.
- Some category labels that appear to mean the same thing were not merged (`COD` / `Cash on Delivery`, `CC` / `Credit Card`, `Phone` / `Mobile Phone`, `Mobile` / `Mobile Phone`).
- Associations do not prove causation.
 
---
 
## Task 2: Time Series Sales Forecasting
 
**Objective:** Analyse historical sales and forecast the next six months.
 
**Data:** 9,800 Superstore transactions (January 2015 to December 2018), aggregated into 48 monthly totals.
 
### Workflow
1. Parsed dates and checked for missing values and duplicates.
2. Analysed trend, seasonality, moving averages and outliers (IQR method).
3. Created calendar, cyclical month, lag (1, 2, 3, 6, 12) and rolling-mean (3, 6, 12) features.
4. Split chronologically: 28 months for training and 8 for testing.
5. Compared Seasonal Naive, Linear Regression and Random Forest.
6. Produced a recursive six-month forecast.
 
### Model comparison (one-month-ahead)
 
| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| Linear Regression | 13,672.94 | 16,195.84 | 19.07% |
| Random Forest | 13,430.42 | 17,554.80 | 18.17% |
| Seasonal Naive | 18,312.77 | 21,215.94 | 25.47% |
 
Linear Regression was selected on RMSE. Random Forest was slightly better on MAE and MAPE.
 
### Forecast
 
| Month (2019) | Jan | Feb | Mar | Apr | May | Jun |
|--------------|-----|-----|-----|-----|-----|-----|
| Sales | 42,774 | 37,659 | 65,600 | 54,484 | 61,965 | 61,092 |
 
### Observations
- Annual sales dipped slightly in 2016, then rose in 2017 and 2018.
- November, December and September have the highest average sales. February and January have the lowest.
- November 2018 (117,938) was the highest month and the only IQR outlier.
 
### Limitations
- The data is small (28 training and 8 test months), so the model ranking may not be stable.
- Errors can accumulate in the recursive forecast. The test scores measure one-month-ahead accuracy, not six-month accuracy.
 
---
 
## Task 3: End-to-End Fraud Detection & Risk Analysis
 
**Objective:** Identify potentially fraudulent transactions and analyse the errors.
 
**Data:** 51,000 transactions and 12 columns, with a fraud rate of 4.92%. Removing 881 exact duplicates left 50,119 rows.
 
### Workflow
1. Explored fraud rates and numerical distributions.
2. Removed exact duplicates and excluded ID columns from the features.
3. Engineered cyclical hour features and a log-transformed amount.
4. Used a stratified 80/20 split with preprocessing inside pipelines.
5. Handled imbalance with class weights and sample weights.
6. Compared four models using ROC and precision-recall analysis, confusion matrices and decision thresholds.
 
### Model comparison
 
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Hist Gradient Boosting | 0.482 | 0.048 | 0.501 | 0.087 | 0.490 |
| Decision Tree | 0.565 | 0.048 | 0.418 | 0.086 | 0.494 |
| Logistic Regression | 0.512 | 0.046 | 0.450 | 0.083 | 0.487 |
| Random Forest | 0.951 | 0.000 | 0.000 | 0.000 | 0.496 |
 
### Error analysis
- At the 0.50 threshold, Hist Gradient Boosting missed 246 of 493 fraud cases and wrongly flagged 4,947 genuine transactions.
- Lowering the threshold catches more fraud but flags nearly every transaction.
- Random Forest's high accuracy is misleading because it detected no fraud.
 
### Feature importance
Random Forest ranked account age, transaction amount and recent transaction count highest. Because the model has no predictive skill, these should not be treated as reliable fraud indicators.
 
### Recommendations
- Do not deploy the current models.
- Verify the fraud labels.
- Collect richer data, such as merchant, device history and user spending behaviour.
- Validate improved models with cross-validation and newer transactions.
- Keep human review for flagged transactions.
 

 
