# Customer Churn Prediction (Python, Scikit-learn, Streamlit)

Predicts which telecom customers are likely to leave, explains the main drivers, and serves predictions through an interactive web app.

**Dataset:** IBM Telco Customer Churn (7,043 customers, 20 features, 26.5% churn rate)

## What it does
- **Data quality checks:** duplicate IDs, text-typed `TotalCharges` converted to numeric, 11 blank values imputed with the median.
- **Pipeline:** median imputation + scaling for numeric features, one-hot encoding for categorical features, all inside a Scikit-learn `Pipeline` so there is no data leakage.
- **Models compared:** Logistic Regression vs Random Forest, tuned with 5-fold `GridSearchCV` (ROC-AUC), with class weights to handle the imbalance.
- **Evaluation:** stratified 80/20 split, reporting accuracy, precision, recall, F1 and ROC-AUC.
- **Explainability:** permutation importance to show business users what drives churn.
- **Streamlit app:** single-customer prediction with risk level and reasons, batch CSV scoring with download, and a model performance tab.

## Results (held-out test set)
| Model | ROC-AUC | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 0.841 | 0.783 | 0.615 |
| Random Forest (selected) | 0.842 | 0.781 | 0.629 |

Top churn drivers: contract type, tenure, internet service type, total charges, online security.
Month-to-month customers with short tenure are the highest-risk group.

## Run it
```bash
pip install -r requirements.txt
python train.py          # trains and saves model/
streamlit run app.py     # launches the app
```

## Project structure
```
data/        Telco-Customer-Churn.csv
train.py     cleaning, model comparison, tuning, export
app.py       Streamlit app
model/       saved pipeline, metrics, feature importance
```

## Possible next steps
Threshold tuning based on retention-offer cost, SHAP explanations, and gradient boosting.
