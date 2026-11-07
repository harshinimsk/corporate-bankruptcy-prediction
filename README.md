# Bankruptcy Radar — Corporate Bankruptcy EWS

A student-level Streamlit project for **Explainable AI-Based Corporate Bankruptcy Prediction and Early Warning**.

### Models
- XGBoost
- Random Forest
- Logistic Regression

### Run in VS Code
Open the folder that directly contains `app.py`, then run:

```powershell
python -m pip install -r requirements.txt
python -m src.train
python -m streamlit run app.py
```

The ZIP includes the UCI training CSV, trained model files, and sample upload CSVs. Running `python -m src.train` will retrain and replace the model files using the included training data.

### Pages
1. **Dashboard** — project introduction, dataset overview, class balance and visual comparison of model metrics.
2. **Company Risk** — company probability, risk level, health score and financial indicators.
3. **Explainable AI** — feature importance and SHAP explanation for tree models.
4. **Early Warning** — high-risk and watchlist companies.

### CSV upload
The app uses CSV upload only. Each row is one company. `Company_Name` is optional and is only an identifier; it is not used by the model. The upload must contain the exact financial feature column names in `models/feature_columns.json`. The `Bankrupt?` target column is not required in the uploaded company CSV.

Ready-to-upload examples are in `sample_uploads/`:
- `sample_stable.csv`
- `sample_mixed.csv`
- `sample_distress.csv`

### Dataset and limitations
Dataset: Taiwanese Bankruptcy Prediction, UCI Machine Learning Repository. The included training set has 6,819 rows and 94 financial features after preprocessing; 220 records are bankrupt and 6,599 are non-bankrupt. This is an academic prototype. Predictions are estimates based on historical data, not financial advice or guarantees.

The health score is a simple project score based on the model probability, not a credit rating.
