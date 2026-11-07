"""Prediction helpers."""
from __future__ import annotations
import json, joblib, numpy as np, pandas as pd
from src.data_utils import MODEL_DIR, clean_feature_frame, IDENTIFIER_CANDIDATES

def load_model_and_columns(model_name="xgboost"):
    p=MODEL_DIR/f"{model_name}.pkl"; cp=MODEL_DIR/"feature_columns.json"
    if not p.exists() or not cp.exists(): raise FileNotFoundError("Model files are missing. Run python -m src.train first.")
    model=joblib.load(p); cols=json.load(open(cp,encoding="utf-8")); return model,cols

def predict_dataframe(df,model_name="xgboost"):
    model,cols=load_model_and_columns(model_name); X,missing=clean_feature_frame(df,cols)
    if missing: raise ValueError(f"Missing {len(missing)} required financial column(s): {', '.join(missing[:10])}{' ...' if len(missing)>10 else ''}")
    if X.empty: raise ValueError("CSV has no rows.")
    bad=int(X.isna().sum().sum())
    if bad: raise ValueError("Blank or non-numeric values found in required financial columns. Please correct the CSV.")
    prob=model.predict_proba(X)[:,1]
    out=df.copy().reset_index(drop=True)
    out["Bankruptcy_Probability"]=prob
    out["Risk_Level"]=pd.cut(prob,[-.000001,.20,.50,1.000001],labels=["Low","Medium","High"],include_lowest=True).astype(str)
    out["Financial_Health_Score"]=np.rint((1-prob)*100).astype(int)
    out["Early_Warning"]=np.where(prob>=.5,"High risk",np.where(prob>=.2,"Watchlist","Low risk"))
    if not any(c in out.columns for c in IDENTIFIER_CANDIDATES):out.insert(0,"Company_ID",[f"Company {i+1}" for i in range(len(out))])
    return out,X,model
