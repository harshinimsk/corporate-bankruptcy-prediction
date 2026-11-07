"""Train Logistic Regression, Random Forest and XGBoost models."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data_utils import DATA_DIR, MODEL_DIR, find_target_column, read_csv_safely, IDENTIFIER_CANDIDATES

DATA_FILE=DATA_DIR/"taiwanese_bankruptcy.csv"

def metric(fn,y,p):
    try:return float(fn(y,p))
    except Exception:return None

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}\nSave the UCI Taiwanese Bankruptcy CSV as data/taiwanese_bankruptcy.csv.")
    df=read_csv_safely(DATA_FILE)
    target=find_target_column(df)
    if target is None: raise ValueError("Target column 'Bankrupt?' was not found.")
    yraw=pd.to_numeric(df[target],errors="coerce")
    valid=yraw.isin([0,1])
    df=df.loc[valid].copy(); y=yraw.loc[valid].astype(int)
    excluded={target}|{c for c in IDENTIFIER_CANDIDATES if c in df.columns}
    X=df.drop(columns=list(excluded),errors="ignore").copy()
    for c in X.columns:X[c]=pd.to_numeric(X[c],errors="coerce")
    X=X.replace([np.inf,-np.inf],np.nan).dropna(axis=1,how="all")
    X=X.drop(columns=[c for c in X.columns if X[c].nunique(dropna=True)<=1])
    if y.nunique()!=2: raise ValueError("Target must contain both 0 and 1.")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)

    models={
      "logistic_regression":Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler()),("model",LogisticRegression(class_weight="balanced",max_iter=3000,random_state=42))]),
      "random_forest":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=300,class_weight="balanced_subsample",min_samples_leaf=2,random_state=42,n_jobs=-1))])
    }
    try:
        from xgboost import XGBClassifier
        scale=float((ytr==0).sum())/max(1,float((ytr==1).sum()))
        models["xgboost"]=Pipeline([("imputer",SimpleImputer(strategy="median")),("model",XGBClassifier(n_estimators=350,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,scale_pos_weight=scale,eval_metric="logloss",random_state=42,n_jobs=-1))])
    except ImportError as e:
        raise ImportError("XGBoost is required. Run: pip install xgboost") from e

    metrics={}
    for name,m in models.items():
        m.fit(Xtr,ytr); prob=m.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        metrics[name]={"accuracy":float(accuracy_score(yte,pred)),"precision":float(precision_score(yte,pred,zero_division=0)),
        "recall":float(recall_score(yte,pred,zero_division=0)),"f1":float(f1_score(yte,pred,zero_division=0)),
        "roc_auc":metric(roc_auc_score,yte,prob),"pr_auc":metric(average_precision_score,yte,prob),
        "confusion_matrix":confusion_matrix(yte,pred,labels=[0,1]).tolist(),"test_rows":int(len(yte)),"threshold":.5}

    MODEL_DIR.mkdir(exist_ok=True)
    for name,m in models.items():joblib.dump(m,MODEL_DIR/f"{name}.pkl")
    json.dump(list(X.columns),open(MODEL_DIR/"feature_columns.json","w",encoding="utf-8"),indent=2)
    json.dump(metrics,open(MODEL_DIR/"model_metrics.json","w",encoding="utf-8"),indent=2)
    json.dump({"source_file":DATA_FILE.name,"target_column":target,"rows_used":len(df),"feature_count":X.shape[1],"bankrupt_rows":int((y==1).sum()),"non_bankrupt_rows":int((y==0).sum()),"random_state":42,"test_size":.2,"models":["logistic_regression","random_forest","xgboost"]},open(MODEL_DIR/"training_info.json","w",encoding="utf-8"),indent=2)
    print("Training complete.")
    print(f"Rows: {len(df):,} | Features: {X.shape[1]}")
    for n,r in metrics.items(): print(f"{n}: F1={r['f1']:.3f} | ROC-AUC={r['roc_auc']:.3f} | PR-AUC={r['pr_auc']:.3f}")

if __name__=="__main__":main()
