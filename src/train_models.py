import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score,
                             classification_report)
from sklearn.inspection import permutation_importance
from src.config import PROCESSED, MODELS, REPORTS
from src.prepare_data import clean

RANDOM_STATE=42

def make_preprocessor(X):
    cats=X.select_dtypes(include=["object","string","category"]).columns.tolist()
    nums=[c for c in X.columns if c not in cats]
    return ColumnTransformer([
        ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),
        ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                         ("onehot",OneHotEncoder(handle_unknown="ignore", min_frequency=10))]),cats)
    ])

def fit_classifier(name, df, target, drop_cols, do_grid=False):
    X=df.drop(columns=[target]+drop_cols,errors="ignore")
    y=df[target]
    X=X.replace([np.inf,-np.inf],np.nan)
    strat=y if y.nunique()<20 else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=RANDOM_STATE,stratify=strat)
    pipe=Pipeline([("prep",make_preprocessor(Xtr)),("model",RandomForestClassifier(
        n_estimators=180,max_depth=14,min_samples_leaf=2,class_weight="balanced",n_jobs=-1,random_state=RANDOM_STATE))])
    if do_grid:
        grid=GridSearchCV(pipe,{"model__max_depth":[10,14,None],"model__min_samples_leaf":[1,2,4]},
                          cv=3,scoring="f1_weighted",n_jobs=-1)
        grid.fit(Xtr,ytr); model=grid.best_estimator_
        best_params=grid.best_params_
    else:
        model=pipe.fit(Xtr,ytr); best_params={}
    pred=model.predict(Xte)
    metrics={"accuracy":float(accuracy_score(yte,pred)),
             "f1_weighted":float(f1_score(yte,pred,average="weighted")),
             "confusion_matrix":confusion_matrix(yte,pred).tolist(),
             "labels":[str(x) for x in model.classes_],
             "classification_report":classification_report(yte,pred,output_dict=True,zero_division=0),
             "best_params":best_params}
    if y.nunique()==2:
        try: metrics["roc_auc"]=float(roc_auc_score(yte,model.predict_proba(Xte)[:,1]))
        except Exception: metrics["roc_auc"]=None
    joblib.dump({"model":model,"features":list(X.columns)},MODELS/f"{name}.joblib")
    return metrics

def fit_regressor(df):
    target="booking_value"
    # Fare is predicted from pre-confirmation signals only; excludes actual trip duration/outcome.
    drop=["booking_id","booking_date","booking_time","booking_datetime","booking_status",
          "incomplete_ride_reason","customer_id","driver_id","actual_ride_time_min",
          "booking_value","fare_per_km","fare_per_min","city_pair"]
    X=df.drop(columns=drop,errors="ignore").copy()
    y=df[target].copy()
    X=X.replace([np.inf,-np.inf],np.nan)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=RANDOM_STATE)
    pipe=Pipeline([("prep",make_preprocessor(Xtr)),("model",RandomForestRegressor(
        n_estimators=180,max_depth=16,min_samples_leaf=2,n_jobs=-1,random_state=RANDOM_STATE))])
    model=pipe.fit(Xtr,ytr); pred=model.predict(Xte)
    rmse=float(np.sqrt(mean_squared_error(yte,pred)))
    metrics={"rmse":rmse,"mae":float(mean_absolute_error(yte,pred)),
             "r2":float(r2_score(yte,pred)),"mean_actual_fare":float(yte.mean()),
             "rmse_pct_of_mean":float(rmse/yte.mean()*100)}
    joblib.dump({"model":model,"features":list(X.columns)},MODELS/"fare_regression.joblib")
    return metrics

def main():
    b,c,d,l,t=clean()
    # Join customer/driver history to each booking; exclude their target flags from ride outcome features.
    joined=b.merge(c,on="customer_id",how="left",suffixes=("","_customer"))
    joined=joined.merge(d,on="driver_id",how="left",suffixes=("","_driver"))
    # Target outcome model excludes target-derived/ post-trip columns and identity keys.
    outcome_drop=["booking_id","booking_date","booking_time","booking_datetime","booking_status",
      "incomplete_ride_reason","actual_ride_time_min","booking_value","fare_per_km","fare_per_min",
      "customer_id","driver_id","customer_cancel_flag","driver_delay_flag"]
    outcome=fit_classifier("ride_outcome",joined,"booking_status",outcome_drop)
    cancel_drop=["customer_id","customer_cancel_flag"]
    cancel=fit_classifier("customer_cancellation",c,"customer_cancel_flag",cancel_drop)
    delay_drop=["driver_id","driver_delay_flag"]
    delay=fit_classifier("driver_delay",d,"driver_delay_flag",delay_drop)
    fare=fit_regressor(b)
    metrics={"ride_outcome":outcome,"customer_cancellation":cancel,"driver_delay":delay,"fare_regression":fare}
    (REPORTS/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps({k:{a:v for a,v in m.items() if a not in ("confusion_matrix","classification_report")} for k,m in metrics.items()},indent=2))
    print("Models saved in models/ and metrics in reports/metrics.json")

if __name__=="__main__": main()
