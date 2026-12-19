import sqlite3
import pandas as pd
import numpy as np
from src.config import RAW, PROCESSED, ROOT

def load():
    b = pd.read_csv(RAW / "bookings.csv")
    c = pd.read_csv(RAW / "customers.csv")
    d = pd.read_csv(RAW / "drivers.csv")
    l = pd.read_csv(RAW / "location_demand.csv")
    t = pd.read_csv(RAW / "time_features.csv")
    return b, c, d, l, t

def clean():
    b,c,d,l,t = load()
    # Standardize text columns and missing values
    for df in (b,c,d,l,t):
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype("string").str.strip()
    b["booking_date"] = pd.to_datetime(b["booking_date"], errors="coerce")
    b["booking_time"] = pd.to_timedelta(b["booking_time"].fillna("00:00:00").astype(str), errors="coerce")
    b["booking_datetime"] = b["booking_date"] + b["booking_time"]
    t["datetime"] = pd.to_datetime(t["datetime"], errors="coerce")
    # Numeric missing values: median; categorical missing values: explicit category
    for df in (b,c,d,l,t):
        for col in df.select_dtypes(include=np.number).columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(include=["object","string"]).columns:
            df[col] = df[col].fillna("Unknown")
    # Guard against invalid rates and build interpretable features
    b["fare_per_km"] = b["booking_value"] / b["ride_distance_km"].replace(0,np.nan)
    b["fare_per_min"] = b["booking_value"] / b["estimated_ride_time_min"].replace(0,np.nan)
    b["rush_hour_flag"] = b["hour_of_day"].isin([7,8,9,17,18,19,20]).astype(int)
    b["long_distance_flag"] = (b["ride_distance_km"] >= 15).astype(int)
    b["city_pair"] = b["pickup_location"].astype(str) + "_to_" + b["drop_location"].astype(str)
    b["booking_month"] = b["booking_datetime"].dt.month.fillna(0).astype(int)
    b["booking_weekday"] = b["booking_datetime"].dt.dayofweek.fillna(0).astype(int)
    # Reliability/loyalty scores are descriptive historical aggregates from supplied tables
    d["driver_reliability_score"] = (1-d["delay_rate"].clip(0,1))*0.6 + d["acceptance_rate"].clip(0,1)*0.4
    c["customer_loyalty_score"] = (c["completed_rides"] / c["total_bookings"].replace(0,np.nan)).fillna(0)
    for name,df in {"bookings":b,"customers":c,"drivers":d,"location_demand":l,"time_features":t}.items():
        df.to_csv(PROCESSED/f"{name}_clean.csv",index=False)
    # SQLite data mart
    db=ROOT/"rapido.db"
    with sqlite3.connect(db) as con:
        for name,df in {"bookings":b,"customers":c,"drivers":d,"location_demand":l,"time_features":t}.items():
            df.to_sql(name,con,if_exists="replace",index=False)
    return b,c,d,l,t

if __name__=="__main__":
    frames=clean()
    print("Cleaned rows:", [len(x) for x in frames])
    print("Saved processed CSVs and rapido.db")
