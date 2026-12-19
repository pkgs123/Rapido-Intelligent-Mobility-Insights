import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from src.config import PROCESSED, MODELS, REPORTS

st.set_page_config(page_title="Rapido Mobility Insights",page_icon="🛵",layout="wide")
st.title("🛵 Rapido: Intelligent Mobility Insights")
st.caption("Ride patterns • cancellations • fare forecasting")
if not (PROCESSED/"bookings_clean.csv").exists():
    st.warning("Run `uv run python -m src.prepare_data` and `uv run python -m src.train_models` first.")
    st.stop()
b=pd.read_csv(PROCESSED/"bookings_clean.csv")
c=pd.read_csv(PROCESSED/"customers_clean.csv")
d=pd.read_csv(PROCESSED/"drivers_clean.csv")
l=pd.read_csv(PROCESSED/"location_demand_clean.csv")
tab1,tab2,tab3,tab4=st.tabs(["Overview & EDA","Risk predictions","Fare estimator","Model performance"])
with tab1:
    st.subheader("Business snapshot")
    total=len(b); cancel=(b.booking_status=="Cancelled").mean()
    completed=(b.booking_status=="Completed").mean()
    incomplete=(b.booking_status=="Incomplete").mean()
    cols=st.columns(4)
    for col,label,val in zip(cols,["Bookings","Cancellation rate","Completion rate","Incomplete rate"],
                             [f"{total:,}",f"{cancel:.1%}",f"{completed:.1%}",f"{incomplete:.1%}"]):
        col.metric(label,val)
    st.subheader("Ride volume by hour")
    hourly=b.groupby("hour_of_day").size().reset_index(name="rides")
    st.plotly_chart(px.bar(hourly,x="hour_of_day",y="rides",title="Bookings by hour"),use_container_width=True)
    st.subheader("Cancellation patterns")
    city=b.groupby("city").booking_status.apply(lambda s:(s=="Cancelled").mean()).reset_index(name="cancellation_rate")
    st.plotly_chart(px.bar(city,x="city",y="cancellation_rate",title="Cancellation rate by city",text_auto=".1%"),use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.plotly_chart(px.scatter(b.sample(min(5000,len(b)),random_state=42),x="ride_distance_km",y="booking_value",
                                   color="vehicle_type",title="Distance vs booking value"),use_container_width=True)
    with right:
        st.plotly_chart(px.histogram(b,x="booking_status",color="booking_status",title="Booking outcomes"),use_container_width=True)
    st.subheader("Traffic and weather vs cancellation")
    traffic=b.groupby("traffic_level").booking_status.apply(lambda s:(s=="Cancelled").mean()).reset_index(name="rate")
    weather=b.groupby("weather_condition").booking_status.apply(lambda s:(s=="Cancelled").mean()).reset_index(name="rate")
    left,right=st.columns(2)
    left.plotly_chart(px.bar(traffic,x="traffic_level",y="rate",title="Cancellation by traffic"),use_container_width=True)
    right.plotly_chart(px.bar(weather,x="weather_condition",y="rate",title="Cancellation by weather"),use_container_width=True)
    st.subheader("Payment method")
    st.info("The supplied bookings.csv does not contain a payment-method column, so payment usage cannot be analysed from this dataset.")
with tab2:
    st.subheader("Customer cancellation risk")
    p=st.selectbox("Choose a customer",c.customer_id.astype(str).head(1000).tolist())
    if (MODELS/"customer_cancellation.joblib").exists():
        pack=joblib.load(MODELS/"customer_cancellation.joblib")
        row=c[c.customer_id.astype(str)==p].drop(columns=["customer_cancel_flag","customer_id"],errors="ignore")
        prob=pack["model"].predict_proba(row)[0]
        st.metric("Predicted cancellation risk",f"{prob[1]:.1%}")
        st.progress(float(prob[1]))
        st.caption("This is a customer-level historical risk estimate, not a guarantee for an individual booking.")
    st.subheader("Driver reliability")
    show=d[["driver_id","driver_city","vehicle_type","acceptance_rate","delay_rate","driver_reliability_score","avg_driver_rating"]].copy()
    st.dataframe(show.sort_values("driver_reliability_score",ascending=False).head(20),use_container_width=True)
    st.subheader("Demand allocation hints")
    st.write("Prioritize available drivers in locations and hours with high request volume and elevated wait time.")
    st.dataframe(l.sort_values(["total_requests","avg_wait_time_min"],ascending=[False,False]).head(15),use_container_width=True)
with tab3:
    st.subheader("Fare prediction")
    if not (MODELS/"fare_regression.joblib").exists():
        st.warning("Train the models first.")
    else:
        pack=joblib.load(MODELS/"fare_regression.joblib")
        with st.form("fare_form"):
            a,bx,cx=st.columns(3)
            distance=a.number_input("Distance (km)",min_value=.1,value=5.0)
            duration=bx.number_input("Estimated duration (min)",min_value=1.0,value=20.0)
            city=cx.selectbox("City",sorted(b.city.dropna().unique()))
            vehicle=a.selectbox("Vehicle type",sorted(b.vehicle_type.dropna().unique()))
            traffic=bx.selectbox("Traffic",sorted(b.traffic_level.dropna().unique()))
            weather=cx.selectbox("Weather",sorted(b.weather_condition.dropna().unique()))
            hour=a.slider("Booking hour",0,23,18)
            surge=bx.number_input("Surge multiplier",min_value=1.0,max_value=5.0,value=1.0,step=.1)
            base= cx.number_input("Base fare",min_value=1.0,value=60.0)
            go=st.form_submit_button("Estimate fare")
        if go:
            sample=pd.DataFrame([{"city":city,"vehicle_type":vehicle,"traffic_level":traffic,
                "weather_condition":weather,"ride_distance_km":distance,"estimated_ride_time_min":duration,
                "hour_of_day":hour,"surge_multiplier":surge,"base_fare":base,
                "day_of_week":"Friday","is_weekend":0,"rush_hour_flag":int(hour in [7,8,9,17,18,19,20]),
                "long_distance_flag":int(distance>=15),"is_holiday":0}])
            # Align to training feature schema; use defaults for other supported training columns.
            for f in pack["features"]:
                if f not in sample.columns:
                    sample[f]=0
            sample=sample[pack["features"]]
            pred=float(pack["model"].predict(sample)[0])
            st.success(f"Estimated booking value: ₹{pred:,.2f}")
with tab4:
    st.subheader("Evaluation metrics")
    path=REPORTS/"metrics.json"
    if path.exists():
        metrics=json.loads(path.read_text())
        for name,m in metrics.items():
            st.markdown(f"**{name.replace('_',' ').title()}**")
            if "accuracy" in m:
                st.write({k:m.get(k) for k in ["accuracy","f1_weighted","roc_auc"] if k in m})
                st.write("Confusion matrix (rows = actual, columns = predicted):")
                st.dataframe(pd.DataFrame(m["confusion_matrix"],index=m["labels"],columns=m["labels"]))
            else:
                st.write({k:m.get(k) for k in ["rmse","mae","r2","rmse_pct_of_mean"] if k in m})
    else: st.info("Train models to populate metrics.")
