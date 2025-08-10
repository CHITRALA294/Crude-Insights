import streamlit as st
import pandas as pd
import pickle
from prophet import Prophet
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

# Load the Prophet model
@st.cache_resource
def load_model():
    model_path = 'prophet_refitted_model.pkl'
    try:
        with open(model_path, 'rb') as file:
            return joblib.load(file)
    except Exception as e:
        st.error(f"Error loading model with joblib: {e}")
        with open(model_path, 'rb') as file:
            return pickle.load(file)

prophet_model = load_model()

# Title of the app
st.title("📈 Prophet-Based 30-Day Forecast")

# Generate forecast
future = prophet_model.make_future_dataframe(periods=30)
forecast = prophet_model.predict(future)

# Display forecast data
st.subheader("Forecast Data for the Next 30 Days")
st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30))

# User selects a date to view predictions
st.subheader("Select a Date to View Prediction")
available_dates = forecast['ds'].dt.date.tolist()
selected_date = st.selectbox("Choose a date", available_dates)

# Display forecast for selected date
selected_forecast = forecast[forecast['ds'].dt.date == selected_date]
if not selected_forecast.empty:
    yhat = selected_forecast['yhat'].values[0]
    yhat_lower = selected_forecast['yhat_lower'].values[0]
    yhat_upper = selected_forecast['yhat_upper'].values[0]
    
    st.write(f"### Predicted Closing Value on {selected_date}:")
    st.metric(label="Predicted Value", value=f"{yhat:.2f}")
    st.metric(label="Lower Bound", value=f"{yhat_lower:.2f}")
    st.metric(label="Upper Bound", value=f"{yhat_upper:.2f}")
    
    # Monthly high/low calculations
    start_of_month = datetime(selected_date.year, selected_date.month, 1)
    end_of_month = pd.to_datetime(start_of_month) + pd.offsets.MonthEnd(1)
    monthly_forecast = forecast[(forecast['ds'] >= start_of_month) & (forecast['ds'] <= end_of_month)]
    
    monthly_high = monthly_forecast['yhat'].max()
    monthly_low = monthly_forecast['yhat'].min()
    
    st.write(f"**Highest Forecast for the Month**: {monthly_high:.2f}")
    st.write(f"**Lowest Forecast for the Month**: {monthly_low:.2f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly_forecast['ds'], monthly_forecast['yhat'], label='Predicted Closing', color='blue')
    ax.axhline(monthly_high, color='red', linestyle='--', label='Monthly High')
    ax.axhline(monthly_low, color='green', linestyle='--', label='Monthly Low')
    ax.axvline(pd.to_datetime(selected_date), color='orange', linestyle=':', label='Selected Date')
    ax.set_title('Predicted Closing Values for the Month')
    ax.set_xlabel('Date')
    ax.set_ylabel('Closing Value')
    ax.legend()
    plt.xticks(rotation=45)
    st.pyplot(fig)
else:
    st.warning(f"No prediction available for {selected_date}.")
