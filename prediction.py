import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
#from tensorflow.keras.layers import Input, Dense

PATH = "/Users/marius/Downloads/global_disaster_response_2018_2024.csv"
df = pd.read_csv(PATH)

# Feature Engineering
df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["week"] = df["date"].dt.isocalendar().week.astype(int)
df["dayofyear"] = df["date"].dt.dayofyear
df["quarter"] = df["date"].dt.quarter

le_country = LabelEncoder()
df["country_encoded"] = le_country.fit_transform(df["country"])

num_features = ["severity_index", "casualties", "economic_loss_usd",
                "response_time_hours", "aid_amount_usd",
                "response_efficiency_score", "recovery_days",
                "latitude", "longitude"]

scaler = StandardScaler()
df[num_features] = scaler.fit_transform(df[num_features])

le_disaster = LabelEncoder()
df["disaster_encoded"] = le_disaster.fit_transform(df["disaster_type"])