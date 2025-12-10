import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("/Users/marius/Downloads/global_disaster_response_2018_2024.csv")

num_features = ["severity_index", "casualties", "economic_loss_usd",
                "response_time_hours", "aid_amount_usd",
                "response_efficiency_score", "recovery_days",
                "latitude", "longitude"]

scaler = StandardScaler()
df[num_features] = scaler.fit_transform(df[num_features])

df[["Y_date","Y_country", "Y_disaster_type", "Y_severity"]] = df[["date", "country", "disaster_type", "severity_index"]]
df[["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]] = df[["casualties", "economic_loss_usd", "response_time_hours", "aid_amount_usd", "response_efficiency_score", "recovery_days", "latitude", "longitude"]]
df = df[["Y_date","Y_country", "Y_disaster_type", "Y_severity", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]]

le_country = LabelEncoder()
df["Y_country"] = le_country.fit_transform(df["Y_country"])

le_disaster = LabelEncoder()
df["Y_disaster_type"] = le_disaster.fit_transform(df["Y_disaster_type"])

df["Y_date"] = pd.to_datetime(df["Y_date"])
df["Y_date"] = df["Y_date"].diff().dt.days.fillna(0)

N_FEATURES = 8
LOOKBACK_WINDOW = 50
N_COUNTRIES = 20
N_TYPES = 10
LSTM_UNITS = 64

input_sequence = Input(
    shape=(LOOKBACK_WINDOW, N_FEATURES),
    name='Input Sequence'
)

shared_lstm = LSTM(
    units=LSTM_UNITS,
    activation='relu',
    name='Shared_LSTM_Encoder'
)(input_sequence)

head_date = Dense(32, activation='relu')(shared_lstm)
output_date = Dense(1, activation='linear', name='Date_Delta_Prediction')(head_date)

head_country = Dense(32, activation='relu')(shared_lstm)
output_country = Dense(N_COUNTRIES, activation='softmax', name='Country_Prediction')(head_country)

head_type = Dense(32, activation='relu')(shared_lstm)
output_type = Dense(N_TYPES, activation='softmax', name='Type_Prediction')(head_type)

head_severity = Dense(32, activation='relu')(shared_lstm)
output_severity = Dense(1, activation='linear', name='Severity_Prediction')(head_severity)

model = Model(
    inputs=input_sequence,
    outputs=[output_date, output_country, output_type, output_severity]
)

model.compile(
    optimizer='adam',
    loss={
        'Date_Delta_Prediction': 'mse',
        'Severity_Prediction': 'mse',
        'Country_Prediction': 'categorical_crossentropy',
        'Type_Prediction': 'categorical_crossentropy'
    },
    metrics={
        'Country_Prediction': 'accuracy',
        'Type_Prediction': 'accuracy'
    },
    loss_weights={
        'Date_Delta_Prediction': 1.0, 
        'Severity_Prediction': 1.0, 
        'Country_Prediction': 1.0,
        'Type_Prediction': 1.0 
    }
)



def create_sequences(df, features, lookback=LOOKBACK_WINDOW):
    X, y_date, y_country, y_type, y_severity = [], [], [], [], []

    for i in range(len(df) - lookback):
        seq = df[features].iloc[i:i+lookback].values
        X.append(seq)

        y_date.append(df["Y_date"].iloc[i+lookback])
        y_country.append(df["Y_country"].iloc[i+lookback])
        y_type.append(df["Y_disaster_type"].iloc[i+lookback])
        y_severity.append(df["Y_severity"].iloc[i+lookback])

    return (
        np.array(X),
        np.array(y_date),
        np.array(y_country),
        np.array(y_type),
        np.array(y_severity),
    )

FEATURES = ["F1","F2","F3","F4","F5","F6","F7","F8"]

X, y_date, y_country, y_type, y_severity = create_sequences(df, FEATURES)

y_country_cat = to_categorical(y_country, num_classes=N_COUNTRIES)
y_type_cat = to_categorical(df["Y_disaster_type"], num_classes=N_TYPES)

n = len(X)

y_date = y_date[:n]
y_country_cat = y_country_cat[:n]
y_type_cat = y_type_cat[:n]
y_severity = y_severity[:n]

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_date_train = y_date[:split]
y_date_test = y_date[split:]

y_country_train = y_country_cat[:split]
y_country_test = y_country_cat[split:]

y_type_train = y_type_cat[:split]
y_type_test = y_type_cat[split:]

y_severity_train = y_severity[:split]
y_severity_test = y_severity[split:]

y_date_train = np.asarray(y_date_train).astype("float32")
y_date_test  = np.asarray(y_date_test).astype("float32")

y_severity_train = np.asarray(y_severity_train).astype("float32")
y_severity_test  = np.asarray(y_severity_test).astype("float32")

y_country_train = np.asarray(y_country_train).astype("float32")
y_country_test  = np.asarray(y_country_test).astype("float32")

y_type_train = np.asarray(y_type_train).astype("float32")
y_type_test  = np.asarray(y_type_test).astype("float32")

shape = (LOOKBACK_WINDOW, N_FEATURES)

history = model.fit(
    X_train,
    {
        "Date_Delta_Prediction": y_date_train,
        "Country_Prediction": y_country_train,
        "Type_Prediction": y_type_train,
        "Severity_Prediction": y_severity_train
    },
    validation_data=(
        X_test,
        {
            "Date_Delta_Prediction": y_date_test,
            "Country_Prediction": y_country_test,
            "Type_Prediction": y_type_test,
            "Severity_Prediction": y_severity_test
        }
    ),
    epochs=20,
    batch_size=64
)

last_sequence = X[-1]
last_sequence = np.expand_dims(last_sequence, axis=0)

pred_date_delta, pred_country, pred_type, pred_severity = model.predict(last_sequence)

country_class = np.argmax(pred_country)
disaster_class = np.argmax(pred_type)

pred_country_label = le_country.inverse_transform([country_class])[0]
pred_type_label = le_disaster.inverse_transform([disaster_class])[0]

severity_idx = num_features.index("severity_index")

sev_scaled = pred_severity[0][0]

temp = np.zeros((1, len(num_features)))

temp[0, severity_idx] = sev_scaled

temp_inv = scaler.inverse_transform(temp)

severity_real = temp_inv[0, severity_idx]

prediction_dict = {
    "predicted_country": [pred_country_label],
    "predicted_type": [pred_type_label],
    "predicted_severity": [severity_real]
}

pred_df = pd.DataFrame(prediction_dict)

pred_df.to_csv("predictions.csv", index=True)

model.save("models/disaster_pred_mtl_model.h5")