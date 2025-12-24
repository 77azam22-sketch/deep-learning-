import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
df = pd.read_csv("C:/Users/USER PC/Downloads/AirPassengers.csv")
print(df.columns)


# Use only passenger count
values = df["#Passengers"].values.reshape(-1, 1)

# -----------------------------
# 2️⃣ Normalize
# -----------------------------
scaler = MinMaxScaler()
values_scaled = scaler.fit_transform(values)

# -----------------------------
# 3️⃣ Create sequences
# -----------------------------
def create_sequences(data, seq_length=12):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

SEQ_LENGTH = 12  # past 12 months → predict next month
X, y = create_sequences(values_scaled, SEQ_LENGTH)

# Train-test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -----------------------------
# 4️⃣ Build the LSTM Model
# -----------------------------
model = Sequential([
    LSTM(64, activation="tanh", input_shape=(SEQ_LENGTH, 1)),
    Dense(1)
])

model.compile(optimizer="adam", loss="mse")

# -----------------------------
# 5️⃣ Train the Model
# -----------------------------
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=16,
    validation_split=0.1
)

# -----------------------------
# 6️⃣ Predict
# -----------------------------
pred_scaled = model.predict(X_test)

# Inverse scaling
pred_values = scaler.inverse_transform(pred_scaled)
true_values = scaler.inverse_transform(y_test)

# -----------------------------
# 7️⃣ Plot Results
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(true_values, label="True Passengers")
plt.plot(pred_values, label="Predicted Passengers")
plt.xlabel("Time step")
plt.ylabel("Number of Passengers")
plt.title("LSTM Forecast vs True Values")
plt.legend()
plt.show()

# -----------------------------
# 8️⃣ Model Summary
# -----------------------------
model.summary()