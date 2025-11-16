import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# Load data
df = pd.read_csv('../data/sample_stock.csv')
values = df['Close'].values.reshape(-1,1)

# Scale values
scaler = MinMaxScaler()
scaled = scaler.fit_transform(values)

# Prepare training data (tiny demo)
X, y = [], []
for i in range(1, len(scaled)):
    X.append(scaled[i-1:i])
    y.append(scaled[i])
X, y = np.array(X), np.array(y)

# Define simple model
model = Sequential([
    LSTM(10, input_shape=(1,1)),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=10, verbose=0)

# Predict next value
last_val = scaled[-1].reshape(1,1,1)
next_pred = model.predict(last_val)
next_price = scaler.inverse_transform(next_pred)[0][0]

with open('../output/predictions.txt', 'w') as f:
    f.write(f'Predicted next closing price: {next_price:.2f}\n')

print('Prediction saved to output/predictions.txt')
