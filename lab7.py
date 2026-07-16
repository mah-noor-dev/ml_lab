import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.model_selection import train_test_split

# Load dataset from CSV
df = pd.read_csv("insurance_data.csv")

print(df.head())

# Split
X = df[['age']]
y = df['bought_insurance']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=25
)

# Scaling
X_train_scaled = X_train / 100
X_test_scaled = X_test / 100

# Model
model = keras.Sequential([
    keras.Input(shape=(1,)),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train_scaled, y_train, epochs=100, verbose=0)

model.evaluate(X_test_scaled, y_test)

pred = model.predict(X_test_scaled)
print((pred > 0.5).astype(int))