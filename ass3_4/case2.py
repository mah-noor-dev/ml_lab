import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from minisom import MiniSom
data = pd.read_csv(r"D:\OneDrive\Desktop\ml_lab\ass3_4\mini_kdd_dataset.csv")
X = data.drop("attack_type", axis=1)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
som = MiniSom(x=10, y=10, input_len=X_scaled.shape[1], sigma=1.0, learning_rate=0.5)
som.random_weights_init(X_scaled)
som.train_random(X_scaled, 200)
print("SOM trained successfully")
import matplotlib.pyplot as plt
plt.pcolor(som.distance_map().T, cmap='coolwarm')
plt.colorbar()
plt.title("SOM Distance Map (Anomaly Detection)")
plt.show()