import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
data = pd.read_csv(r"D:\OneDrive\Desktop\ml_lab\ass3_4\student-por.csv")
X = data[['G1', 'G2', 'G3', 'studytime', 'absences']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X_pca)
data['Cluster'] = labels
print(data[['G3', 'Cluster']].head())
import matplotlib.pyplot as plt
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap='rainbow')
plt.title("Student Performance Clusters")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.show()