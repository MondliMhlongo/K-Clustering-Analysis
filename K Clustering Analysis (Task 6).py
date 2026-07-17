import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

dfIris = pd.read_csv("C:\\Data Set For Task\\1) iris.csv")
dfIris.columns = dfIris.columns.str.strip()
dfIris = dfIris.dropna()

xIris = dfIris.drop("species", axis=1)

scaler = StandardScaler()
xIrisScaled = scaler.fit_transform(xIris)

wcssIris = []
k_range = (1, 11)

for k in k_range:
    kmeansIris = KMeans(n_clusters=k, n_init=10, random_state=42)
    kmeansIris.fit(xIrisScaled)
    wcssIris.append(kmeansIris.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(k_range, wcssIris, marker = "o", color="b", linestyle="-")
plt.title("Elbow Method To Find Optimal Clusters")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Inertia)")
plt.grid(True)
plt.show()

optimal_kIris = 3
final_kmeansIris = KMeans(n_clusters=optimal_kIris, n_init=10, random_state=42)
y_meansIris = final_kmeansIris.fit_predict(xIrisScaled)

dfIris["Cluster"] = y_meansIris

plt.figure(figsize=(8, 6))
scatterIris = plt.scatter(xIrisScaled[:, 0], xIrisScaled[:, 1], c = dfIris["Cluster"], cmap= "viridis", marker="o", s=50)

centroidsIris = final_kmeansIris.cluster_centers_
plt.scatter(centroidsIris[:, 0], centroidsIris[:, 1], c="red", marker="X", s=200, label="centroids Iris")

plt.title(f"K-Means Clustering for Iris (K={optimal_kIris})")
plt.xlabel("Sepal Length (Scaled)")
plt.ylabel("Sepal Width (Scaled)")
plt.legend()
plt.grid(True)
plt.show()