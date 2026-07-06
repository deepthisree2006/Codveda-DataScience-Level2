import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# ---------------------------
# 1. LOAD DATASET
# ---------------------------
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)

print("Dataset Preview:")
print(X.head())

# ---------------------------
# 2. DATA PREPROCESSING
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 3. ELBOW METHOD
# ---------------------------
inertia = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), inertia, marker='o')
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.show()

# ---------------------------
# 4. APPLY KMEANS
# ---------------------------
k = 3  # iris dataset best cluster = 3
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)

# ---------------------------
# 5. EVALUATION
# ---------------------------
score = silhouette_score(X_scaled, labels)
print("\nSilhouette Score:", score)

# ---------------------------
# 6. PCA VISUALIZATION
# ---------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis')
plt.title("KMeans Clustering Visualization (PCA)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

# ---------------------------
# 7. FINAL OUTPUT
# ---------------------------
X['Cluster'] = labels
print("\nClustered Data Preview:")
print(X.head())