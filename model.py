import numpy as np
import joblib

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering


data = load_iris()
X = data.data


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


model = AgglomerativeClustering(n_clusters=3)
labels = model.fit_predict(X_scaled)


centers = []
for i in np.unique(labels):
    centers.append(X_scaled[labels == i].mean(axis=0))

centers = np.array(centers)


joblib.dump(model, "hierarchical_model.pkl")
joblib.dump(scaler, "iris_scaler.pkl")
joblib.dump(centers, "iris_centers.pkl")