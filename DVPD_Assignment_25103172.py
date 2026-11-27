import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("Wholesale customers data.csv")
cols = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

print("Missing values:", df.isnull().sum().sum())

df[cols] = np.log1p(df[cols])

scaled = StandardScaler().fit_transform(df[cols])
scaled = pd.DataFrame(scaled, columns=cols)

cat = pd.get_dummies(df[["Channel", "Region"]], dtype=int)

x = pd.concat([scaled, cat], axis=1)

pca = PCA(n_components=0.90)
z = pca.fit_transform(x)

print("PCA components:", z.shape[1])
print("Variance of first two PCs:",
      round(sum(pca.explained_variance_ratio_[:2]) * 100, 2), "%")

print("Silhouette scores:")

for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(z)
    score = silhouette_score(z, labels)
    print("k =", k, "score =", round(score, 3))

km = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = km.fit_predict(z)

total = df[cols].sum(axis=1)
avg = total.groupby(df["Cluster"]).mean().sort_values()
order = list(avg.index)

for new, old in enumerate(order):
    df.loc[df["Cluster"] == old, "Cluster"] = new

df["Cluster"] = df["Cluster"].astype(int)

print("Customers in each cluster:")
print(df["Cluster"].value_counts().sort_index())

plt.figure(figsize=(7, 5))
sns.scatterplot(
    x=z[:, 0],
    y=z[:, 1],
    hue=df["Cluster"],
    palette="Set2"
)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Customer Segments  Name : Vaibhav Jindal")
plt.tight_layout()
plt.savefig("customer_clusters.png", dpi=200)
plt.show()

profile = scaled.groupby(df["Cluster"]).mean()

plt.figure(figsize=(9, 4))
sns.heatmap(profile, annot=True, cmap="coolwarm", center=0)
plt.title("Spending Pattern of Each Cluster     Name : Vaibhav Jindal")
plt.tight_layout()
plt.savefig("cluster_heatmap.png", dpi=200)
plt.show()

print("Average spending in each cluster:")
print(df.groupby("Cluster")[cols].mean().round(2))

print("Channel percentage in each cluster:")
print(pd.crosstab(df["Cluster"], df["Channel"], normalize="index").round(2) * 100)

print("Correlation between Grocery and Detergents_Paper:")
print(df["Grocery"].corr(df["Detergents_Paper"]))