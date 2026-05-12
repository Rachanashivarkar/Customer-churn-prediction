import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df = pd.read_csv("data/churn.csv")

# Simple features for segmentation
features = df[['tenure', 'MonthlyCharges']].dropna()

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(features)

# Plot clusters
plt.scatter(df['tenure'], df['MonthlyCharges'], c=df['Cluster'])
plt.title("Customer Segmentation (KMeans)")
plt.xlabel("Tenure")
plt.ylabel("Monthly Charges")
plt.show()