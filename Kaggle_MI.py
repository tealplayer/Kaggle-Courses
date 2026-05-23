import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_regression

plt.style.use("seaborn-v0_8-whitegrid")

df = pd.read_csv('/Users/srgtchuckles/Documents/melbourne_ml/melb_data.csv')

df.head(10)

X = df.drop(columns=["Price", "Address"]).copy()
y = df["Price"]

for colname in X.select_dtypes("object"):
    X[colname], _ = X[colname].factorize()

X = X.fillna(X.mean(numeric_only=True))

discrete_features = [pd.api.types.is_integer_dtype(t) for t in X.dtypes]

def make_mi_scores(X, y, discrete_features):
    mi_scores = mutual_info_regression(X, y, discrete_features=discrete_features)

    mi_scores = pd.Series(mi_scores, name="MI Scores", index=X.columns)
    mi_scores = mi_scores.sort_values(ascending=False)

    return mi_scores

mi_scores = make_mi_scores(X, y, discrete_features)
mi_scores[::3]

def plot_mi_scores(scores):
    scores = scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)

    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("Mutual Information Scores")

plt.figure(dpi=100, figsize=(8, 5))
plot_mi_scores(mi_scores)

df["Era"] = pd.cut(df["YearBuilt"], 
                   bins=[1850, 1940, 1980, 2000, 2020], 
                   labels=["Pre-war", "Mid-century", "Late-century", "Modern"])

sns.lmplot(x="BuildingArea", y="Price", hue="Era", data=df)
plt.show()
