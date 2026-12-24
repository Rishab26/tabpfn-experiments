"""The shared 5-fold split of S6E12: data/train.csv -> data/train_folds.csv with a `fold` column."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold

d = pd.read_csv("data/train.csv")
d["fold"] = -1
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(d, d.attrition)):
    d.loc[d.index[va], "fold"] = k
d.to_csv("data/train_folds.csv", index=False)
print(d.fold.value_counts().sort_index().to_string())
