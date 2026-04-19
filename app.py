import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

# ----------------------------
# Improved Dataset (more realistic)
# ----------------------------
data = {
    "distance": [1,2,3,4,5,6,7,8,9,10,12,15],
    "traffic":  [1,1,2,2,2,3,3,2,1,3,3,2],
    "weather":  [1,1,1,2,2,2,1,2,1,2,2,1],
    "prep_time":[5,7,8,10,12,15,18,20,22,25,28,30],
    "time":     [10,12,15,18,22,25,30,35,38,42,50,60]
}

df = pd.DataFrame(data)

X = df[["distance", "traffic", "weather", "prep_time"]]
y = df["time"]

model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X, y)