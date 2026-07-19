
# Step 1: Create synthetic test dataset and build/test the full milestone_02.py solution

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)
n_users = 5000

session_minutes = np.random.lognormal(mean=2.5, sigma=0.9, size=n_users)  # right-skewed
session_minutes = np.clip(session_minutes, 1, 500)

# score_views: count data, Poisson-like
score_views = np.random.poisson(lam=4.5, size=n_users)

# Create dataframe and save
import os
os.makedirs('/tmp/data', exist_ok=True)
df = pd.DataFrame({'session_minutes': session_minutes, 'score_views': score_views})
df.to_csv('/tmp/data/finflow_users.csv', index=False)
print(f"Dataset created: {df.shape}")
print(df.describe())

