
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load data
df = pd.read_csv("C://Nikola//Year 2//Semester 4//Personal Project//Final_Project//Bulgarian_Election_Results1.csv")
df['Votes'] = pd.to_numeric(df['Votes'].astype(str).str.replace(" ", ""), errors='coerce')
df['Vote_Percent'] = pd.to_numeric(df['Vote_Percent'], errors='coerce')
for col in ['Population',  'Avg_Income', 'Minority_Percent', 'Bachalover_Percent']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df['Above_4'] = (df['Vote_Percent'] >= 4).astype(int)

# Set up
model_dict = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

party_colors = {
    'GERB': '#0077b6',
    'PP/DB': '#ffd60a',
    'V': '#000000',
    'DPS': '#00bbf9',
    'BSP': '#d00000',
    'APS': '#adb5bd',
    'ITN': '#480ca8',
    'METCH': '#6a994e',
    'VEL': '#ffbf00'
}

features = ["Population", "Avg_Income", "Minority_Percent"]
target = "Vote_Percent"
regions = df["Region_Name"].unique()
all_parties = list(party_colors.keys())

st.title(" Bulgarian Elections – Best Model by Region")

selected_region = st.selectbox("Select Region:", sorted(regions))

region_data = df[df["Region_Name"] == selected_region]
train_df = region_data[region_data["Year"].isin([2023, 2024])].dropna(subset=features + [target])
X = train_df[features]
y = train_df[target]

base_future_df = region_data[region_data["Year"] == 2024].copy()
base_future_df["Year"] = 2025
base_future_df["Population"] *= 0.995
base_future_df["Bachalover_Percent"] *= 1.05
base_future_df["Minority_Percent"] += 0.2

best_model_name = None
best_rmse = float('inf')
best_preds = None

for name, model in model_dict.items():
    if len(X) < 5:
        continue
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    if rmse < best_rmse:
        best_rmse = rmse
        best_model_name = name
        best_preds = model.predict(base_future_df[features])

base_future_df["Vote_Percent"] = best_preds
base_future_df["Above_4"] = (base_future_df["Vote_Percent"] >= 4).astype(int)

combined_df = pd.concat([
    df[df["Region_Name"] == selected_region][df["Year"].isin([2023, 2024])],
    base_future_df
])

# Create pivot with fixed structure
pivot = combined_df.pivot_table(index="Party", columns="Year", values="Vote_Percent").fillna(0)
for party in all_parties:
    if party not in pivot.index:
        pivot.loc[party] = {2023: 0, 2024: 0, 2025: 0}
pivot = pivot.loc[all_parties].fillna(0)

# Plot diagram exactly as user requested
st.subheader(f"{selected_region} – 2023 vs 2024 vs Predicted 2025 (Best model: {best_model_name})")
fig, ax = plt.subplots(figsize=(12, 6))
bar_width = 0.25
x = range(len(pivot))

for j, party in enumerate(pivot.index):
    color = party_colors.get(party, "#999999")
    ax.bar(j - bar_width, pivot.loc[party, 2023], width=bar_width, color=color)
    ax.bar(j, pivot.loc[party, 2024], width=bar_width, color=color, alpha=0.8)
    ax.bar(j + bar_width, pivot.loc[party, 2025], width=bar_width, color=color, alpha=0.5)

ax.set_title(f"{selected_region} – Vote %")
ax.set_xticks(list(x))
ax.set_xticklabels(pivot.index, rotation=45)
ax.set_ylabel("Vote %")
ax.set_ylim(0, pivot[[2023, 2024, 2025]].to_numpy().max() * 1.15)
plt.tight_layout()
st.pyplot(fig)
st.markdown(" **Bar positions:** Left = 2023, Center = 2024, Right = Predicted 2025")
st.markdown(" The most accurate model was automatically selected based on the lowest RMSE (prediction error).")

