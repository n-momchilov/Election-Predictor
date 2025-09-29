# Election Predictor

## Overview
Election Predictor is a Streamlit application for exploring Bulgarian parliamentary election results and projecting future outcomes. It combines historical data from 2023 and 2024 with machine-learning models to estimate how parties may perform in the 2025 election for any selected region in Bulgaria.

## Features
- Interactive Streamlit UI that lets you pick a region and instantly refresh visualizations.
- Cleans and shapes the raw CSV dataset (numeric parsing, derived `Above_4` flag, and pivot tables) so that each party appears consistently in charts.
- Trains three regression models (Linear Regression, Random Forest, Gradient Boosting) on the fly and automatically selects the one with the lowest RMSE on a validation split.
- Applies a configurable scenario for 2025 by adjusting demographic features (population decline, higher bachelor share, and minority percentage shift) before generating predictions.
- Renders a side-by-side bar chart comparing actual 2023 and 2024 vote shares with the predicted 2025 results, color coded per party.

## Project Structure
- `app.py`: Streamlit entry point that loads the dataset, fits models, and renders the dashboard.
- `Bulgarian_Election_Results1.csv`: Source data with regional vote totals, party percentages, and demographic indicators for 2023-2024.
- `Bulgarian_Elections_Notebook.ipynb` / `.html`: Exploratory analysis notebook exported for reference.
- Supporting documents (`ML_Research_Report_Bulgaria.docx`, `Proposal_Final_Integrated_UPDATED.docx`, etc.) that explain the research background.

## Prerequisites
- Python 3.10 or newer.
- pip for installing Python packages.

## Setup
1. Clone or download this repository.
2. (Recommended) Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install the required Python libraries:
   ```powershell
   python -m pip install --upgrade pip
   pip install streamlit pandas numpy matplotlib scikit-learn
   ```

## Running the App
1. Make sure the dataset path in `app.py` points to the location of `Bulgarian_Election_Results1.csv`. The app currently loads it from an absolute path; feel free to change it to a relative path such as `pd.read_csv("Bulgarian_Election_Results1.csv")` if you keep the CSV in the project folder.
2. Start the Streamlit development server:
   ```powershell
   streamlit run app.py
   ```
3. Streamlit will display a local URL (typically `http://localhost:8501`). Open it in your browser to interact with the dashboard.

## Customizing Scenarios
- Edit the transformations applied to `base_future_df` inside `app.py` to explore different 2025 scenarios (e.g., change the population multiplier or minority percentage adjustment).
- Update the `party_colors` dictionary in `app.py` if you want to change the palette shown in the bar chart.

## Troubleshooting
- If Streamlit cannot find the CSV, double-check that the path in `pd.read_csv` is correct relative to where you run the app.
- For missing dependencies, rerun the installation step or verify that your virtual environment is activated.
- If matplotlib charts fail to render, make sure you have the latest version of `streamlit` and `matplotlib` installed.

## License
This project is distributed under the terms of the `LICENSE` file included in the repository.
