# Predict the Supply Chain Disruptions

This Break Through Tech AI Studio project develops machine learning tools and an interactive dashboard to identify and explain supply chain disruption risk using operational and contextual data.

**Organization:** Accenture  
**Program:** Break Through Tech AI Studio — Fall 2026  
**Challenge Advisor:** Ashok Shivdarajan  
**AI Studio Coach:** Swagath Babu

## Team Members

| Name | GitHub Handle | Contributions |
|---|---|---|
| Valeria Olguin | [@v-yaya](https://github.com/v-yaya) | Data exploration and data cleaning |
| Chelsea Romero | [@ChelseaRomero](https://github.com/ChelseaRomero) | Data cleaning |
| Amina Hassan | [@aminahassan](https://github.com/aminahassan) | Data preprocessing, feature engineering, and data validation |
| Jacky Lin | [@lyunljl](https://github.com/lyunljl) | Data preprocessing, feature engineering, and data validation |
| Priya Mehta | [@pmehta](https://github.com/pmehta) | Model selection, hyperparameter tuning, and model optimization |
| Chris Park | [@chrispark](https://github.com/chrispark) | Model evaluation and results interpretation |
| Renee Ngai | [@reneengai126](https://github.com/reneengai126) | Model evaluation, performance analysis, and model fine-tuning |
| Bomi Shin | [@b2507s](https://github.com/b2507s) | Model evaluation, performance analysis, and model fine-tuning |
| Eiliyah Sarowar | [@eilstars](https://github.com/eilstars) | Data cleaning and model comparison |

## Project Highlights

- Developed classification and regression approaches to predict supply chain disruptions and quantify risk.
- Compared Random Forest, XGBoost, and related machine-learning approaches.
- Built an interactive **Streamlit Supply Chain Risk Radar** for scenario-based disruption risk assessment.
- Added risk-tier classification, driver attribution, seasonal and route alerts, port comparisons, and what-if workarounds.
- Organized exploratory analysis, model development, data cleaning, and dashboard artifacts in a reproducible repository.

## Project Overview

Supply chains can be disrupted by weather, congestion, geopolitical events, factory shutdowns, seasonality, and other operational conditions. The goal of this project is to predict the likelihood of disruption and provide decision-makers with interpretable risk signals and mitigation options.

The project uses operational and contextual information to:

- Estimate disruption risk for the next week.
- Identify high-risk suppliers, routes, ports, and risk drivers.
- Compare possible shipping-port alternatives.
- Support scenario planning and proactive mitigation decisions.

The work reflects Accenture's focus on using innovation and technology to improve organizational performance and customer value.

## Repository Structure

```text
.
├── Challenge-Project-Overview.md  # Full challenge brief and success criteria
├── Getting-Started-for-Fellows.md # Repository orientation
├── data/
│   ├── Global Supply Chain Disruption Dataset (2015–2026).zip
│   └── dataCleaning.ipynb         # Data-cleaning workflow
├── notebooks/
│   ├── Accenture_ML_model.ipynb
│   ├── Accenture2B_ML Model.ipynb
│   ├── Accentre2B_RandomForestModel.ipynb
│   ├── Accenture2B_RandomForestModel.html
│   ├── Accenture2B_XGBoostModel
│   └── evaluate_policy-2.ipynb
└── dashboard/
    ├── app.py                     # Streamlit interface
    ├── engine.py                  # Risk scoring and scenario engine
    ├── train_model.py             # Exported Random Forest training script
    ├── config.py                  # Ports, routes, industries, and alerts
    └── requirements.txt
```

## Data

The primary data source is a **Global Supply Chain Disruption Dataset (2015–2026)** stored as a ZIP archive in `data/`. The challenge brief also references a Kaggle supply-chain competition dataset, with CSV/TSV numeric and time-series data. The dataset can support classification and regression approaches, including predicting whether disruption occurs and estimating disruption severity or other risk measures.

The `data/dataCleaning.ipynb` notebook documents preprocessing work. In the dashboard pipeline, the training target is:

```text
target_disrupted_next_week
```

Key preprocessing and modeling considerations include:

- Handling categorical features and missing values.
- Creating lag, rolling-window, and time-based features.
- Preventing leakage from time information when required.
- Using a stratified train/test split with a fixed random state.
- Evaluating class imbalance and uncertainty.

## Data Exploration

The team explored the supply-chain data and compared multiple model formulations. The notebooks include exploratory analyses and experiments with Random Forest, XGBoost, and an additional general ML workflow.

The dashboard training pipeline uses a **25% test split**, a fixed random state of `42`, and stratified sampling. It exports the resulting data and model artifacts for scenario scoring and baseline comparisons.

## Model Development

### Model experiments

The repository contains notebooks for:

- Random Forest modeling.
- XGBoost modeling with hyperparameter tuning and ROC-AUC scoring.
- A broader ML workflow and policy evaluation.
- Data cleaning and feature preparation.

The XGBoost experiment uses 5-fold stratified cross-validation and grid searches over estimators, tree depth, learning rate, subsampling, and column subsampling. It optimizes ROC-AUC and reports in-sample and out-of-sample MSE and ROC-AUC.

### Interactive Random Forest dashboard

`dashboard/train_model.py` trains a **Random Forest classifier** with:

- 150 estimators.
- Maximum depth of 15.
- Minimum of 5 samples per split.
- Minimum of 2 samples per leaf.
- Square-root feature sampling.
- Balanced subsampling.
- Fixed random state of `42`.

The dashboard scores scenarios with test-set-derived probability thresholds and organizes disruption probability into **Low**, **Moderate**, **Elevated**, and **High** risk tiers.

## Results & Key Findings

The repository demonstrates model experimentation and an interactive decision-support prototype. The dashboard reports test-set ROC-AUC, MSE, probability tiers, observed disruption rates by tier, and model risk attributions.

Specific metrics and visualizations should be recorded from the final exported model artifacts and notebook outputs before submission. The dashboard itself includes:

- Probability and percentile comparisons against historical scenarios.
- Risk-driver and what-if contribution charts.
- A U.S. destination-state and port-risk map.
- Alternative-port rankings and distance comparisons.
- Seasonal route alerts and workarounds.

## Setup and Installation

### Prerequisites

- Python 3.9 or later recommended.
- Jupyter Notebook or JupyterLab for the notebooks.
- A working internet connection for package installation.

### Clone the repository

```bash
git clone https://github.com/Break-Through-Tech/Accenture-2B-predict-the-supply-chain-disruptions.git
cd Accenture-2B-predict-the-supply-chain-disruptions
```

### Run the notebooks

```bash
python -m pip install --upgrade pip
pip install pandas numpy matplotlib scikit-learn xgboost jupyter
jupyter notebook
```

Open notebooks from the `notebooks/` directory and place data paths at project-relative locations rather than local absolute paths.

### Run the Supply Chain Risk Radar dashboard

```bash
cd dashboard
python -m pip install -r requirements.txt
python train_model.py --csv "PATH/TO/model_ready_dataset.csv"
streamlit run app.py
```

`train_model.py` creates model artifacts in `dashboard/artifacts/`:

- `model.joblib`
- `meta.json`
- `reference.csv.gz`

Use `--drop-time-features` to exclude `year` and `weeks_since_start` from training when testing the model's ability to generalize to new time periods.

## Dashboard Features

- Origin, destination, industry, route, ship date, and port selection.
- Adjustable operational conditions such as congestion, delay, inventory, shipping costs, and fuel costs.
- Random Forest disruption probability with percentile and historical context.
- Risk-driver attribution and all-drivers-neutral what-if analysis.
- Port comparison by modeled risk and distance.
- Seasonal, weather, holiday, and chokepoint alerts.
- Workaround recommendations for elevated-risk scenarios.

The dashboard requires model artifacts before it will start. Train the model with `dashboard/train_model.py` using a CSV containing `target_disrupted_next_week`.

## Next Steps

- Publish final, reproducible notebook and test-set metrics.
- Tune feature engineering and class imbalance strategies.
- Add robust cross-validation and temporal validation.
- Evaluate model fairness across industries, regions, and routes.
- Validate seasonal and geopolitical rules against additional sources.
- Add a secure data update pipeline and automated model retraining.
- Complete and validate the stretch goal of disruption-specific mitigation recommendations.
- Improve portability by removing local absolute paths from scripts and notebooks.

## License

This repository does not currently contain a license file. The team should select and have the Challenge Advisor approve a license before making reuse terms explicit.

## References

- [Break Through Tech AI Studio Challenge Overview](Challenge-Project-Overview.md)
- [Accenture Datathon — Supply Chain Data](https://www.kaggle.com/competitions/datathon-2022-upc-accenture/overview)
- [Streamlit documentation](https://docs.streamlit.io/)
- [scikit-learn documentation](https://scikit-learn.org/)
- [XGBoost documentation](https://xgboost.readthedocs.io/)

## Acknowledgements

Thank you to Challenge Advisor Ashok Shivdarajan, AI Studio Coach Swagath Babu, and the Break Through Tech AI Studio team for their guidance and support.