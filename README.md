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

### Objective and scope

The project uses operational and contextual information to:

- Estimate disruption risk for the next week.
- Identify high-risk suppliers, routes, ports, and risk drivers.
- Compare possible shipping-port alternatives.
- Support scenario planning and proactive mitigation decisions.

The analysis covers 2015–2026 route operations and related commodity, geopolitical, trade-route, country, and timeline data. It does not claim to predict every real-world disruption; instead, it provides a decision-support view that combines weekly model probabilities with explainable what-if analysis and seasonal alerts.

### Business relevance

Accurate, earlier disruption signals can help supply-chain teams prioritize inventory buffers, reroute shipments, adjust suppliers, and negotiate alternate capacity before disruption costs accumulate. The project supports Accenture's focus on improving organizational performance and customer value by turning fragmented operational data into an interpretable risk score and action-oriented dashboard.

Data
The primary data source is the Global Supply Chain Disruption Dataset (2015–2026) stored as a ZIP archive in data/. The challenge brief also references a Kaggle supply-chain competition dataset. The archive contains six related CSV tables:

Table	Rows	Columns	Main content
weekly_route_operations.csv	31,300	13	Weekly route volume, delay, freight cost, congestion, fuel, weather, geopolitical risk, route status, and emissions
geopolitical_events.csv	10,003	7	Event type, date, region, severity, duration, and modeled risk increase
commodity_market.csv	626	7	Oil, natural gas, steel, wheat, copper, and commodity stress
weekly_timeline.csv	626	1	Timeline dates for the weekly observations
trade_routes.csv	50	7	Route endpoints, distance, shipping method, route type, and estimated transit time
country_metadata.csv	10	9	Country/region demographics, trade dependency, port capacity, and logistics performance
The model-ready Random Forest table is 31,050 rows by 133 columns. The disruption target target_disrupted_next_week is highly imbalanced: 30,058 records are class 0 and 992 are class 1 (3.19% disrupted).

The data/dataCleaning.ipynb notebook documents preprocessing work. In the dashboard pipeline, the training target is:

Text
target_disrupted_next_week
Key preprocessing and modeling considerations include:

Handling categorical features and missing values.
Creating lag, rolling-window, and time-based features.
Preventing leakage from time information when required.
Using a stratified train/test split with a fixed random state.
Evaluating class imbalance and uncertainty.
Data Exploration
The team explored the supply-chain data and compared multiple model formulations. The notebooks include exploratory analyses and experiments with Random Forest, XGBoost, and an additional general ML workflow.

The dashboard training pipeline uses a 25% test split, a fixed random state of 42, and stratified sampling. It exports the resulting data and model artifacts for scenario scoring and baseline comparisons.

Key exploratory findings
![Weekly route-operation status counts](docs/eda_route_status.png)

Figure 1 — Route-status distribution. Most of the 31,300 route-weeks are normal or delayed, while disrupted observations are the minority. This imbalance motivates stratified splitting and class-aware model settings.

![Shipping delay distribution by route status](docs/eda_delay_by_status.png)

Figure 2 — Delay by route status. Delayed route-weeks have a visibly higher median shipping delay than normal route-weeks, confirming delay data as a useful operational signal for risk classification.

Additional workflow findings include:

Disruption is rare relative to normal operations, so accuracy alone is misleading.
Freight cost, port congestion, weather, geopolitical risk, lead/lag variables, and time features are important candidate predictors.
The data contains missing values and categorical fields that require cleaning and encoding before modeling.
Time-based lag and rolling features can leak future or repeated temporal information if not carefully constructed.
Data Cleaning and Preprocessing
Key cleaning and feature preparation steps are documented in data/dataCleaning.ipynb and the model notebooks:

Read and combine route operations with commodity, geopolitical, country, timeline, and route metadata.
Normalize field names and parse dates.
Convert categorical variables to numeric form using one-hot encoding or equivalent transformations.
Impute or remove missing values according to feature availability.
Engineer lag and rolling-window features, calendar features, and time-derived variables.
Create the weekly disruption target target_disrupted_next_week.
Use a stratified 25% holdout to preserve the disruption class distribution.
Fix the random seed at 42 for reproducible splits and model runs.
Exclude highly direct or post-outcome fields where they could leak target information.
Assumption: the available weekly observations are the unit of modeling and prediction. The dashboard interprets a model probability as an estimated probability of disruption in the next week; it is not a guarantee or a causal estimate.

Model Development
Model experiments
The repository contains notebooks for:

Random Forest modeling.
XGBoost modeling with hyperparameter tuning and ROC-AUC scoring.
A broader ML workflow and policy evaluation.
Data cleaning and feature preparation.
The XGBoost experiment uses 5-fold stratified cross-validation and grid searches over estimators, tree depth, learning rate, subsampling, and column subsampling. It optimizes ROC-AUC and reports in-sample and out-of-sample MSE and ROC-AUC.

Interactive Random Forest dashboard
dashboard/train_model.py trains a Random Forest classifier with:

150 estimators.
Maximum depth of 15.
Minimum of 5 samples per split.
Minimum of 2 samples per leaf.
Square-root feature sampling.
Balanced subsampling.
Fixed random state of 42.
The dashboard scores scenarios with test-set-derived probability thresholds and organizes disruption probability into Low, Moderate, Elevated, and High risk tiers.

Why these methods
Random Forest is robust to mixed numeric features, captures non-linear relationships, provides feature importance, and supports class balancing.
XGBoost is included as a complementary boosted-tree baseline because it can learn interactions and often performs strongly on tabular operational data.
Logistic Regression provides a simple interpretable comparison in the general ML experiment.
Rule-based seasonal alerts supplement the model for known operational windows such as hurricane season, Lunar New Year, peak retail season, and canal constraints.
ROC-AUC measures ranking ability, while MSE, PR-AUC, accuracy, precision, recall, F1, confusion matrices, and intervention cost provide complementary views.
The technical pipeline is:

Text
ZIP CSV tables
  -> cleaning and joins
  -> categorical encoding and feature engineering
  -> stratified train/test or chronological validation
  -> model fitting and threshold/tier selection
  -> held-out metrics and model comparison
  -> exported model, metadata, and reference data
  -> Streamlit scenario scoring and what-if dashboard
Results & Key Findings
The repository demonstrates model experimentation and an interactive decision-support prototype. The dashboard reports test-set ROC-AUC, MSE, probability tiers, observed disruption rates by tier, and model risk attributions.

Experiment	Holdout metric	Baseline/comparison	Interpretation
Random Forest, disruption target	Test ROC-AUC 0.6226; test MSE 0.0515	In-sample ROC-AUC 0.9984; in-sample MSE 0.0318	Moderate generalization: substantial overfit from time and repeated features
Random Forest, 3 route-status classes	Test accuracy 68.7%; macro F1 57.2%	Majority-class baseline 63.9% accuracy	Exceeds the simple majority baseline, but disrupted-route recall remains limited
Policy evaluation	Chronological test MAE 2.55 days	64% threshold-classifier accuracy; $0 net modeled savings	The current intervention policy does not yet create demonstrated cost savings
The negative policy result is useful: it shows that adding an intervention policy is not automatically beneficial and that intervention thresholds and costs require further validation.

The dashboard includes:

Probability and percentile comparisons against historical scenarios.
Risk-driver and what-if contribution charts.
A U.S. destination-state and port-risk map.
Alternative-port rankings and distance comparisons.
Seasonal route alerts and workarounds.
Setup and Installation
Prerequisites
Python 3.9 or later recommended.
Jupyter Notebook or JupyterLab for the notebooks.
A working internet connection for package installation.
Clone the repository
bash
git clone https://github.com/Break-Through-Tech/Accenture-2B-predict-the-supply-chain-disruptions.git
cd Accenture-2B-predict-the-supply-chain-disruptions
Run the notebooks
bash
python -m pip install --upgrade pip
pip install pandas numpy matplotlib scikit-learn xgboost jupyter
jupyter notebook
Open notebooks from the notebooks/ directory and place data paths at project-relative locations rather than local absolute paths.

Run the Supply Chain Risk Radar dashboard
bash
cd dashboard
python -m pip install -r requirements.txt
python train_model.py --csv "PATH/TO/model_ready_dataset.csv"
streamlit run app.py
train_model.py creates model artifacts in dashboard/artifacts/:

model.joblib
meta.json
reference.csv.gz
Use --drop-time-features to exclude year and weeks_since_start from training when testing the model's ability to generalize to new time periods.

Dashboard Features
Origin, destination, industry, route, ship date, and port selection.
Adjustable operational conditions such as congestion, delay, inventory, shipping costs, and fuel costs.
Random Forest disruption probability with percentile and historical context.
Risk-driver attribution and all-drivers-neutral what-if analysis.
Port comparison by modeled risk and distance.
Seasonal, weather, holiday, and chokepoint alerts.
Workaround recommendations for elevated-risk scenarios.
The dashboard requires model artifacts before it will start. Train the model with dashboard/train_model.py using a CSV containing target_disrupted_next_week.

Code Highlights
File or directory	Responsibility
notebooks/Accenture_ML_model.ipynb	End-to-end modeling, validation, baseline comparisons, threshold analysis, and policy-cost experiment
notebooks/Accentre2B_RandomForestModel.ipynb	Main Random Forest experiment, train/test metrics, confusion matrix, feature importance, and ROC curve
notebooks/Accenture2B_ML Model.ipynb	Chronological route-status experiment and majority-class baseline comparison
notebooks/Accenture2B_XGBoostModel	XGBoost tuning experiment and ROC-AUC cross-validation
notebooks/evaluate_policy-2.ipynb	Layered delay, disruption, and financial-impact policy evaluation
data/dataCleaning.ipynb	Dataset cleaning and preparation workflow
dashboard/train_model.py	Trains the Random Forest, creates risk tiers, and exports model artifacts
dashboard/engine.py	Builds scenarios, scores probabilities, attributes drivers, and compares candidate ports
dashboard/app.py	Streamlit interface for scenarios, charts, alerts, maps, and workarounds
dashboard/config.py	Ports, routes, industries, calendar rules, weights, and recommendation playbooks
Discussion and Reflection
What worked
Tree-based models handled the mixed operational, geographic, and temporal features more effectively than a no-signal baseline in the route-status experiment.
Random Forest produced interpretable feature rankings and supported a working scenario dashboard.
Stratified holdouts and fixed random seeds made experiments reproducible.
Combining model probabilities with lane baselines, seasonal rules, and what-if neutralization made the prototype more useful than a standalone score.
What did not work
The disruption-target Random Forest generalizes weakly: test ROC-AUC is 0.6226, far below its 0.9984 training score.
Severe class imbalance suppresses disruption detection and makes a high-accuracy result misleading.
Time features such as year and weeks_since_start dominate importance and may capture memorized temporal patterns rather than stable operational relationships.
The policy experiment improved no current metric and produced $0 net modeled savings under its tested assumptions.
Why
The gap between training and test performance is consistent with overfitting, temporal drift, and the difficulty of learning a rare event from limited positive observations. Some useful signals are also contextual or external: weather, port closures, labor disputes, and geopolitical shocks may not be fully represented in the supplied tables. A strong benchmark should therefore use chronological splits, stronger rare-event metrics, and domain-tested intervention costs.

Next Steps
Publish final, reproducible notebook outputs and exact model artifacts.
Improve minority-class precision and recall with temporal validation, class weighting, calibration, and resampling tests.
Add robust cross-validation and a strictly chronological holdout that does not allow future-looking features.
Remove or isolate dominant time features to test whether the model generalizes across dates.
Evaluate fairness and calibration across industries, regions, routes, and shipping modes.
Validate seasonal, geopolitical, and work-around rules against external, domain-authoritative sources.
Revisit intervention thresholds using shipment-specific costs and end-to-end delay impacts.
Add automated data ingestion, data validation, retraining, and model-performance monitoring.
Improve portability by removing notebook-local absolute paths and pinning reproducible dependency versions.
License
This repository does not currently contain a license file. In the absence of an explicit open-source license, reuse rights are not granted. The team should have the Challenge Advisor approve a license before distributing reuse terms to external users.

Thank you to Challenge Advisor Calvin Miller, AI Studio Coach Swagath Babu, and the Break Through Tech AI Studio team for their guidance and support.

Code
Ask a follow-up. Type @ to add references.

## Repository Structure

```text
.
├── Challenge-Project-Overview.md
├── Getting-Started-for-Fellows.md
├── data/
│   ├── Global Supply Chain Disruption Dataset (2015–2026).zip
│   └── dataCleaning.ipynb
├── notebooks/
│   ├── Accenture_ML_model.ipynb
│   ├── Accenture2B_ML Model.ipynb
│   ├── Accentre2B_RandomForestModel.ipynb
│   ├── Accenture2B_RandomForestModel.html
│   ├── Accenture2B_XGBoostModel
│   └── evaluate_policy-2.ipynb
└── dashboard/
    ├── app.py
    ├── engine.py
    ├── train_model.py
    ├── config.py
    └── requirements.txt
