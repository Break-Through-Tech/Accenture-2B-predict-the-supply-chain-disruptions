# Predicting Supply Chain Disruptions
### Accenture 2B | Break Through Tech AI Studio — Fall 2026

An end-to-end machine learning and supply chain intelligence project that predicts next-week shipping disruptions, identifies high-risk routes, and translates predictive insights into actionable business decisions through an interactive Streamlit dashboard.

**Company / Organization:** Accenture  
**Challenge Advisor:** Ashok Shivarajan ([ashok27kumar@gmail.com](mailto:ashok27kumar@gmail.com))  
**AI Studio Coach:** Swagath Babu ([swagath.babu@breakthroughtech.org](mailto:swagath.babu@breakthroughtech.org))  
**Program:** Break Through Tech AI Studio — Fall 2026

---

## Table of Contents

1. [About Accenture](#-about-accenture)
2. [Project Overview](#-project-overview)
3. [Business Objectives](#-business-objectives)
4. [Dataset](#-dataset)
5. [Exploratory Data Analysis](#-exploratory-data-analysis)
6. [Data Cleaning and Feature Engineering](#-data-cleaning-and-feature-engineering)
7. [Machine Learning Methodology](#-machine-learning-methodology)
8. [Model Evaluation and Results](#-model-evaluation-and-results)
9. [Explainability and Geographic Risk Analysis](#-explainability-and-geographic-risk-analysis)
10. [Financial Impact and Intervention Analysis](#-financial-impact-and-intervention-analysis)
11. [Interactive Supply Chain Risk Radar](#-interactive-supply-chain-risk-radar)
12. [Technology Stack](#-technology-stack)
13. [Repository Structure](#-repository-structure)
14. [Installation and Getting Started](#-installation-and-getting-started)
15. [Limitations and Future Directions](#-limitations-and-future-directions)
16. [Team Members](#-team-members)
17. [Acknowledgements](#-acknowledgements)

---

## 🏢 About Accenture

[Accenture](https://www.accenture.com/) is a global professional services company providing strategy, consulting, technology, and operations services. Through innovative technologies and data-driven solutions, Accenture helps organizations improve operational performance, strengthen business resilience, and deliver value to customers.

## 🎯 Project Overview

Global supply chains face increasing uncertainty from geopolitical conflicts, extreme weather, port congestion, commodity price fluctuations, transportation delays, and other operational disruptions.

These events can create cascading consequences, including increased freight costs, delayed deliveries, inventory shortages, and financial losses.

Our project addresses this challenge by developing a machine learning-based supply chain intelligence system that combines operational and contextual data to predict upcoming disruptions and support proactive mitigation decisions.

Rather than simply identifying historical disruptions, our solution aims to help supply chain managers understand **where disruptions are most likely to occur, what factors are driving the risk, and which alternative actions could reduce potential operational exposure.**

### Core Capabilities

| Capability | Description |
|---|---|
| Disruption Prediction | Estimate the probability of a supply chain disruption in the following week. |
| Risk Identification | Identify high-risk routes, ports, destinations, and shipping methods. |
| Explainable AI | Identify influential disruption drivers using feature importance and SHAP-based analysis. |
| Scenario Analysis | Compare alternative ports and shipping configurations under different operating conditions. |
| Financial Analysis | Evaluate potential intervention costs, disruption exposure, and modeled financial outcomes. |
| Decision Support | Deliver predictive insights through an interactive Streamlit dashboard. |

### Business Relevance

The system is designed to help supply chain decision-makers:

- Identify potentially vulnerable routes before disruptions occur.
- Prioritize high-risk shipments and transportation networks.
- Understand the operational factors contributing to elevated risk.
- Compare alternative shipping routes and ports.
- Evaluate potential mitigation strategies and their financial implications.

---

## 🎯 Business Objectives

Our project focuses on three primary objectives:

**1. Predict Disruptions**

Develop classification and regression models using historical supply chain time-series data to estimate next-week disruption risk and shipping delays.

**2. Flag Risk Early**

Generate interpretable risk scores to identify vulnerable routes, suppliers, ports, and shipping networks while detecting early warning signals.

**3. Quantify Business Impact**

Translate model predictions into financial and operational insights through cost projections, intervention scenarios, and interactive dashboards.

---

## 📊 Dataset

**Primary Dataset:** Global Supply Chain Disruption Dataset (2015–2026)  
**Original Challenge Dataset Reference:** [Kaggle – Datathon 2022 UPC Accenture](https://www.kaggle.com/competitions/datathon-2022-upc-accenture/overview)

**Data Format:** CSV  
**Time Period:** January 2015 – December 2026  
**Coverage:** 50 trade routes across 10 countries  
**Temporal Coverage:** 626 weekly observations

The project combines six interconnected datasets containing operational, geographic, economic, and geopolitical information.

### Dataset Overview

| Dataset | Rows | Description |
|---|---:|---|
| `weekly_route_operations.csv` | 31,300 | Weekly route operations, shipping delays, freight costs, port congestion, fuel costs, weather, geopolitical risk, and route status. |
| `geopolitical_events.csv` | 10,003 | Geopolitical events, severity, affected regions, duration, and modeled risk increases. |
| `commodity_market.csv` | 626 | Weekly oil, natural gas, steel, wheat, and copper prices, along with a commodity stress index. |
| `weekly_timeline.csv` | 626 | Weekly calendar dates covering January 2015 through December 2026. |
| `trade_routes.csv` | 50 | Origin and destination locations, transportation distances, shipping methods, and estimated transit times. |
| `country_metadata.csv` | 10 | Country-level economic indicators, trade dependency, port capacity, and logistics performance. |

### Target Variable

The primary classification target is:

`target_disrupted_next_week`

This variable identifies whether a route is expected to experience a disruption in the following week.

The model-ready Random Forest dataset contains:

- **31,050 observations**
- **133 features**
- **992 disruption observations (3.19%)**
- **30,058 non-disruption observations**

The target is highly imbalanced, making accurate identification of rare disruption events a central modeling challenge.

---

## 🔍 Exploratory Data Analysis

We conducted exploratory data analysis (EDA) to understand the distribution of supply chain disruptions and identify potential predictors.

### 1. Route Status Distribution

Across the 31,300 route-week observations:

| Route Status | Observations | Percentage |
|---|---:|---:|
| Normal | 10,187 | 32.8% |
| Delayed | 19,882 | 64.0% |
| Disrupted | 981 | 3.2% |

The analysis reveals that most route observations experience some level of delay, while severe disruptions represent a relatively small proportion of the dataset.

This imbalance motivates the use of class-aware modeling techniques and evaluation metrics beyond accuracy.

### 2. Feature Correlation Analysis

Our exploratory analysis identified several variables associated with next-week disruption outcomes:

- Oil prices
- Weeks since the start of the dataset
- Year
- Shipping delays and rolling delay averages
- Geopolitical risk scores
- Freight costs
- Route status

Oil prices exhibited the strongest positive Pearson correlation with next-week disruption in the exploratory analysis.

### 3. Key Observations

- Shipping delays provide important operational signals for identifying elevated route risk.
- Freight costs and geopolitical risk scores are relevant contextual predictors.
- Weather, port congestion, and commodity prices contribute additional information.
- Temporal variables can capture historical patterns but may introduce overfitting when predicting unseen time periods.

---

## 🛠️ Data Cleaning and Feature Engineering

The six datasets were integrated into a unified modeling pipeline.

Our preprocessing workflow included:

1. Loading and merging operational, geopolitical, commodity, route, timeline, and country-level datasets.
2. Standardizing column names and parsing date variables.
3. Handling missing values and categorical variables.
4. Encoding categorical features into machine-learning-compatible representations.
5. Engineering lagged and rolling-window features to capture historical trends.
6. Creating time-based features to capture seasonality and temporal patterns.
7. Constructing the next-week disruption target.
8. Preparing reproducible training and testing datasets.

A stratified 75/25 train-test split with a fixed random state of 42 was used in the dashboard's Random Forest training pipeline.

We also considered temporal information leakage, particularly when engineering lagged variables and evaluating generalization across different periods.

---

## 🤖 Machine Learning Methodology

We experimented with multiple machine learning approaches to evaluate their effectiveness in identifying supply chain disruptions.

### 1. Random Forest

Random Forest was used as the primary classification approach for predicting next-week disruption risk.

The dashboard training configuration uses:

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 150 |
| Maximum depth | 15 |
| Minimum samples per split | 5 |
| Minimum samples per leaf | 2 |
| Feature sampling | Square root |
| Class balancing | Balanced subsampling |
| Random state | 42 |

Random Forest was selected because it:

- Captures nonlinear relationships between operational variables.
- Handles complex interactions among supply chain risk factors.
- Supports feature importance analysis.
- Provides probability estimates for risk scoring.
- Supports class-balancing strategies.

### 2. XGBoost

We also experimented with XGBoost to evaluate whether gradient-boosted decision trees could improve predictive performance.

The experimentation included:

- Hyperparameter tuning.
- Five-fold stratified cross-validation.
- Optimization of tree depth and number of estimators.
- Learning-rate and subsampling adjustments.
- ROC-AUC-based model evaluation.

### 3. Logistic Regression

Logistic Regression was included as an interpretable baseline to compare traditional statistical classification against more complex tree-based approaches.

### 4. Evaluation Metrics

We used multiple metrics to evaluate model performance:

| Metric | Purpose |
|---|---|
| ROC-AUC | Measures the model's ability to distinguish between disruption and non-disruption observations. |
| PR-AUC | Evaluates precision and recall under severe class imbalance. |
| Accuracy | Measures overall classification correctness. |
| Precision | Measures the proportion of predicted disruptions that are actual disruptions. |
| Recall | Measures the proportion of actual disruptions successfully identified. |
| F1-Score | Balances precision and recall. |
| MAE | Measures average absolute prediction error for delay forecasting. |
| MSE | Measures squared prediction error. |

---

## 📈 Model Evaluation and Results

Our experiments demonstrate the importance of evaluating predictive performance on unseen observations rather than relying exclusively on training performance.

### Random Forest: Binary Disruption Prediction

The dashboard's Random Forest model produced the following results:

| Evaluation Metric | Training | Testing |
|---|---:|---:|
| ROC-AUC | 0.9984 | 0.6226 |
| MSE | 0.0318 | 0.0515 |

The model demonstrates a substantial gap between training and testing performance, indicating overfitting and limited generalization.

The final test ROC-AUC of approximately 0.62 suggests that the model has some ability to rank disruption risk, but additional improvements are necessary before operational deployment.

### Random Forest: Three-Class Route Status Classification

A separate experiment evaluated classification across three route-status categories:

| Metric | Result |
|---|---:|
| Test Accuracy | 68.7% |
| Macro F1-Score | 57.2% |
| Majority-Class Baseline Accuracy | 63.9% |

The model outperformed the majority-class baseline in overall accuracy. However, recall for the minority disrupted class remains limited.

### Financial and Delay Prediction Experiments

Additional experiments evaluated shipping-delay predictions and intervention policies.

The chronological delay-regression experiment reported an MAE of 2.55 days.

The initial next-week disruption experiment presented in our final presentation reported an out-of-sample ROC-AUC of approximately 0.62, compared with an in-sample ROC-AUC of approximately 0.998.

These results reinforce the importance of temporal validation and preventing the model from memorizing historical time patterns.

**Key takeaway:** Predicting rare, high-cost disruptions remains more challenging than identifying common operational delays. Future improvements should prioritize minority-class recall, temporal generalization, and probability calibration.

---

## 🔬 Explainability and Geographic Risk Analysis

Predictive performance alone is insufficient for supply chain decision-making. Managers must also understand why particular routes receive elevated risk scores.

We incorporated feature importance analysis and SHAP-based explainability to investigate the factors contributing to disruption risk.

### Key Risk Drivers

Our model experiments identified several influential features:

- Geopolitical risk scores and their lagged values.
- Weather disruption scores.
- Shipping delays and rolling delay averages.
- Freight costs.
- Port congestion.
- Commodity prices.
- Destination port capacity and geographic characteristics.

### Geographic Analysis

We also explored geographic risk patterns across U.S. destination states and entry ports.

The analysis helps visualize:

- High-risk shipping entry points.
- Geographic concentrations of operational exposure.
- Destination-specific vulnerabilities.
- Potential alternative ports for rerouting.

By combining geographic information with predictive risk scores, the system provides a more actionable perspective on supply chain vulnerabilities.

---

## 💰 Financial Impact and Intervention Analysis

An important component of our project is translating predictive insights into potential business value.

We developed financial impact and intervention analyses to examine how different shipping methods could be affected by operational disruptions and mitigation decisions.

### 1. Cost Modeling

The project incorporates illustrative disruption and delay cost assumptions to estimate financial exposure.

The evaluation framework considers:

- Shipping delays.
- Severe disruption events.
- Transportation methods.
- Intervention costs.
- Potential reductions in shipping delays.

### 2. Intervention Rate Analysis

We examined the percentage of shipments recommended for intervention across four transportation methods:

- Air
- Rail
- Road
- Sea

In the analyzed scenario, road transportation accounted for the largest recommended intervention rate, at approximately 51.6%.

Rail accounted for approximately 3.6%, while air accounted for 0.2% and sea approximately 0%.

These values reflect the model's intervention policy under the tested assumptions, rather than universal transportation risk levels.

### 3. Policy Evaluation

We compared a baseline strategy of never intervening against a model-guided intervention strategy.

The current policy evaluation produced approximately $0 in net modeled savings under the tested assumptions.

This is an important finding: predictive risk scores do not automatically translate into financial benefits. Effective intervention requires appropriately calibrated risk thresholds, realistic intervention costs, and validated estimates of how mitigation changes actual outcomes.

The financial framework therefore serves as a foundation for future decision optimization rather than evidence of realized cost savings.

---

## 🖥️ Interactive Supply Chain Risk Radar

To translate our machine learning experiments into a practical decision-support tool, we developed an interactive Streamlit dashboard.

The dashboard allows users to explore potential supply chain scenarios, evaluate disruption probabilities, and compare alternative mitigation strategies.

### Dashboard Capabilities

**1. Scenario-Based Risk Assessment**

Users can configure shipment and operational characteristics, including:

- Origin and destination.
- Industry and shipping route.
- Shipping date.
- Port selection.
- Congestion and shipping delays.
- Inventory and transportation costs.
- Fuel costs.

The trained Random Forest model estimates disruption probabilities and assigns risk tiers:

- Low
- Moderate
- Elevated
- High

**2. Risk Driver Attribution**

The dashboard provides insights into the operational variables contributing to elevated disruption probabilities.

**3. What-If Scenario Analysis**

Users can evaluate how neutralizing individual risk drivers may change the model's predicted risk.

**4. Alternative Port Comparison**

The dashboard compares potential alternative ports using modeled risk and transportation distance.

**5. Seasonal and Operational Alerts**

Rule-based alerts identify potentially vulnerable periods and conditions, including:

- Hurricane season.
- Lunar New Year.
- Peak retail season.
- Major shipping chokepoints.

**6. Mitigation Workarounds**

The dashboard provides suggested workarounds for elevated-risk scenarios to support proactive supply chain planning.

### Running the Dashboard

The dashboard requires trained model artifacts before it can perform scenario scoring.

See [Installation and Getting Started](#-installation-and-getting-started) for instructions.

---

## 💻 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, Random Forest, XGBoost |
| Explainable AI | Feature Importance, SHAP |
| Data Visualization | Matplotlib |
| Interactive Dashboard | Streamlit |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook, Google Colab |
| Version Control | Git, GitHub |

---

## 📁 Repository Structure

```text
.
├── README.md
├── Challenge-Project-Overview.md
├── Getting-Started-for-Fellows.md
│
├── data/
│   ├── Global Supply Chain Disruption Dataset (2015–2026).zip
│   └── dataCleaning.ipynb
│
├── notebooks/
│   ├── Accenture_ML_model.ipynb
│   ├── Accenture2B_ML Model.ipynb
│   ├── Accentre2B_RandomForestModel.ipynb
│   ├── Accenture2B_RandomForestModel.html
│   ├── Accenture2B_XGBoostModel
│   └── evaluate_policy-2.ipynb
│
└── dashboard/
    ├── app.py
    ├── engine.py
    ├── train_model.py
    ├── config.py
    └── requirements.txt
```

### Key Files

| File | Description |
|---|---|
| `data/dataCleaning.ipynb` | Dataset cleaning, integration, and preprocessing. |
| `notebooks/Accenture_ML_model.ipynb` | End-to-end modeling, validation, baseline comparisons, and financial policy evaluation. |
| `notebooks/Accentre2B_RandomForestModel.ipynb` | Random Forest experiments, feature importance, and ROC analysis. |
| `notebooks/Accenture2B_ML Model.ipynb` | Route-status classification and majority-class baseline comparison. |
| `notebooks/Accenture2B_XGBoostModel` | XGBoost experimentation and hyperparameter tuning. |
| `notebooks/evaluate_policy-2.ipynb` | Delay, disruption, and financial-impact policy evaluation. |
| `dashboard/train_model.py` | Trains the Random Forest model and exports model artifacts. |
| `dashboard/engine.py` | Scenario generation, probability scoring, driver attribution, and port comparisons. |
| `dashboard/app.py` | Main Streamlit dashboard application. |
| `dashboard/config.py` | Route, port, industry, calendar, and recommendation configurations. |

---

## 🚀 Installation and Getting Started

### Prerequisites

- Python 3.9 or later.
- pip package manager.
- Jupyter Notebook or JupyterLab.
- Internet connection for installing dependencies.

### 1. Clone the Repository

```bash
git clone https://github.com/Break-Through-Tech/Accenture-2B-predict-the-supply-chain-disruptions.git

cd Accenture-2B-predict-the-supply-chain-disruptions
```

### 2. Install Dependencies

For notebook experimentation:

```bash
python -m pip install --upgrade pip

pip install pandas numpy matplotlib scikit-learn xgboost jupyter
```

For the interactive dashboard:

```bash
cd dashboard

pip install -r requirements.txt
```

### 3. Run the Notebooks

From the project root:

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory to explore data preparation, model training, evaluation, and financial analysis.

Begin with `data/dataCleaning.ipynb` to understand the preprocessing workflow.

### 4. Train the Dashboard Model

From the `dashboard/` directory:

```bash
python train_model.py --csv "PATH/TO/model_ready_dataset.csv"
```

The model training script exports the following artifacts:

```text
dashboard/
└── artifacts/
    ├── model.joblib
    ├── meta.json
    └── reference.csv.gz
```

To test the model without dominant time features:

```bash
python train_model.py \
    --csv "PATH/TO/model_ready_dataset.csv" \
    --drop-time-features
```

### 5. Launch the Streamlit Dashboard

From the `dashboard/` directory:

```bash
streamlit run app.py
```

**Note:** The dashboard requires the model artifacts to be generated before launch. The CSV supplied to the training script must contain the `target_disrupted_next_week` target column. Use the preprocessing workflow to prepare the model-ready dataset.

---

## ⚠️ Limitations and Future Directions

Although our project demonstrates an end-to-end predictive analytics and decision-support workflow, several challenges remain before the system could be deployed in a real-world supply chain environment.

### 1. Improve Generalization

The substantial difference between training and testing ROC-AUC indicates overfitting.

Future work should:

- Implement chronological train-validation-test splits.
- Evaluate performance across unseen time periods.
- Investigate temporal drift.
- Reduce dependence on dominant time-derived features.
- Improve probability calibration.

### 2. Address Class Imbalance

Severe disruptions represent only approximately 3.2% of observations.

Future work should explore:

- Class weighting.
- Oversampling and undersampling.
- Threshold optimization.
- Precision-recall trade-offs.
- Improved minority-class recall.

The objective is to identify high-cost disruptions without generating an impractical number of false alarms.

### 3. Incorporate Real-Time External Data

The current system relies primarily on historical datasets.

Future improvements could integrate:

- Live shipping and vessel-tracking information.
- Port congestion and closure updates.
- Weather forecasts.
- Geopolitical news and event data.
- Real-time commodity prices.

### 4. Extend Forecasting Horizons

Expand beyond next-week predictions to forecast potential disruptions approximately 4–8 weeks in advance.

This would provide supply chain managers with additional time to adjust suppliers, inventory, and transportation routes.

### 5. Improve Intervention Recommendations

Further develop the decision-support framework by incorporating shipment-specific costs, intervention effectiveness, and alternative transportation capacity.

The goal is to recommend mitigation strategies that minimize expected financial losses rather than simply flagging high-risk shipments.

### 6. Develop a Live Monitoring Dashboard

Extend the current Streamlit prototype into a more comprehensive operational monitoring system with automated data ingestion, model retraining, risk alerts, and performance tracking.

---

## 👥 Team Members

**Accenture 2B — Break Through Tech AI Studio, Fall 2026**

| Team Member | GitHub |
|---|---|
| Jacky Lin | [@lyunljl](https://github.com/lyunljl) |
| Bomi Shin | [@b2507s](https://github.com/b2507s) |
| Eiliyah Sarowar | [@eilstars](https://github.com/eilstars) |
| Valeria Olguin | [@v-yaya](https://github.com/v-yaya) |
| Chelsea Romero Carino | [@ChelseaRomero](https://github.com/ChelseaRomero) |
| Zejd Avdovic | — |
| Renee Ngai | [@reneengai126](https://github.com/reneengai126) |

---

## 🙏 Acknowledgements

We would like to express our gratitude to:

- **Ashok Shivarajan**, our Accenture Challenge Advisor.
- **Swagath Babu**, our Break Through Tech AI Studio Coach.
- **Break Through Tech**, for providing the opportunity to collaborate on an industry-focused machine learning project.
- **Accenture**, for presenting a meaningful business challenge that allowed us to explore the application of machine learning, predictive analytics 
