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

## # Predicting Supply Chain Disruptions | Accenture 2B

**Break Through Tech AI Studio — Fall 2026**

## Project Highlights

- Developed an end-to-end machine learning system using **Random Forest and XGBoost** to predict next-week supply chain disruptions using operational, geopolitical, economic, and transportation data.
- Integrated **6 datasets covering 50 international trade routes across 10 countries and 626 weeks (2015–2026)** to identify patterns associated with shipping delays and disruptions.
- Achieved an out-of-sample **ROC-AUC of 0.62** in the Random Forest evaluation, demonstrating the model's ability to distinguish disruption risk while identifying opportunities to improve generalization.
- Applied **SHAP-based explainability and feature importance analysis** to identify key disruption drivers, including geopolitical risk, shipping delays, freight costs, and commodity prices.
- Developed a financial impact and intervention framework to evaluate potential mitigation strategies across air, rail, road, and sea transportation.
- Built an interactive **Streamlit Supply Chain Risk Radar** to visualize route-level risk, compare alternative ports, explore what-if scenarios, and generate mitigation recommendations.

---

##  Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Break-Through-Tech/Accenture-2B-predict-the-supply-chain-disruptions.git

cd Accenture-2B-predict-the-supply-chain-disruptions
```

### 2. Set Up the Environment

Create and activate a Python virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Mac/Linux:**
```bash
source venv/bin/activate
```

**Windows:**
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

Install the required machine learning and data processing libraries:

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap
```

For the interactive dashboard:

```bash
pip install streamlit joblib
```

### 4. Access the Dataset

The project uses the Global Supply Chain Disruption Dataset (2015–2026), consisting of six interconnected CSV datasets.

Original challenge dataset reference:

[Kaggle – Datathon 2022 UPC Accenture](https://www.kaggle.com/competitions/datathon-2022-upc-accenture/overview)

Download and organize the datasets in the `data/` directory.

### 5. Run the Notebooks

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Recommended workflow:

1. Run `data/dataCleaning.ipynb` to clean, merge, and preprocess the datasets.
2. Explore the modeling notebooks in `notebooks/`.
3. Run the Random Forest and XGBoost experiments.
4. Execute the evaluation notebooks to reproduce model comparisons and financial impact analyses.

### 6. Run the Streamlit Dashboard

Navigate to the dashboard directory:

```bash
cd dashboard
```

Train the model and generate the required artifacts:

```bash
python train_model.py --csv "PATH/TO/model_ready_dataset.csv"
```

Launch the dashboard:

```bash
streamlit run app.py
```

**Note:** The dashboard requires the trained model artifacts and model-ready dataset. Update file paths to match your local dataset organization.

---

## Project Overview

### Program and Host Company

This project was developed as part of the **Break Through Tech AI Studio Fall 2026 program**, in collaboration with Accenture.

**Host Company:** Accenture  
**Challenge:** Predicting Supply Chain Disruptions  
**Challenge Advisor:** Ashok Shivarajan  
**AI Studio Coach:** Swagath Babu

### Problem Statement

Global supply chains face increasing uncertainty from geopolitical conflicts, extreme weather, port congestion, commodity price fluctuations, and transportation delays.

These disruptions can create cascading operational consequences, including increased freight costs, delayed deliveries, inventory shortages, and financial losses.

Traditional supply chain management often relies on historical reporting and reactive responses after disruptions have already occurred.

Our project addresses this challenge by developing a predictive machine learning system that identifies potential supply chain disruptions before they happen and translates predictive insights into actionable business decisions.

### Project Objectives

Our solution focuses on three primary objectives:

**1. Predict Disruptions**

Develop machine learning models to classify and forecast next-week supply chain disruptions using historical operational and contextual data.

**2. Identify High-Risk Routes**

Generate risk scores to identify vulnerable transportation routes, ports, and destinations while identifying early warning signals.

**3. Quantify Business Impact**

Translate predictive insights into financial projections and potential mitigation strategies to support supply chain decision-making.

### Real-World Significance

The project aims to support supply chain managers and logistics decision-makers by:

- Identifying vulnerable shipping routes before disruptions occur.
- Prioritizing high-risk shipments and transportation networks.
- Understanding the operational and geopolitical factors contributing to elevated risk.
- Evaluating alternative ports and transportation methods.
- Comparing potential intervention strategies and their financial implications.

---

##  Data Exploration

### Dataset Overview

Our project integrates six datasets covering 50 international trade routes across 10 countries and 626 weekly observations from 2015 to 2026.

**Data Format:** CSV  
**Number of Datasets:** 6  
**Total Operational Observations:** 31,300

| Dataset | Rows | Description |
|---|---:|---|
| `weekly_route_operations` | 31,300 | Shipping delays, freight costs, congestion, weather, geopolitical risk, and route status. |
| `geopolitical_events` | 10,003 | Event type, severity, affected regions, duration, and risk increases. |
| `commodity_market` | 626 | Weekly oil, natural gas, steel, wheat, and copper prices, plus a stress index. |
| `weekly_timeline` | 626 | Weekly calendar dates from January 2015 to December 2026. |
| `trade_routes` | 50 | Origin, destination, transportation distance, shipping method, and transit days. |
| `country_metadata` | 10 | Income group, trade dependency, port capacity, and logistics index. |

### Data Preprocessing

We performed the following preprocessing steps:

- Integrated the six datasets into a unified modeling dataset.
- Cleaned and standardized numerical and categorical variables.
- Processed temporal variables and weekly observations.
- Engineered lagged and rolling-window features to capture historical operational trends.
- Constructed the next-week disruption prediction target.
- Prepared model-ready features for classification and regression experiments.

### Exploratory Data Analysis Findings

**1. Distribution of Route Status**

Across 31,300 route-week observations:

| Route Status | Observations | Percentage |
|---|---:|---:|
| Normal | 10,187 | 32.8% |
| Delayed | 19,882 | 64.0% |
| Disrupted | 981 | 3.2% |

The dataset is highly imbalanced, with severe disruptions accounting for only 3.2% of observations.

**2. Key Correlated Features**

Exploratory correlation analysis identified several variables associated with next-week disruption:

- Oil prices.
- Weeks since the beginning of the dataset.
- Year.
- Shipping delays and rolling delay averages.
- Geopolitical risk scores.
- Freight costs.

Oil prices exhibited the strongest positive Pearson correlation in the initial correlation analysis.

**3. Data Challenges**

Several challenges influenced the modeling process:

- Severe class imbalance, making disruption detection difficult.
- Temporal dependencies between weekly observations.
- Potential data leakage from time-based features.
- Complex interactions between geopolitical, economic, and operational factors.
- Differences in risk patterns across transportation methods and geographic regions.

---

## Model Development

### Machine Learning Approaches

We experimented with multiple machine learning techniques to identify the most effective approach for predicting supply chain disruptions.

**1. Random Forest**

Random Forest was used as a primary classification approach to predict next-week disruption probabilities.

The model captures nonlinear relationships and interactions between operational variables while supporting feature importance analysis and probability-based risk scoring.

Dashboard training configuration:

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 150 |
| Maximum depth | 15 |
| Minimum samples split | 5 |
| Minimum samples leaf | 2 |
| Feature sampling | Square root |
| Class balancing | Balanced subsampling |

**2. XGBoost**

We explored XGBoost to evaluate whether gradient-boosted decision trees could improve predictive performance.

The modeling process included:

- Hyperparameter tuning.
- Five-fold stratified cross-validation.
- Learning-rate optimization.
- Tree-depth and estimator adjustments.
- ROC-AUC-based evaluation.

**3. Logistic Regression**

Logistic Regression was included as an interpretable baseline for comparing traditional statistical classification against more complex tree-based models.

### Feature Engineering

We incorporated operational and contextual variables, including:

- Geopolitical risk scores and lagged values.
- Weather disruption indicators.
- Shipping delays and rolling averages.
- Freight costs.
- Port congestion.
- Commodity prices.
- Transportation route characteristics.
- Geographic and country-level indicators.

### Model Evaluation

We evaluated models using multiple metrics:

| Metric | Purpose |
|---|---|
| ROC-AUC | Measures the ability to distinguish disruption from non-disruption observations. |
| PR-AUC | Evaluates precision and recall under class imbalance. |
| Accuracy | Measures overall classification correctness. |
| Precision | Measures the reliability of predicted disruptions. |
| Recall | Measures the proportion of actual disruptions detected. |
| F1-Score | Balances precision and recall. |
| MAE / MSE | Evaluates prediction errors in delay and regression experiments. |

We also examined the difference between training and out-of-sample performance to assess model generalization and overfitting.

---

## 📈 Results & Key Findings

### 1. Random Forest Model Performance

The Random Forest evaluation demonstrated a substantial difference between training and testing performance.

| Metric | Training | Testing |
|---|---:|---:|
| ROC-AUC | 0.998 | 0.620 |

The high training ROC-AUC and considerably lower testing ROC-AUC indicate overfitting.

Although the model captures patterns within the training data, its ability to generalize to unseen observations remains a key area for improvement.

A separate next-week disruption experiment reported a ROC-AUC of approximately 0.415, highlighting the sensitivity of performance to the modeling and validation setup.

### 2. Feature Importance and Explainability

We used feature importance analysis and SHAP-based explainability to investigate the factors contributing to disruption risk.

Key influential features included:

- Geopolitical risk scores.
- Weather disruption scores.
- Shipping delays.
- Freight costs.
- Port congestion.
- Commodity market indicators.

Our analysis suggests that both operational conditions and external economic and geopolitical factors contribute to supply chain vulnerability.

### 3. Geographic Risk Analysis

We conducted geographic analysis to identify potentially vulnerable shipping entry points and destination regions.

This analysis provides a framework for:

- Identifying high-risk ports.
- Comparing geographic exposure.
- Evaluating alternative shipping destinations.
- Understanding regional supply chain vulnerabilities.

### 4. Financial Impact and Intervention Analysis

We developed a financial impact framework to evaluate potential mitigation strategies across air, rail, road, and sea transportation.

Our analysis examined:

- Predicted intervention rates by shipping method.
- Baseline versus model-guided intervention policies.
- Illustrative delay and disruption costs.
- Potential financial exposure under alternative scenarios.

The scenario analysis identified road transportation as having the highest recommended intervention rate, approximately 51.6%.

However, the tested intervention policy produced approximately $0 in net modeled savings. This demonstrates that identifying risk does not automatically translate into financial benefits without effective intervention strategies and realistic cost assumptions.

### 5. Interactive Supply Chain Risk Radar

We developed a Streamlit dashboard to operationalize model predictions and provide an interactive decision-support experience.

Key functionalities include:

- **Risk Assessment:** Estimate disruption probabilities and assign route-level risk tiers.
- **Risk Attribution:** Identify operational factors contributing to elevated risk.
- **What-If Analysis:** Explore how changes in individual risk drivers affect predicted probabilities.
- **Alternative Port Comparison:** Compare potential alternative ports using modeled risk and transportation distance.
- **Seasonal Alerts:** Identify potentially vulnerable periods and operational conditions.
- **Mitigation Recommendations:** Generate suggested workarounds for elevated-risk scenarios.

---

## 🚀 Next Steps

### 1. Improve Model Generalization

The substantial gap between training and testing ROC-AUC indicates overfitting.

Future work will focus on:

- Chronological train-validation-test splits.
- Reducing dependence on time-derived features.
- Evaluating performance across unseen time periods.
- Improving probability calibration.
- Testing additional regularization strategies.

### 2. Address Class Imbalance

Severe disruptions represent only approximately 3.2% of observations.

We plan to explore:

- Class weighting.
- SMOTE and other resampling approaches.
- Decision threshold optimization.
- Precision-recall trade-offs.
- Improved minority-class recall.

The goal is to identify high-cost disruptions while minimizing false alarms.

### 3. Incorporate Real-Time External Data

Future iterations could integrate:

- Live shipping and vessel-tracking data.
- Port congestion and closure updates.
- Weather forecasts.
- Geopolitical news and event data.
- Real-time commodity prices.

This would help validate whether the model can generalize beyond historical Kaggle data.

### 4. Extend Forecasting Horizons

Expand beyond next-week predictions to forecast potential disruptions 4–8 weeks in advance, giving supply chain managers more time to adjust inventory, suppliers, and transportation routes.

### 5. Optimize Mitigation Recommendations

Develop a more sophisticated decision-support framework that incorporates shipment-specific costs, intervention effectiveness, alternative transportation capacity, and expected financial losses.

### 6. Enhance the Interactive Dashboard

Continue developing the Streamlit Supply Chain Risk Radar with automated data ingestion, live risk monitoring, model retraining, and performance tracking.

---

## 📝 License

No open-source license has been specified for this project yet.

A license such as the [MIT License](https://opensource.org/license/mit) may be considered, subject to approval from the Accenture Challenge Advisor and confirmation of dataset redistribution rights.

---

## 📄 References

1. [Kaggle – Datathon 2022 UPC Accenture](https://www.kaggle.com/competitions/datathon-2022-upc-accenture/overview) — Original challenge dataset reference.
2. [Scikit-learn Documentation](https://scikit-learn.org/stable/) — Machine learning models, preprocessing, and evaluation.
3. [XGBoost Documentation](https://xgboost.readthedocs.io/) — Gradient-boosted decision trees.
4. [SHAP Documentation](https://shap.readthedocs.io/) — Explainable machine learning and feature attribution.
5. [Streamlit Documentation](https://docs.streamlit.io/) — Interactive dashboard development.

---

## 🙏 Acknowledgements

We would like to thank:

- **Ashok Shivarajan**, our Accenture Challenge Advisor, for providing the industry challenge.
- **Swagath Babu**, our Break Through Tech AI Studio Coach, for his guidance and support.
- **Accenture**, for presenting an industry-relevant challenge that allowed us to explore machine learning applications in supply chain resilience.
- **Break Through Tech**, for providing the opportunity to collaborate on an applied AI/ML project.

### Team Accenture 2B

- Jacky Lin
- Bomi Shin
- Eiliyah Sarowar
- Valeria Olguin
- Chelsea Romero Carino
- Zejd Avdovic
- Renee Ngai

