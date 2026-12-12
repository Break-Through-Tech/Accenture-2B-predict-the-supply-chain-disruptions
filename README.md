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
