# House Price Prediction using Voting Regression

## Project Overview
This project builds an end-to-end supervised continuous regression pipeline to predict residential property prices (`price`) in King County using a **Voting Regressor** ensemble. By combining the top three individual regression models—**Gradient Boosting**, **XGBoost**, and **Random Forest**—the ensemble reduces individual model variance and achieves stronger generalization on unseen test data.

## Objectives
- Perform Exploratory Data Analysis (EDA) on property dimensions, quality ratings, temporal attributes, and geospatial coordinates.
- Engineer temporal (`sale_year`, `sale_month`, `house_age`, `is_renovated`, `years_since_renovation`) and spatial/ratio (`living_to_lot_ratio`, `basement_ratio`) features.
- Prevent data leakage by performing `train_test_split` before `zipcode` target encoding and `StandardScaler` fitting.
- Benchmark 7 regression algorithms and combine the top 3 into a `VotingRegressor`.
- Extract feature importances and provide an end-to-end inference function for new property valuations.

## Dataset Description
The dataset (`dataset/kc_house_data.csv`, 21,613 rows, 21 columns) contains King County home sales with:
- **Target**: `price`
- **Structural**: `bedrooms`, `bathrooms`, `floors`, `sqft_living`, `sqft_lot`, `sqft_above`, `sqft_basement`
- **Quality & Views**: `waterfront`, `view`, `condition`, `grade`
- **Temporal**: `date`, `yr_built`, `yr_renovated`
- **Geospatial & Neighborhood**: `zipcode`, `lat`, `long`, `sqft_living15`, `sqft_lot15`

## Repository Structure
```text
6/
├── dataset/
│   └── kc_house_data.csv
├── house_price_prediction_voting_regressor.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation
```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction_voting_regressor.ipynb
```

## Results (Test Set)
| Model | R² | MAE ($) | RMSE ($) |
| :--- | :---: | :---: | :---: |
| **Voting Regressor (RF + GB + XGB)** | **0.8924** | **65,448.11** | **127,556.07** |
| Gradient Boosting | 0.8890 | 67,068.67 | 129,514.47 |
| XGBoost | 0.8886 | 65,310.76 | 129,788.74 |
| Random Forest | 0.8720 | 71,308.49 | 139,122.90 |
| Linear Regression | 0.7891 | 104,255.66 | 178,549.24 |
| Ridge Regression | 0.7886 | 104,225.48 | 178,760.15 |
| Lasso Regression | 0.7883 | 104,276.45 | 178,893.72 |
| Decision Tree | 0.7410 | 92,836.47 | 197,865.17 |

- **Sample Inference**: A 4-bed, 2.5-bath, 2,400 sqft property in `zipcode=98052` was estimated at **$733,984.67**.

## Conclusion
The **Voting Regressor** outperformed all individual models in both **R² (0.8924)** and **RMSE ($127,556.07)**, demonstrating the effectiveness of combining diverse tree-based ensembles for real estate valuation.
