# Adult Census Income

## Project Overview
The Adult Income Prediction project focuses on developing a machine learning classification model to predict whether an individual's annual income exceeds $50K or below $50K. The project uses the UCI Adult (Census Income) dataset, which contains information about individuals, including age, education, occupation, workclass, marital status, hours worked per week and capital gains/losses.

---

## Problem Statement
The objective of this project is to Predict whether annual income of an individual exceeds $50K/yr based on census data. The project aims to identify patterns and relationships between socioeconomic factors and income levels while developing a reliable predictive model. The trained model is subsequently deployed through a **Streamlit** web application to provide interactive income predictions based on user inputs.

---

## Dataset Overview

The project uses the **Adult Census Income Dataset** from the UCI Machine Learning Repository.

The dataset contains demographic, educational, and employment-related information about individuals, which is used to predict whether their annual income exceeds $50,000.

| Attribute | Description |
|---|---|
| Dataset Name | Adult Census Income Dataset |
| Source | UCI Machine Learning Repository |
| Problem Type | Binary Classification |
| Total Features | 14 independent variables |
| Target Variable | Income |
| Target Classes | `<=50K` and `>50K` |
| Feature Types | Numerical and Categorical |
| Data Format | CSV |

### Key Features

- **Demographic:** Age, Sex, Race, Native Country
- **Educational:** Education, Education Number
- **Employment:** Workclass, Occupation, Hours per Week
- **Financial:** Capital Gain, Capital Loss
- **Social:** Marital Status, Relationship

### Target Variable

The target variable `income` represents the annual income category of an individual:

- `<=50K`: Annual income is $50,000 or below.
- `>50K`: Annual income exceeds $50,000.

---

## Project Workflow
The project follows the following workflow:
```mermaid
flowchart TD
    A[Data Import] --> B[Data Cleaning]
    B --> C[Outlier Detection]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Importance Analysis]
    E --> F[Data Preprocessing]
    F --> G[ML Model Training & Evaluation]
    G --> H[Hyperparameter Tuning]
    H --> I[Final Model Selection]
    I --> J[Final Evaluation on Test Data]
```
---


## Exploratory Data Analysis

1. Capital gain generally increases with education level. For individuals having 12-15 years of education it has shown substantial growth. Individuals with ‘Prof-school’ education exhibit the highest capital gains. Capital loss shows variability among individuals with lower education levels (1–8 years). From secondary education levels (up to ‘12th’), there is an increasing trend in losses.
<img width="1189" height="390" alt="image" src="https://github.com/user-attachments/assets/37ae7375-c931-4e08-9acf-ddd61369fa8b" />

2. The majority of individuals are non-government employees. Capital gain for both groups is concentrated around zero, although some non-government employees have significantly higher capital gains than others. A small number of gov-employees show high capital gain. Similarly, capital loss is concentrated around zero for both groups, with some non-government employees exhibiting higher capital losses than others.

3. Capital_gain and capital_loss show significant outliers, representing individuals with unusually high profits or losses. These variables are highly skewed and zero-dominated.
<img width="965" height="292" alt="image" src="https://github.com/user-attachments/assets/8d0a4e9b-dcfe-4201-bb8c-20ad85fc77db" />

Log transformation reduces the scale of Capital gain and Capital loss. However, Skewness remains because most values are zero.
<img width="1232" height="472" alt="image" src="https://github.com/user-attachments/assets/716a1cf9-7a18-4f7f-9e84-ee246199f8f0" />


4. The features education, marital_status, and relationship show statistically significant associations with the target variable income. They also show strong categorical association (high Cramer's V) and high mutual information with 'income', suggesting that they are potentially important predictors for the machine learning models.

| **Feature** | **Mutual Information (MI)** | **Chi-Square** | **p-value** | **Cramér's V** | **Significance / Strength** |
|---|---:|---:|---:|---:|---|
| marital_status | 0.182576 | 6517.741654 | 0.000000e+00 | 0.447404 | sig/strong |
| education | 0.148494 | 4429.653302 | 0.000000e+00 | 0.368838 | sig/strong |
| relationship | 0.084895 | 6699.076897 | 0.000000e+00 | 0.453585 | sig/strong |
| occupation | 0.070357 | 4031.974280 | 0.000000e+00 | 0.351892 | sig/strong |

---

### Key findings

1. The features education, marital_status, and relationship show statistically significant associations with the target variable income. They also show strong categorical association (high Cramer's V) and high mutual information with 'income', suggesting that they are potentially important predictors for the machine learning models.

| **Feature** | **Mutual Information (MI)** | **Chi-Square** | **p-value** | **Cramér's V** | **Significance / Strength** |
|---|---:|---:|---:|---:|---|
| marital_status | 0.182576 | 6517.741654 | 0.000000e+00 | 0.447404 | sig/strong |
| education | 0.148494 | 4429.653302 | 0.000000e+00 | 0.368838 | sig/strong |
| relationship | 0.084895 | 6699.076897 | 0.000000e+00 | 0.453585 | sig/strong |
| occupation | 0.070357 | 4031.974280 | 0.000000e+00 | 0.351892 | sig/strong |

2. Feature importance using Random Forest

'race' and 'gov_employee' are statistically significant with respect to 'income', but they show very weak association (low Cramer's V), low mutual information, and very low feature importance in the Random Forest model. This suggests that 'race' and 'gov_employee' has little contribution in predicting income and may be considered for removal from the model.

| **Feature** | **Feature Importance (FI)** |
|---|---:|
| marital_status | 0.190267 |
| capital_gain | 0.147357 |
| relationship | 0.095549 |
| occupation | 0.095095 |
| age | 0.087514 |
| education | 0.087119 |
| education_num | 0.081187 |
| hours_per_week | 0.060879 |
| fnlwgt | 0.043507 |
| capital_loss | 0.040375 |
| gender | 0.024754 |
| workclass | 0.024157 |
| native_country | 0.010501 |
| race | 0.008181 |
| gov_employee | 0.003559 |

---

## Data Preprocessing

## Machine Learning Models
The following models were evaluated:

## Model Evaluation
The model were evaluated using:

-Accuracy
-Precision

Since the dataset is imbalanced precision, were given greater importance
**Model Evaluation**
| MODEL | Precision | Recall | f1-score |
|---|---:|---:|---:|---:|

## Model Validation
To obtain more reliable estimate of model performance:

-
-

## Final Results
The final model achieved:

## Project Structure

Clone the repository:

git clone https://github.com/username/customer-churn-prediction.git
cd customer-churn-prediction

Create a virtual environment:

python -m venv venv

Activate the environment:
Windows
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

## Usage
Run the application:

streamlit run app/app.py

The application allows users to enter customer information and receive a churn prediction.

## Deployment
The machine learning model was deployed using Streamlit.
The application provides an interface where users can input customer information and obtain predictions from the trained model.

## Future Improvements

## License
This project is licensed under the MIT License.











