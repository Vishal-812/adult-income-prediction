# Adult Census Income

## Project Overview
The Adult Income Prediction project focuses on developing a machine learning classification model to predict whether an individual's annual income exceeds $50K or below $50K. The project uses the UCI Adult (Census Income) dataset, which contains information about individuals, including age, education, occupation, workclass, marital status, hours worked per week and capital gains/losses.

---

## Problem Statement
The objective of this project is to Predict whether annual income of an individual exceeds $50K/yr based on census data. The project aims to identify patterns and relationships between socioeconomic factors and income levels while developing a reliable classification model. The trained model is subsequently deployed through a **Streamlit** web application to provide interactive income predictions based on user inputs.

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
<img width="1489" height="790" alt="image" src="https://github.com/user-attachments/assets/63c5b71d-c0ad-4422-b458-cb38613af537" />

3. Capital_gain and capital_loss show significant outliers, representing individuals with unusually high profits or losses. These variables are highly skewed and zero-dominated.
<img width="965" height="292" alt="image" src="https://github.com/user-attachments/assets/8d0a4e9b-dcfe-4201-bb8c-20ad85fc77db" />

- Log transformation reduces the scale of Capital gain and Capital loss. However, Skewness remains because most values are zero.

<img width="1232" height="472" alt="image" src="https://github.com/user-attachments/assets/716a1cf9-7a18-4f7f-9e84-ee246199f8f0" />

4. The features education, marital_status and relationship show statistically significant associations with the target variable income. They also show strong categorical association (high Cramer's V) and high mutual information with 'income', suggesting that they are potentially important predictors for the machine learning models.

| **Feature** | **Mutual Information (MI)** | **Chi-Square** | **p-value** | **Cramér's V** | **Significance / Strength** |
|---|---:|---:|---:|---:|---|
| marital_status | 0.182576 | 6517.741654 | 0.000000e+00 | 0.447404 | sig/strong |
| education | 0.148494 | 4429.653302 | 0.000000e+00 | 0.368838 | sig/strong |
| relationship | 0.084895 | 6699.076897 | 0.000000e+00 | 0.453585 | sig/strong |
| occupation | 0.070357 | 4031.974280 | 0.000000e+00 | 0.351892 | sig/strong |

---

### Key findings

1. The features education, marital_status and relationship show statistically significant associations with the target variable income. They also show strong categorical association (high Cramer's V) and high mutual information with 'income', suggesting that they are potentially important predictors for the machine learning models.

| **Feature** | **Mutual Information (MI)** | **Chi-Square** | **p-value** | **Cramér's V** | **Significance / Strength** |
|---|---:|---:|---:|---:|---|
| marital_status | 0.182576 | 6517.741654 | 0.000000e+00 | 0.447404 | sig/strong |
| education | 0.148494 | 4429.653302 | 0.000000e+00 | 0.368838 | sig/strong |
| relationship | 0.084895 | 6699.076897 | 0.000000e+00 | 0.453585 | sig/strong |
| occupation | 0.070357 | 4031.974280 | 0.000000e+00 | 0.351892 | sig/strong |

2. Feature importance using Random Forest

'race' and 'gov_employee' are statistically significant with respect to 'income', but they show very weak association (low Cramer's V), low mutual information, and very low feature importance in the Random Forest model. This suggests that **'race'** and **'gov_employee'** has little contribution in predicting income and may be considered for removal from the model.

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

1. **One-Hot Encoding:** Applied to nominal categorical features to convert them into numerical representations.

   ```python
   nominal_col = [
       'workclass', 'marital_status', 'occupation',
       'relationship', 'gender', 'native_country'
   ]

2. Ordinal Encoding: Applied to the education feature to preserve its natural educational hierarchy.

   ```python
   education_order = [
    'Preschool', '1st-4th', '5th-6th', '7th-8th',
    '9th', '10th', '11th', '12th', 'HS-grad',
    'Some-college', 'Assoc-voc', 'Assoc-acdm',
    'Bachelors', 'Masters', 'Prof-school', 'Doctorate'] 

---

## Machine Learning Models
The following models were evaluated:
1. Logistic Regression
2. Ridge Regression
3. RandomForest
4. GradientBoost
5. AdaBoost
6. DecisionTree
7. KNN
8. SVM
9. CatBoost
10. XGBoost
11. LightGBM

---

## Model Evaluation

The model were evaluated using:
- Accuracy
- Precision
- f1 score
- roc auc score

---

### Model Performance Comparison

| **Model** | **Train Accuracy** | **Test Accuracy** | **Train Precision** | **Test Precision** | **Train Recall** | **Test Recall** | **Train F1** | **Test F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.843498 | 0.841130 | 0.709741 | 0.712264 | 0.590436 | 0.575360 | 0.644615 | 0.636534 |
| Ridge | 0.844024 | 0.838878 | 0.736480 | 0.729604 | 0.546815 | 0.530059 | 0.627632 | 0.614026 |
| Random Forest | 0.977755 | 0.849933 | 0.965717 | 0.719178 | 0.940865 | 0.622354 | 0.953129 | 0.667272 |
| Gradient Boost | 0.871227 | 0.861296 | 0.802138 | 0.789534 | 0.616353 | 0.581287 | 0.697079 | 0.669593 |
| AdaBoost | 0.861399 | 0.857406 | 0.764961 | 0.761468 | 0.611243 | 0.597375 | 0.679517 | 0.669514 |
| Decision Tree | 0.977755 | 0.822295 | 0.988025 | 0.641373 | 0.918598 | 0.601185 | 0.952048 | 0.620629 |
| KNN | 0.871885 | 0.814003 | 0.749951 | 0.622472 | 0.700675 | 0.586367 | 0.724476 | 0.603881 |
| SVM | 0.839154 | 0.833555 | 0.766539 | 0.760255 | 0.475817 | 0.455123 | 0.587162 | 0.569386 |
| CatBoost | 0.894437 | 0.869178 | 0.833369 | 0.780538 | 0.701040 | 0.638442 | 0.761499 | 0.702375 |
| XGBoost | 0.895797 | 0.869895 | 0.832050 | 0.778458 | 0.709801 | 0.645639 | 0.766079 | 0.705855 |
| LightGBM | 0.887022 | 0.869383 | 0.816892 | 0.778747 | 0.683154 | 0.642252 | 0.744061 | 0.703944 |

- CatBoost, XGBoost, and LightGBM show strong generalization performance with high F1-score, precision, and recall on the test set. In contrast, Random Forest and Decision Tree exhibit severe overfitting due to a large gap between training and testing performance.

### Model Performance After Hyperparameter Tuning

Hyperparameter tuning was performed using **RandomizedSearchCV** with `n_iter=50` and `cv=5`.

| **Model** | **Train Accuracy** | **Test Accuracy** | **Train Precision** | **Test Precision** | **Train Recall** | **Test Recall** | **Train F1** | **Test F1** | **Train ROC-AUC** | **Test ROC-AUC** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 0.888645 | 0.869178 | 0.823258 | 0.783473 | 0.683519 | 0.634208 | 0.746909 | 0.700983 | 0.944597 | 0.927780 |
| XGBoost | 0.893296 | 0.870509 | 0.833443 | 0.783463 | 0.695017 | 0.641829 | 0.757962 | 0.705609 | 0.951580 | 0.928385 |
| LightGBM | 0.895753 | 0.868666 | 0.834015 | 0.775396 | 0.707063 | 0.643099 | 0.765310 | 0.703078 | 0.956166 | 0.926760 |

- Among all tunned models, **XGBoost** demonstrates the best generalization performance, achieving the best precision, recall, F1-score, and ROC-AUC score on the test set among all evaluated models.

---

## Final Results

The final model achieved the following performance on the test dataset:

| **Evaluation Metric** | **Score** |
|---|---:|
| Accuracy | 87.37% |
| Precision | 78.27% |
| Recall | 64.43% |
| F1 Score | 70.68% |
| ROC-AUC | 92.73% |

<img width="507" height="351" alt="image" src="https://github.com/user-attachments/assets/c6a365cc-d678-415d-9cda-994d5cc3ab29" />

- The confusion matrix indicates that the model correctly classifies the majority of income groups with relatively few false positive predictions. Overall, **XGBoost** is the most suitable model for predicting income classification (<=50K vs >50K) among all evaluated models.

## Project Structure

Clone the repository:

https://github.com/Vishal-812/adult-income-prediction.git
cd adult-income-prediction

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

## Deployment
The machine learning model was deployed using Streamlit.
The application provides an interface where users can input customer information and obtain predictions from the trained model.

- The project is developed using **python version 3.8.20**

## License
This project is licensed under the MIT License.











