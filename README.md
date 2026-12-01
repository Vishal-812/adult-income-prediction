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
feature importance
    D --> E[Data Preprocessing]
    E --> F[Baseline Model]
    F --> G[Imbalance Handling]
    G --> H[ML Model Training & Evaluation]
    H --> I[Stratified K-Fold Cross-Validation]
    I --> J[Out-of-Fold Predictions]
    J --> K[Threshold Optimization]
    K --> L[Final Model Selection]
    L --> M[Final Evaluation on Test Data]
```
---


## Exploratory Data Analysis


### Key findings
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











