# Customer Churn Prediction Using Machine Learning

A machine learning project focused on analyzing customer behavior and predicting customer churn using Python. The project explores customer data, visualizes important patterns, and compares classification models to identify customers who are likely to leave a service.

## Project Overview

Customer churn is an important business problem because losing existing customers can affect a company's revenue and growth.

This project uses customer records to analyze churn patterns and build machine learning models that classify customers based on whether they stayed or churned.

The project uses **Logistic Regression** and **Random Forest Classification** to predict customer churn and evaluate model performance.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Machine Learning
- Data Visualization

## Project Features

### 1. Data Loading and Integration
- Loads customer information from `Client.csv`.
- Loads customer records from `Record.csv`.
- Combines both datasets using `Customer_ID`.
- Validates the one-to-one relationship between records.

### 2. Exploratory Data Analysis
Analyzes customer data to understand churn patterns, including:

- Customer churn distribution.
- Monthly usage comparison.
- Monthly revenue comparison.
- Handset price comparison.
- Customer tenure comparison.
- Customer care calls and dropped voice calls.

### 3. Data Preprocessing
- Identifies missing values.
- Checks duplicate customer IDs.
- Examines categorical and numerical features.
- Handles missing numerical values using median imputation.
- Handles missing categorical values using constant imputation.
- Applies feature scaling.
- Uses one-hot encoding for categorical variables.

### 4. Machine Learning Models

Two classification models are implemented:

**Logistic Regression**
- Used as a classification model.
- Evaluated using standard classification metrics.

**Random Forest Classifier**
- Uses 100 decision trees.
- Maximum tree depth of 15.
- Minimum leaf size of 5.
- Evaluated against the same test dataset.

### 5. Model Evaluation

Both models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

### 6. Feature Importance

The Random Forest model is also used to identify the top 15 features contributing to its predictions.

## Visualizations

The project generates six exploratory data analysis charts and one feature importance chart.

| Chart | Description |
|---|---|
| `churn.png` | Customer churn distribution |
| `usage.png` | Monthly usage comparison |
| `billing.png` | Monthly revenue comparison |
| `handset.png` | Handset price comparison |
| `tenure.png` | Customer tenure comparison |
| `customer_care.png` | Customer care and dropped calls |
| `feature_importance.png` | Top 15 important features |

All charts are saved in the `charts/` directory.

## Project Structure

```text
customer-churn-prediction/
│
├── main.py
│
├── Client.csv
├── Record.csv
│
├── charts/
│   ├── churn.png
│   ├── usage.png
│   ├── billing.png
│   ├── handset.png
│   ├── tenure.png
│   ├── customer_care.png
│   └── feature_importance.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Dataset files should only be included if their distribution is authorized.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/customer-churn-prediction.git
```

### 2. Navigate to the Project

```bash
cd customer-churn-prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Place the required `Client.csv` and `Record.csv` files in the project directory.

### 5. Run the Project

```bash
python main.py
```

The script will generate visualizations, perform data preprocessing, train both machine learning models, and display their evaluation results.

## Learning Outcomes

Through this project, the following concepts are explored:

- Data cleaning and integration.
- Exploratory data analysis.
- Data preprocessing pipelines.
- Classification algorithms.
- Model evaluation and comparison.
- Feature importance analysis.
- Data visualization using Python.

## License

Add a license only after confirming that you have the rights to distribute the project and its contents.

---

**Customer Churn Prediction | Python & Machine Learning**
