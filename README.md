# Python Data Science & Machine Learning

A practical collection of Python-based Data Science and Machine Learning exercises, implementations, notebooks and interactive applications.

This repository documents my learning and practical implementation of Data Science fundamentals, data preprocessing, visualization, supervised machine learning algorithms and Streamlit applications.

## Table of Contents

- [Overview](#overview)
- [Technologies](#technologies)
- [Data Science Fundamentals](#1-data-science-fundamentals)
- [Data Preprocessing](#2-data-preprocessing)
- [Machine Learning](#3-machine-learning)
- [Data Visualization](#4-data-visualization)
- [Streamlit Applications](#5-streamlit-applications)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running Applications](#running-applications)
- [Learning Objectives](#learning-objectives)

## Overview

This repository covers practical implementation of various concepts in Data Science and Machine Learning using Python.

The work is organized into the following areas:

1. Python for Data Science
2. Numerical Computing with NumPy
3. Data Manipulation with Pandas
4. Data Visualization with Matplotlib
5. Data Cleaning and Preprocessing
6. Supervised Machine Learning
7. Regression Algorithms
8. Classification Algorithms
9. Interactive Applications using Streamlit

## Technologies

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Interactive coding and experimentation |
| NumPy | Numerical computing |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Machine Learning algorithms |
| Streamlit | Interactive web applications |

## 1. Data Science Fundamentals

### NumPy

Notebook: `numpyPractice.ipynb`

Topics:
- Array creation and manipulation
- Multidimensional arrays
- Numerical operations
- Mathematical functions
- Array calculations

### Pandas

Notebook: `pandasM.ipynb`

Topics:
- Series and DataFrames
- Data selection and indexing
- Filtering data
- Data manipulation
- Dataset exploration

### Matplotlib

Notebook: `matplotlibM.ipynb`

Topics:
- Line plots
- Bar charts
- Histograms
- Subplots
- Data visualization and chart customization

## 2. Data Preprocessing

Notebook: `dataPreprocessing.ipynb`

Topics:
- Dataset loading
- Feature and target separation
- Categorical data encoding
- One-Hot Encoding
- ColumnTransformer
- NumPy array conversion

Data preprocessing prepares raw datasets for Machine Learning algorithms.

## 3. Machine Learning

This repository primarily covers Supervised Learning.

### A. Regression

Regression is used to predict continuous numerical values.

#### Simple Linear Regression

Files:
- `simpleLinerregrasion.ipynb`
- `linearRegression.py`

Topics:
- Independent and dependent variables
- Linear relationships
- Train-test splitting
- Model training
- Predictions

Example: Salary prediction using years of experience.

#### Multiple Linear Regression

Notebook: `startupRegratin.ipynb`

Topics:
- Multiple independent variables
- Feature selection
- Categorical feature encoding
- Model training
- Profit prediction

Example: Predicting startup profit using business expenditure and other features.

#### Polynomial Regression

Files:
- `polynomialregrrasion.ipynb`
- `ploy_rig.ipynb`
- `polyrig.ipynb`
- `stremPoly.py`

Topics:
- Polynomial feature transformation
- Polynomial degree selection
- Nonlinear relationships
- Model training
- Prediction and visualization

Examples:
- Position-based salary prediction
- Car resale price prediction
- Manufacturing quality-rating experiments

### B. Classification

Classification predicts discrete categories or class labels.

#### K-Nearest Neighbors (KNN)

Notebook: `knn.ipynb`

Topics:
- KNN algorithm
- Distance-based classification
- Nearest neighbor selection
- Feature scaling
- StandardScaler
- Model training and prediction

#### Logistic Regression

Notebook: `logisticrgrasion.ipynb`

Topics:
- Logistic Regression
- Binary classification
- Feature scaling
- Model training
- Class prediction

## 4. Data Visualization

Visualization is used to understand datasets, identify patterns and interpret results.

Libraries:
- Matplotlib
- Pandas
- NumPy

Topics:
- Scatter plots
- Histograms
- Bar charts
- Line graphs
- Statistical summaries
- Correlation visualization

## 5. Streamlit Applications

Practical applications built using Streamlit.

| File | Application |
|---|---|
| `Analysis2.py` | Mall Customer Analysis Dashboard |
| `dataprocess.py` | Data Processing Application |
| `linearRegression.py` | Salary Prediction Application |
| `stremPoly.py` | Car Resale Price Prediction |

These applications demonstrate dataset loading, interactive data exploration, visualization and machine learning model demonstrations.

## Datasets

Datasets included in this repository:

- `50_Startups.csv`
- `Data.csv`
- `Mall_Customers.csv`
- `Position_Salaries.csv`
- `Salary_Data.csv`
- `Social_Network_Ads.csv`
- `car_polynomial_regression_120_records.csv`
- `manufacturing.csv`
- `train.csv.csv`
- `logistics_polynomial_regression_dataset.csv`
- `Sample.csv`

## Project Structure

```text
python-data-science-machine-learning/
│
├── ML_Project/
│
├── Analysis2.py
├── dataprocess.py
├── linearRegression.py
├── stremPoly.py
│
├── dataPreprocessing.ipynb
├── knn.ipynb
├── logisticrgrasion.ipynb
├── simpleLinerregrasion.ipynb
├── startupRegratin.ipynb
├── polynomialregrrasion.ipynb
├── ploy_rig.ipynb
├── polyrig.ipynb
├── trainLinerrigrasion.ipynb
│
├── numpyPractice.ipynb
├── pandasM.ipynb
├── matplotlibM.ipynb
│
├── 50_Startups.csv
├── Data.csv
├── Mall_Customers.csv
├── Position_Salaries.csv
├── Salary_Data.csv
├── Social_Network_Ads.csv
├── car_polynomial_regression_120_records.csv
├── manufacturing.csv
├── train.csv.csv
├── logistics_polynomial_regression_dataset.csv
├── Sample.csv
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Durgesh22Patil/knn-algorithm-demonstration.git
```

Move into the project directory:

```bash
cd knn-algorithm-demonstration
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter streamlit
```

## Running Applications

Run Jupyter Notebook:

```bash
jupyter notebook
```

Run the Mall Customer Analysis application:

```bash
streamlit run Analysis2.py
```

Run the Data Processing application:

```bash
streamlit run dataprocess.py
```

Run the Linear Regression application:

```bash
streamlit run linearRegression.py
```

Run the Polynomial Regression application:

```bash
streamlit run stremPoly.py
```

## Learning Objectives

- Develop practical Python programming skills for Data Science.
- Understand data analysis and preprocessing.
- Learn numerical computing and visualization.
- Implement supervised Machine Learning algorithms.
- Understand regression and classification.
- Build interactive applications using Streamlit.
- Practice working with real-world and sample datasets.

## Author

**Durgesh Patil**

GitHub: [Durgesh22Patil](https://github.com/Durgesh22Patil)