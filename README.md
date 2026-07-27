# Sleep Health and Lifestyle Prediction using Machine Learning 

## Project Overview

This project focuses on analyzing sleep health and lifestyle factors and building Machine Learning models to predict sleep disorders.

The project follows a complete Data Science workflow, including:

- Data Understanding
- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Data Visualization
- Feature Engineering
- Machine Learning Model Development
- Model Evaluation
- Prediction Application


## Dataset

The dataset used in this project was obtained from **Kaggle: Sleep Health and Lifestyle Dataset**.

The dataset contains information about sleep habits, lifestyle choices, and health indicators.

### Dataset Information

- Number of records: **374**
- Number of features: **13**
- Target variable: **Sleep Disorder**


### Main Features

| Feature | Description |
|---------|-------------|
| Gender | Gender of the individual |
| Age | Age of the individual |
| Occupation | Professional occupation |
| Sleep Duration | Average hours of sleep |
| Quality of Sleep | Sleep quality score |
| Physical Activity Level | Daily activity level |
| Stress Level | Stress score |
| BMI Category | BMI classification |
| Blood Pressure | Blood pressure measurement |
| Heart Rate | Resting heart rate |
| Daily Steps | Number of daily steps |
| Sleep Disorder | Prediction target |


# Data Processing

The following preprocessing steps were performed:

- Dataset exploration and statistical analysis
- Missing value handling
- Replacement of missing Sleep Disorder values with **"No Disorder"**
- Blood Pressure transformation into numerical features:
  - BP High
  - BP Low
- BMI category standardization
- Encoding of categorical variables
- Preparation of the final dataset for Machine Learning


# Exploratory Data Analysis (EDA)

Different visualizations were created to analyze relationships between lifestyle factors and sleep disorders.

Visualizations include:

- Sleep Disorder Distribution
- Gender Distribution
- Age Distribution
- BMI Distribution
- Occupation Analysis
- Sleep Duration Analysis
- Quality of Sleep Analysis
- Stress Level Analysis
- Heart Rate Analysis
- Daily Steps Analysis
- Correlation Matrix

# Feature Engineering

Feature engineering was performed to prepare the dataset for Machine Learning models.

Steps included:

- Removing unnecessary features
- Encoding categorical variables
- Preparing training and testing datasets
- Applying scaling techniques where required


# Machine Learning Models

The following classification algorithms were trained and evaluated:

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)


# Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report


## Model Performance

| Model | Accuracy |
|------|----------|
| Random Forest | 93.33% |
| Decision Tree | 90.67% |
| SVM | 88% |
| Logistic Regression | 86.67% |
| KNN | 86.67% |


## Best Model

The best-performing model was:

**Random Forest Classifier**

with an accuracy of:

**93.33%**

Random Forest was selected because it achieved the highest performance and can capture complex relationships between lifestyle and sleep-related factors.


# Streamlit Application

A Streamlit application was developed to allow users to input personal sleep and lifestyle information and receive a predicted sleep disorder category.

The application uses:

- Trained Machine Learning models
- Saved encoders
- User input processing
- Prediction output

![Streamlit Application](images/streamlit_1.png)
![Streamlit Application](images/streamlit_2.png)



# Power BI Dashboard

An interactive Power BI dashboard was created to visualize important sleep health indicators.

![Power BI Dashboard](images/powerbi.png)

# Technologies Used

| Technology | Purpose |
|-----------|---------|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Seaborn | Data analysis visualization |
| Scikit-learn | Machine Learning |
| Pickle | Model serialization |
| Jupyter Notebook | Development environment |
| Power BI | Interactive dashboard |
| Streamlit | Prediction application |


# Author

**Maltine Rama**