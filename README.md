# Hospital Appointment No-Show Prediction

## Project Overview

This project uses machine learning to predict the likelihood of patients missing their scheduled hospital appointments.

The objective is to help hospital staff identify appointments with a higher risk of no-show and support proactive follow-up actions such as appointment reminders and confirmation calls.

The project covers data cleaning, exploratory data analysis, feature engineering, patient appointment history, machine learning model development, cost-sensitive evaluation, threshold optimization, model comparison, risk classification and model explainability.

---

## Dataset

The project uses a hospital appointment dataset containing patient information, appointment details, medical conditions, SMS reminders and appointment outcomes.

After data cleaning, the modelling dataset contains:

- **110,522 appointments**
- **20 modelling features**
- **88,208 attended appointments**
- **22,314 no-show appointments**

The target variable is:

- `0` – Appointment attended
- `1` – Appointment no-show

---

## Data Preparation and Feature Engineering

The data preparation process includes:

- Converting scheduling and appointment dates into datetime format.
- Calculating waiting days between scheduling and appointment dates.
- Removing records with invalid negative waiting days.
- Handling invalid age values using median imputation.
- Creating appointment weekday, month, day and scheduled-hour features.
- Creating an appointment weekend indicator.
- Creating age groups and waiting-time groups.
- Engineering patient appointment history features.

Patient history features include:

- Previous appointments
- Previous no-shows
- Previous no-show rate

Historical features are calculated using previous appointments to avoid using the current appointment outcome as historical information.

---

## Features Used

The model uses 20 features:

- Gender
- Age
- Neighbourhood
- Scholarship
- Hypertension
- Diabetes
- Alcoholism
- Handicap
- SMS received
- Waiting days
- Appointment weekday
- Appointment month
- Appointment day
- Scheduled hour
- Age group
- Appointment weekend
- Waiting-time group
- Previous appointments
- Previous no-shows
- Previous no-show rate

The preprocessing pipeline uses numerical scaling and categorical one-hot encoding.

The 20 input features are transformed into **115 processed features**.

---

## Train, Validation and Test Strategy

A chronological split was used instead of a random split to reflect the time-based nature of hospital appointments.

| Dataset | Number of Records |
|---|---:|
| Training | 75,278 |
| Validation | 13,257 |
| Testing | 21,987 |

The training data is used to fit the preprocessing pipeline and machine learning models.

The validation data is used for model comparison and decision threshold selection.

The test data is used for final evaluation after the model and threshold are selected.

---

## Machine Learning Models

Seven machine learning models were developed and compared:

1. Logistic Regression (Baseline)
2. Random Forest
3. Cost-sensitive Logistic Regression
4. Artificial Neural Network (ANN)
5. XGBoost
6. Decision Tree
7. Gradient Boosting

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- False positives
- False negatives

---

## Cost-Sensitive Model Comparison

Missing a patient who may not attend an appointment can be more costly than generating an additional follow-up alert.

Therefore, the project uses an assumed cost ratio of 1:4, where a false negative is assigned four times the cost of a false positive.

The validation cost is calculated as:

**Validation Cost = FP + (FN × 4)**

The decision threshold for each model was optimized using the validation dataset.

### Validation Results

| Model | Best Threshold | Validation Cost | No-show Recall |
|---|---:|---:|---:|
| Random Forest | 0.22 | 6,869 | 84.07% |
| XGBoost | 0.46 | 6,890 | 80.18% |
| Gradient Boosting | 0.51 | 6,958 | 80.54% |
| Cost-sensitive Logistic Regression | 0.51 | 7,003 | 81.23% |
| Logistic Regression (Baseline) | 0.20 | 7,029 | 85.33% |
| Decision Tree | 0.49 | 7,029 | 80.62% |
| ANN | 0.17 | 7,032 | 83.83% |

Random Forest achieved the lowest validation cost and was selected as the final model.

The cost ratio is an assumed business preference for this project, not an actual measured hospital financial cost.

---

## Final Model

**Selected Model: Random Forest**

**Decision Threshold: 0.22**

**Minimum Validation Cost: 6,869**

The Random Forest model was selected based on its validation performance under the defined cost-sensitive evaluation approach.

The final prediction threshold is 0.22.

### Risk Classification

The predicted no-show probability is divided into three risk categories:

- **Below 22%:** Low Risk
- **22% to below 50%:** Medium Risk
- **50% or above:** High Risk

---

## Final Test Performance

The selected Random Forest model was evaluated on the test dataset containing 21,987 appointments.

### Performance Metrics

| Metric | Result |
|---|---:|
| Accuracy | 55% |
| ROC-AUC | 0.722 |
| PR-AUC | 0.327 |
| No-show Precision | 27% |
| No-show Recall | 85% |
| No-show F1-score | 0.41 |

### Confusion Matrix

```text
                 Predicted
                 Attended   No-show

Actual Attended    8644      9273
Actual No-show      613      3457
```

The model identifies approximately 85% of actual no-show appointments.

The relatively low precision means that some patients predicted as high risk may still attend their appointments. This is an important trade-off when prioritizing the identification of potential no-shows.

---

## Model Explainability

Random Forest feature importance was used to identify the features that contributed most to the model's predictions.

The top features include:

1. Age
2. Waiting days
3. Previous appointments
4. Previous no-show rate
5. Scheduled hour
6. Previous no-shows
7. Appointment day

Feature importance represents the model's learned predictive relationships. It does not establish that a feature directly causes a patient to miss an appointment.

---

## Prediction Function

A reusable prediction function was developed to:

- Accept patient appointment information.
- Apply the saved preprocessing pipeline.
- Generate the no-show probability.
- Apply the selected decision threshold.
- Return the predicted class and risk category.

This allows predictions to be generated for individual patient appointments.

---

## Model Saving

The final model and its supporting components are saved using Joblib.

The project generates three files:

- `no_show_model.pkl` – Trained Random Forest model.
- `no_show_preprocessor.pkl` – Fitted preprocessing pipeline.
- `no_show_threshold.pkl` – Selected decision threshold.

These files can be reused for future predictions without retraining the model.

---

## Streamlit Application

The project also includes a Streamlit application for presenting appointment risk predictions through an interactive interface.

The application is intended to make model predictions easier to access and interpret for hospital staff.

---

## Project Structure

```text
hospital-appointment-no-show/
│
├── 01_Niveditha_no_show_prediction.ipynb
├── app.py
├── hospital_appointment.csv
├── no_show_model.pkl
├── no_show_preprocessor.pkl
├── no_show_threshold.pkl
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- TensorFlow / Keras (if used in the ANN implementation)
- Joblib
- Streamlit
- Jupyter Notebook

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Nivi91/hospital-appointment-no-show.git
```

### 2. Navigate to the project folder

```bash
cd hospital-appointment-no-show
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Important Note

The predicted no-show probability is an estimate generated by the machine learning model.

This project is intended as a decision-support tool to help prioritize appointment follow-up. It should not be treated as a definitive prediction of an individual patient's behaviour.

The model's predictions should be interpreted alongside hospital policies and staff judgement.

---

## About

Hospital Appointment No-Show Prediction using Machine Learning, Cost-Sensitive Evaluation and Random Forest.
