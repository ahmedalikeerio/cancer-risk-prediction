# Cancer Risk Prediction Model

This is a GitHub-ready machine learning project for predicting cancer risk level using the **Cancer Risk Factors Dataset**.

The model predicts:

- `Low`
- `Medium`
- `High`

## Important Data Leakage Fix

The dataset contains `Overall_Risk_Score`. This column is removed before training because it is an aggregate/calculated score that can leak the target information into the model.

The following columns are removed:

```text
Patient_ID
Overall_Risk_Score
```

## Final Model Used

After testing the dataset, the final project uses:

```text
SMOTE + Logistic Regression
```

This model was selected because it gave a strong balance between overall accuracy and high-risk patient detection.

## Current Holdout Results

Using a stratified 90/10 split with `random_state=42`:

| Metric | Score |
|---|---:|
| Accuracy | 0.865 |
| Macro F1-score | 0.760 |
| Weighted F1-score | 0.881 |
| High-risk recall | 0.900 |
| High-risk correct | 9 / 10 |

## Folder Structure

```text
cancer-risk-prediction-updated/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── raw/
│       └── cancer-risk-factors.csv
│
├── models/
│   └── final_smote_logistic_model.pkl
│
├── reports/
│   ├── classification_report.txt
│   ├── metrics.json
│   └── figures/
│       └── confusion_matrix.png
│
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── predict.py
│   └── train.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python main.py
```

This will save:

```text
models/final_smote_logistic_model.pkl
reports/metrics.json
reports/classification_report.txt
reports/figures/confusion_matrix.png
```

## Run Streamlit App

```bash
streamlit run app/streamlit_app.py
```

## Batch Prediction

The batch prediction file must contain the same feature columns used during training:

```text
Cancer_Type, Age, Gender, Smoking, Alcohol_Use, Obesity, Family_History,
Diet_Red_Meat, Diet_Salted_Processed, Fruit_Veg_Intake, Physical_Activity,
Air_Pollution, Occupational_Hazards, BRCA_Mutation, H_Pylori_Infection,
Calcium_Intake, BMI, Physical_Activity_Level
```

Do not include `Overall_Risk_Score` for prediction.

## Notes

This is an educational machine learning project. It should not be used as a real medical diagnosis system.
