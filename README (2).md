# Diabetic Patient 30-Day Hospital Readmission Prediction

## Project overview

- Course: CDS 4003 — Data Science for Business Application
- Business problem: identifying diabetic patients at risk of early hospital readmission to support discharge planning and follow-up.
- Task: binary classification (`readmit_30d`), where 1 indicates readmission in less than 30 days and 0 indicates otherwise.
- Status: All seven stages completed; Streamlit application deployed.

## Team members

| Member | Role and contribution |
|---|---|
| Bashayer Matar | Stages 4, 5 and 6: EDA and feature engineering, model development, hyperparameter tuning and evaluation |
| Jawahr Ali | Stages 1, 2, 3 and 7: business problem, dataset selection, data understanding and cleaning, deployment |
| Abdalla Sultan | Stages 5 and 7: model development and deployment; README documentation |

## Dataset

- Name: Diabetes 130-US Hospitals for Years 1999–2008
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Original CSV: 101,766 rows and 50 columns (including identifiers and target).
- Cleaned dataset: 69,979 rows and 49 columns, including engineered features.
- Positive class proportion after cleaning: 8.98%.
- Download the original dataset from UCI and place `diabetic_data.csv` alongside the notebook.

## Project workflow

1. Business problem formulation
2. Dataset selection
3. Data understanding and cleaning
4. Exploratory data analysis and feature engineering
5. Model selection and development
6. Hyperparameter tuning and evaluation
7. Deployment (completed)

## Models and results

Models compared: Logistic Regression, Random Forest and Gradient Boosting.

Final selected model: tuned Gradient Boosting, ranked by cross-validation PR-AUC followed by F1.

Held-out test results recorded in the notebook:

| Metric | Value |
|---|---:|
| Accuracy | 0.659 |
| ROC-AUC | 0.640 |
| PR-AUC | 0.168 |
| Recall | 0.525 |
| Precision | 0.137 |
| F1 | 0.217 |

Educational prototype only; not validated for clinical use. Historical US hospital data and low precision limit practical applicability.

## Repository structure

```text
.
├── README.md
├── DataScience.ipynb
├── diabetic_data.csv
├── diabetic_data_cleaned_v2.csv
├── requirements.txt
├── readmission_model.pkl
└── app.py
```

The notebook and CSV files are kept together to match the notebook's relative file paths.

## Running the notebook locally

Clone the repository, open a terminal in its root directory, and install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install matplotlib seaborn jupyter
jupyter notebook
```

Open `DataScience.ipynb` and run the cells from top to bottom. Once the final model is fitted, export the trained pipeline:

```python
import joblib
joblib.dump(FINAL_TUNED_MODEL, "readmission_model.pkl")
```

The local development environment used Python 3.14.5. Deployment dependencies are pinned in `requirements.txt`: pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1, joblib 1.6.0, streamlit 1.67.0 and scipy 1.18.1.

## Streamlit application

Status: deployed on Streamlit Community Cloud using Python 3.14. The application loads the saved Gradient Boosting pipeline, accepts patient inputs, calculates engineered features and displays a predicted class and model-estimated probability. Use fictional inputs only.

Local launch command (from the repository root after installing dependencies):

```bash
python -m streamlit run app.py
```

Live application URL: [Open Streamlit application](https://diabetic-aj9prnxphprjywwovkldbp.streamlit.app)

GitHub repository URL: [Jawahr12/Diabetic](https://github.com/Jawahr12/Diabetic)

## AI use declaration

- ChatGPT: assistance with Python code development, debugging, model export, Streamlit implementation and README scaffolding.
- Team members should verify this declaration against their actual AI usage and the course policy before submission.
