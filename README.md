# Diabetic Patient 30-Day Hospital Readmission Prediction

## Project overview

- Course: CDS 4003 — Data Science for Business Application
- Business problem: identifying diabetic patients at risk of early hospital readmission to support discharge planning and follow-up.
- Task: binary classification (`readmit_30d`), where 1 indicates readmission in less than 30 days and 0 indicates otherwise.
- Status: stages 1–6 documented; Streamlit deployment pending.

## Team members

| Member | Role and contribution |
|---|---|
| Bashayer Matar | TODO: confirm actual contribution |
| Jawahr Ali | TODO: confirm actual contribution |
| Abdalla Sultan | TODO: confirm actual contribution |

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
7. Deployment (pending)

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
├── requirements.txt          # planned
├── readmission_model.pkl      # export in progress
└── app.py                    # planned
```

The notebook and CSV files are kept together to match the notebook's relative file paths. Update this tree if the repository is reorganized.

## Running the notebook locally

Clone the repository, open a terminal in its root directory, and install the dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter streamlit
jupyter notebook
```

Open `DataScience.ipynb` and run the cells from top to bottom. Once the final model is fitted, export the trained pipeline:

```python
import joblib
joblib.dump(FINAL_TUNED_MODEL, "readmission_model.pkl")
```

TODO: create `requirements.txt` with verified dependency versions, especially the scikit-learn version used to train and export the model. Once available, install with `python -m pip install -r requirements.txt`.

## Streamlit application

Status: not yet implemented.

Planned local launch command (after `app.py` and the model file are ready):

```bash
python -m streamlit run app.py
```

Live application URL: TODO — add after successful Streamlit Community Cloud deployment.

GitHub repository URL: TODO — add actual repository URL.

## AI use declaration

- ChatGPT: assistance with deployment planning, model export code and preparation of this README scaffold.
- TODO: team members must document all other actual AI-assisted coding activities and verify this declaration against the course policy. Replace scaffold wording with your own verified documentation before submission where required.
