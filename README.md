# Telecom Customer Churn Prediction

An end-to-end Data Science and Machine Learning project that predicts whether a telecom customer is likely to leave the service (churn).

## 1. Project objective

Use customer account, usage, service and demographic attributes to estimate churn risk. The project includes data cleaning, exploratory data analysis (EDA), visualizations, model training and evaluation, holdout predictions, and a Streamlit user interface.

## 2. Dataset

The project uses the two supplied Cell2Cell telecom CSV files:

- `data/cell2celltrain.csv` — 51,047 labelled customer records.
- `data/cell2cellholdout.csv` — 20,000 records with an empty `Churn` target.

The training target is `Churn` (`Yes` / `No`). `CustomerID` is retained for holdout prediction output but excluded from model features because it is an identifier.

**Important:** The holdout file has no ground-truth churn labels. It is used only to generate predictions, not to calculate model accuracy.

## 3. Project workflow

1. Data collection — load the supplied CSV datasets.
2. Data cleaning — remove duplicate rows, normalize target labels, handle placeholder missing values, and exclude the customer identifier from model inputs.
3. EDA — inspect churn distribution, revenue, usage, tenure, numeric correlations and selected categorical churn rates.
4. Modeling — stratified 80/20 train-test split and Logistic Regression with a preprocessing pipeline.
5. Evaluation — accuracy, precision, recall, F1-score, ROC-AUC, classification report, confusion matrix, ROC and precision-recall curves.
6. Deployment — Streamlit application with customer inputs, prediction and churn probability.

## 4. Folder structure

```text
telecom_churn_prediction/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── cell2celltrain.csv
│   └── cell2cellholdout.csv
│
├── artifacts/
│   ├── churn_pipeline.joblib       # created after training
│   └── input_schema.json           # created after training
│
└── reports/
    ├── eda_summary.json             # created after training
    ├── model_metrics.json            # created after training
    ├── holdout_predictions.csv      # created after training
    └── figures/                     # EDA and evaluation charts
```

## 5. Setup in Windows VS Code

Open the project folder in VS Code. Open **Terminal → New Terminal** and run:

### Create virtual environment

```powershell
py -m venv .venv
```

### Activate virtual environment (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```powershell
.\.venv\Scripts\Activate.ps1
```

If you are using Command Prompt (CMD), use:

```cmd
.venv\Scripts\activate.bat
```

### Install packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Train the model and create reports

```powershell
python main.py
```

This creates the trained model, input schema, EDA charts, evaluation charts, metrics and holdout predictions.

## 7. Run the Streamlit application

```powershell
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal (usually `http://localhost:8501`). Open that URL in your browser.

## 8. Model evaluation

After training, check:

- `reports/model_metrics.json`
- `reports/figures/07_confusion_matrix.png`
- `reports/figures/08_roc_curve.png`
- `reports/figures/09_precision_recall_curve.png`

The current run produced these validation results on the stratified 20% test split: Accuracy 0.5784, Precision 0.3555, Recall 0.5697, F1-score 0.4378, and ROC-AUC 0.6099. These are baseline results, not a guarantee of strong production performance. Do not claim higher performance; further feature engineering and model comparison may improve results.

## 9. Deployment
9. Deployment

The Telecom Churn Predictor application is deployed using Streamlit Community Cloud for public access.

Deployment Process
The complete project source code is maintained in GitHub.
The GitHub repository is connected to Streamlit Community Cloud.
The main application file is configured as app.py.
Trained model and required schema artifacts are included in the repository.
All required Python dependencies are specified in requirements.txt.
Live Application

Live Demo: [https://synent-task9-telecomchurn-kavivala-kds9jzgzceqtikgkvsjzvy.streamlit.app/]

The deployed application allows users to enter customer details and receive churn predictions through an interactive web interface.


## 10. GitHub repository naming


## 11. Limitations and responsible use

- The model estimates patterns from historical data; it cannot guarantee future customer behaviour.
- The holdout target is blank, so holdout prediction output cannot be evaluated without the true labels.
- Use churn scores as decision support, not as the sole basis for customer treatment.
