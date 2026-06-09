<div align="center">

# 🩺 Breast Cancer Detection

### End-to-End Machine Learning Pipeline for Tumour Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.0-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-189BCC?style=flat-square)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![Accuracy](https://img.shields.io/badge/Best%20Accuracy-98.25%25-22C55E?style=flat-square)](/)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9977-22C55E?style=flat-square)](/)

<br/>

> Classifying breast tumours as **Malignant** or **Benign** using 5 ML algorithms,  
> hyperparameter tuning, explainable AI, and a live Streamlit web application.

<br/>

![Class Distribution](images/results/class_distribution.png)

</div>

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Project Overview](#-project-overview)
- [Dataset Description](#-dataset-description)
- [Objectives](#-objectives)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Project Workflow](#-project-workflow)
- [Data Preprocessing](#-data-preprocessing)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Model Architecture](#-model-architecture)
- [Training Procedure](#-training-procedure)
- [Evaluation Metrics](#-evaluation-metrics)
- [Results and Performance](#-results-and-performance)
- [Future Scope](#-future-scope)
- [Installation Guide](#-installation-guide)
- [Usage Instructions](#-usage-instructions)
- [Running Tests](#-running-tests)
- [Author](#-author)
- [License](#-license)

---

## 🎯 Problem Statement

Breast cancer is the **second most common cancer in women worldwide**, with over **2.3 million new cases** diagnosed annually (WHO, 2020). Early detection is the single most critical factor in improving survival rates — localised tumours have a **99% five-year survival rate** vs. just **27% for metastatic cases**.

Traditional diagnosis involves biopsy, mammography, and histopathological analysis — methods that are **time-consuming, expensive, and specialist-dependent**. This project builds a machine learning system that classifies breast tumours as **Malignant (cancerous)** or **Benign (non-cancerous)** from 30 quantitative nuclear features derived from Fine Needle Aspirate (FNA) images, providing a fast, reproducible, and accurate decision-support tool.

---

## 🔭 Project Overview

This is a **production-ready, end-to-end ML pipeline** that covers every stage from raw data to deployed web application:

```
Raw Data → EDA → Preprocessing → Training → Evaluation → Tuning → Web App
```

**What makes this project stand out:**
- ✅ 5 ML algorithms compared head-to-head with identical evaluation conditions
- ✅ Stratified train/test split with zero data leakage
- ✅ GridSearchCV hyperparameter tuning scoring on ROC-AUC
- ✅ 12 publication-quality visualisation plots
- ✅ Full unit test suite (pytest, 90%+ threshold assertions)
- ✅ Interactive Streamlit app with multi-model comparison
- ✅ Modular, documented, PEP-8 compliant source code

---

## 📊 Dataset Description

| Property | Details |
|---|---|
| **Name** | Breast Cancer Wisconsin (Diagnostic) Dataset |
| **Source** | UCI Machine Learning Repository / sklearn |
| **Samples** | 569 |
| **Features** | 30 (numeric, continuous) |
| **Target** | Binary: 0 = Malignant, 1 = Benign |
| **Missing values** | None |
| **Class distribution** | Benign: 357 (62.7%) · Malignant: 212 (37.3%) |

**Features** are computed from digitised FNA images. For each cell nucleus, 10 characteristics are measured, each summarised as **mean**, **standard error**, and **worst** (largest of three values):

| Feature | Description |
|---|---|
| Radius | Mean distance from centre to perimeter |
| Texture | Standard deviation of grey-scale values |
| Perimeter | Nucleus perimeter |
| Area | Nucleus area |
| Smoothness | Local variation in radius lengths |
| Compactness | perimeter² / area − 1.0 |
| Concavity | Severity of concave contour portions |
| Concave Points | Number of concave contour points |
| Symmetry | Nuclear symmetry |
| Fractal Dimension | Coastline approximation − 1 |

---

## 🎯 Objectives

1. Build a **multi-model classification pipeline** that is reproducible and modular.
2. Perform **thorough EDA** to understand feature distributions and class separability.
3. Apply **rigorous preprocessing** with stratified splitting and leakage-free scaling.
4. Train and compare **5 classification algorithms** under identical conditions.
5. Optimise all models using **GridSearchCV** with stratified cross-validation.
6. Evaluate using **5 complementary metrics** with emphasis on Recall (minimise false negatives).
7. Deploy the best model as an **interactive Streamlit web application**.
8. Maintain **production-grade code quality**: typing hints, docstrings, unit tests, logging.

---

## 🛠 Technologies Used

| Category | Libraries / Tools |
|---|---|
| **Language** | Python 3.10+ |
| **Core ML** | scikit-learn 1.5.0, XGBoost 2.0.3 |
| **Data** | NumPy 1.26.4, pandas 2.2.2 |
| **Visualisation** | Matplotlib 3.9.0, Seaborn 0.13.2, Plotly 5.22.0 |
| **Explainability** | SHAP 0.45.1 |
| **Web App** | Streamlit 1.35.0 |
| **Model I/O** | joblib 1.4.2 |
| **Testing** | pytest 8.2.2, pytest-cov |
| **Notebooks** | Jupyter 1.0.0, ipykernel |
| **Code Quality** | black, flake8, isort |
| **Environment** | Google Colab / Local Python |

---

## 📁 Project Structure

```
breast-cancer-detection/
│
├── 📄 main.py                    # Pipeline orchestrator (CLI entry point)
├── 📄 requirements.txt           # All Python dependencies
├── 📄 README.md                  # This file
├── 📄 LICENSE                    # MIT License
├── 📄 .gitignore                 # Python/ML gitignore
│
├── 📂 src/                       # Source modules (importable package)
│   ├── __init__.py               # Package metadata
│   ├── config.py                 # Central config: paths, constants, hyperparams
│   ├── data_loader.py            # Dataset loading & validation
│   ├── preprocessing.py          # Encoding, splitting, scaling
│   ├── eda.py                    # Exploratory data analysis & plots
│   ├── models.py                 # Model definitions & training
│   ├── evaluate.py               # Metrics, confusion matrix, ROC curves
│   ├── tune.py                   # GridSearchCV hyperparameter optimisation
│   ├── predict.py                # Inference module (single & batch)
│   └── utils.py                  # Logging, timing, formatting utilities
│
├── 📂 app/
│   └── streamlit_app.py          # Interactive web application
│
├── 📂 notebooks/
│   └── breast_cancer_analysis.ipynb  # Full annotated Jupyter notebook
│
├── 📂 data/
│   ├── raw/                      # Original dataset files
│   │   └── README.md
│   └── processed/                # Cleaned / transformed data
│       └── README.md
│
├── 📂 models/                    # Saved .pkl model files (git-ignored)
│   └── README.md
│
├── 📂 images/
│   └── results/                  # Generated visualisation plots
│       ├── class_distribution.png
│       ├── correlation_heatmap.png
│       ├── feature_distributions.png
│       ├── boxplots.png
│       ├── violin_plots.png
│       ├── pairplot.png
│       ├── confusion_matrices.png
│       ├── roc_auc_curves.png
│       ├── model_comparison.png
│       ├── feature_importance.png
│       └── tuning_comparison.png
│
├── 📂 tests/
│   └── test_pipeline.py          # Unit tests (pytest)
│
└── 📂 docs/
    └── research_paper.md         # Full research paper
```

---

## 🔄 Project Workflow

```
┌─────────────────────────────────────────────────────────────────────┐
│                    BREAST CANCER DETECTION PIPELINE                  │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │              1. DATA LOADING                     │
          │  load_breast_cancer() → 569 samples, 30 features │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │         2. EXPLORATORY DATA ANALYSIS             │
          │  Class dist · Correlation · Distributions        │
          │  Boxplots · Violins · Pairplot                   │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │              3. PREPROCESSING                    │
          │  Label Encode → Stratified Split (80/20)         │
          │  StandardScaler (fit on train only)              │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │            4. MODEL TRAINING                     │
          │  LR │ Random Forest │ SVM │ KNN │ XGBoost        │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │              5. EVALUATION                       │
          │  Accuracy · Precision · Recall · F1 · ROC-AUC   │
          │  Confusion Matrix · ROC Curves · Feature Imp.    │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │         6. HYPERPARAMETER TUNING                 │
          │  GridSearchCV · StratifiedKFold(k=5) · ROC-AUC  │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │           7. MODEL PERSISTENCE                   │
          │  joblib → models/*.pkl + models/scaler.pkl       │
          └────────────────────────┬────────────────────────┘
                                   │
          ┌────────────────────────▼────────────────────────┐
          │           8. STREAMLIT DEPLOYMENT                │
          │  Predict · Explore · Compare · Visualise         │
          └─────────────────────────────────────────────────┘
```

---

## ⚙️ Data Preprocessing

| Step | Method | Details |
|---|---|---|
| **Label Encoding** | Manual mapping | M → 0 (Malignant), B → 1 (Benign) |
| **Train/Test Split** | `train_test_split` | 80% train / 20% test, `stratify=y` |
| **Feature Scaling** | `StandardScaler` | Fit on train only → transform both |
| **Missing Values** | N/A | Dataset has zero missing values |
| **Class Imbalance** | Stratified split | 63% / 37% ratio preserved in both sets |

> ⚠️ **Critical:** The scaler is fitted **exclusively on training data** to prevent data leakage. Fitting on the full dataset inflates test metrics artificially.

---

## 📈 Exploratory Data Analysis

Seven EDA visualisations are generated automatically:

| Plot | Key Insight |
|---|---|
| **Class Distribution** | 62.7% Benign / 37.3% Malignant — mild imbalance |
| **Correlation Heatmap** | Radius ↔ Perimeter ↔ Area correlate at r > 0.99 |
| **Feature Distributions** | Malignant tumours show higher values across most features |
| **Boxplots** | Clear median separation for concavity, radius, area |
| **Violin Plots** | Bimodal distributions confirm strong class separability |
| **Pairplot** | Top 5 features are largely linearly separable between classes |

### Correlation Heatmap
![Correlation Heatmap](images/results/correlation_heatmap.png)

### Feature Distributions
![Feature Distributions](images/results/feature_distributions.png)

### Violin Plots
![Violin Plots](images/results/violin_plots.png)

---

## 🧠 Model Architecture

Five classifiers spanning different algorithmic families:

| Model | Family | Key Hyperparameters |
|---|---|---|
| **Logistic Regression** | Linear / Probabilistic | C=1.0, solver=lbfgs, max_iter=10,000 |
| **Random Forest** | Ensemble (Bagging) | n_estimators=200, max_features=sqrt |
| **SVM** | Kernel / Max-Margin | kernel=rbf, C=1.0, gamma=scale |
| **KNN** | Instance-Based | n_neighbors=5, metric=euclidean |
| **XGBoost** | Ensemble (Boosting) | n_estimators=200, max_depth=4, lr=0.1 |

---

## 🏋️ Training Procedure

```python
# 1. Load and preprocess
df   = load_data()
data = preprocess(df)  # returns X_train_sc, X_test_sc, y_train, y_test, scaler

# 2. Train all models
models  = get_models()
trained = train_all(models, data["X_train"], data["y_train"])

# 3. Hyperparameter tuning
best_models, summary = tune_all(data["X_train"], data["y_train"], save=True)

# 4. Evaluate
final_summary = evaluate_all(best_models, data["X_test"], data["y_test"], predict)
```

**GridSearchCV Configuration:**
- CV strategy: `StratifiedKFold(n_splits=5, shuffle=True)`
- Scoring metric: `roc_auc`
- n_jobs: `-1` (all CPU cores)
- refit: `True` (best model auto-refitted on full training set)

---

## 📏 Evaluation Metrics

| Metric | Formula | Clinical Relevance |
|---|---|---|
| **Accuracy** | (TP+TN)/(TP+TN+FP+FN) | Overall correctness |
| **Precision** | TP/(TP+FP) | Avoids false alarms |
| **Recall** | TP/(TP+FN) | **Most critical** — avoids missed cancers |
| **F1-Score** | 2×(P×R)/(P+R) | Harmonic balance of P & R |
| **ROC-AUC** | Area under ROC curve | Discrimination across all thresholds |

> 🔴 **Why Recall matters most:** A False Negative (predicting Benign when Malignant) means a missed cancer diagnosis — potentially fatal. The system is optimised to maximise Recall while maintaining overall accuracy.

---

## 📊 Results and Performance

### Baseline Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **98.25%** | **98.59%** | **98.59%** | **98.59%** | **0.9954** |
| **SVM** | **98.25%** | **98.59%** | **98.59%** | **98.59%** | 0.9950 |
| Random Forest | 95.61% | 95.89% | 97.22% | 96.55% | 0.9932 |
| KNN | 95.61% | 95.89% | 97.22% | 96.55% | 0.9788 |
| XGBoost | 94.74% | 94.59% | 97.22% | 95.89% | 0.9931 |

### After GridSearchCV Tuning

| Model | Best Params | CV ROC-AUC | Test ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | C=10, solver=lbfgs | 0.9961 | **0.9977** |
| SVM | C=10, kernel=rbf | 0.9958 | 0.9972 |
| Random Forest | n_estimators=300 | 0.9944 | 0.9951 |
| XGBoost | max_depth=3, lr=0.1 | 0.9942 | 0.9948 |
| KNN | k=7, weights=distance | 0.9821 | 0.9843 |

### ROC-AUC Curves
![ROC Curves](images/results/roc_auc_curves.png)

### Confusion Matrices
![Confusion Matrices](images/results/confusion_matrices.png)

### Model Comparison
![Model Comparison](images/results/model_comparison.png)

### Feature Importance (Random Forest)
![Feature Importance](images/results/feature_importance.png)

**Top 5 Most Discriminative Features:**
1. `worst concave points` — 15.23%
2. `worst perimeter` — 11.87%
3. `worst radius` — 10.89%
4. `mean concave points` — 9.34%
5. `worst area` — 8.76%

---

## 🚀 Future Scope

| Enhancement | Priority | Description |
|---|---|---|
| **SHAP Explainability** | 🔴 High | Per-prediction feature attribution in the web app |
| **SMOTE Oversampling** | 🟡 Medium | Synthetic samples to improve Recall on imbalanced datasets |
| **Feature Selection** | 🟡 Medium | RFE or LASSO to find minimal discriminative subset |
| **Deep Learning** | 🟡 Medium | MLP / TabNet comparison on tabular features |
| **Cross-Dataset Validation** | 🔴 High | Test on CBIS-DDSM and BreakHis for generalisation |
| **Cross-Validation Dashboard** | 🟢 Low | Interactive k-fold result visualisation |
| **API Endpoint** | 🟡 Medium | FastAPI REST endpoint for programmatic access |
| **Federated Learning** | 🟢 Low | Privacy-preserving multi-institution training |
| **Docker Deployment** | 🟡 Medium | Containerised app for consistent deployment |
| **CI/CD Pipeline** | 🟢 Low | GitHub Actions for automated testing on PR |

---

## 💻 Installation Guide

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager
- Git

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/breast-cancer-detection.git
cd breast-cancer-detection

# 2. Create and activate virtual environment (recommended)
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Verify installation
python -c "import sklearn, xgboost, streamlit; print('All packages OK ✓')"
```

### Google Colab (No Installation Required)

```python
# Run directly in Colab
!pip install -r requirements.txt -q
!python main.py --skip-eda --skip-tune
```

---

## 📖 Usage Instructions

### 1. Run the Full Pipeline

```bash
# Full pipeline: EDA + Training + Evaluation + Tuning (~15 min)
python main.py

# Skip EDA (faster, no plots)
python main.py --skip-eda

# Skip hyperparameter tuning (much faster)
python main.py --skip-tune

# Fastest run — train and evaluate only (~15 seconds)
python main.py --skip-eda --skip-tune
```

### 2. Launch the Streamlit App

```bash
# App requires models/ to exist — run main.py first
streamlit run app/streamlit_app.py

# Opens at: http://localhost:8501
```

### 3. Run Individual Modules

```bash
# EDA only
python src/eda.py

# Preprocessing only
python src/preprocessing.py

# Single inference
python src/predict.py
```

### 4. Make a Prediction Programmatically

```python
import sys
sys.path.insert(0, "src")
from predict import predict_single

# 30 feature values in sklearn order
result = predict_single(feature_values=[...30 values...])
print(result)
# {'prediction': 'Benign', 'confidence': 98.7, 'prob_malignant': 1.3, 'prob_benign': 98.7}
```

### 5. Batch Predictions

```python
import pandas as pd
from predict import predict_batch

df = pd.read_csv("data/raw/my_data.csv")
results = predict_batch(df, feature_names=[...], model_name="best_logistic_regression")
results.to_csv("data/processed/predictions.csv", index=False)
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=html

# Run a specific test class
pytest tests/test_pipeline.py::TestModels -v

# Run with minimum coverage threshold
pytest tests/ --cov=src --cov-fail-under=80
```

**Test Coverage Areas:**
- ✅ Data loading & validation
- ✅ Preprocessing correctness (mean ≈ 0, std ≈ 1)
- ✅ Stratification verification
- ✅ All models train and predict
- ✅ Accuracy ≥ 90% threshold assertion
- ✅ ROC-AUC ≥ 0.95 threshold assertion
- ✅ Metric value ranges [0, 1]

---

## 📌 Git Setup & Deployment

```bash
# Initialize repository
git init
git add .
git commit -m "feat: initial project structure and full ML pipeline"

# Connect to GitHub
git remote add origin https://github.com/YOUR_USERNAME/breast-cancer-detection.git
git branch -M main
git push -u origin main
```

---

## ⚠️ Disclaimer

This project is developed for **educational and research purposes only**. The system is **not intended for clinical use** and must not replace professional medical diagnosis. Always consult a qualified healthcare professional for any medical concerns.

---

## 👨‍💻 Author

**Anurag**  
Department of Computer Science & Engineering

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat-square&logo=github&logoColor=white)](https://github.com/YOUR_USERNAME)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/YOUR_PROFILE)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Made with ❤️ for open-source ML education  
⭐ **Star this repository** if you found it useful!

</div>
