# 🎯 Job Acceptance Prediction System

A complete end-to-end Machine Learning pipeline that predicts whether a 
candidate will **accept or reject a job offer**, built on HR Analytics data.

---

## 📌 Project Overview

Recruitment teams face a major challenge — not all candidates who receive 
offers end up accepting them. This project analyzes 51,500 candidate records 
and builds a prediction system to identify candidates likely to accept offers, 
helping HR teams reduce offer dropouts and optimize hiring strategies.

---

## 🗂️ Project Structure


job-acceptance-prediction-system/
├── app/
│ └── app.py ← Streamlit dashboard (3 pages)
├── data/
│ ├── raw/ ← Original downloaded dataset (excluded from Git)
│ └── cleaned/ ← Processed files (excluded from Git)
├── notebooks/
│ ├── data_collection-understanding.ipynb
│ ├── phase3_data_cleaning.ipynb
│ ├── phase4_eda.ipynb
│ ├── phase5_feature_engineering.ipynb
│ └── phase6_ml_modeling.ipynb
├── outputs/
│ ├── best_model.pkl ← Saved Gradient Boosting model
│ ├── feature_names.pkl ← Feature list for prediction
│ ├── model_comparison.png
│ ├── confusion_matrix.png
│ ├── roc_auc_curve.png
│ └── feature_importance.png
├── sql/ ← SQL storage notebook
├── .gitignore
└── README.md


---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.13 |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, imbalanced-learn (SMOTE) |
| Dashboard | Streamlit |
| Database | MySQL, SQLAlchemy |
| IDE | VS Code + Jupyter Notebook |
| Version Control | Git + GitHub |

---

## 📊 Dataset

- **Source:** HR Job Placement Dataset
- **Records:** 51,500 candidates
- **Features:** 26 original + 9 engineered = 35 total features
- **Target:** `status` — Placed (1) or Not Placed (0)
- **Class Distribution:** 30.3% Placed, 69.7% Not Placed (imbalanced — fixed with SMOTE)

---

## 🔄 Project Phases

### Phase 1 & 2 — Data Collection & Understanding
- Loaded 51,500 rows × 26 columns
- Identified 47,290 missing values across columns
- Found 1,376 duplicate rows
- Confirmed class imbalance: 69.7% Not Placed vs 30.3% Placed

### Phase 3 — Data Cleaning & Preprocessing
- Removed 1,376 duplicate rows
- Fixed inconsistent categorical values using `.str.strip()` and `.str.title()`
- Filled numeric NaNs with **median**, categorical NaNs with **mode**
- Encoded all categorical columns (Label Encoding + ordinal mapping)
- Scaled 14 numeric columns using **StandardScaler**

### Phase 4 — Exploratory Data Analysis (EDA)
- Created 20 visualizations covering academic, assessment, experience, 
  company, and personal factors
- **Key Finding 1:** Technical score (r=0.40) and certifications count 
  (r=0.33) are the strongest placement predictors
- **Key Finding 2:** Academic marks (SSC, HSC, Degree %) show near-zero 
  correlation — school marks barely predict placement
- **Key Finding 3:** High salary expectations negatively correlate (r=-0.16) 
  with placement

### Phase 5 — Feature Engineering
Created 9 new features from existing columns:

| Feature | Description |
|---|---|
| `academic_score_avg` | Average of SSC, HSC, Degree % |
| `academic_performance_band` | Weak / Average / Good / Excellent |
| `experience_category` | Fresher / Junior / Mid-Level / Senior |
| `skills_match_level` | Low / Medium / High |
| `composite_test_score` | Weighted: Technical(50%) + Aptitude(25%) + Communication(25%) |
| `interview_performance_category` | Poor / Average / Good / Excellent |
| `salary_hike_expectation` | Expected CTC minus Previous CTC |
| `is_job_ready` | 1 if relevant experience + role match + internship all = Yes |
| `placement_probability_score` | Weighted composite score 0→1 |

### Phase 6 — Machine Learning Modeling
- Applied **SMOTE** to fix class imbalance (training data only)
- Trained and compared 3 classification models

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|---|---|---|---|---|---|
| Logistic Regression | — | — | — | — | — |
| Random Forest | — | — | — | — | — |
| **Gradient Boosting** ✅ | **89.93%** | **80.31%** | **88.40%** | **84.16%** | **0.9646** |

### Phase 7 — SQL Storage
- Connected Python to MySQL using SQLAlchemy
- Stored cleaned dataset in structured tables

### Phase 8 — Streamlit Dashboard
3-page interactive dashboard:
- **Page 1:** HR Analytics Dashboard with 8 KPI cards and 5 live charts
- **Page 2:** Real-time candidate prediction form with computed profile
- **Page 3:** Model performance report with all evaluation charts

---

## 🚀 How to Run

**1. Clone the repository:**
```bash
git clone https://github.com/YourUsername/job-acceptance-prediction-system.git
cd job-acceptance-prediction-system
```

**2. Install dependencies:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn streamlit joblib sqlalchemy mysql-connector-python
```

**3. Download the dataset** and place it in `data/raw/`

**4. Run notebooks in order:**
- `data_collection-understanding.ipynb`
- `phase3_data_cleaning.ipynb`
- `phase4_eda.ipynb`
- `phase5_feature_engineering.ipynb`
- `phase6_ml_modeling.ipynb`

**5. Launch Streamlit dashboard:**
```bash
streamlit run app/app.py
```

---

## 📈 Key Results

- **Best Model:** Gradient Boosting Classifier
- **Accuracy:** 89.93%
- **AUC Score:** 0.9646 (Excellent — above 0.90 threshold)
- **Top Predictors:** Technical Score, Certifications Count, Skills Match %, Composite Test Score
- **Business Insight:** Academic marks have near-zero impact on placement — 
  skills and assessment performance matter far more

---

## 👩‍💻 Author

**Maragatha Rajalakshmi Murugan**  
Data Science Student — GUVI  
[LinkedIn](https://www.linkedin.com/in/maragatha-rajalakshmi-murugan-072b51244)  
[GitHub](https://github.com/MaragathaRajalakshmi99)

---

## 📄 Domain

Human Resource Analytics | Predictive Modeling | Machine Learning | Recruitment Analytics