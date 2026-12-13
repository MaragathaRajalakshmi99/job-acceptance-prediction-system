# 🎯 Job Acceptance Prediction System

An end-to-end machine learning project that predicts whether a candidate will **accept a job offer**, built on HR analytics data. It covers data cleaning, exploratory analysis, feature engineering, a comparison of three models, and a Streamlit app for HR teams.

**Result at a glance:** Gradient Boosting reaches **89.8% accuracy, 83.8% F1 and 0.964 AUC** on a held-out 20% test set (one train/test split, no tuning; see Limitations below).

<!-- After saving a screenshot of the dashboard as docs/dashboard.png, remove the comment markers around the next line -->
<!-- ![Dashboard](docs/dashboard.png) -->

---

## 📌 Business problem

Not every candidate who receives an offer accepts it, and every dropout costs recruiters time and delays hiring. This project studies 51,500 candidate records (50,124 after removing duplicates) to find what separates candidates who accept from those who do not, and gives HR a tool that scores how likely a candidate is to accept.

---

## 🗂️ Project structure

```
job-acceptance-prediction-system/
├── app/
│   └── app.py                      ← Streamlit app (3 pages)
├── data/
│   ├── raw/                        ← original dataset (not in Git)
│   └── cleaned/
│       └── cleaned_data_v2.csv     ← cleaned data + engineered features (used by the app)
├── notebook/
│   ├── data_collection-understanding.ipynb
│   ├── phase3_data_cleaning.ipynb
│   ├── phase4_eda.ipynb
│   ├── phase5_feature_engineering.ipynb
│   └── phase6_ml_modeling.ipynb
├── outputs/                        ← saved model, feature list, charts
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Tech stack

| Category | Tools |
|---|---|
| Language | Python 3.13 |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn, imbalanced-learn (SMOTE) |
| Dashboard | Streamlit |
| IDE | VS Code + Jupyter Notebook |
| Version control | Git + GitHub |

---

## 📊 Dataset

- **Source:** HR Job Placement Dataset (course dataset)
- **Size:** 51,500 rows × 26 columns, reduced to **50,124 rows** after removing 1,376 duplicates
- **Columns:** 25 input columns + the target `status`, plus 9 engineered features, so the models use **34 inputs**
- **Target:** `status`, Placed (accepted the offer) or Not Placed
- **Class balance after cleaning:** 30.3% Placed (15,174) and 69.7% Not Placed (34,950), which is imbalanced and handled with SMOTE on the training data

---

## 🔄 What was done

### Phases 1-2: Data collection and understanding
- Loaded 51,500 rows × 26 columns
- Found 47,290 missing values and 1,376 duplicate rows
- Confirmed the class imbalance (about 70% / 30%)

### Phase 3: Cleaning
- Removed duplicates and standardised text values with `.str.strip()` and `.str.title()`
- Filled numeric gaps with the **median** and categorical gaps with the **mode**
- Saved a readable `cleaned_data.csv` and an encoded, scaled `processed_data.csv` (used for the correlation heatmap)
- Encoded the two-label columns with **explicit maps and `assert` checks**, so a label mismatch can never silently produce blanks (see Data-quality fix below)

### Phase 4: Exploratory data analysis
- 20 charts covering academic, assessment, experience, company and personal factors
- **Technical score is the strongest signal** (r ≈ 0.40), followed by **years of experience** (≈ 0.33), **skills match** (≈ 0.20) and **job-role match** (≈ 0.17)
- **Academic marks** (SSC, HSC, degree %) show near-zero correlation with acceptance
- **Higher expected salary** goes with lower acceptance (r ≈ -0.16)
- **High-competition roles** have a 23.8% placement rate versus about 31.9% for low and medium competition; **company tier** makes almost no difference (30.0% to 30.5%)

### Phase 5: Feature engineering
Nine new features:

| Feature | Description |
|---|---|
| `academic_score_avg` | Average of SSC, HSC and degree % |
| `academic_performance_band` | Weak / Average / Good / Excellent |
| `experience_category` | Fresher / Junior / Mid-Level / Senior |
| `skills_match_level` | Low / Medium / High |
| `composite_test_score` | Technical 50% + Aptitude 25% + Communication 25% |
| `interview_performance_category` | Poor / Average / Good / Excellent |
| `salary_hike_expectation` | Expected CTC minus previous CTC |
| `is_job_ready` | 1 if experience is relevant, the job role matches and an internship was done |
| `placement_probability_score` | Hand-weighted 0-1 score (technical 35%, certifications 25%, skills match 20%, composite test 15%, internship 5%) |

Job-ready candidates (12,480 of 50,124) accepted at **45.5%** versus **25.2%** for the rest.

### Phase 6: Machine learning
- Text columns label-encoded; stratified 80/20 split (`random_state=42`); **SMOTE on the training part only**
- Three models compared on the untouched test set

### Phase 7: Streamlit app
- **Dashboard:** 8 KPI cards and 6 charts
- **Predict a candidate:** a form for the 25 inputs; the 9 engineered features are rebuilt automatically; warns when a value is outside the range seen in training
- **Model performance:** model table, train-vs-test check, charts drawn live from the saved model, and a **self-check** that rebuilds features and re-scores the test set to prove the app matches the notebooks

| Dashboard KPI | Value |
|---|---|
| Total candidates | 50,124 |
| Placement rate = job acceptance rate | 30.3% |
| Offer dropout rate | 69.7% |
| Average interview (composite test) score | 66.5 |
| Average skills match | 73.9% |
| High-risk candidates (Placed score below 0.30, adjustable) | 61.2% |
| Job-ready candidates | 24.9% |

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 84.09% | 69.96% | 83.16% | 75.99% | 0.9237 |
| Random Forest | 87.05% | 74.72% | 86.49% | 80.18% | 0.9449 |
| **Gradient Boosting** ✅ | **89.76%** | **80.30%** | **87.68%** | **83.82%** | **0.9641** |

*Placed is the positive class. All scores are on the held-out test set. Logistic Regression was trained on unscaled features, so treat it as a baseline.*

**Overfitting check (Gradient Boosting):** train F1 0.8916 versus test F1 0.8382, a gap of 5.3 points. That is mild; the test score is the one to quote.

![Model comparison](outputs/model_comparison.png)
![Confusion matrix](outputs/confusion_matrix.png)
![ROC curve](outputs/roc_auc_curve.png)

### What drives the prediction (Gradient Boosting, top 10)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `technical_score` | 0.213 |
| 2 | `placement_probability_score` | 0.191 |
| 3 | `years_of_experience` | 0.139 |
| 4 | `job_role_match` | 0.105 |
| 5 | `salary_hike_expectation` | 0.084 |
| 6 | `skills_match_percentage` | 0.061 |
| 7 | `employment_gap_months` | 0.036 |
| 8 | `layoff_history` | 0.035 |
| 9 | `bond_requirement` | 0.026 |
| 10 | `composite_test_score` | 0.022 |

Features that carry overlapping information (`technical_score`, `composite_test_score` and `placement_probability_score` all contain the technical score) share credit, so read this as a guide, not an exact measure. The ranking agrees with the EDA, and school marks do not appear.

![Feature importance](outputs/feature_importance.png)

---

## 💡 Business insights

1. **Skills and experience matter far more than school marks.** Technical score, years of experience and skills match lead the model; SSC, HSC and degree % do not.
2. **Role fit matters.** Candidates whose job role matches their background accept more often.
3. **"Job-ready" candidates accept far more often** (45.5% versus 25.2%): relevant experience, a matching role and an internship together.
4. **Competition lowers acceptance** (23.8% when competition is high, about 31.9% otherwise), while company tier makes no real difference.
5. **Salary expectations are a risk signal.** The gap between expected and previous pay is the model's 5th most important feature.

**How HR can use it:** rank candidates by the model's *Placed score* and give early attention (a faster process, a closer follow-up) to strong candidates who score low. It supports a recruiter's judgement; it does not replace it.

---

## ⚠️ Limitations

- **One train/test split, no cross-validation or hyper-parameter tuning.** Scores could move by a point or two with another split, and tuning could narrow the train/test gap.
- **The Placed score is a ranking, not a probability.** Training used SMOTE, which pushes scores up for the minority class.
- **The dataset looks simulated** (features are almost independent of each other), so results on real hiring data may differ.
- **`placement_probability_score` uses hand-picked weights.** Certifications get 25% of it although certifications show almost no relationship with acceptance here. The model can down-weight it, but it is a design weakness. Its importance is also shared with the features it is built from.
- **Some levels never occur in the data** (Weak academic band, Senior experience, Low skills match, Poor interview category). The app maps such candidates to the nearest known level and says so.
- **Gender and age are model inputs.** Acceptable for a learning project; a real hiring tool would need a fairness review first.
- **Engineered features were not tested by ablation** (training without them), so their benefit is not measured.

---

## 🚀 How to run

**1. Clone and install**
```bash
git clone https://github.com/MaragathaRajalakshmi99/job-acceptance-prediction-system.git
cd job-acceptance-prediction-system
pip install -r requirements.txt
```

**2. Launch the app** (uses the included `data/cleaned/cleaned_data_v2.csv` and `outputs/best_model.pkl`)
```bash
streamlit run app/app.py
```
The sidebar shows **Self-check passed** when the app and the saved model agree. If the app cannot load the model, it was saved with a different scikit-learn version: re-run `phase6_ml_modeling` (step 3) and restart the app.

**3. Rebuild everything from the raw data (optional)**
Place `HR_Job_Placement_Dataset.csv` in `data/raw/`, then run the notebooks top to bottom in this order:
`data_collection-understanding` → `phase3_data_cleaning` → `phase4_eda` → `phase5_feature_engineering` → `phase6_ml_modeling`

---

## 🔧 Data-quality fix

A review of the pipeline found a silent encoding problem. Five two-label columns (`career_switch_willingness`, `relevant_experience`, `job_role_match`, `bond_requirement`, `relocation_willingness`) use labels such as *Willing / Not Willing* and *Matched / Not Matched* rather than *Yes / No*. An earlier version mapped them as Yes / No, which turned all five columns into missing values and left `is_job_ready` at zero for every candidate.

The fix: explicit label maps with `assert` checks, `is_job_ready` rebuilt, all notebooks re-run, all models retrained, and the app extended with a self-check that proves it uses the same encoding as training. **Every number in this README comes from the corrected run.**

---

## 👩‍💻 Author

**Maragatha Rajalakshmi Murugan**  
Data Science student, GUVI  
[LinkedIn](https://www.linkedin.com/in/maragatha-rajalakshmi-murugan-072b51244) · [GitHub](https://github.com/MaragathaRajalakshmi99)

**Domain:** Human Resource Analytics | Predictive Modeling | Machine Learning | Recruitment Analytics