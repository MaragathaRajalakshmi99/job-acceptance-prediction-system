# 🎯 Job Acceptance Prediction System

An end-to-end machine learning project that predicts whether a candidate will **accept a job offer**, built on HR analytics data. It covers data cleaning, exploratory analysis, feature engineering, a comparison of three models, a MySQL database of the cleaned data, and a Streamlit app for HR teams.

**Result at a glance:** Gradient Boosting reaches **89.7% accuracy, 83.8% F1 and 0.963 AUC** on a held-out 20% test set (one train/test split, no tuning; see Limitations below).

<!-- After saving a screenshot of the dashboard as docs/dashboard.png, remove the comment markers around the next line -->
<!-- ![Dashboard](docs/dashboard.png) -->

---

## 📌 Business problem

Not every candidate who receives an offer accepts it, and every dropout costs recruiters time and delays hiring. This project studies 51,500 candidate records (50,000 after removing duplicates) to find what separates candidates who accept from those who do not, and gives HR a tool that scores how likely a candidate is to accept.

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
│   ├── phase6_ml_modeling.ipynb
│   └── phase7_sql_database.ipynb   ← cleaned data into MySQL (optional, needs MySQL)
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
| Database | MySQL 8, SQLAlchemy, PyMySQL |
| Dashboard | Streamlit |
| IDE | VS Code + Jupyter Notebook |
| Version control | Git + GitHub |

---

## 📊 Dataset

- **Source:** HR Job Placement Dataset (course dataset)
- **Size:** 51,500 rows × 26 columns, reduced to **50,000 rows** after removing 1,500 duplicates (1,376 exact copies, then 124 more that only became identical after the text clean-up)
- **Columns:** 25 input columns + the target `status`, plus 9 engineered features, so the models use **34 inputs**
- **Target:** `status`, Placed (accepted the offer) or Not Placed
- **Class balance after cleaning:** 30.3% Placed (15,130) and 69.7% Not Placed (34,870), which is imbalanced and handled with SMOTE on the training data

---

## 🔄 What was done

### Phases 1-2: Data collection and understanding
- Loaded 51,500 rows × 26 columns
- Found 47,290 missing values and 1,376 duplicate rows
- Confirmed the class imbalance (about 70% / 30%)

### Phase 3: Cleaning
- Removed the 1,376 exact duplicates and standardised text values with `.str.strip()` and `.str.title()`
- Filled numeric gaps with the **median** and categorical gaps with the **mode**
- Ran a **second duplicate check after the clean-up**: it removed 124 more rows that had only become identical once the text was standardised and the gaps filled (50,000 rows left)
- Saved a readable `cleaned_data.csv` and an encoded, scaled `processed_data.csv` (used for the correlation heatmap)
- Encoded the two-label columns with **explicit maps and `assert` checks**, so a label mismatch can never silently produce blanks (see Data-quality fixes below)

### Phase 4: Exploratory data analysis
- 20 charts covering academic, assessment, experience, company and personal factors
- **Technical score is the strongest signal** (r ≈ 0.40), followed by **years of experience** (≈ 0.33), **skills match** (≈ 0.20) and **job-role match** (≈ 0.17)
- **Academic marks** (SSC, HSC, degree %) show near-zero correlation with acceptance
- **Higher expected salary** goes with lower acceptance (r ≈ -0.16)
- **High-competition roles** have a 23.8% placement rate versus about 31.9% for low and medium competition; **company tier** makes almost no difference (29.9% to 30.5%)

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

Job-ready candidates (12,437 of 50,000) accepted at **45.5%** versus **25.2%** for the rest.

### Phase 6: Machine learning
- Text columns label-encoded; stratified 80/20 split (`random_state=42`); **SMOTE on the training part only**
- Three models compared on the untouched test set

### Phase 7: MySQL database
- Stored the cleaned dataset (`cleaned_data_v2.csv`, 50,000 rows) in MySQL: database `job_acceptance_db`, table `candidates`, with 36 columns (the 35 data columns plus a `candidate_id` primary key)
- The table is designed with **SQLAlchemy**: a suitable data type for every column (`SMALLINT` for whole numbers, `DOUBLE` for decimals, `VARCHAR(n)` for text), no blank values allowed (`NOT NULL`), and indexes on `status` and `company_tier`
- The rows are inserted with SQLAlchemy (PyMySQL driver). Reading the whole table back and comparing it with the CSV, value by value, gives a match
- Seven SQL queries answer business questions. The first four are cross-checked against pandas, and Q1 reproduces the dashboard's headline numbers (50,000 candidates, 30.3% placement rate, 66.5 average interview score, 73.9% skills match, 24.9% job-ready)
- Q7 finds 1,266 strong candidates (composite test score of 80 or more) of whom 411 (32.5%) still did not accept: a group HR could contact first
- Run on MySQL 8.0.43. The password is typed in when the notebook runs and is never saved in the file

### Phase 8: Streamlit app
- **Dashboard:** 8 KPI cards and 6 charts
- **Predict a candidate:** a form for the 25 inputs; the 9 engineered features are rebuilt automatically; warns when a value is outside the range seen in training
- **Model performance:** model table, train-vs-test check, charts drawn live from the saved model, and a **self-check** that rebuilds features and re-scores the test set to prove the app matches the notebooks

| Dashboard KPI | Value |
|---|---|
| Total candidates | 50,000 |
| Placement rate = job acceptance rate | 30.3% |
| Offer dropout rate | 69.7% |
| Average interview (composite test) score | 66.5 |
| Average skills match | 73.9% |
| High-risk candidates (Placed score below 0.30, adjustable) | 61.3% |
| Job-ready candidates | 24.9% |

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Logistic Regression | 83.91% | 69.96% | 82.06% | 75.53% | 0.9219 |
| Random Forest | 86.85% | 74.56% | 85.82% | 79.80% | 0.9428 |
| **Gradient Boosting** ✅ | **89.73%** | **80.26%** | **87.61%** | **83.77%** | **0.9630** |

*Placed is the positive class. All scores are on the held-out test set. Logistic Regression was trained on unscaled features and does not fully converge in 1,000 iterations, so treat it as a baseline; its scores can differ by a few tenths of a point from one computer to another.*

**Overfitting check (Gradient Boosting):** train F1 0.8928 versus test F1 0.8377, a gap of 5.5 points. That is mild; the test score is the one to quote.

![Model comparison](outputs/model_comparison.png)
![Confusion matrix](outputs/confusion_matrix.png)
![ROC curve](outputs/roc_auc_curve.png)

### What drives the prediction (Gradient Boosting, top 10)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `technical_score` | 0.211 |
| 2 | `placement_probability_score` | 0.187 |
| 3 | `years_of_experience` | 0.141 |
| 4 | `job_role_match` | 0.104 |
| 5 | `salary_hike_expectation` | 0.084 |
| 6 | `skills_match_percentage` | 0.059 |
| 7 | `employment_gap_months` | 0.039 |
| 8 | `layoff_history` | 0.037 |
| 9 | `bond_requirement` | 0.025 |
| 10 | `certifications_count` | 0.023 |

Features that carry overlapping information (`technical_score`, `composite_test_score` and `placement_probability_score` all contain the technical score) share credit, so read this as a guide, not an exact measure. `certifications_count` is a similar case: it ranks 10th (0.023, tied with `composite_test_score`) although its own correlation with acceptance is about zero (r = -0.004); it is also one of the inputs of `placement_probability_score`. The top of the ranking agrees with the EDA, and school marks do not appear.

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
- **The database is a copy, not the app's data source.** The Streamlit app reads the CSV, so it runs without a database server; the MySQL table is for SQL reporting.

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

**4. Store the data in MySQL (optional)**
Install MySQL 8 and make sure it is running, then run `notebook/phase7_sql_database.ipynb` top to bottom. It installs SQLAlchemy, PyMySQL and `cryptography` itself and reads the included `data/cleaned/cleaned_data_v2.csv`. When it connects it asks for your MySQL password in a box (the password is never saved in the notebook); if your MySQL user is not `root`, change `MYSQL_USER` in Cell 2. The app does not need MySQL.

---

## 🔧 Data-quality fixes

A review of the pipeline found a silent encoding problem. Five two-label columns (`career_switch_willingness`, `relevant_experience`, `job_role_match`, `bond_requirement`, `relocation_willingness`) use labels such as *Willing / Not Willing* and *Matched / Not Matched* rather than *Yes / No*. An earlier version mapped them as Yes / No, which turned all five columns into missing values and left `is_job_ready` at zero for every candidate.

The fix: explicit label maps with `assert` checks, `is_job_ready` rebuilt, all notebooks re-run, all models retrained, and the app extended with a self-check that proves it uses the same encoding as training.

A second review found that duplicate removal ran **before** the text clean-up and the gap-filling, so 124 rows that only became identical afterwards were still in the data (50,124 rows instead of the 50,000 candidate records the dataset description states). A second `drop_duplicates()` after the clean-up removes them. The notebooks were re-run again, and the final model's test scores moved by less than 0.1 percentage point (AUC by 0.001).

**Every number in this README comes from the final run on the 50,000 cleaned rows.**

---

## 👩‍💻 Author

**Maragatha Rajalakshmi Murugan**  
Data Science student, GUVI  
[LinkedIn](https://www.linkedin.com/in/maragatha-rajalakshmi-murugan-072b51244) · [GitHub](https://github.com/MaragathaRajalakshmi99)

**Domain:** Human Resource Analytics | Predictive Modeling | Machine Learning | Recruitment Analytics