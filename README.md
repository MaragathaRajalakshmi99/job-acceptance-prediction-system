# 🎯 Job Acceptance Prediction System

An end-to-end machine learning project that predicts whether a candidate will **accept a job offer**, built on HR analytics data. It covers data cleaning with quality checks, exploratory analysis, feature engineering with statistical tests, a comparison of three models, a MySQL database of the cleaned data, and a Streamlit app for HR teams.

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
- Checked **logical consistency** on the final 50,000 rows: no percentage or score outside 0-100, no negative count or salary, no age outside 18-65, no employment gap longer than the working life, no label outside the dataset description. Four unusual combinations are reported and kept, because the data cannot show which are mistakes and the task needs all 50,000 records: experience above age minus 18 (474 rows), 0 years of experience with a previous salary (14,952), 0 years with "Relevant" experience (10,137, partly because the 16.4% missing values in that column were filled with "Relevant") and expected pay below previous pay (10,570)
- Checked **outliers** with the IQR rule (more than 1.5 × IQR beyond the quartiles): 10 of the 14 number columns have some, most of all `certifications_count` (2,699 rows, 5.4%) and `notice_period_days` (2,476 rows, 4.95%). They are real values inside the valid ranges (up to 8 certifications, a 90-day notice period), so they are kept and not capped. Chart 21 shows the shape of every number column; the two tall bars in SSC and HSC are the missing marks filled with the median (69.98 and 72.02)
- The dataset description calls technical score the primary screening criterion (candidates below a threshold are not eligible), and the data agrees: the lowest technical score among placed candidates is exactly 60.0, and none of the 12,571 candidates (25.1%) below it was placed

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

Two analyst charts and the significance tests were added on top of the features:
- **Chart 22, skills match vs interview performance:** almost no link (r = 0.005); the average skills match is 73.8%, 74.0% and 74.2% for Average, Good and Excellent interview performance
- **Chart 23, interview score vs placement:** the placement rate climbs from 0.0% (interview score below 50) to 2.2% (50-59), 27.3% (60-69), 49.7% (70-79) and 67.5% (80 and above)
- **Significance tests, Placed vs Not Placed:** a **chi-square test** for the 12 category columns and a **Welch t-test** for the 16 number columns (the Welch version does not assume that both groups have the same spread). Each comes with an effect size (Cramér's V, Cohen's d), because with 50,000 rows almost every p-value is tiny and the effect size shows whether a difference matters. No real difference (p ≥ 0.05) for gender (p = 0.60), company tier (p = 0.445), age, SSC %, HSC %, degree % and certifications count. The largest effects are technical score (d = 0.96), composite test score (d = 0.94) and years of experience (d = 0.76); skills match, salary-hike expectation, expected and previous pay, communication score, job-ready, job-role match, internship, layoff history and relevant experience have small effects; the rest are tiny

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
6. **The interview (composite test) score separates candidates clearly.** The placement rate rises from 2.2% at 50-59 to 27.3%, 49.7% and 67.5% in the next bands. Separately, nobody with a technical score below 60 was placed (12,571 candidates, 25.1%).

**How HR can use it:** rank candidates by the model's *Placed score* and give early attention (a faster process, a closer follow-up) to strong candidates who score low. It supports a recruiter's judgement; it does not replace it.

---

## ⚠️ Limitations

- **One train/test split, no cross-validation or hyper-parameter tuning.** Scores could move by a point or two with another split, and tuning could narrow the train/test gap.
- **The Placed score is a ranking, not a probability.** Training used SMOTE, which pushes scores up for the minority class.
- **The dataset looks simulated** (features are almost independent of each other), so results on real hiring data may differ.
- **`placement_probability_score` uses hand-picked weights.** Certifications get 25% of it although certifications show almost no relationship with acceptance here. The model can down-weight it, but it is a design weakness. Its importance is also shared with the features it is built from.
- **Some levels never occur in the data** (Weak academic band, Senior experience, Low skills match, Poor interview category). The app maps such candidates to the nearest known level and says so.
- **Gender and age are model inputs.** Acceptable for a learning project; a real hiring tool would need a fairness review first. In this data the placement rate is almost the same for women and men (30.2% and 30.4%, chi-square p = 0.60) and the model barely uses either input (gender ranks 28th and age 32nd of 34 features).
- **Missing values were filled with the median or mode.** Simple and easy to explain, but for `job_role_match` and `relevant_experience` the rows that had a missing value placed less often (23.9% and 25.5%) than the rows with a recorded value (31.1% and 31.2%), so "missing" itself carried a small signal that the fill hides. Adding a "was missing" flag column would be a next step.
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