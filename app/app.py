# app/app.py
# Job Acceptance Prediction System — Streamlit Dashboard

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────
st.set_page_config(
    page_title = "Job Acceptance Prediction System",
    page_icon  = "🎯",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ─────────────────────────────────────────
# FILE PATHS  (works regardless of where you run from)
# ─────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, 'data',    'cleaned', 'cleaned_data_v2.csv')
MODEL_PATH  = os.path.join(BASE_DIR, 'outputs', 'best_model.pkl')
FEAT_PATH   = os.path.join(BASE_DIR, 'outputs', 'feature_names.pkl')
OUT_DIR     = os.path.join(BASE_DIR, 'outputs')

# ─────────────────────────────────────────
# LOAD DATA AND MODEL  (cached for speed)
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_model():
    model    = joblib.load(MODEL_PATH)
    features = joblib.load(FEAT_PATH)
    return model, features

@st.cache_resource
def fit_encoders(df):
    """Fit LabelEncoders on full dataset — must match training exactly"""
    encoders = {}
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(df[col].fillna(df[col].mode()[0]))
        encoders[col] = le
    return encoders

df               = load_data()
model, feat_names = load_model()
encoders         = fit_encoders(df)

# ─────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────
st.sidebar.title("🎯 Job Acceptance\nPrediction System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate to:",
    ["📊 Dashboard", "🎯 Predict Candidate", "📈 Model Performance"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset :** {len(df):,} candidates")
st.sidebar.markdown(f"**Features :** {len(feat_names)}")
st.sidebar.markdown(f"**Best Model :** Gradient Boosting")
st.sidebar.markdown(f"**AUC Score :** 0.9646")

# ─────────────────────────────────────────
# HELPER — compute engineered features
# ─────────────────────────────────────────
def add_engineered_features(inp):
    """Computes all 9 engineered features from raw user inputs."""

    # 1. Academic score average
    inp['academic_score_avg'] = round(
        (inp['ssc_percentage'] + inp['hsc_percentage'] + inp['degree_percentage']) / 3, 2
    )

    # 2. Academic performance band (ordinal encoded)
    avg = inp['academic_score_avg']
    if avg < 50:   band = 0   # Weak
    elif avg < 65: band = 1   # Average
    elif avg < 80: band = 2   # Good
    else:          band = 3   # Excellent
    inp['academic_performance_band'] = band

    # 3. Experience category (ordinal encoded)
    yoe = inp['years_of_experience']
    if yoe <= 1:   inp['experience_category'] = 0   # Fresher
    elif yoe <= 4: inp['experience_category'] = 1   # Junior
    elif yoe <= 8: inp['experience_category'] = 2   # Mid-Level
    else:          inp['experience_category'] = 3   # Senior

    # 4. Skills match level (ordinal encoded)
    smp = inp['skills_match_percentage']
    if smp < 40:   inp['skills_match_level'] = 0   # Low
    elif smp < 70: inp['skills_match_level'] = 1   # Medium
    else:          inp['skills_match_level'] = 2   # High

    # 5. Composite test score (weighted — technical gets highest weight)
    cts = (inp['technical_score'] * 0.50 +
           inp['aptitude_score']  * 0.25 +
           inp['communication_score'] * 0.25)
    inp['composite_test_score'] = round(cts, 2)

    # 6. Interview performance category (ordinal encoded)
    if cts < 40:   inp['interview_performance_category'] = 0   # Poor
    elif cts < 60: inp['interview_performance_category'] = 1   # Average
    elif cts < 80: inp['interview_performance_category'] = 2   # Good
    else:          inp['interview_performance_category'] = 3   # Excellent

    # 7. Salary hike expectation
    inp['salary_hike_expectation'] = round(
        inp['expected_ctc_lpa'] - inp['previous_ctc_lpa'], 2
    )

    # 8. Is job ready (binary flag)
    inp['is_job_ready'] = int(
        inp['relevant_experience']   == 'Yes' and
        inp['job_role_match']        == 'Yes' and
        inp['internship_experience'] == 'Yes'
    )

    # 9. Placement probability score (weighted composite 0→1)
    t = inp['technical_score'] / 100
    c = min(inp['certifications_count'] / 10, 1.0)
    s = inp['skills_match_percentage'] / 100
    x = inp['composite_test_score'] / 100
    i = 1 if inp['internship_experience'] == 'Yes' else 0

    inp['placement_probability_score'] = round(
        t*0.35 + c*0.25 + s*0.20 + x*0.15 + i*0.05, 4
    )

    return inp


def predict(inputs):
    """Encode inputs and run model prediction."""
    text_cols = [
        'gender', 'degree_specialization', 'internship_experience',
        'career_switch_willingness', 'relevant_experience', 'job_role_match',
        'bond_requirement', 'layoff_history', 'relocation_willingness',
        'company_tier', 'competition_level'
    ]

    encoded = {}
    for key, val in inputs.items():
        if key in text_cols and key in encoders:
            try:
                encoded[key] = int(encoders[key].transform([val])[0])
            except Exception:
                encoded[key] = 0
        else:
            encoded[key] = val

    # Build array in exact feature order the model expects
    arr = np.array([encoded.get(f, 0) for f in feat_names]).reshape(1, -1)

    pred  = model.predict(arr)[0]
    proba = model.predict_proba(arr)[0]
    return pred, proba


# ══════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════════════════════════
if page == "📊 Dashboard":

    st.title("📊 HR Analytics — Job Acceptance Dashboard")
    st.markdown("Real-time insights from **51,500 candidate records**")
    st.markdown("---")

    # ── KPI Row 1 ──────────────────────────────────────────
    total      = len(df)
    placed     = (df['status'] == 'Placed').sum()
    not_placed = (df['status'] == 'Not Placed').sum()
    p_rate     = placed / total * 100
    drop_rate  = not_placed / total * 100
    avg_tech   = df['technical_score'].mean()
    avg_skills = df['skills_match_percentage'].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("👥 Total Candidates",   f"{total:,}")
    k2.metric("✅ Placement Rate",      f"{p_rate:.1f}%",   delta=f"{placed:,} placed")
    k3.metric("❌ Offer Dropout Rate",  f"{drop_rate:.1f}%", delta=f"-{not_placed:,} not placed")
    k4.metric("🎯 Avg Technical Score", f"{avg_tech:.1f}")

    st.markdown("")

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("🔧 Avg Skills Match",   f"{avg_skills:.1f}%")
    k6.metric("✅ Placed Candidates",   f"{placed:,}")
    k7.metric("❌ Not Placed",          f"{not_placed:,}")
    avg_cert = df['certifications_count'].mean()
    k8.metric("📜 Avg Certifications", f"{avg_cert:.1f}")

    st.markdown("---")

    # ── Charts Row 1 ──────────────────────────────────────
    st.subheader("Placement Breakdown")
    c1, c2, c3 = st.columns(3)

    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        counts  = df['status'].value_counts()
        ax.pie(counts.values,
               labels=counts.index,
               colors=['#e74c3c', '#2ecc71'],
               autopct='%1.1f%%', startangle=90,
               wedgeprops=dict(edgecolor='white', linewidth=2))
        ax.set_title('Overall Placement Split', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c2:
        tier_rate = (
            df.groupby('company_tier')['status']
            .apply(lambda x: (x == 'Placed').mean() * 100)
            .reset_index()
        )
        tier_rate.columns = ['Tier', 'Rate']
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(tier_rate['Tier'], tier_rate['Rate'],
               color=['#f39c12','#3498db','#95a5a6'], edgecolor='white')
        ax.set_title('Placement Rate by Company Tier', fontweight='bold')
        ax.set_ylabel('Placement Rate (%)')
        for i, v in enumerate(tier_rate['Rate']):
            ax.text(i, v+0.5, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c3:
        comp_rate = (
            df.groupby('competition_level')['status']
            .apply(lambda x: (x == 'Placed').mean() * 100)
            .reindex(['Low', 'Medium', 'High'])
            .reset_index()
        )
        comp_rate.columns = ['Level', 'Rate']
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(comp_rate['Level'], comp_rate['Rate'],
               color=['#2ecc71','#f39c12','#e74c3c'], edgecolor='white')
        ax.set_title('Placement Rate by Competition', fontweight='bold')
        ax.set_ylabel('Placement Rate (%)')
        for i, v in enumerate(comp_rate['Rate']):
            ax.text(i, v+0.5, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Charts Row 2 ──────────────────────────────────────
    st.subheader("Score Distributions by Outcome")
    c4, c5 = st.columns(2)

    with c4:
        fig, ax = plt.subplots(figsize=(6, 4))
        for status, color in [('Placed','#2ecc71'), ('Not Placed','#e74c3c')]:
            ax.hist(df[df['status'] == status]['technical_score'],
                    bins=30, alpha=0.6, label=status,
                    color=color, edgecolor='white')
        ax.set_title('Technical Score Distribution', fontweight='bold')
        ax.set_xlabel('Technical Score')
        ax.set_ylabel('Count')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c5:
        fig, ax = plt.subplots(figsize=(6, 4))
        data = [df[df['status'] == 'Placed']['skills_match_percentage'],
                df[df['status'] == 'Not Placed']['skills_match_percentage']]
        bp = ax.boxplot(
    data,
    tick_labels=['Placed', 'Not Placed'],
    patch_artist=True,
    medianprops=dict(color='black', linewidth=2)
)
        bp['boxes'][0].set_facecolor('#2ecc71')
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_facecolor('#e74c3c')
        bp['boxes'][1].set_alpha(0.7)
        ax.set_title('Skills Match % by Outcome', fontweight='bold')
        ax.set_ylabel('Skills Match (%)')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Data Preview ──────────────────────────────────────
    st.markdown("---")
    st.subheader("Dataset Preview")
    n = st.slider("Rows to display:", 5, 50, 10)
    st.dataframe(df.head(n), use_container_width=True)


# ══════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ══════════════════════════════════════════════════════════
elif page == "🎯 Predict Candidate":

    st.title("🎯 Predict Job Offer Acceptance")
    st.markdown("Enter the candidate's details. The model will predict if they will accept the offer.")
    st.markdown("---")

    with st.form("candidate_form"):

        # Personal Info
        st.subheader("👤 Personal Information")
        p1, p2, p3 = st.columns(3)
        age    = p1.number_input("Age (years)",          18, 60,  25)
        gender = p2.selectbox("Gender",                  ["Male", "Female"])
        gap    = p3.number_input("Employment Gap (months)", 0, 60, 0)

        # Academic
        st.subheader("🎓 Academic Background")
        a1, a2, a3, a4 = st.columns(4)
        ssc    = a1.number_input("SSC % (10th)",  0.0, 100.0, 70.0, step=0.1)
        hsc    = a2.number_input("HSC % (12th)",  0.0, 100.0, 70.0, step=0.1)
        degree = a3.number_input("Degree %",      0.0, 100.0, 70.0, step=0.1)
        spec   = a4.selectbox("Specialization",
                   sorted(df['degree_specialization'].dropna().unique().tolist()))

        # Scores
        st.subheader("🧠 Assessment Scores")
        s1, s2, s3, s4 = st.columns(4)
        tech   = s1.number_input("Technical Score",     0.0, 100.0, 70.0, step=0.1)
        apt    = s2.number_input("Aptitude Score",      0.0, 100.0, 65.0, step=0.1)
        comm   = s3.number_input("Communication Score", 0.0, 100.0, 65.0, step=0.1)
        skills = s4.number_input("Skills Match %",      0.0, 100.0, 60.0, step=0.1)

        # Work Experience
        st.subheader("💼 Work Experience")
        w1, w2, w3, w4 = st.columns(4)
        yoe        = w1.number_input("Years of Experience",  0, 30, 2)
        certs      = w2.number_input("Certifications Count", 0, 20, 2)
        internship = w3.selectbox("Internship Done?",        ["Yes", "No"])
        rel_exp    = w4.selectbox("Relevant Experience?",    ["Yes", "No"])

        w5, w6 = st.columns(2)
        career_sw = w5.selectbox("Career Switch Willingness?", ["Yes", "No"])
        notice    = w6.number_input("Notice Period (days)",    0, 180, 30)

        # Job Details
        st.subheader("🏢 Job & Company Details")
        j1, j2, j3 = st.columns(3)
        tier     = j1.selectbox("Company Tier",        ["Tier 1", "Tier 2", "Tier 3"])
        job_role = j2.selectbox("Job Role Match?",     ["Yes", "No"])
        comp_lvl = j3.selectbox("Competition Level",   ["Low", "Medium", "High"])

        j4, j5 = st.columns(2)
        bond  = j4.selectbox("Bond Requirement?",      ["No", "Yes"])
        reloc = j5.selectbox("Willing to Relocate?",   ["Yes", "No"])

        # Salary
        st.subheader("💰 Salary Details")
        m1, m2 = st.columns(2)
        prev_ctc = m1.number_input("Previous CTC (LPA)", 0.0, 100.0, 5.0, step=0.5)
        exp_ctc  = m2.number_input("Expected CTC (LPA)", 0.0, 100.0, 8.0, step=0.5)

        # Other
        st.subheader("📋 Other")
        layoff = st.selectbox("Layoff History?", ["No", "Yes"])

        submitted = st.form_submit_button("🔮 Predict Now", use_container_width=True)

    # ── Prediction Result ──────────────────────────────
    if submitted:

        raw = {
            'age_years'                : age,
            'gender'                   : gender,
            'ssc_percentage'           : ssc,
            'hsc_percentage'           : hsc,
            'degree_percentage'        : degree,
            'degree_specialization'    : spec,
            'technical_score'          : tech,
            'aptitude_score'           : apt,
            'communication_score'      : comm,
            'skills_match_percentage'  : skills,
            'certifications_count'     : certs,
            'internship_experience'    : internship,
            'years_of_experience'      : yoe,
            'career_switch_willingness': career_sw,
            'relevant_experience'      : rel_exp,
            'previous_ctc_lpa'         : prev_ctc,
            'expected_ctc_lpa'         : exp_ctc,
            'company_tier'             : tier,
            'job_role_match'           : job_role,
            'competition_level'        : comp_lvl,
            'bond_requirement'         : bond,
            'notice_period_days'       : notice,
            'layoff_history'           : layoff,
            'employment_gap_months'    : gap,
            'relocation_willingness'   : reloc
        }

        all_inputs        = add_engineered_features(raw.copy())
        prediction, proba = predict(all_inputs)

        st.markdown("---")
        st.subheader("🔮 Prediction Result")

        r1, r2, r3 = st.columns(3)

        if prediction == 1:
            r1.success("✅ PLACED — Candidate will likely accept the offer")
            confidence = proba[1] * 100
        else:
            r1.error("❌ NOT PLACED — Candidate may decline or not receive the offer")
            confidence = proba[0] * 100

        r2.metric("Model Confidence",      f"{confidence:.1f}%")
        r3.metric("Placement Probability", f"{proba[1]*100:.1f}%")

        st.markdown("---")
        st.subheader("📊 Computed Candidate Profile")

        band_map = {0:'Weak', 1:'Average', 2:'Good', 3:'Excellent'}
        exp_map  = {0:'Fresher', 1:'Junior', 2:'Mid-Level', 3:'Senior'}

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Academic Average",      f"{all_inputs['academic_score_avg']:.1f}%")
        e2.metric("Composite Test Score",  f"{all_inputs['composite_test_score']:.1f}")
        e3.metric("Salary Hike Expected",  f"₹{all_inputs['salary_hike_expectation']:.1f}L")
        e4.metric("Placement Score",       f"{all_inputs['placement_probability_score']:.3f} / 1.0")

        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Academic Band",      band_map.get(all_inputs['academic_performance_band'], 'N/A'))
        f2.metric("Experience Level",   exp_map.get(all_inputs['experience_category'], 'N/A'))
        f3.metric("Is Job Ready",       "✅ Yes" if all_inputs['is_job_ready'] == 1 else "❌ No")
        f4.metric("Skills Level",       {0:'Low', 1:'Medium', 2:'High'}.get(
                                          all_inputs['skills_match_level'], 'N/A'))


# ══════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════
elif page == "📈 Model Performance":

    st.title("📈 Model Performance Report")
    st.markdown("Evaluation results across all 3 trained models.")
    st.markdown("---")

    # Metrics
    st.subheader("🏆 Best Model: Gradient Boosting")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy",  "89.93%")
    m2.metric("Precision", "80.31%")
    m3.metric("Recall",    "88.40%")
    m4.metric("F1-Score",  "84.16%")
    m5.metric("AUC",       "0.9646")

    st.markdown("---")

    # Saved charts
    img1 = os.path.join(OUT_DIR, 'model_comparison.png')
    img2 = os.path.join(OUT_DIR, 'confusion_matrix.png')
    img3 = os.path.join(OUT_DIR, 'roc_auc_curve.png')
    img4 = os.path.join(OUT_DIR, 'feature_importance.png')

    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists(img1):
            st.image(img1, caption="Model Comparison", use_container_width=True)
    with c2:
        if os.path.exists(img2):
            st.image(img2, caption="Confusion Matrix — Best Model", use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if os.path.exists(img3):
            st.image(img3, caption="ROC-AUC Curve", use_container_width=True)
    with c4:
        if os.path.exists(img4):
            st.image(img4, caption="Feature Importance", use_container_width=True)

    st.markdown("---")
    st.subheader("📋 What These Metrics Mean")
    st.info("""
**Accuracy (89.93%)** — For every 100 candidates, the model predicted correctly for ~90 of them.

**Precision (80.31%)** — When the model predicts "Placed", it is correct 80% of the time.

**Recall (88.40%)** — Out of all actual Placed candidates, the model caught 88% of them.

**F1-Score (84.16%)** — The balanced score combining Precision and Recall. Best metric for imbalanced data.

**AUC (0.9646)** — The model ranks a truly Placed candidate above a Not Placed one 96.5% of the time. 
Anything above 0.90 is considered excellent for real-world HR prediction.
    """)