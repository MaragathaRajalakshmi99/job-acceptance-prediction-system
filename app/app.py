"""
Job Acceptance Prediction System  -  Streamlit app
Run from the PROJECT ROOT folder:   streamlit run app/app.py

Needs these files (made by your notebooks):
    data/cleaned/cleaned_data_v2.csv    (Phase 5)
    outputs/best_model.pkl              (Phase 6)
    outputs/feature_names.pkl           (Phase 6)
"""
import os
import warnings
from datetime import datetime
from types import SimpleNamespace

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 1. WHERE THE FILES LIVE
# ------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "cleaned", "cleaned_data_v2.csv")
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "best_model.pkl")
FEAT_PATH  = os.path.join(BASE_DIR, "outputs", "feature_names.pkl")
OUT_DIR    = os.path.join(BASE_DIR, "outputs")

# ------------------------------------------------------------------
# 2. PHASE 6 RESULTS  (typed once, here. Update this block if you retrain.)
# ------------------------------------------------------------------
BEST_MODEL = "Gradient Boosting"
METRICS = {
    "Logistic Regression": {"Accuracy": 83.91, "Precision": 69.96, "Recall": 82.06, "F1": 75.53, "AUC": 0.9219},
    "Random Forest":       {"Accuracy": 86.85, "Precision": 74.56, "Recall": 85.82, "F1": 79.80, "AUC": 0.9428},
    "Gradient Boosting":   {"Accuracy": 89.73, "Precision": 80.26, "Recall": 87.61, "F1": 83.77, "AUC": 0.9630},
}
TRAIN_F1, TEST_F1 = 0.8928, 0.8377

# ------------------------------------------------------------------
# 3. FEATURE ENGINEERING RULES  (these must match Phase 5 exactly)
# ------------------------------------------------------------------
ENGINEERED = [
    "academic_score_avg", "academic_performance_band", "experience_category",
    "skills_match_level", "composite_test_score", "interview_performance_category",
    "salary_hike_expectation", "is_job_ready", "placement_probability_score",
]
BAND_ORDER = {
    "academic_performance_band":      ["Weak", "Average", "Good", "Excellent"],
    "experience_category":            ["Fresher", "Junior", "Mid-Level", "Senior"],
    "skills_match_level":             ["Low", "Medium", "High"],
    "interview_performance_category": ["Poor", "Average", "Good", "Excellent"],
}
# Colour-blind-safe blue / orange (checked with a palette validator); neutral greys for text
BLUE, ORANGE = "#257de0", "#f47230"
SERIES  = [BLUE, ORANGE, "#00b894", "#f2a600"]
PALETTE = {"Placed": BLUE, "Not Placed": ORANGE}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def rnd(x, digits):
    """Round exactly like pandas .round() did in Phase 5 (numpy rounding)."""
    return float(np.round(x, digits))


def engineer(raw, lim):
    """raw = the 25 original columns of ONE candidate (text labels as in the CSV).
    lim = (min, max) of technical_score, certifications_count and composite_test_score
    in the training data. Returns raw + the 9 engineered features (bands still as text)."""
    row = dict(raw)
    s = raw["skills_match_percentage"]

    row["academic_score_avg"] = rnd(
        (raw["ssc_percentage"] + raw["hsc_percentage"] + raw["degree_percentage"]) / 3, 2)
    a = row["academic_score_avg"]
    row["academic_performance_band"] = (
        "Weak" if a < 50 else "Average" if a < 65 else "Good" if a < 80 else "Excellent")

    y = raw["years_of_experience"]
    row["experience_category"] = (
        "Fresher" if y <= 1 else "Junior" if y <= 4 else "Mid-Level" if y <= 8 else "Senior")

    row["skills_match_level"] = "Low" if s < 40 else "Medium" if s < 70 else "High"

    row["composite_test_score"] = rnd(
        raw["technical_score"] * 0.50 + raw["aptitude_score"] * 0.25
        + raw["communication_score"] * 0.25, 2)
    c = row["composite_test_score"]
    row["interview_performance_category"] = (
        "Poor" if c < 40 else "Average" if c < 60 else "Good" if c < 80 else "Excellent")

    row["salary_hike_expectation"] = rnd(raw["expected_ctc_lpa"] - raw["previous_ctc_lpa"], 2)

    row["is_job_ready"] = int(
        raw["relevant_experience"] == "Relevant"
        and raw["job_role_match"] == "Matched"
        and raw["internship_experience"] == "Yes")

    def scaled(value, col):      # min-max to 0..1 using the TRAINING data's min and max
        lo, hi = lim[col]
        return (value - lo) / (hi - lo) if hi > lo else 0.0

    row["placement_probability_score"] = rnd(
        scaled(raw["technical_score"], "technical_score") * 0.35
        + scaled(raw["certifications_count"], "certifications_count") * 0.25
        + (s / 100) * 0.20
        + scaled(c, "composite_test_score") * 0.15
        + (1 if raw["internship_experience"] == "Yes" else 0) * 0.05, 4)
    return row


# ------------------------------------------------------------------
# 4. TEXT -> NUMBERS  (same LabelEncoders as in Phase 6)
# ------------------------------------------------------------------
def nearest_known(label, order, known):
    """A band that never occurs in the training data -> the closest band that does."""
    i = order.index(label)
    return min(known, key=lambda k: (abs(order.index(k) - i), order.index(k)))


def encode_rows(rows, encoders, feat_names):
    """Candidate dicts (after engineer) -> the number table the model expects.
    Returns (DataFrame in the model's column order, notes to show the user)."""
    codes = {col: {lab: i for i, lab in enumerate(le.classes_)} for col, le in encoders.items()}
    notes, table = [], []
    for row in rows:
        enc = {}
        for col in feat_names:
            val = row[col]
            if col in codes:
                if val not in codes[col]:
                    if col not in BAND_ORDER:
                        raise ValueError(
                            f"'{val}' was never seen for '{col}'. Valid values: {list(codes[col])}")
                    used = nearest_known(val, BAND_ORDER[col], list(codes[col]))
                    notes.append(f"{col}: '{val}' never occurs in the training data, so the nearest "
                                 f"level seen in training ('{used}') was used for this column.")
                    val = used
                enc[col] = codes[col][val]
            else:
                enc[col] = val
        table.append(enc)
    return pd.DataFrame(table, columns=feat_names), sorted(set(notes))


def encode_frame(df, encoders, feat_names):
    """Same idea for a whole DataFrame whose engineered columns are already filled in."""
    X = df[feat_names].copy()
    for col, le in encoders.items():
        X[col] = le.transform(X[col])
    return X


# ------------------------------------------------------------------
# 5. LOAD EVERYTHING + SELF-CHECK
# ------------------------------------------------------------------
def test_split_index(df):
    """Row numbers of the 20% test set, made exactly the way Phase 6 made it."""
    y = (df["status"] == "Placed").astype(int).to_numpy()
    _, test_idx = train_test_split(np.arange(len(df)), test_size=0.20, random_state=42, stratify=y)
    return test_idx, y


def live_metrics(y_true, p, cut=0.5):
    pred = (p > cut).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred) * 100,
            "Precision": precision_score(y_true, pred) * 100,
            "Recall": recall_score(y_true, pred) * 100,
            "F1": f1_score(y_true, pred) * 100,
            "AUC": roc_auc_score(y_true, p)}


def run_selfcheck(df, model, encoders, feat_names, raw_cols, lim, pos, p_all, n=500):
    """Two independent tests that the app speaks the same language as the notebooks.
    A. Rebuild the engineered columns of n random candidates from their RAW columns with this
       app's own code, and compare them with the columns Phase 5 saved.
    B. Re-score the Phase 6 test set from the CSV and compare with the numbers typed in METRICS."""
    sample = df.sample(n=min(n, len(df)), random_state=0)
    rows = [engineer(rec, lim) for rec in sample[raw_cols].to_dict("records")]
    wrong = {}                                       # engineered column -> how many rows differ
    for col in ENGINEERED:
        mine = pd.Series([r[col] for r in rows], index=sample.index)
        if pd.api.types.is_numeric_dtype(df[col]):
            bad = int((np.abs(mine.astype(float) - sample[col].astype(float)) > 1e-9).sum())
        else:
            bad = int((mine != sample[col]).sum())
        if bad:
            wrong[col] = bad

    X_app, _ = encode_rows(rows, encoders, feat_names)
    p_app = model.predict_proba(X_app)[:, pos]
    max_diff = float(np.abs(p_app - p_all[df.index.get_indexer(sample.index)]).max())
    names_ok = (not hasattr(model, "feature_names_in_")) or list(model.feature_names_in_) == feat_names
    parity_ok = bool(names_ok and not wrong and max_diff < 1e-6)

    test_idx, y = test_split_index(df)
    live = live_metrics(y[test_idx], p_all[test_idx])
    typed = METRICS[BEST_MODEL]
    repro_ok = bool(all(abs(live[k] - typed[k]) <= (0.011 if k != "AUC" else 0.00011) for k in live))

    return {"ok": parity_ok and repro_ok, "parity_ok": parity_ok, "repro_ok": repro_ok,
            "names_ok": names_ok, "n": len(sample), "wrong": wrong, "max_diff": max_diff,
            "live": live, "typed": dict(typed), "n_test": int(len(test_idx))}


def build_assets():
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    feat_names = list(joblib.load(FEAT_PATH))
    absent = [c for c in feat_names + ["status"] if c not in df.columns]
    if absent:
        raise ValueError(f"cleaned_data_v2.csv is missing these columns: {absent}")

    raw_cols = [c for c in feat_names if c not in ENGINEERED]
    text_cols = [c for c in feat_names if not pd.api.types.is_numeric_dtype(df[c])]
    encoders = {c: LabelEncoder().fit(df[c].fillna(df[c].mode()[0])) for c in text_cols}
    lim = {c: (float(df[c].min()), float(df[c].max()))
           for c in ("technical_score", "certifications_count", "composite_test_score")}
    ranges = {c: (float(df[c].min()), float(df[c].max())) for c in raw_cols if c not in encoders}

    pos = list(model.classes_).index(1)           # which column of predict_proba is P(Placed)
    p_all = model.predict_proba(encode_frame(df, encoders, feat_names))[:, pos]
    check = run_selfcheck(df, model, encoders, feat_names, raw_cols, lim, pos, p_all)
    check["model_time"] = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH)).strftime("%d %b %Y, %H:%M")
    test_idx, y = test_split_index(df)
    return SimpleNamespace(df=df, model=model, feat_names=feat_names, raw_cols=raw_cols,
                           encoders=encoders, lim=lim, ranges=ranges, pos=pos,
                           p_all=p_all, check=check, test_idx=test_idx, y=y)


@st.cache_resource(show_spinner="Loading data and model ...")
def load_assets(model_stamp, data_stamp, feat_stamp, code_stamp):
    """The arguments are file-save times: when you retrain and save new files, or edit this
    app.py (for example the METRICS block), the cache refreshes by itself."""
    return build_assets()


# ------------------------------------------------------------------
# 6. CHART HELPERS
# ------------------------------------------------------------------
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def clean(ax, grid="y"):
    """Quiet chart: no top/right frame, faint grid, grey ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def title(ax, text):
    ax.set_title(text, fontweight="bold", fontsize=11, loc="left", color=INK)


def rate_by(df, col, order=None):
    """Placement rate (%) for each value of a column."""
    rate = df.groupby(col)["status"].apply(lambda s: (s == "Placed").mean() * 100)
    if order:
        ordered = rate.reindex(order).dropna()
        if len(ordered):                 # if the labels differ from `order`, fall back to A-Z
            return ordered
    return rate


def rate_bars(rate, heading):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar([str(k) for k in rate.index], rate.values, color=BLUE, width=0.55)
    ax.set_ylabel("Placement rate (%)")
    ax.set_ylim(0, max(rate.max() * 1.18, 1))
    for i, v in enumerate(rate.values):
        ax.text(i, v + rate.max() * 0.02, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    title(ax, heading)
    clean(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# 7. PAGE 1 - DASHBOARD
# ------------------------------------------------------------------
def page_dashboard(A):
    df = A.df
    thr = st.sidebar.slider("High-risk cut-off (Placed score below)", 0.05, 0.95, 0.30, 0.05)

    st.title("📊 HR Analytics - Job Acceptance Dashboard")
    st.markdown(f"Insights from **{len(df):,} candidate records**")
    st.markdown("---")

    total = len(df)
    rate = int((df["status"] == "Placed").sum()) / total * 100
    k = st.columns(4)
    k[0].metric("👥 Total Candidates", f"{total:,}")
    k[1].metric("✅ Placement Rate", f"{rate:.1f}%", help="Share of candidates with status Placed.")
    k[2].metric("🤝 Job Acceptance Rate", f"{rate:.1f}%",
                help="Same measure as the placement rate: in this dataset status 'Placed' means "
                     "the candidate accepted the offer.")
    k[3].metric("❌ Offer Dropout Rate", f"{100 - rate:.1f}%",
                help="Share with status 'Not Placed' (offer not accepted). "
                     "Equals 100% minus the acceptance rate.")
    k = st.columns(4)
    k[0].metric("🎤 Avg Interview Score", f"{df['composite_test_score'].mean():.1f}",
                help="Average composite test score: technical 50%, aptitude 25%, communication 25%.")
    k[1].metric("🔧 Avg Skills Match", f"{df['skills_match_percentage'].mean():.1f}%")
    k[2].metric("⚠️ High-Risk Candidates", f"{(A.p_all < thr).mean() * 100:.1f}%",
                help=f"Share of candidates whose model 'Placed score' is below {thr:.2f} "
                     "(change the cut-off in the sidebar). The model was trained on SMOTE-balanced "
                     "data, so read scores as a ranking, not exact probabilities.")
    k[3].metric("🧰 Job-Ready Candidates", f"{df['is_job_ready'].mean() * 100:.1f}%",
                help="Relevant experience + matching job role + internship done.")

    st.markdown("---")
    st.subheader("Placement breakdown")
    c1, c2, c3 = st.columns(3)
    with c1:
        counts = df["status"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(counts.values,
               labels=[f"{name}\n{n:,} ({n / total:.1%})" for name, n in counts.items()],
               colors=[PALETTE.get(name, "#999999") for name in counts.index],
               startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2),
               textprops=dict(color=INK, fontsize=9))
        title(ax, "Overall placement split")
        fig.tight_layout()
        show(fig)
    with c2:
        show(rate_bars(rate_by(df, "company_tier", ["Tier 1", "Tier 2", "Tier 3"]),
                       "Placement rate by company tier"))
    with c3:
        show(rate_bars(rate_by(df, "competition_level", ["Low", "Medium", "High"]),
                       "Placement rate by competition"))

    st.markdown("---")
    st.subheader("What separates placed from not-placed candidates")
    c4, c5, c6 = st.columns(3)
    with c4:
        fig, ax = plt.subplots(figsize=(5, 4))
        for status in ("Not Placed", "Placed"):
            x = df.loc[df["status"] == status, "technical_score"]
            w = np.full(len(x), 100 / len(x))                 # each group adds up to 100%
            ax.hist(x, bins=30, weights=w, histtype="stepfilled", alpha=0.22, color=PALETTE[status])
            ax.hist(x, bins=30, weights=w, histtype="step", linewidth=1.8,
                    color=PALETTE[status], label=status)
        ax.set_xlabel("Technical score")
        ax.set_ylabel("Share of group (%)")
        ax.legend(frameon=False, fontsize=9)
        title(ax, "Technical score distribution")
        clean(ax)
        fig.tight_layout()
        show(fig)
    with c5:
        fig, ax = plt.subplots(figsize=(5, 4))
        groups = ("Placed", "Not Placed")
        box = ax.boxplot([df.loc[df["status"] == g, "skills_match_percentage"] for g in groups],
                         patch_artist=True, widths=0.5,
                         medianprops=dict(color=INK, linewidth=2),
                         whiskerprops=dict(color="#999999"), capprops=dict(color="#999999"),
                         flierprops=dict(marker="o", markersize=3, markeredgecolor="#999999"))
        ax.set_xticklabels(groups)
        for patch, g in zip(box["boxes"], groups):
            patch.set_facecolor(PALETTE[g])
            patch.set_alpha(0.75)
            patch.set_edgecolor("white")
        ax.set_ylabel("Skills match (%)")
        title(ax, "Skills match % by outcome")
        clean(ax)
        fig.tight_layout()
        show(fig)
    with c6:
        ready = rate_by(df, "is_job_ready", [0, 1]).rename({0: "Not job-ready", 1: "Job-ready"})
        show(rate_bars(ready, "Placement rate: job-ready vs not"))

    st.markdown("---")
    st.subheader("Dataset preview")
    n = st.slider("Rows to display:", 5, 50, 10)
    st.dataframe(df.head(n))


# ------------------------------------------------------------------
# 8. PAGE 2 - PREDICT ONE CANDIDATE
# ------------------------------------------------------------------
def page_predict(A):
    df = A.df
    labels = {}                                   # column -> label shown on the form

    def num(box, label, col, lo, hi, step, integer=False):
        labels[col] = label
        lo = min(lo, float(np.floor(df[col].min())))             # the limits always cover the data's
        hi = max(hi, float(np.ceil(df[col].max())))              # own range, so any real row can be typed
        med = min(max(float(df[col].median()), lo), hi)          # default = typical candidate
        if integer:
            return box.number_input(label, min_value=int(lo), max_value=int(hi),
                                    value=int(round(med)), step=int(step))
        return box.number_input(label, min_value=float(lo), max_value=float(hi),
                                value=round(med, 1), step=float(step))

    def pick(box, label, col, order=()):
        present = df[col].dropna().unique().tolist()          # options come from the data itself
        opts = [o for o in order if o in present] + sorted(o for o in present if o not in order)
        return box.selectbox(label, opts, index=opts.index(df[col].mode()[0]))

    st.title("🎯 Predict Job Offer Acceptance")
    st.markdown("Enter a candidate's details. The form starts with the typical candidate in the data.")

    with st.form("candidate_form"):
        st.subheader("👤 Personal")
        a = st.columns(3)
        age = num(a[0], "Age (years)", "age_years", 18, 70, 1, True)
        gender = pick(a[1], "Gender", "gender")
        gap = num(a[2], "Employment gap (months)", "employment_gap_months", 0, 120, 1, True)

        st.subheader("🎓 Academics")
        b = st.columns(4)
        ssc = num(b[0], "SSC % (10th)", "ssc_percentage", 0, 100, 0.1)
        hsc = num(b[1], "HSC % (12th)", "hsc_percentage", 0, 100, 0.1)
        deg = num(b[2], "Degree %", "degree_percentage", 0, 100, 0.1)
        spec = pick(b[3], "Specialization", "degree_specialization")

        st.subheader("🧠 Assessments")
        c = st.columns(4)
        tech = num(c[0], "Technical score", "technical_score", 0, 100, 0.1)
        apt = num(c[1], "Aptitude score", "aptitude_score", 0, 100, 0.1)
        comm = num(c[2], "Communication score", "communication_score", 0, 100, 0.1)
        skills = num(c[3], "Skills match %", "skills_match_percentage", 0, 100, 0.1)

        st.subheader("💼 Experience")
        d = st.columns(3)
        yoe = num(d[0], "Years of experience", "years_of_experience", 0, 40, 0.5)
        certs = num(d[1], "Certifications", "certifications_count", 0, 30, 1, True)
        notice = num(d[2], "Notice period (days)", "notice_period_days", 0, 180, 1, True)
        e = st.columns(3)
        intern = pick(e[0], "Internship done?", "internship_experience")
        relevant = pick(e[1], "Experience relevance", "relevant_experience")
        career = pick(e[2], "Career switch", "career_switch_willingness")

        st.subheader("🏢 Job and company")
        f = st.columns(4)
        tier = pick(f[0], "Company tier", "company_tier")
        role = pick(f[1], "Job role match", "job_role_match")
        comp = pick(f[2], "Competition level", "competition_level", ("Low", "Medium", "High"))
        bond = pick(f[3], "Bond", "bond_requirement")

        st.subheader("💰 Salary and other")
        g = st.columns(4)
        prev = num(g[0], "Previous CTC (LPA)", "previous_ctc_lpa", 0, 100, 0.5)
        exp = num(g[1], "Expected CTC (LPA)", "expected_ctc_lpa", 0, 100, 0.5)
        layoff = pick(g[2], "Layoff history", "layoff_history")
        reloc = pick(g[3], "Relocation", "relocation_willingness")
        go = st.form_submit_button("🔮 Predict now")

    if not go:
        return

    raw = {"age_years": age, "gender": gender, "ssc_percentage": ssc, "hsc_percentage": hsc,
           "degree_percentage": deg, "degree_specialization": spec, "technical_score": tech,
           "aptitude_score": apt, "communication_score": comm, "skills_match_percentage": skills,
           "certifications_count": certs, "internship_experience": intern,
           "years_of_experience": yoe, "career_switch_willingness": career,
           "relevant_experience": relevant, "previous_ctc_lpa": prev, "expected_ctc_lpa": exp,
           "company_tier": tier, "job_role_match": role, "competition_level": comp,
           "bond_requirement": bond, "notice_period_days": notice, "layoff_history": layoff,
           "employment_gap_months": gap, "relocation_willingness": reloc}
    if set(raw) != set(A.raw_cols):
        st.error(f"Form fields do not match the model's inputs. Difference: {set(raw) ^ set(A.raw_cols)}")
        return

    row = engineer(raw, A.lim)
    X, notes = encode_rows([row], A.encoders, A.feat_names)
    p = float(A.model.predict_proba(X)[0, A.pos])             # score for "Placed"

    warn = [f"**{labels[col]}** = {raw[col]:g} is outside the range seen in training ({lo:g} to {hi:g})"
            for col, (lo, hi) in A.ranges.items() if not lo <= raw[col] <= hi] + notes
    if warn:
        st.warning("The model has not seen values like these, so treat this prediction with extra caution:\n\n"
                   + "\n".join(f"- {w}" for w in warn))

    st.markdown("---")
    st.subheader("🔮 Prediction result")
    if p >= 0.5:
        st.success("✅ **PLACED**: this candidate is likely to accept the offer")
    else:
        st.error("❌ **NOT PLACED**: this candidate is unlikely to accept the offer")
    r1, r2, r3 = st.columns(3)
    r1.metric("Placed score", f"{p * 100:.1f}%",
              help="The model's score for 'Placed'. Training used SMOTE, so read it as a ranking, not an exact probability.")
    r2.metric("Certainty of the call", f"{max(p, 1 - p) * 100:.1f}%",
              help="How far the score is from the 50% line: 100% = very sure, 50% = on the fence. "
                   "Not a calibrated probability.")
    r3.metric("Job-ready?", "Yes" if row["is_job_ready"] else "No",
              help="Relevant experience + matching job role + internship done.")
    st.progress(min(max(p, 0.0), 1.0))
    st.caption("The bar shows the Placed score. The call flips to PLACED at 50%.")

    st.subheader("📊 Features engineered for this candidate")
    shown = pd.DataFrame({"Feature": ENGINEERED, "Value": [str(row[k]) for k in ENGINEERED]})
    st.table(shown.set_index("Feature"))


# ------------------------------------------------------------------
# 9. PAGE 3 - MODEL PERFORMANCE  (charts are drawn live from the saved model)
# ------------------------------------------------------------------
def fig_comparison():
    names, keys = list(METRICS), ["Accuracy", "Precision", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    x, w = np.arange(len(names)), 0.2
    for j, k in enumerate(keys):
        ax.bar(x + (j - 1.5) * w, [METRICS[n][k] for n in names], w * 0.9, color=SERIES[j], label=k)
    best = names.index(BEST_MODEL)
    for j, k in enumerate(keys):                       # label only the best model's bars
        v = METRICS[BEST_MODEL][k]
        ax.text(best + (j - 1.5) * w, v + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names])
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylim(0, 120)
    ax.set_ylabel("Score (%)")
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper center")
    title(ax, "Three models, four scores (test set)")
    clean(ax)
    fig.tight_layout()
    return fig


def fig_confusion(A):
    te = A.test_idx
    cm = confusion_matrix(A.y[te], (A.p_all[te] > 0.5).astype(int))   # rows = actual, cols = predicted
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.imshow(cm, cmap="Blues")
    names = ["Not Placed", "Placed"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(names)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    title(ax, "Confusion matrix (test set)")
    fig.tight_layout()
    return fig


def fig_roc(A):
    te = A.test_idx
    fpr, tpr, _ = roc_curve(A.y[te], A.p_all[te])
    auc = roc_auc_score(A.y[te], A.p_all[te])
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot([0, 1], [0, 1], color="#aaaaaa", linestyle="--", linewidth=1)
    ax.plot(fpr, tpr, color=BLUE, linewidth=2)
    ax.text(0.97, 0.05, f"AUC = {auc:.3f}", ha="right", fontsize=11, fontweight="bold",
            color=INK, transform=ax.transAxes)
    ax.text(0.56, 0.45, "random guessing", rotation=45, fontsize=8, color=MUTED,
            ha="center", va="center", rotation_mode="anchor")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)                                  # square plot, so the diagonal is 45 degrees
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    title(ax, "ROC curve (test set)")
    clean(ax, grid="both")
    fig.tight_layout()
    return fig


def fig_importance(A, top=10):
    imp = pd.Series(A.model.feature_importances_, index=A.feat_names).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + imp.max() * 0.015, i, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, imp.max() * 1.15)
    ax.set_xlabel("Importance")
    title(ax, f"Top {top} features ({BEST_MODEL})")
    clean(ax, grid="x")
    fig.tight_layout()
    return fig


def page_performance(A):
    chk, best, df = A.check, METRICS[BEST_MODEL], A.df
    keys = ["Accuracy", "Precision", "Recall", "F1", "AUC"]

    st.title("📈 Model Performance")
    st.markdown("All scores are measured on **test candidates the model never saw**: "
                f"a random 20% ({chk['n_test']:,} candidates) held back before training.")

    st.subheader("Which model is best?")
    table = pd.DataFrame(METRICS).T[keys]
    for c in keys[:4]:
        table[c] = table[c].map(lambda v: f"{v:.2f}%")
    table["AUC"] = table["AUC"].map(lambda v: f"{v:.4f}")
    table.index = [f"⭐ {m}" if m == BEST_MODEL else m for m in table.index]
    st.table(table)
    n_best = sum(best[k] >= max(m[k] for m in METRICS.values()) for k in keys)
    st.success(f"**{BEST_MODEL}** is the saved final model: highest score on {n_best} of 5 measures.")

    c = st.columns(5)
    for col, k in zip(c, keys):
        col.metric(k, f"{best[k]:.3f}" if k == "AUC" else f"{best[k]:.1f}%")

    st.subheader("Is the model memorising? Train vs test F1")
    gap = (TRAIN_F1 - TEST_F1) * 100
    verdict = "small" if gap < 3 else "mild" if gap < 8 else "large, a sign of overfitting"
    c = st.columns(3)
    c[0].metric("Train F1", f"{TRAIN_F1:.4f}")
    c[1].metric("Test F1", f"{TEST_F1:.4f}")
    c[2].metric("Gap", f"{gap:.1f} points")
    st.caption(f"The gap is {verdict}. The model does a little better on candidates it trained on than "
               "on new ones, which is normal for boosted trees. The test score is the honest one to "
               "quote. Cross-validation and tuning (not done here) are the next step to shrink the gap.")

    st.subheader("Charts (drawn live from the saved model)")
    a, b = st.columns(2)
    with a:
        show(fig_comparison())
    with b:
        show(fig_confusion(A))
    a, b = st.columns(2)
    with a:
        show(fig_roc(A))
    with b:
        if hasattr(A.model, "feature_importances_"):
            show(fig_importance(A))
            st.caption("Features that carry overlapping information (technical_score, composite_test_score "
                       "and placement_probability_score all contain the technical score) share credit, so "
                       "read this ranking as a guide, not an exact measure.")
        else:
            st.info("This model type does not report feature importances.")

    st.subheader("How to read these scores")
    te = A.test_idx
    tn, fp, fn, tp = confusion_matrix(A.y[te], (A.p_all[te] > 0.5).astype(int)).ravel()
    base = (df["status"] == "Not Placed").mean() * 100
    st.markdown(
        "*Placed* is the positive class.\n\n"
        f"- **Accuracy {best['Accuracy']:.1f}%**: about {best['Accuracy']:.0f} of every 100 candidates are "
        f"predicted correctly. But always answering *Not Placed* would already be right {base:.0f}% of the "
        "time, so accuracy alone is not enough.\n"
        f"- **Precision {best['Precision']:.1f}%**: when the model says *Placed*, it is right about "
        f"{best['Precision']:.0f} times in 100. Low precision means many false alarms.\n"
        f"- **Recall {best['Recall']:.1f}%**: of 100 candidates who really accept, the model catches about "
        f"{best['Recall']:.0f}. Low recall means missed accepters.\n"
        f"- **F1 {best['F1']:.1f}%**: one number that balances precision and recall.\n"
        f"- **AUC {best['AUC']:.3f}**: pick one accepter and one non-accepter at random, and the model scores "
        f"the accepter higher about {best['AUC'] * 100:.0f}% of the time (0.5 = coin flip, 1.0 = perfect).\n\n"
        f"On the {len(te):,} test candidates: **{tp:,}** accepters found, **{fn:,}** missed, "
        f"**{fp:,}** false alarms, **{tn:,}** correctly flagged as not placed.")

    with st.expander("🔍 Self-check: does this app use the same numbers as the notebooks?"):
        mark = lambda flag: "✅" if flag else "❌"
        st.markdown(f"Model file saved: **{chk['model_time']}**")
        st.markdown(f"{mark(chk['names_ok'])} **Columns**: the model expects the same {len(A.feat_names)} "
                    "columns, in the same order, as `feature_names.pkl`.")
        if chk["wrong"]:
            st.markdown(f"❌ **Engineered features**: these differ from Phase 5 in {chk['n']} rebuilt "
                        "candidates: " + ", ".join(f"`{c}` ({n} rows)" for c, n in chk["wrong"].items()))
        else:
            st.markdown(f"✅ **Engineered features**: {chk['n']} random candidates were rebuilt from their raw "
                        "columns with this app's code; all 9 engineered features are identical to the ones "
                        f"Phase 5 saved (largest score difference {chk['max_diff']:.1e}).")
        rows = []
        for k in keys:
            t, v = chk["typed"][k], chk["live"][k]
            f = "{:.4f}" if k == "AUC" else "{:.2f}"
            rows.append({"Score": k, "Typed in app.py": f.format(t),
                         "Recomputed from model file": f.format(v), "Difference": f.format(abs(t - v))})
        st.markdown(f"{mark(chk['repro_ok'])} **Test-set scores**: the 20% test set is rebuilt exactly as in "
                    "Phase 6 and scored with the saved model.")
        st.table(pd.DataFrame(rows).set_index("Score"))
        st.caption("If a row shows ❌ after retraining, update the METRICS block at the top of app.py. "
                   "If the model and the CSV came from different runs, re-run Phase 5 and Phase 6 from "
                   "top to bottom, then restart the app.")

    with st.expander("⚠️ Known limitations (read before trusting a prediction)"):
        corr = df["certifications_count"].corr((df["status"] == "Placed").astype(int))
        absent = {c: [b for b in order if b not in A.encoders[c].classes_]
                  for c, order in BAND_ORDER.items() if c in A.encoders}
        lines = [
            "- **One train/test split, no cross-validation or tuning.** Scores could move by a point or "
            "two with another split.",
            "- **'Placed score' is a ranking, not a probability.** Training data was balanced with SMOTE, "
            "which pushes scores up. Use it to compare candidates, not as a literal chance.",
            "- **The data is a course dataset that looks simulated** (features are almost independent of "
            "each other), so results on real hiring data may differ.",
            "- **`placement_probability_score` uses hand-picked weights.** certifications_count gets 25% "
            f"of it, yet its correlation with placement is only {corr:.2f} here. The model can down-weight "
            "it, but it is a design weakness.",
            "- **Gender and age are model inputs.** Fine for a learning project; a real hiring tool would "
            "need a fairness review first.",
        ]
        gaps = {c: b for c, b in absent.items() if b}
        if gaps:
            lines.append("- **Some levels never occur in the data:** "
                         + "; ".join(f"`{c}`: {', '.join(b)}" for c, b in gaps.items())
                         + ". A candidate in such a range is mapped to the nearest level the model knows "
                           "(the Predict page tells you when this happens).")
        st.markdown("\n".join(lines))


# ------------------------------------------------------------------
# 10. MAIN
# ------------------------------------------------------------------
PAGES = {"📊 Dashboard": page_dashboard,
         "🎯 Predict a candidate": page_predict,
         "📈 Model performance": page_performance}


def main():
    st.set_page_config(page_title="Job Acceptance Prediction", page_icon="🎯", layout="wide")

    missing = [p for p in (DATA_PATH, MODEL_PATH, FEAT_PATH) if not os.path.exists(p)]
    if missing:
        st.title("🎯 Job Acceptance Prediction System")
        st.error("The app cannot start because these files are missing:")
        st.code("\n".join(os.path.relpath(p, BASE_DIR) for p in missing))
        st.info("`cleaned_data_v2.csv` is made by the Phase 5 notebook, and `best_model.pkl` and "
                "`feature_names.pkl` by the Phase 6 notebook. Run those notebooks top to bottom first "
                "(they need the raw dataset in `data/raw/`, which is not stored in GitHub).")
        return
    try:
        A = load_assets(os.path.getmtime(MODEL_PATH), os.path.getmtime(DATA_PATH),
                        os.path.getmtime(FEAT_PATH), os.path.getmtime(__file__))
    except Exception as exc:
        st.title("🎯 Job Acceptance Prediction System")
        st.error(f"Could not load the data and model: {exc}")
        st.info("If the message mentions scikit-learn or a missing module, the model was saved with a "
                "different library version. Re-run the Phase 6 notebook in the same environment you use "
                "for Streamlit, then restart the app.")
        return

    st.sidebar.title("🎯 Job Acceptance Prediction")
    page = st.sidebar.radio("Go to", list(PAGES))
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Model: {BEST_MODEL}  \nModel file saved: {A.check['model_time']}")
    if A.check["ok"]:
        st.sidebar.success("Self-check passed")
    else:
        st.sidebar.error("Self-check failed: see Model performance")

    if not A.check["parity_ok"]:
        st.error("⚠️ Self-check failed: this app does not rebuild the model's inputs exactly the way the "
                 "notebooks did. Do not trust predictions until it passes. Details: "
                 "Model performance → Self-check.")
    elif not A.check["repro_ok"]:
        st.warning("The scores typed in app.py (METRICS) do not match what the saved model scores on the "
                   "test set. Either you retrained (then update the METRICS block at the top of app.py) "
                   "or the model and the CSV come from different runs (then re-run Phase 5 and 6). "
                   "Details: Model performance → Self-check.")

    PAGES[page](A)


if __name__ == "__main__":
    main()