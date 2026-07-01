"""
SentinelRank — Recruiter Copilot Dashboard
Streamlit web UI for exploring and explaining candidate rankings.

Run:  streamlit run dashboard.py
"""

import json
import math
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SentinelRank · Recruiter Copilot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── import scoring engine ─────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from rank import (
    score_candidate, generate_reasoning, load_candidates,
    detect_honeypot, score_title, score_skills, score_experience,
    score_production_evidence, score_career_consistency,
    score_startup_fit, score_behavioral, score_location, score_education,
    WEIGHTS,
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Global */
body { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1rem; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3e 100%);
    border: 1px solid #3a3a5c;
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.5rem;
}
.metric-card .label { color: #a0a0c0; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }
.metric-card .value { color: #e0e0ff; font-size: 1.8rem; font-weight: 700; }
.metric-card .sub   { color: #7070a0; font-size: 0.75rem; margin-top: 2px; }

/* Score bar */
.score-bar-wrap { background: #2a2a3e; border-radius: 6px; height: 10px; width: 100%; }
.score-bar-fill { height: 10px; border-radius: 6px; }

/* Rank badge */
.rank-badge {
    display: inline-block;
    background: linear-gradient(135deg, #6c63ff, #3ecfcf);
    color: white;
    font-weight: 800;
    font-size: 1.1rem;
    border-radius: 50%;
    width: 2.4rem; height: 2.4rem;
    line-height: 2.4rem;
    text-align: center;
    margin-right: 0.5rem;
}

/* Tag pills */
.tag-green { background:#1a3a2a; color:#4caf82; padding:2px 8px; border-radius:12px; font-size:0.72rem; font-weight:600; margin:2px; display:inline-block; }
.tag-red   { background:#3a1a1a; color:#ef5350; padding:2px 8px; border-radius:12px; font-size:0.72rem; font-weight:600; margin:2px; display:inline-block; }
.tag-gray  { background:#2a2a3e; color:#9090b0; padding:2px 8px; border-radius:12px; font-size:0.72rem; font-weight:600; margin:2px; display:inline-block; }

/* Honeypot alert */
.honeypot-warn { background:#4a1a1a; border:1px solid #ef5350; color:#ff8a80; border-radius:8px; padding:0.6rem 1rem; font-size:0.82rem; }
.honeypot-ok   { background:#1a3a1a; border:1px solid #4caf50; color:#a5d6a7; border-radius:8px; padding:0.6rem 1rem; font-size:0.82rem; }

/* Section headers */
.section-header { color:#6c63ff; font-weight:700; font-size:0.85rem; letter-spacing:0.06em; text-transform:uppercase; margin:1rem 0 0.4rem; }
</style>
""", unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def bar(value: float, color: str = "#6c63ff") -> str:
    pct = int(value * 100)
    return f"""
    <div class="score-bar-wrap">
      <div class="score-bar-fill" style="width:{pct}%;background:{color};"></div>
    </div>
    <small style="color:#7070a0">{pct}%</small>
    """


def color_for(v: float) -> str:
    if v >= 0.7:
        return "#4caf82"
    if v >= 0.45:
        return "#ffc107"
    return "#ef5350"


def tag(text: str, kind: str = "gray") -> str:
    return f'<span class="tag-{kind}">{text}</span>'


@st.cache_data(show_spinner=False)
def load_and_rank(path: str):
    candidates = load_candidates(path)
    scored = []
    for c in candidates:
        score, comps = score_candidate(c)
        scored.append((score, c, comps))
    scored.sort(key=lambda x: (-x[0], x[1]["candidate_id"]))
    # Enforce monotonic
    for i in range(1, min(100, len(scored))):
        if scored[i][0] >= scored[i-1][0]:
            scored[i] = (scored[i-1][0] - 1e-9, scored[i][1], scored[i][2])
    return scored, candidates


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎯 SentinelRank")
    st.caption("Behavioral-Aware Candidate Intelligence")
    st.divider()

    uploaded = st.file_uploader(
        "Upload candidates (JSON / JSONL / JSONL.GZ)",
        type=["json", "jsonl", "gz"],
        help="Upload your candidates file here."
    )

    use_sample = st.checkbox("Use sample_candidates.json", value=True)

    st.divider()
    st.markdown("### Scoring Weights")
    w_tech    = st.slider("Technical Fit",       0.0, 0.5, WEIGHTS["technical_fit"],      0.01)
    w_prod    = st.slider("Production Evidence", 0.0, 0.5, WEIGHTS["production_evidence"], 0.01)
    w_behav   = st.slider("Behavioral",          0.0, 0.4, WEIGHTS["behavioral"],          0.01)
    w_career  = st.slider("Career Consistency",  0.0, 0.3, WEIGHTS["career_consistency"],  0.01)
    w_exp     = st.slider("Experience YoE",      0.0, 0.3, WEIGHTS["experience"],          0.01)
    w_startup = st.slider("Startup Fit",         0.0, 0.3, WEIGHTS["startup_fit"],         0.01)

    st.divider()
    st.markdown("### Filters")
    show_honeypots = st.checkbox("Show suspected honeypots", value=False)
    min_yoe = st.number_input("Min Years Experience", 0, 20, 0)
    max_yoe = st.number_input("Max Years Experience", 0, 30, 30)


# ── load data ─────────────────────────────────────────────────────────────────

data_path = None
if uploaded:
    tmp = Path("/tmp/uploaded_candidates")
    tmp.mkdir(exist_ok=True)
    fpath = tmp / uploaded.name
    with open(fpath, "wb") as f:
        f.write(uploaded.getbuffer())
    data_path = str(fpath)
elif use_sample and Path("sample_candidates.json").exists():
    data_path = "sample_candidates.json"

if not data_path:
    st.info("👈 Upload a candidates file or check 'Use sample_candidates.json' in the sidebar.")
    st.stop()

with st.spinner("🧠 Running SentinelRank scoring engine..."):
    ranked, all_candidates = load_and_rank(data_path)

top100 = ranked[:100]


# ── header ────────────────────────────────────────────────────────────────────

st.markdown("# 🎯 SentinelRank — Recruiter Copilot")
st.caption(f"Scored {len(all_candidates):,} candidates · Showing top 100")

# ── KPI row ───────────────────────────────────────────────────────────────────

c1, c2, c3, c4, c5 = st.columns(5)

honeypot_count = sum(1 for sc, c, comps in top100 if comps["honeypot_multiplier"] < 0.5)
ai_title_count = sum(1 for sc, c, comps in top100 if comps["title"] >= 0.8)
avg_score = sum(sc for sc, c, comps in top100) / len(top100) if top100 else 0
open_count = sum(1 for sc, c, comps in top100 if c.get("redrob_signals", {}).get("open_to_work_flag"))

c1.metric("Candidates Scored", f"{len(all_candidates):,}")
c2.metric("AI-Title in Top 100", ai_title_count)
c3.metric("Avg Top-100 Score", f"{avg_score:.3f}")
c4.metric("Open to Work (Top100)", open_count)
c5.metric("Honeypot Suspects", honeypot_count, delta=f"{'⚠️' if honeypot_count > 10 else '✅'}")

st.divider()

# ── tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs(["🏆 Top 100 Ranking", "🔍 Candidate Deep-Dive", "⚠️ Honeypot Radar", "📥 Export CSV"])


# ────────────────────────────────────────────────────────────────────────────
# TAB 1: Ranked table
# ────────────────────────────────────────────────────────────────────────────

with tab1:
    st.markdown("### Top 100 Candidates")

    # Build dataframe
    rows = []
    for rank, (score, c, comps) in enumerate(top100, 1):
        p = c["profile"]
        sig = c.get("redrob_signals", {})
        yoe = p.get("years_of_experience", 0)
        if yoe < min_yoe or yoe > max_yoe:
            continue
        if not show_honeypots and comps["honeypot_multiplier"] < 0.5:
            continue
        rows.append({
            "Rank": rank,
            "ID": c["candidate_id"],
            "Title": p.get("current_title", ""),
            "YoE": round(yoe, 1),
            "Location": p.get("location", ""),
            "Score": round(score, 4),
            "Tech": round(comps["technical_fit"], 2),
            "Prod": round(comps["production_evidence"], 2),
            "Behav": round(comps["behavioral"], 2),
            "Career": round(comps["career_consistency"], 2),
            "Startup": round(comps["startup_fit"], 2),
            "HP": "⚠️" if comps["honeypot_multiplier"] < 0.5 else "✅",
            "Open": "✅" if sig.get("open_to_work_flag") else "❌",
            "Reasoning": generate_reasoning(c, comps, rank),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        st.dataframe(
            df,
            use_container_width=True,
            height=600,
            column_config={
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1),
                "Tech":  st.column_config.ProgressColumn("Tech",  min_value=0, max_value=1),
                "Prod":  st.column_config.ProgressColumn("Prod",  min_value=0, max_value=1),
                "Behav": st.column_config.ProgressColumn("Behav", min_value=0, max_value=1),
            },
            hide_index=True,
        )
    else:
        st.warning("No candidates match current filters.")


# ────────────────────────────────────────────────────────────────────────────
# TAB 2: Deep-dive
# ────────────────────────────────────────────────────────────────────────────

with tab2:
    st.markdown("### Candidate Deep-Dive")

    candidate_options = {
        f"#{rank} {c['candidate_id']} — {c['profile'].get('current_title','?')} ({c['profile'].get('years_of_experience',0):.1f}yr)": (rank, sc, c, comps)
        for rank, (sc, c, comps) in enumerate(top100, 1)
    }
    selected_label = st.selectbox("Select candidate", list(candidate_options.keys()))
    rank_sel, sc_sel, c_sel, comps_sel = candidate_options[selected_label]

    p = c_sel["profile"]
    sig = c_sel.get("redrob_signals", {})
    skills = c_sel.get("skills", [])
    career = c_sel.get("career_history", [])
    edu = c_sel.get("education", [])

    col_l, col_r = st.columns([1.6, 1])

    with col_l:
        # Header
        hp_flag = comps_sel["honeypot_multiplier"]
        if hp_flag < 0.5:
            st.markdown(f'<div class="honeypot-warn">⚠️ Possible honeypot detected (consistency score {hp_flag:.2f})</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="honeypot-ok">✅ Profile appears authentic (consistency {hp_flag:.2f})</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="margin-top:1rem">
          <span class="rank-badge">#{rank_sel}</span>
          <strong style="font-size:1.3rem">{p.get('current_title','?')}</strong>
          &nbsp;<span style="color:#7070a0">{c_sel['candidate_id']}</span>
        </div>
        <p style="color:#a0a0c0;margin-top:4px">
          📍 {p.get('location','?')}, {p.get('country','?')} &nbsp;|&nbsp;
          🏢 {p.get('current_company','?')} ({p.get('current_company_size','?')}) &nbsp;|&nbsp;
          🕒 {p.get('years_of_experience',0):.1f} yrs experience
        </p>
        """, unsafe_allow_html=True)

        st.markdown(f"*{p.get('summary','No summary available.')}*")

        # Score breakdown
        st.markdown('<div class="section-header">Score Breakdown</div>', unsafe_allow_html=True)
        score_components = [
            ("Technical Fit",       comps_sel["technical_fit"]),
            ("Production Evidence", comps_sel["production_evidence"]),
            ("Behavioral",          comps_sel["behavioral"]),
            ("Career Consistency",  comps_sel["career_consistency"]),
            ("Experience Fit",      comps_sel["experience"]),
            ("Startup Fit",         comps_sel["startup_fit"]),
            ("Title Signal",        comps_sel["title"]),
            ("Location",            comps_sel["location"]),
            ("Education",           comps_sel["education"]),
        ]
        for label, val in score_components:
            c_col1, c_col2 = st.columns([1, 2])
            with c_col1:
                st.caption(label)
            with c_col2:
                st.markdown(bar(val, color_for(val)), unsafe_allow_html=True)

        # Career history
        st.markdown('<div class="section-header">Career History</div>', unsafe_allow_html=True)
        for job in sorted(career, key=lambda j: j.get("start_date", ""), reverse=True):
            current_badge = " 🟢" if job.get("is_current") else ""
            st.markdown(f"**{job.get('title','?')}** @ {job.get('company','?')}{current_badge}  "
                        f"({job.get('start_date','?')} → {job.get('end_date') or 'present'}, "
                        f"{job.get('duration_months',0)}mo)")
            st.caption(job.get("description", "")[:300])

        # Education
        if edu:
            st.markdown('<div class="section-header">Education</div>', unsafe_allow_html=True)
            for e in edu:
                st.markdown(f"**{e.get('degree','?')}** in {e.get('field_of_study','?')} — "
                            f"{e.get('institution','?')} ({e.get('end_year','?')}) "
                            f"[{e.get('tier','?')}]")

    with col_r:
        # Key signals
        st.markdown('<div class="section-header">Platform Signals</div>', unsafe_allow_html=True)

        notice = sig.get("notice_period_days", "?")
        notice_color = "green" if notice <= 30 else ("gray" if notice <= 60 else "red")
        resp = sig.get("recruiter_response_rate", 0)
        last_active = sig.get("last_active_date", "?")
        github = sig.get("github_activity_score", -1)
        verified = sum([sig.get("verified_email", False), sig.get("verified_phone", False), sig.get("linkedin_connected", False)])

        signals_html = f"""
        <table style="width:100%;font-size:0.82rem;color:#c0c0d0;">
        <tr><td>🟢 Open to Work</td><td>{'Yes' if sig.get('open_to_work_flag') else 'No'}</td></tr>
        <tr><td>📅 Last Active</td><td>{last_active}</td></tr>
        <tr><td>💬 Response Rate</td><td>{resp:.0%}</td></tr>
        <tr><td>⏱ Avg Response</td><td>{sig.get('avg_response_time_hours',0):.0f}h</td></tr>
        <tr><td>📋 Notice Period</td><td>{notice} days</td></tr>
        <tr><td>💰 Salary (INR LPA)</td><td>{sig.get('expected_salary_range_inr_lpa',{}).get('min','?')}–{sig.get('expected_salary_range_inr_lpa',{}).get('max','?')}</td></tr>
        <tr><td>🏠 Work Mode</td><td>{sig.get('preferred_work_mode','?')}</td></tr>
        <tr><td>✈️ Relocate</td><td>{'Yes' if sig.get('willing_to_relocate') else 'No'}</td></tr>
        <tr><td>🐙 GitHub Score</td><td>{f"{github:.0f}/100" if github >= 0 else "Not linked"}</td></tr>
        <tr><td>👀 Profile Views (30d)</td><td>{sig.get('profile_views_received_30d',0)}</td></tr>
        <tr><td>💾 Saved by Recruiters</td><td>{sig.get('saved_by_recruiters_30d',0)}</td></tr>
        <tr><td>🎯 Interview Rate</td><td>{sig.get('interview_completion_rate',0):.0%}</td></tr>
        <tr><td>✅ Verified</td><td>{verified}/3</td></tr>
        </table>
        """
        st.markdown(signals_html, unsafe_allow_html=True)

        # Skills
        st.markdown('<div class="section-header">Top Skills</div>', unsafe_allow_html=True)
        top_skills = sorted(skills, key=lambda s: (
            {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}.get(s.get("proficiency"), 0),
            s.get("endorsements", 0)
        ), reverse=True)[:10]
        skills_html = ""
        for s in top_skills:
            prof = s.get("proficiency", "?")
            col = "green" if prof in ("expert", "advanced") else "gray"
            skills_html += tag(f"{s['name']} ({prof[0].upper()}) {s.get('endorsements',0)}⭐", col)
        st.markdown(skills_html, unsafe_allow_html=True)

        # Assessment scores
        assessments = sig.get("skill_assessment_scores", {})
        if assessments:
            st.markdown('<div class="section-header">Assessment Scores</div>', unsafe_allow_html=True)
            for skill, score_val in sorted(assessments.items(), key=lambda x: -x[1]):
                col_a, col_b = st.columns([1.2, 1])
                with col_a:
                    st.caption(skill)
                with col_b:
                    st.markdown(bar(score_val / 100, color_for(score_val / 100)), unsafe_allow_html=True)

        # AI Recommendation
        st.markdown('<div class="section-header">🤖 AI Recommendation</div>', unsafe_allow_html=True)
        reasoning = generate_reasoning(c_sel, comps_sel, rank_sel)
        st.info(reasoning)

        final_score = comps_sel["final_score"]
        if final_score >= 0.65:
            verdict = "🟢 **Strong Hire** — Advance to interview"
        elif final_score >= 0.45:
            verdict = "🟡 **Potential** — Screen call recommended"
        elif final_score >= 0.25:
            verdict = "🔶 **Weak Match** — Consider only if pipeline thin"
        else:
            verdict = "🔴 **Not Recommended** — Poor fit or honeypot"
        st.markdown(verdict)


# ────────────────────────────────────────────────────────────────────────────
# TAB 3: Honeypot radar
# ────────────────────────────────────────────────────────────────────────────

with tab3:
    st.markdown("### ⚠️ Honeypot Radar")
    st.caption("Candidates in the top 100 with suspicious profile consistency scores. Submissions with >10% honeypots in top 100 are **disqualified**.")

    hp_rows = []
    for rank, (score, c, comps) in enumerate(top100, 1):
        hp = comps["honeypot_multiplier"]
        if hp < 0.85:
            p = c["profile"]
            hp_rows.append({
                "Rank": rank,
                "ID": c["candidate_id"],
                "Title": p.get("current_title", ""),
                "YoE": p.get("years_of_experience", 0),
                "HP Score": round(hp, 3),
                "Risk": "🔴 High" if hp < 0.3 else ("🟡 Medium" if hp < 0.6 else "🟠 Low"),
                "Final Score": round(score, 4),
            })

    if hp_rows:
        st.warning(f"⚠️ {len(hp_rows)} candidates with honeypot risk found in top 100 "
                   f"({'DISQUALIFICATION RISK' if len(hp_rows) > 10 else 'within safe limit'})")
        st.dataframe(pd.DataFrame(hp_rows), use_container_width=True, hide_index=True)
    else:
        st.success("✅ No honeypot suspects in top 100. Submission is clean.")

    st.markdown("#### How Honeypot Detection Works")
    st.markdown("""
    SentinelRank flags candidates with these impossible/inconsistent patterns:
    - **Experience mismatch**: Stated YoE >> Sum of career duration months
    - **Expert skills, zero months used**: Claiming expertise in skills never practised
    - **Expert skill cluster (10+)**: Unrealistically broad expert coverage
    - **Unverified + high completeness**: Full profile but nothing verified
    - **Title-description mismatch**: Non-tech title with ML buzzwords in description
    """)


# ────────────────────────────────────────────────────────────────────────────
# TAB 4: Export
# ────────────────────────────────────────────────────────────────────────────

with tab4:
    st.markdown("### 📥 Export Submission CSV")
    st.caption("Download the validator-ready CSV for submission.")

    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for rank, (score, c, comps) in enumerate(top100, 1):
        reasoning = generate_reasoning(c, comps, rank)
        writer.writerow([c["candidate_id"], rank, f"{score:.6f}", reasoning])

    csv_bytes = buf.getvalue().encode("utf-8")
    st.download_button(
        label="⬇️  Download submission.csv",
        data=csv_bytes,
        file_name="submission.csv",
        mime="text/csv",
    )

    st.markdown("#### Preview (first 10 rows)")
    preview_rows = []
    for rank, (score, c, comps) in enumerate(top100[:10], 1):
        preview_rows.append({
            "candidate_id": c["candidate_id"],
            "rank": rank,
            "score": round(score, 6),
            "reasoning": generate_reasoning(c, comps, rank),
        })
    st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Validate Locally")
    st.code("python validate_submission.py submission.csv", language="bash")
