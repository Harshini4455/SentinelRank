#!/usr/bin/env python3
"""
SentinelRank — Behavioral-Aware Multi-Agent Candidate Intelligence Engine
Redrob Hackathon: Intelligent Candidate Discovery & Ranking Challenge

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
    python rank.py --candidates ./sample_candidates.json --out ./submission.csv --sample
"""

import argparse
import csv
import gzip
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# JD-derived constants  (Senior AI Engineer — Redrob AI, Pune/Noida)
# ─────────────────────────────────────────────────────────────────────────────

REFERENCE_DATE = date(2026, 6, 27)   # competition date

# Titles that signal a genuine AI/ML engineer background
STRONG_AI_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "senior ai engineer", "senior ml engineer",
    "nlp engineer", "nlp scientist",
    "applied scientist", "applied ml",
    "research engineer", "research scientist",
    "data scientist",  # acceptable if ML-heavy
    "search engineer", "ranking engineer",
    "retrieval engineer", "recommendation engineer",
    "deep learning engineer",
}

# Titles that are neutral (may be OK with strong descriptions)
OK_TITLES = {
    "software engineer", "backend engineer", "full stack engineer",
    "platform engineer", "infrastructure engineer",
    "senior software engineer", "staff engineer", "principal engineer",
    "tech lead", "engineering manager",   # penalised separately
}

# Titles that are red-flags for this JD
BAD_TITLES = {
    "marketing manager", "hr manager", "hr", "accountant",
    "content writer", "graphic designer", "civil engineer",
    "mechanical engineer", "operations manager", "sales executive",
    "customer support", "project manager", "business analyst",
    "recruiter", "finance",
}

# Skills the JD explicitly requires
MUST_HAVE_SKILLS = {
    # embeddings / retrieval
    "embeddings", "sentence transformers", "sentence-transformers",
    "openai embeddings", "bge", "e5", "text embeddings",
    "embedding", "dense retrieval", "semantic search",
    # vector DBs / hybrid search
    "pinecone", "weaviate", "qdrant", "milvus", "faiss",
    "opensearch", "elasticsearch", "vector database", "vector db",
    "hybrid search", "bm25",
    # ranking / evaluation
    "learning to rank", "ltr", "ndcg", "mrr", "map",
    "ranking", "retrieval", "information retrieval",
    # core
    "python",
}

# Skills the JD says are "nice to have"
NICE_SKILLS = {
    "lora", "qlora", "peft", "fine-tuning", "fine tuning", "finetuning",
    "xgboost", "lightgbm", "learning-to-rank",
    "distributed systems", "inference optimization",
    "open source", "rag", "retrieval augmented generation",
}

# Production evidence keywords in career descriptions
PRODUCTION_KEYWORDS = [
    "deployed", "production", "serving", "latency", "a/b test",
    "retrieval", "evaluation", "vector", "pinecone", "milvus", "faiss",
    "qdrant", "opensearch", "weaviate", "elasticsearch",
    "ndcg", "mrr", "map", "ranking", "embedding", "embeddings",
    "embedding drift", "index refresh", "retrieval quality",
    "recommendation", "search", "hybrid search",
    "sentence transformer", "bm25", "dense retrieval",
]

# Startup / ownership keywords
OWNERSHIP_KEYWORDS = [
    "built", "owned", "designed", "launched", "scaled", "created",
    "deployed", "optimized", "led", "architected", "shipped",
    "drove", "pioneered", "developed", "implemented", "established",
]

# Consulting bias indicators (NOT disqualifying alone, just penalised)
CONSULTING_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware",
}

# Preferred locations
PREFERRED_LOCATIONS = {
    "pune", "noida", "delhi", "ncr", "gurgaon", "gurugram",
    "hyderabad", "mumbai", "bengaluru", "bangalore",
}

# ─────────────────────────────────────────────────────────────────────────────
# Honeypot detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_honeypot(c: dict) -> float:
    """
    Returns a penalty multiplier 0.0–1.0.
    1.0 = clean. 0.0 = certain honeypot.
    """
    penalties = []
    profile = c.get("profile", {})
    career = c.get("career_history", [])
    skills = c.get("skills", [])

    # --- Impossible experience ---
    stated_yoe = profile.get("years_of_experience", 0)
    # Sum career durations
    career_months = sum(job.get("duration_months", 0) for job in career)
    career_years = career_months / 12.0

    if stated_yoe > 0 and career_years > 0:
        ratio = career_years / stated_yoe
        if ratio < 0.35:   # career < 35% of stated YoE — impossible
            penalties.append(0.0)
        elif ratio < 0.55:
            penalties.append(0.3)

    # --- Expert skill with 0 months used ---
    zero_duration_experts = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )
    if zero_duration_experts >= 3:
        penalties.append(0.1)
    elif zero_duration_experts >= 1:
        penalties.append(0.5)

    # --- 10+ expert skills (suspicious cluster) ---
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count >= 10:
        penalties.append(0.2)

    # --- Skills with 0 endorsements but "expert" proficiency and many of them ---
    zero_endorse_expert = sum(
        1 for s in skills
        if s.get("proficiency") in ("expert", "advanced")
        and s.get("endorsements", 0) == 0
        and s.get("duration_months", 0) >= 24
    )
    if zero_endorse_expert >= 5:
        penalties.append(0.4)

    # --- Company founded after start date (would need date lookup; approximation) ---
    # If profile says "8 years at company X" but career shows 3 years total
    for job in career:
        dur = job.get("duration_months", 0)
        if dur > stated_yoe * 12 * 1.1:   # job longer than stated total YoE
            penalties.append(0.1)

    # --- Title / description mismatch ---
    title = profile.get("current_title", "").lower()
    desc_text = " ".join(job.get("description", "") for job in career).lower()
    if any(t in title for t in ["marketing", "hr", "accountant", "sales", "civil"]):
        if any(kw in desc_text for kw in ["machine learning", "deep learning", "llm", "embedding"]):
            # Title says non-tech but description claims heavy ML → suspicious
            penalties.append(0.3)

    # --- Signals anomaly: open_to_work=False, verified=False, 0 views ---
    sig = c.get("redrob_signals", {})
    trust_flags = sum([
        sig.get("verified_email", False),
        sig.get("verified_phone", False),
        sig.get("linkedin_connected", False),
    ])
    if trust_flags == 0 and sig.get("profile_completeness_score", 100) > 80:
        # High completeness but nothing verified → suspicious
        penalties.append(0.6)

    if not penalties:
        return 1.0
    return max(0.05, min(penalties))


# ─────────────────────────────────────────────────────────────────────────────
# Agent 1 — Resume / Skills / Experience
# ─────────────────────────────────────────────────────────────────────────────

def score_title(c: dict) -> float:
    title = c["profile"].get("current_title", "").lower().strip()
    for bad in BAD_TITLES:
        if bad in title:
            return 0.05
    for good in STRONG_AI_TITLES:
        if good in title:
            return 1.0
    for ok in OK_TITLES:
        if ok in title:
            return 0.55
    return 0.3


def score_skills(c: dict) -> float:
    skills = c.get("skills", [])
    if not skills:
        return 0.0

    skill_map = {}
    for s in skills:
        name = s["name"].lower()
        skill_map[name] = s

    # Must-have skill hit score with trust weighting
    must_hits = 0
    must_score = 0.0
    for sk_name, sk_data in skill_map.items():
        for must in MUST_HAVE_SKILLS:
            if must in sk_name or sk_name in must:
                # Trust multiplier: endorsements + duration
                endorsements = min(sk_data.get("endorsements", 0), 100)
                duration = min(sk_data.get("duration_months", 0), 60)
                prof_map = {"beginner": 0.4, "intermediate": 0.65, "advanced": 0.85, "expert": 1.0}
                prof = prof_map.get(sk_data.get("proficiency", "beginner"), 0.4)
                trust = (endorsements / 100) * 0.4 + (duration / 60) * 0.4 + prof * 0.2
                must_score += trust
                must_hits += 1
                break

    nice_hits = 0
    for sk_name in skill_map:
        for nice in NICE_SKILLS:
            if nice in sk_name or sk_name in nice:
                nice_hits += 1
                break

    # Normalise
    must_component = min(must_score / max(must_hits, 1), 1.0) * min(must_hits / 4, 1.0)
    nice_component = min(nice_hits / 3, 1.0) * 0.3

    # Assessment scores bonus
    assessments = c.get("redrob_signals", {}).get("skill_assessment_scores", {})
    if assessments:
        avg_assess = sum(assessments.values()) / len(assessments)
        assess_bonus = (avg_assess / 100) * 0.15
    else:
        assess_bonus = 0.0

    return min(must_component * 0.7 + nice_component + assess_bonus, 1.0)


def score_experience(c: dict) -> float:
    yoe = c["profile"].get("years_of_experience", 0)
    # JD sweet spot: 5-9 years; prefers 6-8
    if 6 <= yoe <= 8:
        yoe_score = 1.0
    elif 5 <= yoe < 6 or 8 < yoe <= 9:
        yoe_score = 0.85
    elif 4 <= yoe < 5 or 9 < yoe <= 11:
        yoe_score = 0.65
    elif yoe < 3:
        yoe_score = 0.2
    elif yoe > 14:
        yoe_score = 0.4  # over-qualified concern
    else:
        yoe_score = 0.5

    return yoe_score


def score_production_evidence(c: dict) -> float:
    """Detect real production ML/retrieval experience in career descriptions."""
    career = c.get("career_history", [])
    if not career:
        return 0.0

    total_prod_score = 0.0
    for job in career:
        desc = job.get("description", "").lower()
        hits = sum(1 for kw in PRODUCTION_KEYWORDS if kw in desc)
        # Weight more recent jobs higher
        is_current = job.get("is_current", False)
        recency_mult = 1.3 if is_current else 1.0
        job_score = min(hits / 6, 1.0) * recency_mult
        total_prod_score += job_score

    return min(total_prod_score / max(len(career), 1), 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 2 — Career Consistency & Trajectory
# ─────────────────────────────────────────────────────────────────────────────

def score_career_consistency(c: dict) -> float:
    career = c.get("career_history", [])
    if len(career) < 2:
        return 0.5   # no evidence either way

    # Check industry progression toward AI/ML
    ml_industries = {"artificial intelligence", "machine learning", "technology",
                     "software", "internet", "fintech", "saas", "cloud"}
    non_ml_industries = {"paper products", "manufacturing", "retail",
                         "government", "healthcare", "real estate"}

    # Title progression over time (oldest first)
    sorted_career = sorted(career, key=lambda j: j.get("start_date", "2000-01-01"))
    titles = [j.get("title", "").lower() for j in sorted_career]
    industries = [j.get("industry", "").lower() for j in sorted_career]

    # Moving toward AI/ML over career?
    recent_titles = titles[-2:]
    early_titles = titles[:max(1, len(titles) - 2)]

    recent_ai = sum(1 for t in recent_titles if any(kw in t for kw in
                    ["ml", "ai", "data", "nlp", "machine learning", "retrieval",
                     "search", "ranking", "engineer"]))
    early_ai = sum(1 for t in early_titles if any(kw in t for kw in
                   ["ml", "ai", "data", "nlp", "machine learning"]))

    trajectory_score = 0.5
    if recent_ai > 0 and recent_ai >= early_ai:
        trajectory_score = 0.9
    elif recent_ai > 0:
        trajectory_score = 0.7
    elif early_ai > 0 and recent_ai == 0:
        trajectory_score = 0.3   # moving AWAY from ML
    else:
        trajectory_score = 0.4

    # Penalize erratic jumping (many industries, none ML)
    unique_industries = set(industries)
    if len(unique_industries) > 4 and not any(ind in " ".join(industries) for ind in ml_industries):
        trajectory_score *= 0.6

    # Check for consulting-only background
    company_names = [j.get("company", "").lower() for j in career]
    consulting_count = sum(1 for cn in company_names
                           if any(cc in cn for cc in CONSULTING_COMPANIES))
    total = len(career)
    if consulting_count == total and total >= 2:
        trajectory_score *= 0.6   # all consulting, no product company
    elif consulting_count > 0 and consulting_count < total:
        trajectory_score *= 0.85  # mixed: some consulting, some product

    # Job tenure: penalize very short stints (title chasing)
    short_stints = sum(1 for j in career if j.get("duration_months", 12) < 10
                       and not j.get("is_current", False))
    if short_stints >= 3:
        trajectory_score *= 0.7

    return min(max(trajectory_score, 0.0), 1.0)


def score_startup_fit(c: dict) -> float:
    """Ownership language, product companies, startup culture signals."""
    career = c.get("career_history", [])
    all_desc = " ".join(j.get("description", "") for j in career).lower()

    ownership_hits = sum(1 for kw in OWNERSHIP_KEYWORDS if kw in all_desc)
    ownership_score = min(ownership_hits / 5, 1.0)

    # Product company vs. services
    company_sizes = [j.get("company_size", "") for j in career]
    big_consulting = ["10001+"]
    small_prod = ["11-50", "51-200", "201-500", "501-1000"]

    prod_roles = sum(1 for sz in company_sizes if sz in small_prod)
    large_roles = sum(1 for sz in company_sizes if sz in big_consulting)
    total = max(len(career), 1)

    size_score = (prod_roles / total) * 0.6 + max(0, (total - large_roles) / total) * 0.4

    # GitHub activity
    github = c.get("redrob_signals", {}).get("github_activity_score", -1)
    if github == -1:
        github_score = 0.2   # no github → slight negative
    else:
        github_score = github / 100

    return min(ownership_score * 0.4 + size_score * 0.3 + github_score * 0.3, 1.0)


def score_education(c: dict) -> float:
    education = c.get("education", [])
    if not education:
        return 0.4

    tier_scores = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.6, "tier_4": 0.4, "unknown": 0.5}
    best_tier = max(tier_scores.get(e.get("tier", "unknown"), 0.5) for e in education)

    # CS/ML/Math fields bonus
    relevant_fields = {"computer science", "information technology", "mathematics",
                       "statistics", "data science", "artificial intelligence",
                       "machine learning", "electrical engineering", "electronics"}
    field_bonus = 0.0
    for edu in education:
        field = edu.get("field_of_study", "").lower()
        if any(rf in field for rf in relevant_fields):
            field_bonus = 0.15
            break

    return min(best_tier * 0.85 + field_bonus, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 3 — Behavioral / Platform Signals
# ─────────────────────────────────────────────────────────────────────────────

def days_since(date_str: str) -> int:
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return (REFERENCE_DATE - d).days
    except Exception:
        return 9999


def score_behavioral(c: dict) -> float:
    sig = c.get("redrob_signals", {})

    # 1. Availability
    open_to_work = 1.0 if sig.get("open_to_work_flag", False) else 0.3
    days_inactive = days_since(sig.get("last_active_date", "2020-01-01"))
    if days_inactive <= 7:
        activity_score = 1.0
    elif days_inactive <= 30:
        activity_score = 0.85
    elif days_inactive <= 90:
        activity_score = 0.6
    elif days_inactive <= 180:
        activity_score = 0.35
    else:
        activity_score = 0.1

    # 2. Responsiveness
    resp_rate = sig.get("recruiter_response_rate", 0.0)
    avg_resp_h = sig.get("avg_response_time_hours", 999)
    if avg_resp_h <= 4:
        resp_time_score = 1.0
    elif avg_resp_h <= 24:
        resp_time_score = 0.8
    elif avg_resp_h <= 72:
        resp_time_score = 0.55
    else:
        resp_time_score = 0.25
    responsiveness = resp_rate * 0.6 + resp_time_score * 0.4

    # 3. Notice period (JD: prefers sub-30; up to 60 OK; 60+ penalised)
    notice = sig.get("notice_period_days", 90)
    if notice <= 15:
        notice_score = 1.0
    elif notice <= 30:
        notice_score = 0.9
    elif notice <= 60:
        notice_score = 0.7
    elif notice <= 90:
        notice_score = 0.45
    else:
        notice_score = 0.2

    # 4. Recruiter interest signals
    views = min(sig.get("profile_views_received_30d", 0), 100)
    saved = min(sig.get("saved_by_recruiters_30d", 0), 20)
    recruiter_interest = (views / 100) * 0.5 + (saved / 20) * 0.5

    # 5. Interview reliability
    interview_rate = sig.get("interview_completion_rate", 0.5)
    offer_acc = sig.get("offer_acceptance_rate", -1)
    if offer_acc == -1:
        offer_score = 0.5  # no history
    else:
        offer_score = offer_acc
    reliability = interview_rate * 0.6 + offer_score * 0.4

    # 6. Trust / verification
    verified = sum([
        sig.get("verified_email", False),
        sig.get("verified_phone", False),
        sig.get("linkedin_connected", False),
    ]) / 3

    # 7. Profile quality
    completeness = sig.get("profile_completeness_score", 50) / 100

    # Weighted behavioral composite
    behavioral = (
        open_to_work     * 0.15 +
        activity_score   * 0.20 +
        responsiveness   * 0.20 +
        notice_score     * 0.15 +
        recruiter_interest * 0.10 +
        reliability      * 0.10 +
        verified         * 0.05 +
        completeness     * 0.05
    )
    return min(behavioral, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 4 — Location fit
# ─────────────────────────────────────────────────────────────────────────────

def score_location(c: dict) -> float:
    location = c["profile"].get("location", "").lower()
    country = c["profile"].get("country", "").lower()
    relocate = c.get("redrob_signals", {}).get("willing_to_relocate", False)

    if country not in ("india", "in", ""):
        # JD: outside India is case-by-case, no visa sponsorship
        if relocate:
            return 0.4
        return 0.2

    if any(loc in location for loc in PREFERRED_LOCATIONS):
        return 1.0
    if relocate:
        return 0.75
    return 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Master scoring
# ─────────────────────────────────────────────────────────────────────────────

WEIGHTS = {
    "technical_fit":      0.30,   # skills
    "production_evidence":0.18,   # real production deployment evidence
    "behavioral":         0.15,   # platform signals
    "career_consistency": 0.10,   # trajectory & growth
    "experience":         0.10,   # YoE fit
    "startup_fit":        0.08,   # ownership, product companies, github
    "title":              0.05,   # current title signal
    "location":           0.03,   # geo fit
    "education":          0.01,   # education tier
}

RISK_PENALTY_WEIGHT = 0.16   # subtracted after weighted sum


def score_candidate(c: dict) -> tuple[float, dict]:
    """Returns (final_score, component_dict)"""

    components = {
        "title":              score_title(c),
        "technical_fit":      score_skills(c),
        "experience":         score_experience(c),
        "production_evidence":score_production_evidence(c),
        "career_consistency": score_career_consistency(c),
        "startup_fit":        score_startup_fit(c),
        "behavioral":         score_behavioral(c),
        "location":           score_location(c),
        "education":          score_education(c),
    }

    raw = sum(WEIGHTS[k] * v for k, v in components.items() if k in WEIGHTS)

    # Honeypot / risk penalty
    honeypot_mult = detect_honeypot(c)
    risk_penalty = (1.0 - honeypot_mult) * RISK_PENALTY_WEIGHT

    # Title hard-gate: non-ML title → heavy cap
    title_gate = components["title"]
    if title_gate <= 0.05:
        # Clearly wrong domain — cap at 0.25
        final = min(raw - risk_penalty, 0.25)
    else:
        final = max(0.0, raw - risk_penalty)

    components["honeypot_multiplier"] = honeypot_mult
    components["risk_penalty"] = risk_penalty
    components["raw_score"] = raw
    components["final_score"] = final

    return final, components


# ─────────────────────────────────────────────────────────────────────────────
# Reasoning generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_reasoning(c: dict, comps: dict, rank: int) -> str:
    profile = c["profile"]
    sig = c.get("redrob_signals", {})
    skills = c.get("skills", [])

    title = profile.get("current_title", "N/A")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "Unknown")
    notice = sig.get("notice_period_days", "?")
    resp_rate = sig.get("recruiter_response_rate", 0)
    github = sig.get("github_activity_score", -1)

    # Top skills
    top_skills = sorted(
        [s for s in skills if s.get("proficiency") in ("expert", "advanced")],
        key=lambda s: s.get("endorsements", 0), reverse=True
    )[:3]
    skill_names = ", ".join(s["name"] for s in top_skills) if top_skills else "N/A"

    # Positives
    positives = []
    if comps["technical_fit"] >= 0.7:
        positives.append(f"strong retrieval/ML skills ({skill_names})")
    if comps["production_evidence"] >= 0.6:
        positives.append("production AI deployment evidence in career history")
    if comps["startup_fit"] >= 0.65:
        positives.append("product-company ownership mindset")
    if comps["behavioral"] >= 0.7:
        positives.append(f"high engagement (response rate {resp_rate:.0%})")
    if github > 50:
        positives.append(f"active GitHub score {github:.0f}/100")
    if comps["career_consistency"] >= 0.75:
        positives.append("consistent ML/AI career trajectory")

    # Concerns
    concerns = []
    if notice > 60:
        concerns.append(f"long notice period ({notice}d)")
    if comps["behavioral"] < 0.4:
        concerns.append("low platform engagement")
    if comps["honeypot_multiplier"] < 0.7:
        concerns.append("profile consistency flags")
    if comps["location"] < 0.5:
        concerns.append(f"location {location} outside preferred cities")
    if comps["production_evidence"] < 0.3:
        concerns.append("limited production deployment evidence")

    pos_str = "; ".join(positives[:3]) if positives else "some relevant background"
    con_str = f" Concern: {'; '.join(concerns[:2])}." if concerns else ""

    return f"{title} with {yoe:.1f} yrs; {pos_str}.{con_str}"


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_candidates(path: str) -> list[dict]:
    p = Path(path)
    candidates = []

    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
    elif p.suffix == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
    elif p.suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        candidates = data if isinstance(data, list) else [data]
    else:
        raise ValueError(f"Unsupported file type: {p.suffix}")

    return candidates


def write_submission(ranked: list[tuple], out_path: str) -> None:
    top100 = ranked[:100]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (score, cand, comps) in enumerate(top100, start=1):
            reasoning = generate_reasoning(cand, comps, rank)
            # Clamp scores to [0.01, 0.9999] range, monotonically non-increasing
            writer.writerow([
                cand["candidate_id"],
                rank,
                f"{score:.6f}",
                reasoning,
            ])


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SentinelRank candidate ranker")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl / .jsonl.gz / .json")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--sample", action="store_true", help="Sample mode (JSON list input)")
    parser.add_argument("--top", type=int, default=100, help="How many to output (default 100)")
    args = parser.parse_args()

    print(f"[SentinelRank] Loading candidates from {args.candidates} ...", flush=True)
    candidates = load_candidates(args.candidates)
    print(f"[SentinelRank] Loaded {len(candidates)} candidates.", flush=True)

    print("[SentinelRank] Scoring ...", flush=True)
    scored = []
    for i, c in enumerate(candidates):
        if i % 10000 == 0 and i > 0:
            print(f"  ... {i}/{len(candidates)}", flush=True)
        score, comps = score_candidate(c)
        scored.append((score, c, comps))

    # Sort descending by score; tie-break by candidate_id ascending
    scored.sort(key=lambda x: (-x[0], x[1]["candidate_id"]))

    # Enforce strict monotonic non-increasing scores in output
    # (tiny epsilon nudge to avoid any edge ties that confuse validator)
    for i in range(1, min(100, len(scored))):
        if scored[i][0] >= scored[i - 1][0]:
            scored[i] = (scored[i - 1][0] - 1e-9, scored[i][1], scored[i][2])

    out_path = args.out
    write_submission(scored, out_path)
    print(f"[SentinelRank] Submission written to {out_path}", flush=True)

    # Quick summary
    top10 = scored[:10]
    print("\n[SentinelRank] Top 10 Preview:")
    for rank, (score, c, comps) in enumerate(top10, 1):
        title = c["profile"].get("current_title", "?")
        yoe = c["profile"].get("years_of_experience", 0)
        print(f"  #{rank:2d}  {c['candidate_id']}  score={score:.4f}  "
              f"title={title!r}  yoe={yoe:.1f}  "
              f"honeypot={comps['honeypot_multiplier']:.2f}  "
              f"tech={comps['technical_fit']:.2f}  "
              f"behav={comps['behavioral']:.2f}")

    print(f"\n[SentinelRank] Done. Validate with: python validate_submission.py {out_path}")


if __name__ == "__main__":
    main()
