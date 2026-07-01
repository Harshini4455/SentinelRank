# SentinelRank 🎯
### Behavioral-Aware Multi-Agent Candidate Intelligence Engine
*Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge*

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate submission CSV (ranking step)
```bash
# From the full 100K candidate pool:
python rank.py --candidates ./candidates.jsonl --out ./submission.csv

# From the gzipped pool:
python rank.py --candidates ./candidates.jsonl.gz --out ./submission.csv

# From sample (50 candidates, for testing):
python rank.py --candidates ./sample_candidates.json --out ./submission.csv --sample
```

### 3. Validate before submitting
```bash
python validate_submission.py submission.csv
```

### 4. Launch the Recruiter Copilot Dashboard
```bash
streamlit run dashboard.py
```

---

## Architecture

SentinelRank scores every candidate across **6 independent agents**, then combines scores with a weighted formula, applying a honeypot risk penalty.

```
Job Description
      │
      ▼
 ┌─────────────────────────────────────────────────────┐
 │              6-Agent Scoring Engine                 │
 │                                                     │
 │  Agent 1: Technical Fit (skills + assessments)      │
 │  Agent 2: Production Evidence (career descriptions) │
 │  Agent 3: Behavioral (platform signals)             │
 │  Agent 4: Career Consistency & Trajectory           │
 │  Agent 5: Startup Fit (ownership + GitHub)          │
 │  Agent 6: Honeypot Detector (risk penalty)          │
 └─────────────────────────────────────────────────────┘
      │
      ▼
 Final Score = Weighted Sum − Risk Penalty × (1 − HP_mult)
      │
      ▼
 Top 100 + Per-candidate Reasoning
```

### Scoring Formula

| Component            | Weight | What it measures |
|----------------------|--------|-----------------|
| Technical Fit        | 30%    | Must-have + nice-to-have skills with trust weighting (endorsements + duration + proficiency) |
| Production Evidence  | 18%    | Keywords in career descriptions: deployed, FAISS, NDCG, vector DB, retrieval, A/B test … |
| Behavioral           | 15%    | Activity, response rate, notice period, recruiter interest, interview reliability |
| Career Consistency   | 10%    | ML/AI trajectory, product-company bias, low job-hopping |
| Experience Fit       | 10%    | JoE sweet spot 6–8 years (per JD) |
| Startup Fit          | 8%     | Ownership verbs, product company sizes, GitHub activity |
| Title Signal         | 5%     | Hard gate: non-ML titles capped at 0.25 total score |
| Location             | 3%     | Pune/Noida/NCR/Hyderabad preferred |
| Education            | 1%     | Institution tier + relevant field |
| **Risk Penalty**     | **−16%** | Applied as `(1 − honeypot_mult) × 0.16` |

---

## Honeypot Detection

The dataset contains ~80 honeypot candidates with subtly impossible profiles. SentinelRank detects them via:

1. **Experience mismatch** — stated YoE >> sum of career history months
2. **Expert skills, zero months used** — claiming expertise in unpractised skills
3. **Expert skill cluster (≥10)** — unrealistically broad expert coverage
4. **Unverified + high completeness** — full profile, nothing verified
5. **Title/description mismatch** — non-tech title with heavy ML claims

Candidates with honeypot score < 0.5 have their total score heavily penalised.

---

## Why This Beats Keyword Matching

Most naive rankers compute:
```
score = cosine_similarity(candidate_embedding, jd_embedding)
```

Problems:
- Keyword stuffers score high (FAISS, Pinecone, Milvus listed with 0 months used)
- HR Managers with AI skills in their LinkedIn headline rank above real ML engineers
- Inactive candidates (6+ months) look identical to active ones
- Honeypots with AI buzzwords everywhere pass through undetected

SentinelRank counters this with:
- **Skill trust weighting** (endorsements × duration × proficiency) — a skill listed with 0 endorsements and 0 months carries little weight
- **Title hard gate** — non-ML titles are capped regardless of skill score
- **Production evidence** — checks descriptions, not skill lists
- **Behavioral multiplier** — inactive or unresponsive candidates are down-weighted

---

## Compute Constraints Compliance

| Constraint | Requirement | This System |
|-----------|------------|-------------|
| Runtime   | ≤ 5 min    | ~10–30 sec for 100K candidates (pure Python, no ML model inference) |
| Memory    | ≤ 16 GB    | < 2 GB (streams JSONL line by line) |
| CPU only  | Yes        | No GPU required |
| No network| Yes        | Zero external API calls |

The ranker is entirely rule-based with O(N) complexity. No model weights, no embeddings computed at runtime.

---

## Dashboard Features

The Streamlit dashboard (`dashboard.py`) provides:

- **Top 100 Ranking Table** with sortable progress bars for each score component
- **Candidate Deep-Dive** — full profile, career history, skill breakdown, behavioral signals, AI recommendation
- **Honeypot Radar** — flags risky candidates before submission
- **Export CSV** — download a validator-ready `submission.csv` directly from the UI

---

## File Structure

```
sentinelrank/
├── rank.py                    # Core scoring engine (CLI)
├── dashboard.py               # Streamlit Recruiter Copilot UI
├── validate_submission.py     # Official hackathon validator
├── requirements.txt
├── submission_metadata.yaml   # Fill this before submitting
├── sample_candidates.json     # 50-candidate sample for testing
└── README.md
```

---

## Submission Checklist

- [ ] `python rank.py --candidates candidates.jsonl --out submission.csv` runs in < 5 min
- [ ] `python validate_submission.py submission.csv` prints "Submission is valid."
- [ ] Fill in `submission_metadata.yaml` with team details
- [ ] Push code to GitHub (private OK, grant organizer access at Stage 3)
- [ ] Deploy sandbox on HuggingFace Spaces / Streamlit Cloud
- [ ] Submit CSV + metadata via portal

---

## Methodology Summary (≤200 words)

Rule-based multi-agent ranker with explicit reasoning capture. Nine scoring components (technical skills, production evidence, behavioral signals, career consistency, experience YoE, startup fit, title signal, location, education) combined with a multiplicative honeypot risk penalty.

**Key differentiators:**
- Skills are weighted by endorsements × duration × proficiency level — not just presence — defeating keyword stuffers
- A title hard-gate caps non-ML-domain candidates regardless of skill lists
- Production evidence is detected in career *descriptions* (deployed, FAISS, NDCG, A/B test) not in the skills section
- Behavioral signals (last-active date, recruiter response rate, notice period, interview completion) are first-class features, not an afterthought
- Honeypot detection via experience-timeline consistency, expert-skill clustering, and verification signal anomalies
- Pure Python, CPU-only, runs in ~10–30 seconds on 100K candidates
