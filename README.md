# VibeCheck — Affective NLP Studio, Movie & Topic Vibe Scanner & Tone Guard

**Live App:** [https://vibecheck-llcw.onrender.com/](https://vibecheck-llcw.onrender.com/)

**VibeCheck** is a modular Flask + `scikit-learn 1.8.0` multi-class emotion classification platform trained on **`15,936` clean conflict-free texts** (`16,000` raw → `60` label conflicts + `4` duplicates removed; `12,748` train / `3,188` held-out test) across 6 emotions (`anger`, `fear`, `joy`, `love`, `sadness`, `surprise`).

## Architecture & Package Layout

```text
emotion-classifier/
├── app.py                        # Flask route controllers (/health, /api/predict, /api/tone-guard, /api/pulse/movie, ...)
├── train_model.py                # 7-stage ablation, 7-model CV ranking, McNemar & Bootstrap, Stress Suite
├── preprocessor.py               # Backward-compatible re-export of core.features.preprocess
├── core/
│   ├── features.py               # Contraction normalization, AffectiveSyntaxExtractor (15 cues), FeatureUnion
│   ├── research_stats.py         # McNemar's test, vectorized paired bootstrap 95% CI, 10-bin ECE/Brier
│   ├── nlp_service.py            # Multi-model inference, token heatmap XAI, Live A/B, Batch Analyzer
│   ├── live_pulse_service.py     # Movie/Show Vibe Scanner, IMDb Suggest, Live Topic Mood & Tone Guard
│   ├── agent_service.py          # Autonomous 2-pass Tone Helper Copilot driving UI & NLP tools
│   └── llm_client.py             # Resilient Gemini (3.5 Flash Lite fallback chain) / OpenAI client
└── tests/
    └── test_emotion_app.py       # Pytest unit & integration suite
```

## Key NLP & Data Science Highlights

- **Multi-Granularity Feature Extraction & Scaling (`FeatureUnion`):**
  - Combines scaled `(1,2)`-gram Bag-of-Words (`MaxAbsScaler`), sublinear `(1,2)`-gram TF-IDF, `(3,5)` character n-grams (`char_wb`) for elongation/typo resilience, and 15 `AffectiveSyntaxExtractor` features scaled via `MaxAbsScaler` (`44,015` total dimensions).
  - Systematic 7-stage ablation confirms `MaxAbsScaler` (`88.80%` CV / `90.24%` Test) outperforms `StandardScaler(with_mean=False)` (`88.24%` CV / `89.59%` Test) on sparse NLP matrices.
- **CV-Selected Champion & Challengers (`n = 3,188` held-out test set):**
  - **`hybrid_svc` (CV-Selected Champion — Hybrid Word+Char+Syntax + Calibrated LinearSVC `C=0.25`):** **`88.80%` 5-Fold CV Accuracy** (`85.41%` CV Macro-F1), **`90.24%` Held-Out Test Accuracy**, **`86.34%` Test Macro-F1**, **`0.1460` Brier Score**, and lowest **`0.0700` ECE** (`92.2%` paired bootstrap win rate vs Control `bow_lr`).
  - **`hybrid_ensemble` (Unstacked Soft Voting `LR + CalibratedSVC + ComplementNB` challenger):** `88.57%` CV Accuracy (`84.94%` CV Macro-F1), `90.46%` unranked held-out accuracy (`86.50%` Test Macro-F1), `0.1471` Brier, `0.0730` ECE.
  - **`bow_lr` (Control Baseline):** `88.06%` CV Accuracy (`84.08%` CV Macro-F1), `89.59%` Test Accuracy (`85.71%` Macro-F1).
- **Real-World Vibe & Communication Modules:**
  - **Movie/Show Vibe Scanner & Live Topic Mood (`/api/pulse/movie`, `/api/pulse/topic`):** Anti-bot filtered live reception, Watch Verdict Pie Chart, Critics vs Audience alignment, Family vs Adult rating, and Google News/HN sentiment.
  - **Before-You-Send Tone Guard (`/api/tone-guard`):** Detects friction triggers and re-scores calm/warm/apology rewrites live (`9/10` benchmark drafts show verified negative-emotion probability drops).
  - **Adversarial Stress Suite & Live A/B Arena (`/api/ab-compare`):** Evaluates contrast pivots, negation flips, character elongations, and minority classes side-by-side (`8/10` Hybrid pass vs `6/10` BoW Baseline).

## Running Locally & Tests

```bash
pip install -r requirements.txt
pytest tests/test_emotion_app.py -v
python app.py   # http://127.0.0.1:5000
```

## Environment Variables

Configure via `.env` locally (never committed) or Render env vars (see `.env.example`):
- `GEMINI_API_KEY` (uses `gemini-3.5-flash-lite` with automatic fallback chain)
- `OPENAI_API_KEY` (optional alternative)
