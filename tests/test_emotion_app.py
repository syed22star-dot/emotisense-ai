"""Tests for VibeCheck v3.0 NLP feature extraction, A/B analytics, API routes, and agent."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app
from core.features import AffectiveSyntaxExtractor, analyze_syntax_signals, preprocess


def test_syntax_extractor_and_negation_guard():
    diag = analyze_syntax_signals("I didn't feel angry at all, actually I felt relieved!")
    assert "did not" in diag["normalized_text"]
    assert "not" in diag["negations_found"]
    assert "actually" in diag["pivot_cues"]
    assert len(diag["negated_negative_cues"]) >= 1
    assert diag["emotion_lex_hits"]["anger"] == 0.0
    assert diag["emotion_lex_hits"]["joy"] > 0.0

    mat = AffectiveSyntaxExtractor().fit_transform(["i am not angry", "soooo happy"])
    assert mat.shape == (2, 15)
    assert mat.min() >= 0.0


def test_health_emotions_benchmarks_and_ab_routes():
    client = app.test_client()
    r = client.get("/health")
    assert r.status_code == 200
    hd = r.get_json()
    assert hd["status"] == "healthy"
    assert hd["version"] == "3.0.0"

    re_ = client.get("/api/emotions")
    assert re_.status_code == 200
    assert set(re_.get_json()["emotions"]) == {"anger", "fear", "joy", "love", "sadness", "surprise"}

    rb = client.get("/api/benchmarks")
    assert rb.status_code == 200
    bm = rb.get_json()
    assert len(bm["benchmarks"]) >= 6
    assert len(bm["ablation"]) >= 6
    assert "bow_vs_hybrid_ensemble" in bm["ab_tests"]
    assert len(bm["stress_suite"]["cases"]) == 10

    rp = client.post("/api/predict", json={"text": "I did not feel angry at all, actually I felt relieved and grateful.", "model": "hybrid_ensemble"})
    assert rp.status_code == 200
    pr = rp.get_json()
    assert pr["emotion"] == "joy"
    assert "ab_live" in pr
    assert "syntax_signals" in pr

    rab = client.post("/api/ab-compare", json={"text": "I am terrified of losing this chance", "control": "bow_lr", "variant": "hybrid_ensemble"})
    assert rab.status_code == 200
    assert rab.get_json()["variant"]["emotion"] == "fear"

    rbat = client.post("/api/batch", json={"lines": ["I am thrilled!", "I feel lonely tonight."]})
    assert rbat.status_code == 200
    assert rbat.get_json()["summary"]["total_entries"] == 2


def test_tone_guard_and_mocked_live_pulse(monkeypatch):
    client = app.test_client()

    # 1. Before-You-Send Tone Guard with real ML re-scoring
    rtg = client.post(
        "/api/tone-guard",
        json={"text": "Why did nobody check this? This delay is ridiculous and I am furious ASAP.", "goal": "calm"},
    )
    assert rtg.status_code == 200
    tg = rtg.get_json()
    assert tg["original"]["emotion"] == "anger"
    assert len(tg["rewrites"]) == 2
    assert tg["rewrites"][0]["anger_delta"] < 0
    assert isinstance(tg["rewrites"][0]["confidence"], float)

    # 2. Movie Vibe & Topic Pulse (mock network sources for deterministic offline CI)
    from app import live_pulse_service

    monkeypatch.setattr(
        live_pulse_service,
        "fetch_wikipedia_reception",
        lambda title, max_quotes=16: {
            "matched_title": f"{title} (film)",
            "summary": "Critics celebrated the heartwarming humor and emotional depth of the family entertainer film.",
            "raw_reception_text": "On review aggregator Rotten Tomatoes, the film holds an approval rating of 92% and scored 78 out of 100 on Metacritic.",
            "categories_text": "Indian comedy-drama films Family films",
            "quotes": [
                "Audiences praised the joyful friendship, tender heart, and exhilarating uplifting climax.",
                "Viewers called it delightfully funny, deeply moving, and unforgettable entertainment.",
            ],
        },
    )
    monkeypatch.setattr(
        live_pulse_service,
        "fetch_google_news_rss",
        lambda query, limit=16: [
            {"text": "Fans still celebrate why this beloved classic brings pure joy and laughter", "source": "News · Variety", "url": "https://example.com/1", "date": "2026-11-20"},
            {"text": "Critics call the gripping twists thrilling and surprisingly heartfelt", "source": "News · THR", "url": "https://example.com/2", "date": "2026-11-21"},
            {"text": "BUY TICKETS NOW FREE DOWNLOAD HD 1000CR BLOCKBUSTER ALERT", "source": "SpamBot", "url": "", "date": ""},
            {"text": "Nice bro", "source": "Bot", "url": "", "date": ""},
        ],
    )
    monkeypatch.setattr(live_pulse_service, "lookup_imdb_titles", lambda q: [])
    monkeypatch.setattr(live_pulse_service, "fetch_tvmaze_info", lambda title: {})
    monkeypatch.setattr(live_pulse_service, "fetch_hn_stories", lambda topic, limit=10: [])

    rmov = client.post("/api/pulse/movie", json={"title": "TestClassicMovie"})
    assert rmov.status_code == 200
    mv = rmov.get_json()
    assert mv["sample_count"] == 4
    assert mv["bot_filter"]["filtered_count"] == 2
    assert mv["critic_scores"]["rotten_tomatoes"] == 92
    assert mv["critic_scores"]["metacritic"] == 78
    assert mv["audience_suitability"]["tier"] == "family"
    assert len(mv["watch_verdict_pie"]["slices"]) == 4
    assert sum(s["pct"] for s in mv["watch_verdict_pie"]["slices"]) == 100
    assert len(mv["items"]) == 4

    # Verify casual typo watch query routes to movie scanner + returns pie chart
    rchat = client.post("/api/agent/chat", json={"message": "hey i am thinking to wtach TestClassicMovie so shdl i wtach or not", "api_key": ""})
    assert rchat.status_code == 200
    ch = rchat.get_json()
    assert ch["pie_chart"]["winning_label"]
    assert len(ch["pie_chart"]["slices"]) == 4

    # Verify adult-rated classifier triggers cleanly on mature metadata
    adult_res = live_pulse_service.classify_audience_rating("Dark Thriller", "Rated R for graphic violence, nudity and strong profanity.", "American thriller films", {})
    assert adult_res["tier"] == "adult"

    rtop = client.post("/api/pulse/topic", json={"topic": "TestTechTopic"})
    assert rtop.status_code == 200
    tp = rtop.get_json()
    assert tp["sample_count"] == 2
    assert "warmth_temperature" in tp["vibe_indices"]


def test_cv_champion_limits_eval_feedback_and_live_gemini_key_e2e():
    from app import nlp_service

    client = app.test_client()
    hd = client.get("/health").get_json()
    assert hd["llm_agent"]["default_gemini_model"] == "gemini-3.5-flash-lite"
    assert "gemini-3.1-flash-lite" in hd["llm_agent"]["fallback_models"]

    bm = client.get("/api/benchmarks").get_json()
    assert bm["selected_primary_key"] == "hybrid_svc"
    assert "5-fold" in bm["selection_protocol"]["method"].lower()
    assert len(bm.get("messy_limits_examples", [])) >= 5

    # Default prediction without specifying model uses CV Champion hybrid_svc
    rp = client.post("/api/predict", json={"text": "I feel worried and tense before tomorrow's presentation."})
    assert rp.status_code == 200
    assert rp.get_json()["model_key"] == "hybrid_svc"

    # 10-case Tone Guard benchmark output endpoint
    rev = client.get("/api/tone-guard/eval")
    assert rev.status_code == 200
    ev = rev.get_json()
    assert ev["total_cases"] == 10
    assert ev["improved_count"] >= 8

    # Real user feedback endpoint round-trip (restoring log state cleanly)
    fb_path = os.path.join(nlp_service.base_dir, "feedback_log.jsonl")
    existed = os.path.exists(fb_path)
    orig_fb = open(fb_path, "r", encoding="utf-8").read() if existed else None
    try:
        rf = client.post("/api/feedback", json={"rating": 5, "role": "Everyday User", "helpful": True, "comment": "pytest feedback check"})
        assert rf.status_code == 200
        assert rf.get_json()["summary"]["count"] >= 1
        rs = client.get("/api/feedback/summary")
        assert rs.status_code == 200
        assert rs.get_json()["count"] >= 1
    finally:
        if existed:
            open(fb_path, "w", encoding="utf-8").write(orig_fb)
        elif os.path.exists(fb_path):
            os.remove(fb_path)

    # Live Gemini key E2E verification (only runs LLM check if GEMINI_API_KEY configured)
    if os.environ.get("GEMINI_API_KEY", "").strip():
        rc = client.post("/api/agent/chat", json={"message": "Analyze this: I did not feel angry at all, actually relieved!", "model": "hybrid_svc"})
        assert rc.status_code == 200
        data = rc.get_json()
        assert data["mode"] == "llm-autonomous"
        assert data["provider"] == "gemini"
        assert "gemini-3." in data["model"]
        assert data["telemetry"]["attempts"] in (1, 2)

        rtg = client.post("/api/tone-guard", json={"text": "Why is nobody answering me? This is frustrating ASAP!", "goal": "calm"})
        assert rtg.status_code == 200
        assert "LLM (" in rtg.get_json().get("rewrite_source", "")


def test_new_release_resolution_wiki_guard_and_clean_html(monkeypatch):
    from core.live_pulse_service import _strip_html
    from app import live_pulse_service
    import requests as req_mod

    cleaned = _strip_html('Reception <span class="mw-editsection">[edit | edit source]</span> Critics praised [ edit | edit source ] the film.[12]')
    assert "edit source" not in cleaned.lower()
    assert "[12]" not in cleaned

    # Guard against wrong Wikipedia match ("Cult (2026 Telugu film)" when user asks "Maatrubhumi 2026")
    class _FakeResp:
        ok = True
        def json(self):
            return {"query": {"search": [{"title": "Cult (2026 Telugu film)", "snippet": "Cult is a 2026 Indian Telugu film directed by..."}]}}

    monkeypatch.setattr(req_mod, "get", lambda *a, **kw: _FakeResp())
    wiki_miss = live_pulse_service.fetch_wikipedia_reception("Maatrubhumi 2026")
    assert wiki_miss["matched_title"] is None
    monkeypatch.undo()

    # Live new-release discovery & Maatrubhumi 2026 resolution
    client = app.test_client()
    rsug = client.get("/api/pulse/suggest?q=Maatrubhumi+2026")
    assert rsug.status_code == 200
    sugs = rsug.get_json().get("suggestions", [])
    assert any("Maatrubhumi" in s.get("title", "") for s in sugs)

    rrel = client.get("/api/pulse/new-releases?limit=6")
    assert rrel.status_code == 200
    assert len(rrel.get_json().get("releases", [])) >= 3

    rmov = client.post("/api/pulse/movie", json={"title": "Maatrubhumi 2026"})
    assert rmov.status_code == 200
    mv = rmov.get_json()
    assert "Maatrubhumi" in mv["matched_title"]
    assert "Cult" not in mv["matched_title"]
    assert mv["sample_count"] >= 4
    assert all("edit source" not in it["text"].lower() for it in mv["items"])
