"""Verifies the assistant answers, the what-if scenarios and every app page against the project results."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
import assistant, core
from streamlit.testing.v1 import AppTest

D = core.load()

def test_assistant_matches_results():
    best = D["products"].nlargest(1, "units").Description.iloc[0]
    assert best in assistant.answer(D, "What are the best selling products?")["text"]
    assert f"{D['metrics']['churn']['test_auc']:.3f}" in assistant.answer(D, "ما هي دقة موديل التسرب؟")["text"]
    champs = D["segments"].set_index("Segment").customers["Champions"]
    assert f"{champs:,}" in assistant.answer(D, "Describe the customer segments")["text"]
    r = assistant.answer(D, "What is bought with green regency teacup?")
    assert r["intent"] == "recommend" and "TEACUP" in r["table"].iloc[0]["product"]
    assert assistant.answer(D, "tell me a joke")["intent"] is None

def test_what_if():
    low = core.churn_probability(D, core.features(D, 10, 10, 4000))
    high = core.churn_probability(D, core.features(D, 300, 1, 200))
    assert high > low
    assert len(core.mine(D, 0.02, 0.3)[0]) > len(core.mine(D, 0.03, 0.3)[0])
    assert core.recluster(D, 2, "K-Means")[0] > core.recluster(D, 4, "K-Means")[0]

def test_every_page():
    pages = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run().sidebar.radio[0].options
    for page in pages:
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, (page, app.exception)
