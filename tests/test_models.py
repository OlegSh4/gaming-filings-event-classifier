"""Baselines and models: the keyword rule, the config, and the range of
predictions for every model the app can serve without a download."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from filings.config import load_config, resolve
from filings.models import KeywordBaseline, build_model

CONFIG = load_config()
LABELS = CONFIG["labels"]
SAMPLE = pd.read_csv(Path(__file__).parent / "data" / "sample_filings.csv")
LIGHT_MODELS = ["majority", "keyword", "tfidf_lr"]  # no torch, no download


@pytest.mark.parametrize(
    ("headline", "label"),
    [
        ("Acme Gaming Reports Third Quarter 2026 Revenue", "earnings"),
        ("Acme Gaming Appoints New Chief Financial Officer", "leadership"),
        ("Acme Gaming Completes Acquisition of Beta Studios", "m_and_a"),
        ("Acme Gaming Signs Five-Year Supply Agreement", "partnership_contract"),
        ("Acme Gaming to Present at Investor Conference", "other"),
    ],
)
def test_keyword_rule_gets_one_example_per_label_right(headline, label):
    rule = KeywordBaseline(LABELS, **CONFIG["models"]["keyword"])
    assert rule.predict([headline]) == [label]


def test_keyword_rule_reads_only_the_opening():
    rule = KeywordBaseline(LABELS, head_chars=30)
    text = "Acme to Present at Conference " + "x" * 50 + " revenue quarter"
    assert rule.predict([text]) == ["other"]


def test_config_has_every_setting_the_code_reads():
    for key in ("seed", "paths", "labels", "split", "spread", "models", "data"):
        assert key in CONFIG
    for key in ("processed_csv", "registry_dir", "reports_dir", "results_csv"):
        assert key in CONFIG["paths"]
    assert CONFIG["selection"]["final_model"] in CONFIG["models"]
    assert {"min_words", "max_chars"} <= set(CONFIG["app"])


def test_every_label_has_an_item_code_and_back():
    mapped = set(CONFIG["data"]["label_map"].values())
    assert mapped == set(LABELS)


def test_an_unknown_model_name_gives_a_clear_error():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("gpt", CONFIG)


@pytest.mark.parametrize("name", LIGHT_MODELS)
def test_probabilities_cover_all_labels_and_sum_to_one(name):
    settings = {**CONFIG, "models": {**CONFIG["models"], "tfidf_lr": {"min_df": 1}}}
    model = build_model(name, settings)
    model.fit(SAMPLE["text"].tolist(), SAMPLE["label"].tolist())
    proba = model.predict_proba(SAMPLE["text"].tolist())
    assert proba.shape == (len(SAMPLE), len(LABELS))
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert set(model.predict(SAMPLE["text"].tolist())) <= set(LABELS)


def test_results_table_has_every_model_in_the_config():
    results = pd.read_csv(resolve(CONFIG["paths"]["results_csv"]))
    assert set(results["model"]) == set(CONFIG["models"])
    assert results["val_macro_f1"].between(0, 1).all()
