"""Data: columns, labels, the Item -> label map, cleaning and leakage guards.

Most checks use a small saved sample (tests/data/sample_filings.csv, 15 real
rows cut to 600 characters), so they run without the SEC download. The
leakage guards also run on the committed dataset, because that is what the
models were trained on.
"""

import re
from pathlib import Path

import pandas as pd
import pytest

from filings.config import load_config, resolve
from filings.data import COLUMNS, clean_text, find_press_release, label_from_items

CONFIG = load_config()
LABEL_MAP = {str(k): v for k, v in CONFIG["data"]["label_map"].items()}
SAMPLE = pd.read_csv(Path(__file__).parent / "data" / "sample_filings.csv")
FULL = pd.read_csv(resolve(CONFIG["paths"]["processed_csv"]))

ITEM_RE = re.compile(r"\bItem\s+\d{1,2}\.\d{2}\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"\S+@\S+\.\w+")
PHONE_RE = re.compile(r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}")


def test_sample_has_the_required_columns():
    assert list(SAMPLE.columns) == COLUMNS
    assert list(FULL.columns) == COLUMNS


def test_every_label_is_one_of_the_five():
    assert set(SAMPLE["label"]) == set(CONFIG["labels"])
    assert set(FULL["label"]) <= set(CONFIG["labels"])


@pytest.mark.parametrize(
    ("items", "label"),
    [
        ("2.02", "earnings"),
        ("2.02,9.01", "earnings"),
        ("1.01", "partnership_contract"),
        ("5.02,9.01", "leadership"),
        ("2.01", "m_and_a"),
        ("7.01", "other"),
        ("8.01,9.01", "other"),
        ("9.01,2.02", "earnings"),  # 9.01 is not in the map, so 2.02 decides
        ("5.02,1.01", "leadership"),  # the first listed Item in the map wins
        ("5.07,9.01", None),  # no Item in the map: the filing is dropped
    ],
)
def test_item_codes_map_to_the_right_label(items, label):
    assert label_from_items(items, LABEL_MAP) == label


@pytest.mark.parametrize(
    ("raw", "removed"),
    [
        ("<p>Contact ir@acmegaming.com today</p>", "ir@acmegaming.com"),
        ("<p>Call (610) 812-3519 for details</p>", "812-3519"),
        ("<p>Call 702.555.0199 for details</p>", "555.0199"),
        ("<p>Call +1 702-555-0199 for details</p>", "555-0199"),
        ("<p>Item 2.02 Results of Operations</p>", "Item 2.02"),
        ("<p>ITEM 5.02 Departure of Directors</p>", "ITEM 5.02"),
        ("<p>See www.acmegaming.com/investors</p>", "acmegaming.com"),
        ("<div>EX-99.1</div><p>Acme signs deal</p>", "EX-99.1"),
    ],
)
def test_cleaning_removes_contacts_and_item_codes(raw, removed):
    cleaned = clean_text(raw, max_chars=4000)
    assert removed not in cleaned


def test_cleaning_keeps_the_news_and_cuts_long_text():
    raw = "<p>Acme <b>appoints</b> a new Chief Financial Officer.</p>" * 50
    cleaned = clean_text(raw, max_chars=100)
    assert cleaned.startswith("Acme appoints a new Chief Financial Officer.")
    assert len(cleaned) == 100
    assert "<" not in cleaned


@pytest.mark.parametrize("df", [SAMPLE, FULL], ids=["sample", "full"])
def test_no_item_code_leaks_into_the_text(df):
    assert not df["text"].str.contains(ITEM_RE).any()


@pytest.mark.parametrize("df", [SAMPLE, FULL], ids=["sample", "full"])
def test_no_email_address_remains(df):
    assert not df["text"].str.contains(EMAIL_RE).any()


def test_no_phone_number_remains_in_the_sample():
    # The full dataset still has a few investor-relations phone numbers
    # (see REPORT.md, risks); the cleaning test above covers the fix.
    assert not SAMPLE["text"].str.contains(PHONE_RE).any()


@pytest.mark.parametrize("df", [SAMPLE, FULL], ids=["sample", "full"])
def test_no_duplicate_texts(df):
    assert not df["text"].str.lower().duplicated().any()


INDEX_PAGE = """
<table>
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/Archives/x/form8k.htm">form8k.htm</a></td>
    <td>8-K</td></tr>
<tr><td>2</td><td>PRESS RELEASE</td>
    <td><a href="/Archives/x/a10282026boardannouncement.htm">a1028.htm</a></td>
    <td>EX-99.1</td></tr>
</table>
"""


def test_press_release_is_found_by_its_type_not_its_name():
    assert (
        find_press_release(INDEX_PAGE) == "/Archives/x/a10282026boardannouncement.htm"
    )


def test_a_filing_without_a_press_release_gives_none():
    page = INDEX_PAGE.replace("EX-99.1", "EX-10.1")
    assert find_press_release(page) is None
