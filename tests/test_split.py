"""Split: time-ordered, no overlap, the same every run, and the same as the
committed reports/split.csv."""

import pandas as pd
import pytest

from filings.config import load_config, resolve
from filings.features import (
    load_dataset,
    split_table,
    strip_file_prefix,
    time_folds,
    time_split,
)

CONFIG = load_config()
DATA = load_dataset(CONFIG)
TRAIN, VAL, TEST = time_split(DATA, CONFIG)


def test_no_row_is_in_two_parts():
    ids = [set(part["accession"]) for part in (TRAIN, VAL, TEST)]
    assert not ids[0] & ids[1]
    assert not ids[0] & ids[2]
    assert not ids[1] & ids[2]
    assert sum(len(i) for i in ids) == len(DATA)


def test_parts_follow_each_other_in_time():
    assert TRAIN["date"].max() < VAL["date"].min()
    assert VAL["date"].max() < TEST["date"].min()


def test_test_part_is_about_the_size_in_the_config():
    share = len(TEST) / len(DATA)
    assert share == pytest.approx(CONFIG["split"]["test"], abs=0.02)


def test_the_split_is_the_same_every_run():
    again = time_split(load_dataset(CONFIG), CONFIG)
    for first, second in zip((TRAIN, VAL, TEST), again, strict=True):
        pd.testing.assert_frame_equal(first, second)


def test_the_split_matches_the_committed_split_file():
    made = split_table({"train": TRAIN, "val": VAL, "test": TEST})
    saved = pd.read_csv(resolve(CONFIG["paths"]["split_csv"]))
    pd.testing.assert_frame_equal(made, saved)


def test_time_folds_never_train_on_the_future():
    dev = pd.concat([TRAIN, VAL], ignore_index=True)
    folds = time_folds(dev, CONFIG["spread"]["n_folds"])
    assert len(folds) == CONFIG["spread"]["n_folds"]
    for train, val in folds:
        assert len(train) and len(val)
        assert train["date"].max() < val["date"].min()


@pytest.mark.parametrize(
    ("text", "start"),
    [
        (
            "2 ex991q22026earningsrelease.htm Document Acme reports results",
            "Acme reports results",
        ),
        ("EX-99 2 pr-ceo.htm Document Acme appoints CFO", "Acme appoints CFO"),
        ("Acme signs a supply agreement", "Acme signs a supply agreement"),
    ],
)
def test_file_name_prefix_is_removed(text, start):
    # the exhibit file name often gives the label away (q2 -> earnings)
    assert strip_file_prefix(text) == start
