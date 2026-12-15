"""Tests for CSV/JSONL dataset loading, validation, and writing."""

from __future__ import annotations

import io
import math
from pathlib import Path

import pytest

from cal_ece.io import load_dataset, log_softmax, sigmoid, softmax, write_dataset
from cal_ece.models import DatasetError


def test_sigmoid_and_softmax_numerical_stability() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(1000.0) == pytest.approx(1.0)
    assert sigmoid(-1000.0) == pytest.approx(0.0)

    probs = softmax([1000.0, 1001.0, 999.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[1] > probs[0] > probs[2]

    lp = log_softmax([1000.0, 1001.0, 999.0])
    assert [math.exp(v) for v in lp] == pytest.approx(list(probs))


def test_load_binary_csv_probabilities_and_logits(tmp_path: Path) -> None:
    prob_csv = tmp_path / "binary_probs.csv"
    prob_csv.write_text(
        "label,prob\n1,0.9\n0,0.2\ntrue,0.75\nfalse,0.1\n",
        encoding="utf-8",
    )
    ds = load_dataset(prob_csv)
    assert ds.mode == "binary"
    assert ds.input_type == "probabilities"
    assert ds.n_samples == 4
    assert ds.labels == (1, 0, 1, 0)
    assert ds.positive_probabilities == pytest.approx((0.9, 0.2, 0.75, 0.1))
    assert ds.logits is None

    logit_csv = tmp_path / "binary_logits.csv"
    logit_csv.write_text(
        "y_true,logit\n1,2.0\n0,-1.5\n",
        encoding="utf-8",
    )
    ds_logit = load_dataset(logit_csv)
    assert ds_logit.mode == "binary"
    assert ds_logit.input_type == "logits"
    assert ds_logit.logits == ((0.0, 2.0), (0.0, -1.5))
    assert ds_logit.positive_probabilities == pytest.approx((sigmoid(2.0), sigmoid(-1.5)))


def test_load_multiclass_csv_probabilities_and_logits(tmp_path: Path) -> None:
    mc_csv = tmp_path / "mc.csv"
    mc_csv.write_text(
        "label,prob_cat,prob_dog,prob_bird\ncat,0.7,0.2,0.1\ndog,0.1,0.8,0.1\n2,0.05,0.15,0.8\n",
        encoding="utf-8",
    )
    ds = load_dataset(mc_csv)
    assert ds.mode == "multiclass"
    assert ds.class_names == ("cat", "dog", "bird")
    assert ds.labels == (0, 1, 2)
    assert ds.n_classes == 3

    mc_logits = tmp_path / "mc_logits.csv"
    mc_logits.write_text(
        "label,logit_a,logit_b,logit_c\na,2.0,0.5,-1.0\nc,-0.5,0.2,1.8\n",
        encoding="utf-8",
    )
    ds_l = load_dataset(mc_logits)
    assert ds_l.mode == "multiclass"
    assert ds_l.input_type == "logits"
    assert ds_l.class_names == ("a", "b", "c")
    assert ds_l.probabilities[0] == pytest.approx(softmax([2.0, 0.5, -1.0]))


def test_load_jsonl_scalar_list_and_dict_schemas(tmp_path: Path) -> None:
    scalar_path = tmp_path / "scalar.jsonl"
    scalar_path.write_text(
        '{"label": 1, "prob": 0.8}\n{"label": 0, "prob": 0.3}\n',
        encoding="utf-8",
    )
    ds_scalar = load_dataset(scalar_path)
    assert ds_scalar.mode == "binary"
    assert ds_scalar.positive_probabilities == pytest.approx((0.8, 0.3))

    list_path = tmp_path / "list.jsonl"
    list_path.write_text(
        '{"label": 0, "logits": [2.0, 0.5, -0.5]}\n{"label": 2, "logits": [-1.0, 0.0, 3.0]}\n',
        encoding="utf-8",
    )
    ds_list = load_dataset(list_path)
    assert ds_list.mode == "multiclass"
    assert ds_list.input_type == "logits"
    assert ds_list.labels == (0, 2)

    dict_path = tmp_path / "dict.jsonl"
    dict_path.write_text(
        '{"label": "red", "probs": {"red": 0.6, "green": 0.3, "blue": 0.1}}\n'
        '{"label": "blue", "probs": {"red": 0.1, "green": 0.2, "blue": 0.7}}\n',
        encoding="utf-8",
    )
    ds_dict = load_dataset(dict_path)
    assert ds_dict.class_names == ("red", "green", "blue")
    assert ds_dict.labels == (0, 2)


def test_normalize_flag_and_strict_simplex_validation() -> None:
    raw = "label,prob_a,prob_b,prob_c\na,0.6,0.3,0.3\n"
    with pytest.raises(DatasetError, match="probabilities sum to"):
        load_dataset(io.StringIO(raw), fmt="csv")

    ds = load_dataset(io.StringIO(raw), fmt="csv", normalize=True)
    assert sum(ds.probabilities[0]) == pytest.approx(1.0)
    assert ds.probabilities[0] == pytest.approx((0.5, 0.25, 0.25))


@pytest.mark.parametrize(
    ("content", "fmt", "match"),
    [
        ("", "csv", "empty"),
        ("label,prob\n1,1.5\n", "csv", "outside"),
        ("label,prob\n1,nan\n", "csv", "finite"),
        ("label,prob\nmaybe,0.5\n", "csv", "invalid binary label"),
        ("a,b\n1,0.5\n", "csv", "Could not detect label"),
        ("{bad json}\n", "jsonl", "invalid JSON"),
        ('{"label": 1, "probs": [0.5]}\n', "jsonl", "at least 2"),
    ],
)
def test_malformed_inputs_raise_dataset_error(content: str, fmt: str, match: str) -> None:
    with pytest.raises(DatasetError, match=match):
        load_dataset(io.StringIO(content), fmt=fmt)


def test_missing_file_raises_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_write_and_reload_roundtrip(tmp_path: Path) -> None:
    src = io.StringIO(
        "label,prob_cat,prob_dog,prob_bird\ncat,0.75,0.15,0.10\nbird,0.05,0.20,0.75\n"
    )
    ds = load_dataset(src, fmt="csv")

    out_csv = tmp_path / "out.csv"
    write_dataset(ds, out_csv)
    reloaded_csv = load_dataset(out_csv)
    assert reloaded_csv.class_names == ds.class_names
    assert reloaded_csv.labels == ds.labels
    for a, b in zip(reloaded_csv.probabilities, ds.probabilities, strict=True):
        assert a == pytest.approx(b, abs=1e-6)

    out_jsonl = tmp_path / "out.jsonl"
    write_dataset(ds, out_jsonl)
    reloaded_jsonl = load_dataset(out_jsonl)
    assert reloaded_jsonl.class_names == ds.class_names
    assert reloaded_jsonl.labels == ds.labels
    for a, b in zip(reloaded_jsonl.probabilities, ds.probabilities, strict=True):
        assert a == pytest.approx(b, abs=1e-6)
