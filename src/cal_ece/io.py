"""Numerical transforms and CSV/JSONL dataset I/O for classifier predictions."""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from cal_ece.models import DatasetError, InputType, Mode, PredictionDataset

_LABEL_CANDIDATES = ("label", "y_true", "target", "actual", "y", "class")
_SINGLE_PROB_CANDIDATES = ("prob", "probability", "p", "y_prob", "score", "confidence")
_SINGLE_LOGIT_CANDIDATES = ("logit", "z", "raw_score")
_PROB_PREFIXES = ("prob_", "p_", "probability_")
_LOGIT_PREFIXES = ("logit_", "z_")
_PROB_TOLERANCE = 1e-6
_SIMPLEX_TOLERANCE = 1e-3


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def softmax(logits: Sequence[float]) -> tuple[float, ...]:
    """Numerically stable softmax over a sequence of logits."""
    if not logits:
        raise ValueError("logits must be non-empty")
    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    total = sum(exps)
    return tuple(v / total for v in exps)


def log_softmax(logits: Sequence[float]) -> tuple[float, ...]:
    """Numerically stable log-softmax over a sequence of logits."""
    if not logits:
        raise ValueError("logits must be non-empty")
    max_z = max(logits)
    shifted = [z - max_z for z in logits]
    lse = max_z + math.log(sum(math.exp(v) for v in shifted))
    return tuple(z - lse for z in logits)


def _parse_float(raw: Any, field_name: str, row_num: int) -> float:
    if isinstance(raw, bool):
        raise DatasetError(f"Row {row_num}: field '{field_name}' must be numeric, got boolean")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise DatasetError(
            f"Row {row_num}: field '{field_name}' is not a valid float: {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise DatasetError(f"Row {row_num}: field '{field_name}' must be finite, got {raw!r}")
    return value


def _validate_prob_scalar(value: float, row_num: int) -> float:
    if value < -_PROB_TOLERANCE or value > 1.0 + _PROB_TOLERANCE:
        raise DatasetError(f"Row {row_num}: probability {value!r} is outside [0, 1]")
    return min(1.0, max(0.0, value))


def _validate_prob_vector(
    values: Sequence[float],
    row_num: int,
    *,
    normalize: bool,
) -> tuple[float, ...]:
    if len(values) < 2:
        raise DatasetError(f"Row {row_num}: expected at least 2 probability columns")
    clamped: list[float] = []
    for idx, value in enumerate(values):
        if value < -_PROB_TOLERANCE:
            raise DatasetError(f"Row {row_num}: probability at index {idx} is negative ({value!r})")
        if not normalize and value > 1.0 + _PROB_TOLERANCE:
            raise DatasetError(f"Row {row_num}: probability at index {idx} exceeds 1.0 ({value!r})")
        clamped.append(max(0.0, value))
    total = sum(clamped)
    if total <= 0.0:
        raise DatasetError(f"Row {row_num}: probability vector sums to 0")
    if normalize:
        return tuple(v / total for v in clamped)
    if abs(total - 1.0) > _SIMPLEX_TOLERANCE:
        raise DatasetError(
            f"Row {row_num}: probabilities sum to {total:.6f} (expected 1.0 within "
            f"{_SIMPLEX_TOLERANCE}; pass normalize=True / --normalize to renormalize)"
        )
    return tuple(v / total for v in clamped)


def _parse_binary_label(raw: Any, row_num: int) -> int:
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int) and raw in (0, 1):
        return raw
    if isinstance(raw, float) and raw in (0.0, 1.0):
        return int(raw)
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "pos", "positive"):
        return 1
    if text in ("0", "false", "no", "neg", "negative"):
        return 0
    raise DatasetError(f"Row {row_num}: invalid binary label {raw!r} (expected 0/1 or true/false)")


def _parse_class_label(raw: Any, class_names: tuple[str, ...], row_num: int) -> int:
    if isinstance(raw, bool):
        if len(class_names) == 2:
            return 1 if raw else 0
        raise DatasetError(f"Row {row_num}: boolean label invalid for {len(class_names)} classes")
    if isinstance(raw, int):
        if 0 <= raw < len(class_names):
            return raw
        raise DatasetError(
            f"Row {row_num}: integer label {raw} out of range [0, {len(class_names) - 1}]"
        )
    if isinstance(raw, float) and raw.is_integer():
        idx = int(raw)
        if 0 <= idx < len(class_names):
            return idx
        raise DatasetError(
            f"Row {row_num}: numeric label {raw} out of range [0, {len(class_names) - 1}]"
        )
    text = str(raw).strip()
    if text in class_names:
        return class_names.index(text)
    lower_map = {name.lower(): idx for idx, name in enumerate(class_names)}
    if text.lower() in lower_map:
        return lower_map[text.lower()]
    try:
        idx = int(text)
    except ValueError:
        idx = -1
    if 0 <= idx < len(class_names):
        return idx
    if len(class_names) == 2:
        try:
            return _parse_binary_label(text, row_num)
        except DatasetError:
            pass
    raise DatasetError(
        f"Row {row_num}: label {raw!r} does not match class names {list(class_names)} "
        f"or indices 0..{len(class_names) - 1}"
    )


def _derive_class_names(columns: Sequence[str], prefixes: tuple[str, ...]) -> tuple[str, ...]:
    stripped: list[str] = []
    for col in columns:
        name = col
        for prefix in prefixes:
            if col.lower().startswith(prefix) and len(col) > len(prefix):
                name = col[len(prefix) :]
                break
        stripped.append(name)
    if len(set(stripped)) == len(stripped):
        return tuple(stripped)
    return tuple(columns)


def _detect_format(source: Path | str | TextIO, fmt: str | None, content: str) -> str:
    if fmt is not None:
        normalized = fmt.strip().lower()
        if normalized not in ("csv", "jsonl"):
            raise DatasetError(f"Unsupported format {fmt!r}; expected 'csv' or 'jsonl'")
        return normalized
    if isinstance(source, (Path, str)) and str(source) != "-":
        suffix = Path(source).suffix.lower()
        if suffix in (".jsonl", ".ndjson"):
            return "jsonl"
        if suffix in (".csv", ".tsv"):
            return "csv"
    stripped = content.lstrip()
    if stripped.startswith("{"):
        return "jsonl"
    return "csv"


def _resolve_csv_columns(
    fieldnames: Sequence[str],
    *,
    label_col: str | None,
    prob_cols: Sequence[str] | None,
    logit_cols: Sequence[str] | None,
) -> tuple[str, InputType, tuple[str, ...]]:
    if prob_cols and logit_cols:
        raise DatasetError("Specify either prob_cols or logit_cols, not both")

    lower_lookup = {name.lower(): name for name in fieldnames}

    if label_col is not None:
        if label_col not in fieldnames:
            raise DatasetError(f"Label column {label_col!r} not found in header {list(fieldnames)}")
        resolved_label = label_col
    else:
        resolved_label = ""
        for candidate in _LABEL_CANDIDATES:
            if candidate in lower_lookup:
                resolved_label = lower_lookup[candidate]
                break
        if not resolved_label:
            raise DatasetError(
                f"Could not detect label column in header {list(fieldnames)}; "
                f"expected one of {_LABEL_CANDIDATES} or pass --label-col"
            )

    if prob_cols:
        missing = [c for c in prob_cols if c not in fieldnames]
        if missing:
            raise DatasetError(f"Probability columns not found in header: {missing}")
        return resolved_label, "probabilities", tuple(prob_cols)

    if logit_cols:
        missing = [c for c in logit_cols if c not in fieldnames]
        if missing:
            raise DatasetError(f"Logit columns not found in header: {missing}")
        return resolved_label, "logits", tuple(logit_cols)

    remaining = [c for c in fieldnames if c != resolved_label]
    prefixed_probs = [c for c in remaining if any(c.lower().startswith(p) for p in _PROB_PREFIXES)]
    if len(prefixed_probs) >= 2:
        return resolved_label, "probabilities", tuple(prefixed_probs)

    prefixed_logits = [
        c for c in remaining if any(c.lower().startswith(p) for p in _LOGIT_PREFIXES)
    ]
    if len(prefixed_logits) >= 2:
        return resolved_label, "logits", tuple(prefixed_logits)

    for candidate in _SINGLE_PROB_CANDIDATES:
        if candidate in lower_lookup and lower_lookup[candidate] != resolved_label:
            return resolved_label, "probabilities", (lower_lookup[candidate],)

    for candidate in _SINGLE_LOGIT_CANDIDATES:
        if candidate in lower_lookup and lower_lookup[candidate] != resolved_label:
            return resolved_label, "logits", (lower_lookup[candidate],)

    if len(prefixed_probs) == 1:
        return resolved_label, "probabilities", (prefixed_probs[0],)
    if len(prefixed_logits) == 1:
        return resolved_label, "logits", (prefixed_logits[0],)

    raise DatasetError(
        f"Could not detect probability or logit columns in header {list(fieldnames)}; "
        "pass --prob-cols or --logit-cols explicitly"
    )


def _load_csv_text(
    content: str,
    *,
    label_col: str | None,
    prob_cols: Sequence[str] | None,
    logit_cols: Sequence[str] | None,
    normalize: bool,
) -> PredictionDataset:
    stream = io.StringIO(content)
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        raise DatasetError("CSV input is empty or missing a header row")

    fieldnames = [name.strip() for name in reader.fieldnames if name is not None]
    reader.fieldnames = fieldnames

    resolved_label, input_type, value_cols = _resolve_csv_columns(
        fieldnames,
        label_col=label_col,
        prob_cols=prob_cols,
        logit_cols=logit_cols,
    )

    is_single_col = len(value_cols) == 1
    if is_single_col:
        mode: Mode = "binary"
        class_names: tuple[str, ...] = ("0", "1")
    else:
        mode = "binary" if len(value_cols) == 2 else "multiclass"
        prefixes = _PROB_PREFIXES if input_type == "probabilities" else _LOGIT_PREFIXES
        class_names = _derive_class_names(value_cols, prefixes)

    labels: list[int] = []
    probabilities: list[tuple[float, ...]] = []
    logits_list: list[tuple[float, ...]] = []

    for row_idx, row in enumerate(reader, start=2):
        if row is None or all((v is None or str(v).strip() == "") for v in row.values()):
            continue
        raw_label = row.get(resolved_label)
        if raw_label is None or str(raw_label).strip() == "":
            raise DatasetError(f"Row {row_idx}: missing label value in column '{resolved_label}'")

        if is_single_col:
            label = _parse_binary_label(raw_label, row_idx)
            raw_val = row.get(value_cols[0])
            if raw_val is None or str(raw_val).strip() == "":
                raise DatasetError(f"Row {row_idx}: missing value in column '{value_cols[0]}'")
            val = _parse_float(raw_val, value_cols[0], row_idx)
            if input_type == "probabilities":
                p1 = _validate_prob_scalar(val, row_idx)
                probabilities.append((1.0 - p1, p1))
            else:
                p1 = sigmoid(val)
                probabilities.append((1.0 - p1, p1))
                logits_list.append((0.0, val))
        else:
            label = _parse_class_label(raw_label, class_names, row_idx)
            raw_vals: list[float] = []
            for col in value_cols:
                cell = row.get(col)
                if cell is None or str(cell).strip() == "":
                    raise DatasetError(f"Row {row_idx}: missing value in column '{col}'")
                raw_vals.append(_parse_float(cell, col, row_idx))
            if input_type == "probabilities":
                probabilities.append(_validate_prob_vector(raw_vals, row_idx, normalize=normalize))
            else:
                z_vec = tuple(raw_vals)
                logits_list.append(z_vec)
                probabilities.append(softmax(z_vec))

        labels.append(label)

    if not labels:
        raise DatasetError("CSV dataset contains zero prediction rows")

    return PredictionDataset(
        mode=mode,
        input_type=input_type,
        class_names=class_names,
        labels=tuple(labels),
        probabilities=tuple(probabilities),
        logits=tuple(logits_list) if input_type == "logits" else None,
    )


def _extract_jsonl_label(record: dict[str, Any], label_col: str | None, line_num: int) -> Any:
    if label_col is not None:
        if label_col not in record:
            raise DatasetError(f"Line {line_num}: missing label field '{label_col}'")
        return record[label_col]
    for key in _LABEL_CANDIDATES:
        if key in record:
            return record[key]
    raise DatasetError(
        f"Line {line_num}: missing label field (expected one of {_LABEL_CANDIDATES} or --label-col)"
    )


def _load_jsonl_text(
    content: str,
    *,
    label_col: str | None,
    normalize: bool,
) -> PredictionDataset:
    records: list[tuple[int, dict[str, Any]]] = []
    for line_num, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"Line {line_num}: invalid JSON: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise DatasetError(
                f"Line {line_num}: expected JSON object, got {type(parsed).__name__}"
            )
        records.append((line_num, parsed))

    if not records:
        raise DatasetError("JSONL dataset contains zero records")

    first_line, first = records[0]
    input_type: InputType
    container_kind: str  # "scalar", "list", "dict"
    value_key: str

    if any(k in first for k in ("logits", "logit", "z")):
        input_type = "logits"
        for k in ("logits", "logit", "z"):
            if k in first:
                value_key = k
                break
        else:  # pragma: no cover
            raise DatasetError("Unable to resolve logit key")
    elif any(k in first for k in ("probs", "probabilities", "prob", "probability", "score", "p")):
        input_type = "probabilities"
        for k in ("probs", "probabilities", "prob", "probability", "score", "p"):
            if k in first:
                value_key = k
                break
        else:  # pragma: no cover
            raise DatasetError("Unable to resolve probability key")
    else:
        raise DatasetError(
            f"Line {first_line}: record missing probability/logit field "
            "(expected 'prob', 'probs', 'probabilities', 'logit', or 'logits')"
        )

    sample_val = first[value_key]
    if isinstance(sample_val, dict):
        container_kind = "dict"
        if len(sample_val) < 2:
            raise DatasetError(
                f"Line {first_line}: '{value_key}' dict must have at least 2 classes"
            )
        class_names = tuple(str(k) for k in sample_val.keys())
        mode: Mode = "binary" if len(class_names) == 2 else "multiclass"
    elif isinstance(sample_val, list):
        container_kind = "list"
        if len(sample_val) < 2:
            raise DatasetError(
                f"Line {first_line}: '{value_key}' list must have at least 2 classes"
            )
        class_names = tuple(str(i) for i in range(len(sample_val)))
        mode = "binary" if len(class_names) == 2 else "multiclass"
    else:
        container_kind = "scalar"
        class_names = ("0", "1")
        mode = "binary"

    labels: list[int] = []
    probabilities: list[tuple[float, ...]] = []
    logits_list: list[tuple[float, ...]] = []

    for line_num, record in records:
        raw_label = _extract_jsonl_label(record, label_col, line_num)
        if value_key not in record:
            raise DatasetError(f"Line {line_num}: missing field '{value_key}'")
        raw_val = record[value_key]

        if container_kind == "scalar":
            label = _parse_binary_label(raw_label, line_num)
            val = _parse_float(raw_val, value_key, line_num)
            if input_type == "probabilities":
                p1 = _validate_prob_scalar(val, line_num)
                probabilities.append((1.0 - p1, p1))
            else:
                p1 = sigmoid(val)
                probabilities.append((1.0 - p1, p1))
                logits_list.append((0.0, val))
        elif container_kind == "list":
            if not isinstance(raw_val, list) or len(raw_val) != len(class_names):
                raise DatasetError(
                    f"Line {line_num}: '{value_key}' must be a list of length {len(class_names)}"
                )
            label = _parse_class_label(raw_label, class_names, line_num)
            vec = [_parse_float(v, f"{value_key}[{i}]", line_num) for i, v in enumerate(raw_val)]
            if input_type == "probabilities":
                probabilities.append(_validate_prob_vector(vec, line_num, normalize=normalize))
            else:
                z_vec = tuple(vec)
                logits_list.append(z_vec)
                probabilities.append(softmax(z_vec))
        else:
            if not isinstance(raw_val, dict):
                raise DatasetError(f"Line {line_num}: '{value_key}' must be a JSON object")
            if set(str(k) for k in raw_val.keys()) != set(class_names):
                raise DatasetError(
                    f"Line {line_num}: '{value_key}' keys do not match expected classes "
                    f"{list(class_names)}"
                )
            label = _parse_class_label(raw_label, class_names, line_num)
            vec = [
                _parse_float(raw_val[name], f"{value_key}.{name}", line_num) for name in class_names
            ]
            if input_type == "probabilities":
                probabilities.append(_validate_prob_vector(vec, line_num, normalize=normalize))
            else:
                z_vec = tuple(vec)
                logits_list.append(z_vec)
                probabilities.append(softmax(z_vec))

        labels.append(label)

    return PredictionDataset(
        mode=mode,
        input_type=input_type,
        class_names=class_names,
        labels=tuple(labels),
        probabilities=tuple(probabilities),
        logits=tuple(logits_list) if input_type == "logits" else None,
    )


def load_dataset(
    source: Path | str | TextIO,
    *,
    fmt: str | None = None,
    label_col: str | None = None,
    prob_cols: Sequence[str] | None = None,
    logit_cols: Sequence[str] | None = None,
    normalize: bool = False,
) -> PredictionDataset:
    """Load and validate a binary or multiclass prediction dataset from CSV or JSONL."""
    if isinstance(source, (Path, str)):
        if str(source) == "-":
            content = sys.stdin.read()
        else:
            path = Path(source)
            if not path.exists():
                raise DatasetError(f"Input file not found: {path}")
            if not path.is_file():
                raise DatasetError(f"Input path is not a file: {path}")
            content = path.read_text(encoding="utf-8")
    else:
        content = source.read()

    if not content.strip():
        raise DatasetError("Input dataset is empty")

    detected_fmt = _detect_format(source, fmt, content)
    if detected_fmt == "jsonl":
        return _load_jsonl_text(content, label_col=label_col, normalize=normalize)
    return _load_csv_text(
        content,
        label_col=label_col,
        prob_cols=prob_cols,
        logit_cols=logit_cols,
        normalize=normalize,
    )


def write_dataset(
    dataset: PredictionDataset,
    target: Path | str | TextIO,
    *,
    fmt: str | None = None,
) -> None:
    """Write a PredictionDataset (typically calibrated probabilities) to CSV or JSONL."""
    resolved_fmt = fmt
    if resolved_fmt is None:
        if isinstance(target, (Path, str)) and str(target) != "-":
            suffix = Path(target).suffix.lower()
            resolved_fmt = "jsonl" if suffix in (".jsonl", ".ndjson") else "csv"
        else:
            resolved_fmt = "csv"
    resolved_fmt = resolved_fmt.strip().lower()
    if resolved_fmt not in ("csv", "jsonl"):
        raise DatasetError(f"Unsupported output format {resolved_fmt!r}; expected 'csv' or 'jsonl'")

    buffer = io.StringIO()
    if resolved_fmt == "jsonl":
        for label_idx, probs in zip(dataset.labels, dataset.probabilities, strict=True):
            if dataset.mode == "binary" and dataset.class_names == ("0", "1"):
                obj: dict[str, Any] = {"label": label_idx, "prob": round(probs[1], 8)}
            else:
                obj = {
                    "label": dataset.class_names[label_idx],
                    "probs": {
                        name: round(p, 8)
                        for name, p in zip(dataset.class_names, probs, strict=True)
                    },
                }
            buffer.write(json.dumps(obj) + "\n")
    else:
        writer = csv.writer(buffer, lineterminator="\n")
        if dataset.mode == "binary" and dataset.class_names == ("0", "1"):
            writer.writerow(["label", "prob"])
            for label_idx, probs in zip(dataset.labels, dataset.probabilities, strict=True):
                writer.writerow([label_idx, f"{probs[1]:.8f}"])
        else:
            writer.writerow(["label", *[f"prob_{name}" for name in dataset.class_names]])
            for label_idx, probs in zip(dataset.labels, dataset.probabilities, strict=True):
                writer.writerow([dataset.class_names[label_idx], *[f"{p:.8f}" for p in probs]])

    output_text = buffer.getvalue()
    if isinstance(target, (Path, str)):
        if str(target) == "-":
            sys.stdout.write(output_text)
        else:
            path = Path(target)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output_text, encoding="utf-8")
    else:
        target.write(output_text)
