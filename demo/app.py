"""Glue between the demo page and Valencity, run in the browser by Pyodide."""

import io
import json
import logging

import numpy as np
import pandas as pd

from valencity.pii import PIIDetector, PIIMasker
from valencity.validation import DataQualityChecker, DriftDetector

logging.disable(logging.CRITICAL)

_df = None


def _sample() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 240
    first = ["Lina", "Omar", "Sara", "Yousef", "Maya", "Khaled", "Noor", "Adam", "Rana", "Zaid"]
    last = ["Haddad", "Nasser", "Saleh", "Khoury", "Aziz", "Mansour"]
    names = [f"{rng.choice(first)} {rng.choice(last)}" for _ in range(n)]
    emails = [nm.lower().replace(" ", ".") + f"{i}@example.com" for i, nm in enumerate(names)]
    phones = [f"+1 555-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}" for _ in range(n)]
    half = n // 2
    # Second half drifts: older customers, higher spend, a new city appears
    age = np.concatenate([rng.normal(31, 6, half), rng.normal(41, 7, n - half)]).round()
    spend = np.concatenate([rng.gamma(2.0, 40, half), rng.gamma(2.0, 85, n - half)]).round(2)
    city = np.concatenate([
        rng.choice(["Amman", "Dubai", "Riyadh"], half),
        rng.choice(["Amman", "Dubai", "Riyadh", "Doha"], n - half, p=[0.2, 0.2, 0.2, 0.4]),
    ])
    df = pd.DataFrame({
        "customer": names, "email": emails, "phone": phones,
        "age": age, "monthly_spend": spend, "city": city,
    })
    df.loc[rng.choice(n, 12, replace=False), "monthly_spend"] = np.nan
    df = pd.concat([df, df.iloc[[3, 17, 40]]], ignore_index=True)  # a few duplicate rows
    return df


def _clean(v):
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v if isinstance(v, (int, str, bool)) else str(v)


def _preview(df: pd.DataFrame, rows: int = 8) -> dict:
    head = df.head(rows)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[_clean(v) for v in r] for r in head.itertuples(index=False)],
    }


def load_sample() -> str:
    global _df
    _df = _sample()
    return json.dumps({"name": "sample customers.csv", "shape": list(_df.shape), "preview": _preview(_df)})


def load_csv(text: str, name: str) -> str:
    global _df
    _df = pd.read_csv(io.StringIO(text))
    if _df.empty:
        raise ValueError("The file has no rows.")
    return json.dumps({"name": name, "shape": list(_df.shape), "preview": _preview(_df)})


def run_pii(strategy: str = "partial") -> str:
    report = PIIDetector().scan_dataframe(_df)
    cols = []
    for name, r in report.columns_with_pii.items():
        cols.append({
            "column": str(name),
            "types": [t.value if hasattr(t, "value") else str(t) for t in r.pii_types_found],
            "rows": int(r.rows_with_pii),
            "percent": round(float(r.pii_percentage), 1),
        })
    masked = PIIMasker(strategy=strategy).mask_dataframe(_df)
    return json.dumps({
        "has_pii": bool(report.has_pii),
        "scanned": int(report.scanned_columns),
        "columns": cols,
        "masked": _preview(masked),
    })


def run_quality() -> str:
    report = DataQualityChecker().full_report(_df)
    checks = []
    for c in report.checks:
        status = getattr(c.status, "value", c.status)
        checks.append({
            "check": str(getattr(c.check_type, "value", c.check_type)),
            "column": _clean(getattr(c, "column", None)),
            "status": str(status).lower(),
            "message": str(getattr(c, "message", "")),
        })
    return json.dumps({
        "passed": bool(report.passed),
        "rows": int(report.total_rows),
        "cols": int(report.total_columns),
        "checks": checks,
    })


def run_drift(method: str = "ks_test") -> str:
    # Identifier-like text columns (names, emails) are unique per row, so
    # comparing their distributions says nothing; leave them out.
    skipped = [
        str(c) for c in _df.columns
        if not pd.api.types.is_numeric_dtype(_df[c]) and _df[c].nunique() > 0.2 * len(_df)
    ]
    data = _df.drop(columns=skipped)
    if data.shape[1] == 0:
        raise ValueError("No columns suitable for drift checks.")
    half = len(data) // 2
    ref, cur = data.iloc[:half], data.iloc[half:]
    detector = DriftDetector(method=method)
    detector.fit(reference_df=ref)
    report = detector.detect(current_df=cur)
    cols = []
    for r in report.columns.values():
        status = getattr(r.status, "value", r.status)
        cols.append({
            "column": str(r.column),
            "method": str(getattr(r.method, "value", r.method)),
            "statistic": _clean(r.statistic),
            "p_value": _clean(r.p_value),
            "status": str(status),
            "message": str(r.message),
        })
    return json.dumps({
        "has_drift": bool(report.has_drift),
        "drifted": [str(c) for c in report.drifted_columns],
        "reference_rows": int(len(ref)),
        "current_rows": int(len(cur)),
        "skipped": skipped,
        "columns": cols,
    })
