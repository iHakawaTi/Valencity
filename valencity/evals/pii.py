"""A labelled, synthetic PII benchmark and a precision / recall scorer.

Every value is generated, so nothing real is stored in the repo. The set
mixes true PII with look-alikes that a good detector must skip: card-shaped
numbers that fail Luhn, IBANs with wrong check digits, order and invoice
numbers, timestamps and version strings.

Run it::

    python -m valencity.evals.pii                      # print the scores
    python -m valencity.evals.pii --compare            # with vs without checksums
    python -m valencity.evals.pii --thresholds evals/pii_thresholds.json

With ``--thresholds`` the command exits with status 1 when any score falls
below its floor, which is how CI catches a detector regression.
"""

import argparse
import json
import random
import string
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from valencity.pii.detector import PIIDetector
from valencity.pii.patterns import PIIType
from valencity.pii.validators import IBAN_LENGTHS, luhn_valid

EVAL_TYPES: Tuple[PIIType, ...] = (
    PIIType.EMAIL,
    PIIType.PHONE,
    PIIType.SSN,
    PIIType.CREDIT_CARD,
    PIIType.IBAN,
    PIIType.IP_ADDRESS,
    PIIType.API_KEY,
)

Span = Tuple[PIIType, int, int]


@dataclass
class Sample:
    text: str
    spans: List[Span] = field(default_factory=list)


@dataclass
class TypeScore:
    pii_type: PIIType
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


# --------------------------------------------------------------- generators

FIRST = ["omar", "lina", "sara", "yousef", "maya", "adam", "noor", "james", "emily", "li"]
LAST = ["haddad", "khalil", "smith", "nasser", "garcia", "chen", "farouk", "brown"]
DOMAINS = ["example.com", "mail.test", "corp.example.org", "uni.edu.jo", "co.example.ae"]


def _luhn_complete(prefix: str, length: int, rng: random.Random) -> str:
    body = prefix + "".join(rng.choice(string.digits) for _ in range(length - len(prefix) - 1))
    for d in string.digits:
        if luhn_valid(body + d):
            return body + d
    raise AssertionError("unreachable")


def _group4(s: str) -> str:
    return " ".join(s[i:i + 4] for i in range(0, len(s), 4))


def _email(rng: random.Random) -> str:
    sep = rng.choice([".", "_", ""])
    return f"{rng.choice(FIRST)}{sep}{rng.choice(LAST)}{rng.randint(1, 99)}@{rng.choice(DOMAINS)}"


def _phone(rng: random.Random) -> str:
    n = lambda k: "".join(rng.choice(string.digits) for _ in range(k))  # noqa: E731
    return rng.choice([
        f"({rng.randint(201, 989)}) {rng.randint(200, 999)}-{n(4)}",
        f"{rng.randint(201, 989)}-{rng.randint(200, 999)}-{n(4)}",
        f"+1 {rng.randint(201, 989)} {rng.randint(200, 999)} {n(4)}",
        f"+962 7{rng.choice('789')} {n(3)} {n(4)}",
        f"+966 5{rng.randint(0, 9)} {n(3)} {n(4)}",
        f"+971 5{rng.randint(0, 8)} {n(3)} {n(4)}",
    ])


def _ssn(rng: random.Random) -> str:
    area = rng.choice([a for a in range(1, 900) if a != 666])
    return f"{area:03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"


def _card(rng: random.Random) -> str:
    kind = rng.choice(["visa", "mc", "amex"])
    if kind == "amex":
        num = _luhn_complete(rng.choice(["34", "37"]), 15, rng)
        return rng.choice([num, f"{num[:4]} {num[4:10]} {num[10:]}"])
    num = _luhn_complete("4" if kind == "visa" else str(rng.randint(51, 55)), 16, rng)
    return rng.choice([num, _group4(num), num[:4] + "-" + num[4:8] + "-" + num[8:12] + "-" + num[12:]])


def _iban_check(country: str, bban: str) -> str:
    rearranged = bban + country + "00"
    numeric = int("".join(str(int(c, 36)) for c in rearranged))
    return f"{98 - numeric % 97:02d}"


def _iban(rng: random.Random, valid: bool = True) -> str:
    country = rng.choice(["JO", "SA", "AE", "GB", "DE", "QA", "KW"])
    length = IBAN_LENGTHS[country]
    if country in ("JO", "GB", "QA", "KW"):
        bban = "".join(rng.choice(string.ascii_uppercase) for _ in range(4))
        bban += "".join(rng.choice(string.digits) for _ in range(length - 8))
    else:
        bban = "".join(rng.choice(string.digits) for _ in range(length - 4))
    check = _iban_check(country, bban)
    if not valid:
        check = f"{(int(check) + rng.randint(1, 50)) % 100:02d}"
    iban = country + check + bban
    return rng.choice([iban, _group4(iban), iban.lower()])


def _ip(rng: random.Random) -> str:
    return ".".join(str(rng.randint(1, 254)) for _ in range(4))


def _api_key(rng: random.Random) -> str:
    up = string.ascii_uppercase + string.digits
    al = string.ascii_letters + string.digits
    return rng.choice([
        "AKIA" + "".join(rng.choice(up) for _ in range(16)),
        "ghp_" + "".join(rng.choice(al) for _ in range(36)),
        "sk_live_" + "".join(rng.choice(al) for _ in range(28)),
    ])


GENERATORS = {
    PIIType.EMAIL: _email,
    PIIType.PHONE: _phone,
    PIIType.SSN: _ssn,
    PIIType.CREDIT_CARD: _card,
    PIIType.IBAN: _iban,
    PIIType.IP_ADDRESS: _ip,
    PIIType.API_KEY: _api_key,
}

TEMPLATES = {
    PIIType.EMAIL: ["Please reply to {} by Friday.", "Contact: {}", "cc {} on the thread"],
    PIIType.PHONE: ["Call me on {} after 5pm.", "Mobile: {}", "whatsapp {} if urgent"],
    PIIType.SSN: ["SSN on file: {}", "Applicant social security number {}."],
    PIIType.CREDIT_CARD: ["Charge card {} for the renewal.", "Paid with {} yesterday"],
    PIIType.IBAN: ["Transfer the deposit to IBAN {}.", "Beneficiary account: {}"],
    PIIType.IP_ADDRESS: ["Login from {} was blocked.", "client_ip={} status=403"],
    PIIType.API_KEY: ["Rotate the leaked key {} today.", "export TOKEN={}"],
}


def _bad_card(rng: random.Random) -> str:
    num = _luhn_complete("4", 16, rng)
    bad = num[:-1] + str((int(num[-1]) + rng.randint(1, 9)) % 10)
    return rng.choice([bad, _group4(bad)])


def _lookalike(rng: random.Random) -> str:
    d = lambda k: "".join(rng.choice(string.digits) for _ in range(k))  # noqa: E731
    return rng.choice([
        f"Order ORD-{d(8)} has shipped.",
        f"Invoice INV-2026-{d(6)} is attached.",
        f"Reference number {_bad_card(rng)} on the old statement.",
        f"The IBAN {_iban(rng, valid=False)} was rejected by the bank.",
        f"Build finished at 2026-0{rng.randint(1, 9)}-1{rng.randint(0, 9)} 14:{d(2)[0]}2:09.",
        f"Upgrade to v{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 9)} first.",
        f"Total due: ${rng.randint(1, 9)},{d(3)}.00",
        f"Room {rng.randint(100, 999)}, floor {rng.randint(1, 30)}.",
        f"SKU {d(4)}-{d(2)} is out of stock.",
        "Meeting notes: nothing sensitive here.",
        # Known hard cases: a bare 10-digit order number reads like a phone
        # number and a 4-part build number reads like an IP address. Regex
        # alone cannot tell them apart; they keep the scores honest.
        f"Order number {rng.randint(1, 9)}{d(9)} is confirmed.",
        f"Running build {rng.randint(1, 20)}.{rng.randint(0, 9)}.{rng.randint(0, 40)}.{rng.randint(1, 300)}.",
    ])


def generate_benchmark(n: int = 400, seed: int = 7) -> List[Sample]:
    """Build ``n`` labelled samples. The same seed always gives the same set."""
    rng = random.Random(seed)
    samples: List[Sample] = []
    for _ in range(n):
        parts: List[Tuple[str, Optional[PIIType]]] = []
        for _ in range(rng.randint(1, 3)):
            if rng.random() < 0.35:
                parts.append((_lookalike(rng), None))
            else:
                t = rng.choice(EVAL_TYPES)
                value = GENERATORS[t](rng)
                tpl = rng.choice(TEMPLATES[t])
                before, after = tpl.split("{}")
                parts += [(before, None), (value, t), (after, None)]
            parts.append((" ", None))
        text, spans, pos = "", [], 0
        for chunk, t in parts:
            if t is not None:
                spans.append((t, pos, pos + len(chunk)))
            text += chunk
            pos += len(chunk)
        samples.append(Sample(text=text.strip(), spans=spans))
    return samples


# ------------------------------------------------------------------ scoring

def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def evaluate(
    detector: Optional[PIIDetector] = None,
    samples: Optional[Sequence[Sample]] = None,
) -> Dict[PIIType, TypeScore]:
    """Score a detector on the benchmark, per PII type.

    A prediction counts as correct when it has the right type and covers at
    least half of a labelled span. Predictions of types that the benchmark
    does not label (dates, passports, medical codes) are not scored.
    """
    detector = detector or PIIDetector()
    samples = samples if samples is not None else generate_benchmark()
    scores = {t: TypeScore(t) for t in EVAL_TYPES}
    for s in samples:
        preds = [m for m in detector.scan_text(s.text) if m.pii_type in scores]
        used = set()
        for gt, gs, ge in s.spans:
            hit = None
            for i, m in enumerate(preds):
                if i in used or m.pii_type != gt:
                    continue
                if _overlap((m.start, m.end), (gs, ge)) * 2 >= ge - gs:
                    hit = i
                    break
            if hit is None:
                scores[gt].fn += 1
            else:
                used.add(hit)
                scores[gt].tp += 1
        for i, m in enumerate(preds):
            if i not in used:
                scores[m.pii_type].fp += 1
    return scores


def _micro(scores: Dict[PIIType, TypeScore]) -> TypeScore:
    total = TypeScore(PIIType.EMAIL)
    for sc in scores.values():
        total.tp += sc.tp
        total.fp += sc.fp
        total.fn += sc.fn
    return total


def to_markdown(scores: Dict[PIIType, TypeScore], title: str) -> str:
    lines = [f"### {title}", "", "| Type | Precision | Recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for t, sc in scores.items():
        lines.append(f"| {t.value} | {sc.precision:.3f} | {sc.recall:.3f} | {sc.f1:.3f} | {sc.tp} | {sc.fp} | {sc.fn} |")
    m = _micro(scores)
    lines.append(f"| **all** | **{m.precision:.3f}** | **{m.recall:.3f}** | **{m.f1:.3f}** | {m.tp} | {m.fp} | {m.fn} |")
    return "\n".join(lines) + "\n"


def check_thresholds(scores: Dict[PIIType, TypeScore], thresholds: Dict[str, Dict[str, float]]) -> List[str]:
    """Return one message per score that is below its floor."""
    failures = []
    for metric in ("precision", "recall", "f1"):
        for type_name, floor in thresholds.get(f"min_{metric}", {}).items():
            if type_name.startswith("_"):
                continue
            sc = scores.get(PIIType(type_name)) if type_name != "all" else _micro(scores)
            if sc is None:
                failures.append(f"unknown type in thresholds: {type_name}")
                continue
            value = getattr(sc, metric)
            if value + 1e-9 < floor:
                failures.append(f"{type_name} {metric} {value:.3f} is below {floor:.3f}")
    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Score Valencity's PII detector on a labelled benchmark.")
    ap.add_argument("--n", type=int, default=400, help="number of samples (default 400)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--thresholds", help="JSON file with min_precision / min_recall / min_f1")
    ap.add_argument("--compare", action="store_true", help="also score with checksums turned off")
    ap.add_argument("--summary", help="append a Markdown report to this file (e.g. $GITHUB_STEP_SUMMARY)")
    ap.add_argument("--json", dest="json_out", help="write the scores as JSON to this file")
    args = ap.parse_args(argv)

    samples = generate_benchmark(args.n, args.seed)
    scores = evaluate(PIIDetector(), samples)
    report = to_markdown(scores, f"PII detector, {len(samples)} samples (seed {args.seed})")
    if args.compare:
        raw = evaluate(PIIDetector(validate=False, resolve_overlaps=False), samples)
        report += "\n" + to_markdown(raw, "Same set, regex only (no checksums, no overlap handling)")

    failures: List[str] = []
    if args.thresholds:
        with open(args.thresholds) as fh:
            failures = check_thresholds(scores, json.load(fh))
        report += "\n" + ("**Thresholds:** all met ✅\n" if not failures else
                          "**Thresholds failed:**\n" + "".join(f"- {f}\n" for f in failures))

    print(report)
    if args.summary:
        with open(args.summary, "a") as fh:
            fh.write(report + "\n")
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump({t.value: sc.as_dict() for t, sc in scores.items()}, fh, indent=2)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
