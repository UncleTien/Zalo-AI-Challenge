"""ASR error metrics and domain-oriented error categorization."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


_NUMBER_RE = re.compile(r"\d|\b(?:một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười)\b", re.I)
_MONEY_RE = re.compile(r"\d[\d.,]*\s*(?:đ|đồng|vnd|triệu|nghìn|ngàn|k)\b|\b(?:tiền|giá)\b", re.I)
_DATE_RE = re.compile(r"\b(?:\d{1,2}[/-])?\d{1,2}[/-]\d{2,4}\b|\b(?:hôm nay|ngày mai|ngày kia|mai)\b", re.I)
_PHONE_RE = re.compile(r"(?:\+?84|0)\s?\d(?:[\s.-]?\d){8,10}")


@dataclass(frozen=True)
class ErrorReport:
    cer: float
    wer: float
    categories: dict[str, bool]
    predicted: str
    gold: str


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    return " ".join(text.split())


def _edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, token in enumerate(left, start=1):
        current = [i]
        for j, other in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (token != other)))
        previous = current
    return previous[-1]


def _rate(predicted: list[str], gold: list[str]) -> float:
    if not gold:
        return 0.0 if not predicted else 1.0
    return _edit_distance(predicted, gold) / len(gold)


def categorize_asr_errors(predicted: str, gold: str) -> ErrorReport:
    """Return CER/WER and whether each important domain appears in the gold text."""

    pred = _normalize(predicted)
    truth = _normalize(gold)
    categories = {
        "proper_name": False,
        "money": bool(_MONEY_RE.search(truth)),
        "date_time": bool(_DATE_RE.search(truth)),
        "location": False,
        "phone_number": bool(_PHONE_RE.search(truth)),
    }
    # Proper names and locations need a labeled NER model to be reliable; use a
    # conservative signal for capitalized multi-token spans in the gold text.
    categories["proper_name"] = bool(re.search(r"\b[A-ZÀ-Ỵ][\wÀ-Ỵ]+\s+[A-ZÀ-Ỵ][\wÀ-Ỵ]+", gold))
    categories["location"] = bool(re.search(r"\b(?:Hà Nội|Đà Nẵng|TP\.?HCM|Hồ Chí Minh|Huế)\b", gold, re.I))
    return ErrorReport(
        cer=_rate(list(pred.replace(" ", "")), list(truth.replace(" ", ""))),
        wer=_rate(pred.split(), truth.split()),
        categories=categories,
        predicted=pred,
        gold=truth,
    )
