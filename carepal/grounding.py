"""Verification layer: the model is not trusted, its output is checked.

This is deterministic validation, not a clinical interpretation engine. It
checks source grounding and basic structural consistency; it cannot prove
that a quoted phrase was understood correctly.
"""
from __future__ import annotations

import re
import unicodedata

from .schema import DailyReport, Extraction, Rejected, Vitals

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_PUNCT_EDGES = " \\t\\r\\n\\\"'“”‘’.,;:!?-–—()[]"
_NUM = re.compile(r"\\d+(?:[.,]\\d+)?")
# Words which explicitly negate the presence/measurement of a vital. These
# are intentionally conservative: uncertain language is left for a human.
_NEGATION_PATTERNS = (
    re.compile(r"\\b(?:no|not|without|never|denies|denied|absent)\\b", re.I),
    re.compile(r"(?:नहीं|नही|नहीं है|नही है|नहीं था|नही था|नहीं हुई|नही हुई)"),
    re.compile(r"\\b(?:nahi|nahin|nhi|nahi hai|nahin hai)\\b", re.I),
)


def normalise(text: str) -> str:
    """Normalise for comparison only (never for display)."""
    text = unicodedata.normalize("NFC", text).translate(_DEVANAGARI_DIGITS)
    text = text.casefold()
    text = re.sub(r"\\s+", " ", text)
    return text.strip(_PUNCT_EDGES)


def quote_in_note(quote: str, note: str) -> bool:
    q = normalise(quote)
    if len(q) < 2:
        return False
    return q in normalise(note)


def numbers_in(text: str) -> set[str]:
    t = unicodedata.normalize("NFC", text).translate(_DEVANAGARI_DIGITS)
    return {n.replace(",", ".") for n in _NUM.findall(t)}


def _has_negation(text: str) -> bool:
    return any(pattern.search(text) for pattern in _NEGATION_PATTERNS)


def _verify_vitals(v: Vitals, note: str, rejected: list[Rejected]) -> Vitals:
    cleaned = Vitals()
    for name in Vitals.model_fields:
        item = getattr(v, name)
        if item is None:
            continue
        where = f"vitals.{name}"
        if not quote_in_note(item.quote, note):
            rejected.append(Rejected(where=where, reason="quote not found in note", content=item.value))
            continue

        quote_numbers = numbers_in(item.quote)
        value_numbers = numbers_in(item.value)

        # A vital is a measurement, not a qualitative phrase. Requiring a
        # numeric source prevents phrases such as "no fever" becoming a
        # fabricated temperature or a qualitative value like "normal".
        if not quote_numbers or not value_numbers:
            rejected.append(
                Rejected(
                    where=where,
                    reason="vital measurement has no numeric value in its source quote",
                    content=item.value,
                )
            )
            continue

        extra = value_numbers - quote_numbers
        if extra:
            rejected.append(
                Rejected(
                    where=where,
                    reason=f"value has numbers not in quote: {sorted(extra)}",
                    content=item.value,
                )
            )
            continue
        setattr(cleaned, name, item)
    return cleaned


def _keep_grounded(items: list, field: str, note: str, rejected: list[Rejected]) -> list:
    kept = []
    for i, it in enumerate(items):
        if quote_in_note(it.quote, note):
            kept.append(it)
        else:
            rejected.append(
                Rejected(where=f"{field}[{i}]", reason="quote not found in note", content=it.model_dump_json())
            )
    return kept


def verify(note: str, ex: Extraction, summary_language: str, date: str | None = None) -> DailyReport:
    rejected: list[Rejected] = []
    warnings: list[str] = []

    out = Extraction()
    out.vitals = _verify_vitals(ex.vitals, note, rejected)
    out.meals = _keep_grounded(ex.meals, "meals", note, rejected)

    # A medicine can have a grounded name/status quote but an unsupported
    # dose. Keep the grounded medicine and drop only the unsafe dose.
    for i, medicine in enumerate(_keep_grounded(ex.medicines, "medicines", note, rejected)):
        if medicine.dose and numbers_in(medicine.dose) - numbers_in(medicine.quote):
            warnings.append(
                f"Removed unsupported dose '{medicine.dose}' for {medicine.name}; please verify against the medication record."
            )
            out.medicines.append(medicine.model_copy(update={"dose": None}))
        else:
            out.medicines.append(medicine)

    out.activities = _keep_grounded(ex.activities, "activities", note, rejected)
    out.concerns = _keep_grounded(ex.concerns, "concerns", note, rejected)

    if ex.mood is not None:
        if quote_in_note(ex.mood.quote, note):
            out.mood = ex.mood
        else:
            rejected.append(Rejected(where="mood", reason="quote not found in note", content=ex.mood.value))

    for i, line in enumerate(ex.summary):
        good = [q for q in line.evidence if quote_in_note(q, note)]
        if not good:
            rejected.append(Rejected(where=f"summary[{i}]", reason="no evidence quote found in note", content=line.text))
            continue
        bad_nums = numbers_in(line.text) - numbers_in(note)
        if bad_nums:
            rejected.append(
                Rejected(where=f"summary[{i}]", reason=f"numbers not in note: {sorted(bad_nums)}", content=line.text)
            )
            continue
        out.summary.append(line.model_copy(update={"evidence": good}))

    if ex.summary and not out.summary:
        warnings.append("Every summary line failed verification; showing the structured report only.")

    not_mentioned = []
    for name in Vitals.model_fields:
        if getattr(out.vitals, name) is None:
            not_mentioned.append(f"vitals.{name}")
    for sect in ("meals", "medicines", "activities"):
        if not getattr(out, sect):
            not_mentioned.append(sect)
    if out.mood is None:
        not_mentioned.append("mood")

    return DailyReport(
        note=note,
        language_of_summary=summary_language,
        date=date,
        extraction=out,
        rejected=rejected,
        warnings=warnings,
        not_mentioned=not_mentioned,
    )
