"""Text cleaning, section assembly, outcome-leakage scrubbing, label mapping."""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import Iterable, Mapping

log = logging.getLogger(__name__)

SECTION_TITLES = {
    "facts": "Facts",
    "evidence": "Evidence",
    "witness_statements": "Witness statements",
    "plaintiff_arguments": "Plaintiff / Crown / appellant arguments",
    "defendant_arguments": "Defendant / respondent arguments",
    "precedents": "Precedents cited",
    "reasoning": "Reasoning",
    "disposition": "Disposition",
}

# Sentences that announce the result. They show up inside "facts" or
# "arguments" more often than you'd expect (procedural history, headnotes,
# summaries written after the fact). Removing them keeps the task honest:
# predict from the record, not from the court telling you the answer.
# The verdict grammar below is shared with outcome inference
# (scripts/ingest_pdfs.py), so any sentence the labeller can read a verdict from
# is also a sentence the scrubber removes from the model input.
_SUBJ = r"(?P<subj>(?:cross-)?appeals?|applications?|motions?)"
_MODAL = (r"(?:is|are|was|were|be|will be|would be|should be|shall be|must be|ought to be|"
          r"is to be|are to be)")
_ADV = r"(?:\s+(?:hereby|therefore|accordingly|consequently|thus|also|accordingly))?"
# "the appeal (from the decision of ...) should be dismissed", "the appeals are allowed in part"
VERDICT_PASSIVE = re.compile(
    rf"\b(?:the|this|these|both|each|his|her|its|their|[\w’']+[’']s?)\s+{_SUBJ}\b[^.;]{{0,120}}?"
    rf"\b(?P<modal>{_MODAL}){_ADV}\s+(?P<verb>allowed|dismissed|granted|denied|refused)\b",
    re.IGNORECASE)
# "I would dismiss the appeal", "we propose to allow the application in part"
VERDICT_ACTIVE = re.compile(
    rf"\b(?:I|we|the court)\s+(?:(?:would|will|shall|must|propose to|therefore|accordingly|"
    rf"consequently|also|thus)\s+){{0,3}}(?P<verb>allow|dismiss|grant|deny|refuse)\s+"
    rf"(?:the|this|these|both|each|his|her|its|their|[\w’']+[’']s?)\s+{_SUBJ}\b",
    re.IGNORECASE)

_OUTCOME_PATTERNS = [
    VERDICT_PASSIVE.pattern,
    VERDICT_ACTIVE.pattern,
    r"\b(?:is|was|are|were|be) (?:hereby )?(?:acquitted|convicted|found (?:not )?guilty)\b",
    r"\b(?:conviction|acquittal|sentence) (?:is|was|be|should be|will be) (?:hereby )?"
    r"(?:set aside|upheld|affirmed|restored|quashed)\b",
    r"\bnew trial (?:is |was |be |should be |will be )?ordered\b|\border(?:ing)? a new trial\b",
    r"\bjudgment (?:for|in favou?r of) the\b",
    r"\b(?:for these reasons|disposition|it is ordered|this court orders|"
    r"the court orders|order(?=\s*:))",
]
_OUTCOME_RE = re.compile("|".join(f"(?:{re.sub(r'[(][?]P<[a-z]+>', '(?:', p)})"
                                  for p in _OUTCOME_PATTERNS), re.IGNORECASE)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'“])")


def find_verdicts(text: str) -> list[dict]:
    """Every verdict statement in ``text``, in document order.

    Each item is ``{"subj": appeal|application|motion, "cross": bool,
    "verb": allowed|dismissed, "in_part": bool, "past": bool, "hypothetical": bool,
    "pos": char offset}``.
    Descriptions of what a lower court did ("the judge dismissed the appeal")
    don't match: the active form needs I / we / the court as the subject.
    """
    out = []
    for rx in (VERDICT_PASSIVE, VERDICT_ACTIVE):
        for m in rx.finditer(text):
            subj = m.group("subj").lower()
            verb = m.group("verb").lower()
            # look a little past the match for "in part" / "partially"
            window = text[m.start():min(len(text), m.end() + 40)]
            out.append({
                "subj": "appeal" if "appeal" in subj else "application" if "applic" in subj else "motion",
                "cross": subj.startswith("cross"),
                "verb": "allowed" if verb.startswith(("allow", "grant")) else "dismissed",
                "in_part": bool(re.search(r"\b(?:in part|partly|partially)\b", window, re.I)),
                # "was dismissed", "dismissed by the Federal Court": procedural history
                "past": bool(m.groupdict().get("modal") and m.group("modal").lower() in ("was", "were"))
                        or bool(re.match(r"\s+by\b", text[m.end():m.end() + 6])),
                # "if this appeal is dismissed ...": hypothetical, not a ruling
                "hypothetical": bool(re.search(
                    r"\b(?:if|unless|whether|were|had)\b[^.!?]*$", text[max(0, m.start() - 200):m.start()],
                    re.IGNORECASE)),
                "pos": m.start(),
            })
    return sorted(out, key=lambda v: v["pos"])


def clean_text(text: str) -> str:
    """Normalise PDF-extracted text without destroying legal formatting.

    Unlike the original paper we do NOT lower-case: ModernBERT is a cased model
    and capitalisation carries signal in legal text (R. v. Smith, Crown, Act).
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")                      # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)           # de-hyphenate line breaks
    text = re.sub(r"^\s*(?:page\s*)?\d+\s*(?:of\s*\d+)?\s*$", "", text,
                  flags=re.IGNORECASE | re.MULTILINE)      # page numbers
    text = re.sub(r"^\s*\[\d+\]\s*", "", text, flags=re.MULTILINE)  # [12] para numbers
    text = re.sub(r"[^\S\n]+", " ", text)                  # collapse spaces, keep newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    # drop lines that are pure noise (dot leaders, lone symbols)
    lines = [ln for ln in lines if not re.fullmatch(r"[\W_]{1,}", ln)]
    return "\n".join(lines).strip()


# The court's own evaluation, which often appears before any "Analysis" heading
# (e.g. an "Overview" paragraph: "For the reasons that follow, I find that the
# Minister's decision was reasonable..."). Sentences that attribute the view to a
# party or a lower decision-maker, frame an issue, or ask a question are kept: those
# are legitimate input. Over-removal costs a little signal; under-removal leaks.
_CONCLUSION_PARA = re.compile(
    r"\bfor the (?:following )?reasons (?:that follow|which follow|below|set out below|given below)\b|"
    r"\bfor the following reasons\b", re.IGNORECASE)
_COURT_VIEW = re.compile("|".join([
    r"\bI (?:would |also |therefore )?(?:find|conclude|agree|disagree|accept|reject|see no|"
    r"am (?:not |un)?(?:able|satisfied|persuaded|convinced|of the (?:view|opinion))|"
    r"do not (?:accept|agree|find)|cannot (?:accept|agree|find)|would not|have not been persuaded)\b",
    r"\bwe (?:find|conclude|agree|disagree|are (?:not )?(?:satisfied|persuaded|of the view))\b",
    r"\bin (?:my|our) (?:view|opinion|respectful view)\b",
    r"\b(?:no|any|a) (?:reviewable|palpable and overriding|palpable or overriding|reversible|extricable) error\b",
    r"\b(?:did not|didn't) err\b|\berred\b|\berror (?:that|which) (?:requires|warrants|justifies)\b",
    r"\b(?:must|should|cannot|will) (?:fail|succeed)\b|\b(?:is|are|was) (?:well[- ]founded|without merit|"
    r"unfounded|devoid of merit)\b|\b(?:has|have) no merit\b",
    r"\b(?:is|was|were|are) (?:not )?(?:un)?reasonable\b(?!\s+(?:grounds?|doubt|time|period|person|steps|"
    r"efforts|apprehension|basis|notice|excuse|explanation|expectation|belief|suspicion|probability|"
    r"possibility|chance|likelihood|prospect))|\breasonably (?:interpreted|applied|concluded)\b",
    r"\bno (?:basis|reason) (?:to|for) (?:interfere|intervene|intervention|interfering|intervening)\b",
]), re.IGNORECASE)
_ATTRIBUTED = re.compile(
    r"\b(?:submits?|submitted|argues?|argued|contends?|contended|alleges?|alleged|claims?|claimed|"
    r"asserts?|asserted|maintains?|maintained|position|according to|takes the view|says|said|urges?|"
    r"complains?|pleads?|responds?|responded|replies|replied|counters?|countered|found|concluded|held|"
    r"determined|decided|ruled|stated|wrote|reasoned|whether|issues?|question|conceded|concedes|"
    r"admits?|admitted)\b", re.IGNORECASE)


# Header lines that only exist once the case is decided: oral judgment "from the
# Bench" (mostly dismissals), dissent / concurrence markers, and the delivery date
# (the hearing-to-judgment gap correlates with outcome). Hearing date and panel stay.
_POST_DECISION_LINE = re.compile(
    r"^\s*\(?(?:public |confidential |co-|amended )?(?:(?:oral |reasons for )?(?:judgment|order|reasons)s? "
    r"(?:delivered|rendered|pronounced|dated)\b|delivered (?:orally )?from the bench\b|"
    r"(?:dissenting|concurring) reasons\b|(?:reasons for (?:judgment|order)"
    r"(?: of the court)?|concurred in|dissenting|concurring)(?: by)?\s*:?).*$",
    re.IGNORECASE | re.MULTILINE)


def _is_court_view(sentence: str) -> bool:
    return bool(_COURT_VIEW.search(sentence) and not _ATTRIBUTED.search(sentence)
                and not sentence.rstrip().endswith("?"))


def scrub_outcome(text: str, court_views: bool = True) -> tuple[str, int]:
    """Remove sentences that state the verdict and, with ``court_views``, the
    court's own evaluative findings. Returns (text, n_removed)."""
    # Split per line first so paragraph breaks and section headers survive.
    kept_lines, removed = [], 0
    if court_views:
        text, n_meta = _POST_DECISION_LINE.subn("", text)
        removed += n_meta
    for line in text.split("\n"):
        sents = _SENT_SPLIT.split(line)
        if court_views and _CONCLUSION_PARA.search(line):   # "For the reasons that follow, ..." paragraph
            removed += len(sents)
            continue
        kept = [s for s in sents if not (_OUTCOME_RE.search(s) or (court_views and _is_court_view(s)))]
        removed += len(sents) - len(kept)
        if kept or not line.strip():
            kept_lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip(), removed


def assemble_input(record: Mapping, sections: Iterable[str], scrub: bool = True,
                   court_views: bool = True) -> str:
    """Concatenate the chosen sections with light headers into one model input.

    If the record has none of the named sections but has a free-text ``text``
    field, that is used instead (useful for datasets that aren't sectioned).
    """
    parts = []
    for key in sections:
        val = record.get(key)
        if val:
            parts.append(f"{SECTION_TITLES.get(key, key.title())}:\n{clean_text(str(val))}")
    if not parts and record.get("text"):
        parts.append(clean_text(str(record["text"])))
    text = "\n\n".join(parts)
    if scrub:
        text, n = scrub_outcome(text, court_views)
        if n:
            log.debug("scrubbed %d outcome sentence(s) from %s", n, record.get("id", "?"))
    return text


def map_label(raw, label_map: Mapping[str, str], names: list[str]) -> int | None:
    """Map a raw outcome (string or already-a-class-name/index) to a class index."""
    if raw is None:
        return None
    if isinstance(raw, int) and 0 <= raw < len(names):
        return raw
    key = str(raw).strip().lower()
    if key in (n.lower() for n in names):
        return [n.lower() for n in names].index(key)
    mapped = {k.lower(): v for k, v in label_map.items()}.get(key)
    return names.index(mapped) if mapped in names else None


def head_tail_ids(ids: list[int], budget: int, head: int) -> list[int]:
    """Keep the first ``head`` and the last ``budget - head`` token ids."""
    if len(ids) <= budget:
        return ids
    head = min(head, budget)
    tail = budget - head
    return ids[:head] + (ids[-tail:] if tail else [])
