"""Answer candidates drawn only from the retrieved evidence.

Used by the non-oracle DeBERTa run. The gold answer is not an argument and
is not consulted. Comparison questions often place the answer span inside
the question, so entities that also occur in the question are kept, but
they do not crowd out entities that appear only in the evidence.
"""

from __future__ import annotations

ENTITY_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "NORP",
    "FAC",
    "EVENT",
    "WORK_OF_ART",
    "DATE",
    "PRODUCT",
    "LAW",
    "LANGUAGE",
    "ORDINAL",
    "CARDINAL",
    "QUANTITY",
}


def candidate_answers(evidence: str, question: str, nlp, limit: int = 4) -> list[str]:
    """Return up to ``limit`` candidate answer spans from ``evidence``."""
    if limit < 1 or not evidence.strip():
        return []
    doc = nlp(evidence)
    question_text = question.lower()
    in_evidence_only: list[str] = []
    also_in_question: list[str] = []
    seen: set[str] = set()

    def add(text: str, in_question: bool) -> None:
        cleaned = " ".join(text.split()).strip(" ,.;:")
        if len(cleaned) < 2 or len(cleaned) > 80:
            return
        key = cleaned.lower()
        if key in seen:
            return
        seen.add(key)
        if in_question:
            also_in_question.append(cleaned)
        else:
            in_evidence_only.append(cleaned)

    for ent in doc.ents:
        if ent.label_ not in ENTITY_LABELS:
            continue
        add(ent.text, ent.text.lower() in question_text)

    if len(in_evidence_only) < limit:
        for chunk in doc.noun_chunks:
            add(chunk.text, chunk.text.lower() in question_text)
            if len(in_evidence_only) >= limit and len(also_in_question) >= 2:
                break

    # Reserve room for question-overlapping spans so comparison options
    # (Greyia vs Calibanus) are not dropped when the evidence also contains
    # unrelated named entities.
    reserved = also_in_question[: min(2, limit)]
    ordered = reserved + in_evidence_only + also_in_question[len(reserved):]
    unique: list[str] = []
    seen_final: set[str] = set()
    for text in ordered:
        key = text.lower()
        if key in seen_final:
            continue
        seen_final.add(key)
        unique.append(text)
        if len(unique) >= limit:
            break
    return unique
