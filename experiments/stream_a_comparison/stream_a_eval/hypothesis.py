"""Question-to-statement conversion for NLI hypotheses.

NLI models need a declarative hypothesis. A raw HotpotQA question is not a
valid hypothesis, and concatenating the question with the answer is not a
conversion.

Method
------
Rule-based wh-phrase substitution with auxiliary uninversion, using a spaCy
dependency parse (``en_core_web_sm``). The rules are a lightweight analogue
of question-to-declarative conversion (Demszky, Guu, and Liang, 2018): the
answer is placed in the syntactic position the wh-phrase asks about, and
subject-auxiliary inversion is undone.

Patterns, applied in order:

1. Yes/no answers with no wh-word: move the fronted auxiliary back next to
   the subject or verb, and insert "not" when the answer is no.
2. Fronted wh-phrase followed by *be*, with a stranded preposition:
   "What country are both A and B in?" + China
   -> "Both A and B are in China."
3. Fronted wh-phrase followed by *be* as a copula:
   "Who is the director?" + Jane Doe -> "Jane Doe is the director."
   "What is the capital of France?" + Paris -> "The capital of France is Paris."
4. Fronted wh-phrase with do-support:
   "Which actor does A and B have in common?" + Jane Doe
   -> "A and B have Jane Doe in common."
5. In-situ wh-phrase (material precedes the wh-word):
   attribute nouns such as "heritage" keep the head
   ("of what heritage" + Dutch -> "of Dutch heritage");
   otherwise the wh-phrase is replaced by the answer.
6. Other fronted wh-phrases whose head is the subject:
   "Which genus contains more species?" + Greyia
   -> "Greyia contains more species."

If none of these patterns produces a declarative sentence that contains the
answer (or, for yes/no, the right polarity), the example is unsupported.
Unsupported IDs are recorded. They are not filled in by concatenation.

The gold answer is used only when the caller is building an
oracle-answer-conditioned hypothesis. Candidate-answer mode passes a span
taken from the retrieved evidence instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

WH_WORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
}
WH_CONTRACTED = {
    "what's": "what",
    "who's": "who",
    "where's": "where",
    "how's": "how",
    "when's": "when",
}
ATTRIBUTE_HEADS = {
    "heritage",
    "nationality",
    "citizenship",
    "religion",
    "gender",
    "occupation",
    "profession",
    "ethnicity",
    "descent",
    "language",
}
AUX_LEMMAS = {
    "be", "do", "have", "will", "would", "can", "could", "may", "might",
    "shall", "should",
}
_WH_RE = re.compile(
    r"\b(what|which|who|whom|whose|where|when|why|how|what's|who's)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HypothesisResult:
    """Outcome of one question-to-statement attempt."""

    hypothesis: str | None
    status: str
    reason: str
    method: str

    @property
    def constructed(self) -> bool:
        return self.status == "constructed" and bool(self.hypothesis)


def load_spacy(model_name: str = "en_core_web_sm"):
    """Load the spaCy model used for conversion.

    Raises:
        RuntimeError: if spaCy or the model is unavailable.
    """
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is required for question-to-statement conversion."
        ) from exc
    try:
        return spacy.load(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' is not installed. "
            "Run: python -m spacy download en_core_web_sm"
        ) from exc


def build_hypothesis(question: str, answer: str, nlp) -> HypothesisResult:
    """Convert a question and an answer span into a declarative hypothesis.

    Args:
        question: The original question, without gold evidence.
        answer: Either the gold answer (oracle mode) or a candidate span
            taken from retrieved evidence (non-oracle mode).
        nlp: A loaded spaCy English pipeline.

    Returns:
        HypothesisResult. ``hypothesis`` is None when status is unsupported.
    """
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        return _unsupported("empty_input")

    doc = nlp(question)
    wh = _find_wh(doc)
    answer_key = answer.lower()
    relatives = _relative_surfaces(doc)

    if answer_key in {"yes", "no"} and wh is None:
        tokens = _try_yes_no(doc, negate=answer_key == "no")
        text, fail = _finalize(
            tokens, answer, question, require_answer=False, relatives=relatives
        )
        if text:
            return HypothesisResult(text, "constructed", "", "yes_no_uninversion")
        return _unsupported(fail or "yes_no_failed")

    if wh is None:
        return _unsupported("no_wh_word")

    span = _wh_phrase_span(doc, wh)
    next_tok = doc[span[1]] if span[1] < len(doc) else None
    if next_tok is not None and next_tok.lemma_ == "be":
        tokens = _try_be_inversion(doc, wh, span, answer)
        text, fail = _finalize(
            tokens, answer, question, require_answer=True, relatives=relatives
        )
        if text:
            method = (
                "be_inversion_stranded_prep"
                if _ends_with_stranded_prep(doc) and _leading_prep(doc, span) is None
                else "be_inversion_copula"
            )
            return HypothesisResult(text, "constructed", "", method)
        return _unsupported(fail or "be_inversion_failed")

    if next_tok is not None and next_tok.lower_ in {"do", "does", "did"}:
        tokens = _try_do_support(doc, span, answer, aux=next_tok)
        text, fail = _finalize(
            tokens, answer, question, require_answer=True, relatives=relatives
        )
        if text:
            return HypothesisResult(text, "constructed", "", "do_support_object")
        return _unsupported(fail or "do_support_failed")

    if span[0] > 0:
        tokens = _try_insitu(doc, wh, span, answer)
        text, fail = _finalize(
            tokens, answer, question, require_answer=True, relatives=relatives
        )
        if text:
            head = doc[min(span[1] - 1, len(doc) - 1)]
            method = (
                "insitu_attribute"
                if wh.dep_ == "det" and head.lemma_.lower() in ATTRIBUTE_HEADS
                else "insitu_replacement"
            )
            return HypothesisResult(text, "constructed", "", method)

    tokens = _try_subject_replacement(doc, span, answer)
    text, fail = _finalize(
        tokens, answer, question, require_answer=True, relatives=relatives
    )
    if text:
        return HypothesisResult(text, "constructed", "", "subject_replacement")
    return _unsupported(fail or "fronted_failed")


def _unsupported(reason: str) -> HypothesisResult:
    return HypothesisResult(None, "unsupported", reason, "unsupported")


def _token_is_wh(tok) -> bool:
    low = tok.lower_
    if low in WH_CONTRACTED or low in WH_WORDS:
        return True
    return tok.tag_ in {"WP", "WP$", "WRB"} and low != "that"


def _is_relative_wh(tok) -> bool:
    """True when a wh-word introduces a relative clause rather than the question."""
    if tok.head.dep_ == "relcl" or tok.dep_ == "relcl":
        return True
    return False


def _find_wh(doc):
    """Return the interrogative wh-word, skipping relative pronouns."""
    candidates = [tok for tok in doc if _token_is_wh(tok)]
    for tok in candidates:
        if not _is_relative_wh(tok):
            return tok
    return None


def _relative_surfaces(doc) -> set[str]:
    return {tok.lower_ for tok in doc if _token_is_wh(tok) and _is_relative_wh(tok)}


def _wh_phrase_span(doc, wh) -> tuple[int, int]:
    """Core wh-phrase, including coordinated modifiers ("Mexican and American actress").

    Relative pronouns and clauses stay outside the span.
    """
    j = wh.i + 1
    while j < len(doc):
        tok = doc[j]
        if tok.dep_ in {"relcl", "ccomp", "xcomp", "advcl"}:
            break
        if tok.pos_ in {"NOUN", "PROPN", "ADJ", "ADV", "NUM", "CCONJ"} or tok.text == ",":
            j += 1
            continue
        break
    return wh.i, max(j, wh.i + 1)


def _leading_prep(doc, span):
    """Preposition pied-piped in front of the wh-phrase, if there is one."""
    if span[0] <= 0:
        return None
    prev = doc[span[0] - 1]
    if prev.pos_ == "ADP":
        return prev
    return None


def _ends_with_stranded_prep(doc) -> bool:
    last = _last_content_token(doc)
    return last is not None and last.pos_ == "ADP"


def _last_content_token(doc):
    for tok in reversed(doc):
        if tok.pos_ != "PUNCT":
            return tok
    return None


def _content_tokens(doc, start: int, end: int) -> list[str]:
    return [t.text for t in doc[start:end] if t.pos_ != "PUNCT" or t.text == ","]


def _try_be_inversion(doc, wh, span, answer: str) -> list[str] | None:
    be = doc[span[1]]
    if be.lemma_ != "be":
        return None
    leading = _leading_prep(doc, span)
    last = _last_content_token(doc)
    after = _content_tokens(doc, be.i + 1, len(doc))
    after_tokens = [t for t in doc[be.i + 1:] if t.pos_ != "PUNCT" or t.text == ","]

    # "What country are both A and B in?" -> "Both A and B are in China."
    if leading is None and last is not None and last.pos_ == "ADP":
        subject = _content_tokens(doc, be.i + 1, last.i)
        if subject:
            return subject + [be.text.lower(), last.text, answer]

    # "In what year was X born?" -> "X was born in 1943."
    if after_tokens and after_tokens[-1].tag_ == "VBN":
        subject = [t.text for t in after_tokens[:-1]]
        if subject:
            tail = [be.text.lower(), after_tokens[-1].text]
            if leading is not None:
                tail.extend([leading.text.lower(), answer])
            else:
                tail.append(answer)
            return subject + tail

    # "In what city is the museum?" -> "The museum is in Paris."
    if leading is not None and after:
        return after + [be.text.lower(), leading.text.lower(), answer]

    if not after:
        return None
    if wh.lower_ in {"who", "whom", "who's"}:
        return [answer, be.text.lower()] + after
    return after + [be.text.lower(), answer]


def _main_verb_after_do(doc, aux):
    """Find the lexical verb that do-support is attached to.

    "did ... attend?" puts a bare verb at the end of the clause. Prefer that
    over an earlier infinitive ("to wear"). Otherwise trust the auxiliary's
    syntactic head ("did star"), then the first following verb.
    """
    last = _last_content_token(doc)
    if (
        aux.lower_ == "did"
        and last is not None
        and last.tag_ == "VB"
        and last.i > aux.i
    ):
        return last
    head = None
    if aux.dep_ == "aux" and aux.head.i > aux.i and aux.head != aux:
        head = aux.head
    if head is None:
        for tok in doc[aux.i + 1:]:
            if tok.pos_ == "VERB" or tok.tag_.startswith("VB"):
                head = tok
                break
    # "to wear" is an infinitive adjunct. If the clause continues, the matrix
    # verb is the last content token (it is sometimes mistagged as a noun).
    if head is not None and head.i > 0 and doc[head.i - 1].lower_ == "to":
        if last is not None and last.i > head.i:
            return last
    return head


def _try_do_support(doc, span, answer: str, aux) -> list[str] | None:
    main = _main_verb_after_do(doc, aux)
    if main is None or main.i <= aux.i:
        return None
    subject = _content_tokens(doc, aux.i + 1, main.i)
    if not subject:
        return None
    # Bare verbs need the auxiliary for tense ("did invent"). Finite verbs
    # already agree with the real subject, so do-support is dropped
    # ("A and B have Jane in common", not "A and B does have Jane").
    if main.tag_ == "VB" or aux.lower_ == "did":
        verb_tokens = [aux.text.lower(), main.text]
    else:
        verb_tokens = [main.text]
    trail = _content_tokens(doc, main.i + 1, len(doc))
    leading = _leading_prep(doc, span)
    if leading is not None:
        return subject + verb_tokens + trail + [leading.text.lower(), answer]
    return subject + verb_tokens + [answer] + trail


def _np_coordination_span(head) -> tuple[int, int]:
    """Span of a nominal head plus coordinated conjuncts, excluding prepositions."""
    nodes = [head]
    stack = [head]
    while stack:
        current = stack.pop()
        for child in current.children:
            if child.dep_ == "conj":
                nodes.append(child)
                stack.append(child)
    start = head.i
    end = head.i + 1
    for node in nodes:
        start = min(start, node.i)
        end = max(end, node.i + 1)
        for child in node.children:
            if child.dep_ in {"compound", "det", "amod", "nummod", "flat", "poss"} and child.i < start:
                start = min(start, child.left_edge.i)
    return start, end


def _try_insitu(doc, wh, span, answer: str) -> list[str] | None:
    if span[0] <= 0:
        return None
    head = doc[span[1] - 1]
    replace_determiner_only = (
        wh.dep_ == "det"
        and head.lemma_.lower() in ATTRIBUTE_HEADS
        and head.lemma_.lower() not in {w.lower() for w in answer.split()}
    )
    tokens: list[str] = []
    i = 0
    while i < len(doc):
        tok = doc[i]
        if replace_determiner_only and i == wh.i:
            tokens.append(answer)
            i += 1
            continue
        if not replace_determiner_only and i == span[0]:
            tokens.append(answer)
            i = span[1]
            continue
        if tok.pos_ != "PUNCT" or tok.text == ",":
            tokens.append(tok.text)
        i += 1
    return tokens


def _try_subject_replacement(doc, span, answer: str) -> list[str] | None:
    tokens: list[str] = []
    i = 0
    replaced = False
    while i < len(doc):
        if i == span[0]:
            tokens.append(answer)
            i = span[1]
            replaced = True
            continue
        if doc[i].pos_ != "PUNCT" or doc[i].text == ",":
            tokens.append(doc[i].text)
        i += 1
    if not replaced:
        return None
    return tokens


def _try_yes_no(doc, negate: bool) -> list[str] | None:
    if not doc or doc[0].pos_ != "AUX" and doc[0].lemma_ not in AUX_LEMMAS:
        return None
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None:
        return None
    aux_word = doc[0].text.lower()
    if root.pos_ == "AUX" or root.lemma_ == "be":
        subj = next((c for c in root.children if c.dep_ == "nsubj"), None)
        polarity = [aux_word, "not"] if negate else [aux_word]
        if subj is not None:
            start, end = _np_coordination_span(subj)
            subject = _content_tokens(doc, start, end)
            after = _content_tokens(doc, end, len(doc))
        else:
            predicate = next(
                (c for c in root.children if c.dep_ in {"attr", "acomp", "prep"}),
                None,
            )
            if predicate is None:
                return None
            subject = _content_tokens(doc, 1, predicate.i)
            after = _content_tokens(doc, predicate.i, len(doc))
        if not subject:
            return None
        return subject + polarity + after
    # "Did A and B publish ...?" -> "A and B did publish ..."
    # Always keep do-support so the clause stays finite.
    insert = [aux_word, "not"] if negate else [aux_word]
    if doc[0].lower_ not in {"do", "does", "did"} and root.tag_ != "VB":
        insert = ["not"] if negate else []
    tokens: list[str] = []
    for tok in doc[1:]:
        if tok.i == root.i:
            tokens.extend(insert)
        if tok.pos_ != "PUNCT" or tok.text == ",":
            tokens.append(tok.text)
    return tokens or None


def _finalize(
    tokens: list[str] | None,
    answer: str,
    question: str,
    require_answer: bool,
    relatives: set[str] | None = None,
) -> tuple[str | None, str | None]:
    if not tokens:
        return None, "empty_conversion"
    text = _join(tokens)
    if text.endswith("?"):
        return None, "still_interrogative"
    if _contains_interrogative(text, answer, relatives or set()):
        return None, "wh_word_remains"
    if require_answer and not _answer_present(text, answer):
        return None, "answer_not_in_hypothesis"
    if len(text.split()) < 3:
        return None, "too_short"
    if _is_naive_concatenation(text, question, answer):
        return None, "naive_concatenation"
    return text, None


def _join(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:?])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip(" ,")
    if text and text[-1] not in ".!?":
        text += "."
    return _capitalize(text)


def _capitalize(text: str) -> str:
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch.isalpha():
            chars[i] = ch.upper()
            break
    return "".join(chars)


def _answer_present(text: str, answer: str) -> bool:
    """True when the answer span survives light punctuation cleanup."""
    normalized = answer.strip(" \t\n\r,.;:").lower()
    if not normalized:
        return False
    return normalized in text.lower()


def _contains_interrogative(text: str, answer: str, relatives: set[str]) -> bool:
    answer_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z']+", answer)}
    allowed = {WH_CONTRACTED.get(tok, tok) for tok in relatives}
    allowed |= relatives
    for tok in re.findall(r"[A-Za-z']+", text):
        low = tok.lower()
        base = WH_CONTRACTED.get(low, low)
        if base in WH_WORDS and low not in answer_tokens and base not in answer_tokens:
            if low in allowed or base in allowed:
                continue
            return True
    return False


def _is_naive_concatenation(hypothesis: str, question: str, answer: str) -> bool:
    def norm(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip(" ?.!").lower()

    produced = norm(hypothesis)
    naive_forms = {
        norm(f"{question} {answer}"),
        norm(f"{question.rstrip(' ?')} {answer}"),
        norm(f"{answer} {question}"),
    }
    return produced in naive_forms


def remaining_interrogative(text: str) -> bool:
    """Public helper for tests. True when a wh-word survives outside the answer."""
    return bool(_WH_RE.search(text))
