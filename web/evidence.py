"""Turn an `answer_question` result into what the page shows as proof.

Document answers get a passage: the line on the cited page that best supports the answer, plus the
lines around it. Table answers get the matching rows. Pure functions, no LLM calls.
"""

from __future__ import annotations

import math
import re
from typing import Any

import pandas as pd

from kb.structured import QuerySpec, execute_spec

MAX_PASSAGES = 3
MAX_ROWS_SHOWN = 8
CONTEXT_LINES = 2
LONG_LINE = 260

# Display name, page count and public link for each source file (links match scripts/download_data.py).
CATALOGUE: dict[str, dict[str, Any]] = {
    "acme_employee_policy_handbook.pdf": {
        "title": "Employee handbook", "pages": 10,
        "url": "https://microsoft.github.io/mcs-labs/labs/mcs-orchestration/company_policies_sample.pdf"},
    "rag_lewis_2020.pdf": {
        "title": "RAG paper (Lewis et al., 2020)", "pages": 19, "url": "https://arxiv.org/pdf/2005.11401"},
    "attention_is_all_you_need.pdf": {
        "title": "Attention Is All You Need", "pages": 15, "url": "https://arxiv.org/pdf/1706.03762"},
    "employees.csv": {"title": "Employee table"},
}

COLUMN_LABELS = {"employee_id": "ID", "salary_inr": "Salary", "start_date": "Started", "manager_id": "Manager ID"}
OP_WORDS = {"==": "is", "!=": "is not", ">": "is above", ">=": "is at least", "<": "is below",
            "<=": "is at most", "contains": "contains", "in": "is one of"}
DATE_OP_WORDS = {">": "is after", ">=": "is on or after", "<": "is before", "<=": "is on or before"}

_CITATION = re.compile(r"\s*\[[^\[\]]*\.(?:pdf|txt|md|csv)[^\[\]]*\]", re.IGNORECASE)
_MATH = re.compile(r"\$([A-Za-z][^$\n]{0,60})\$(?!\d)")  # "$h = 8$", but not "$76 and $250"
_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s*[A-Z][^.!?]{2,80}$")
_PREAMBLE = re.compile(r"^(?:based on|according to) the (?:provided |computed |given )?(?:data|result|results|table|"
                       r"context|documents?),\s*", re.IGNORECASE)
_STOPWORDS = set("a an and are as at be by can do does for from get had has have how i if in is it its many may "
                 "me must my no not of on or our out so than that the their them they this to up us was we what "
                 "when which who will with you your".split())


def clean_answer(answer: str) -> str:
    """Drop inline citations, bold and math markers, and "Based on the data," openers.

    The page shows the sources separately and doesn't render Markdown or LaTeX.
    """
    text = _MATH.sub(r"\1", _CITATION.sub("", answer).replace("**", "")).strip()
    text = _PREAMBLE.sub("", text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", text[:1].upper() + text[1:])


def split_lines(text: str) -> list[str]:
    """Chunk text -> readable lines. Very long paragraphs are split into sentences."""
    lines: list[str] = []
    for raw in text.split("\n"):
        line = re.sub(r"^[•*\-]\s*", "", raw.strip())
        line = re.sub(r"^(\d+(?:\.\d+)*\.)(?=[A-Z])", r"\1 ", line)  # "14.Paid" -> "14. Paid"
        letters = sum(ch.isascii() and (ch.isalpha() or ch == " ") for ch in line)
        if not line or (letters < 0.6 * len(line) and not re.search(r"[A-Za-z]{4,}", line)):
            continue  # blank, or a formula the PDF extractor turned into symbols
        lines += re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if len(line) > LONG_LINE else [line]
    return lines


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS}


def best_line(lines: list[str], answer: str, question: str) -> tuple[int, float]:
    """Index and score of the line sharing the most distinctive words with the answer.

    Rare words count more than common ones (idf), and long lines are damped so they don't win on size.
    """
    bags = [_words(line) for line in lines]
    df: dict[str, int] = {}
    for bag in bags:
        for w in bag:
            df[w] = df.get(w, 0) + 1
    in_answer, in_question = _words(answer), _words(question)

    def score(i: int) -> float:
        if _HEADING.match(lines[i]):
            return 0.0
        total = sum(math.log(1 + len(lines) / df[w]) * ((w in in_answer) + 0.5 * (w in in_question)) for w in bags[i])
        return total / (len(bags[i]) + 4) ** 0.5

    scores = [score(i) for i in range(len(lines))]
    top = max(range(len(lines)), key=scores.__getitem__)
    return top, scores[top]


def passages(result: dict[str, Any], question: str) -> list[dict[str, Any]]:
    """One passage per cited page, best match first: {title, page, pages, url, section, before, match, after}."""
    found = []
    answer = clean_answer(result["answer"])
    for src in result["sources"][:MAX_PASSAGES]:
        best = None
        for chunk in result.get("retrieved", []):
            if (chunk["file"], chunk["page"]) != (src["file"], src["page"]):
                continue
            lines = split_lines(chunk["text"])
            if len(lines) > 1 and lines[0][:1].islower():
                lines = lines[1:]  # chunks overlap, so the first line can start mid-sentence
            if not lines:
                continue
            i, score = best_line(lines, answer, question)
            if best is None or score > best[0]:
                best = (score, lines, i)
        info = CATALOGUE.get(src["file"], {})
        item = {"title": info.get("title", src["file"]), "page": src["page"], "pages": info.get("pages"),
                "url": f"{info['url']}#page={src['page']}" if info.get("url") else None,
                "section": None, "before": [], "match": None, "after": []}
        if best:
            _, lines, i = best
            heads = [ln for ln in lines[:i] if _HEADING.match(ln)]
            item.update(section=heads[-1] if heads else None, match=lines[i],
                        before=[ln for ln in lines[:i] if not _HEADING.match(ln)][-CONTEXT_LINES:],
                        after=[ln for ln in lines[i + 1:] if not _HEADING.match(ln)][:CONTEXT_LINES])
        found.append((best[0] if best else 0.0, item))
    return [item for _, item in sorted(found, key=lambda pair: -pair[0])]


def _label(column: str) -> str:
    return COLUMN_LABELS.get(column, column.replace("_", " ").capitalize())


def _cell(column: str, value: Any) -> str:
    if pd.isna(value):
        return "None"
    if isinstance(value, pd.Timestamp):
        return f"{value.day} {value:%b %Y}"
    if "salary" in column:
        return f"₹{value:,.0f}"
    if column.endswith("_id"):
        return str(int(value))
    if isinstance(value, float):
        return f"{value:,.0f}" if value == int(value) else f"{value:,.2f}"
    return str(value)


def _filter_words(f: Any, df: pd.DataFrame) -> str:
    is_date = pd.api.types.is_datetime64_any_dtype(df[f.column])
    op = (DATE_OP_WORDS if is_date else {}).get(f.op) or OP_WORDS[f.op]
    value = f.value
    if is_date or "salary" in f.column:
        try:
            value = _cell(f.column, pd.Timestamp(value) if is_date else float(value))
        except ValueError:
            pass
    return f"{_label(f.column)} {op} {value}"


def table_evidence(result: dict[str, Any], df: pd.DataFrame) -> dict[str, Any] | None:
    """Rows behind a table answer: {title, total, matched, filters, columns, rows, more}.

    Grouped questions show the computed groups. Everything else shows the matching employees, with
    any column the question used (e.g. salary) added to the usual ones.
    """
    if not result.get("spec"):
        return None
    spec = QuerySpec.model_validate(result["spec"])
    computed, matched = execute_spec(spec, df)
    if spec.group_by and spec.aggregation != "none":
        shown, columns = computed, list(computed.columns)
    else:
        # An "is" filter column would repeat one value on every row, and the filters are listed anyway.
        used = [*spec.select, spec.agg_column, spec.sort_by, *(f.column for f in spec.filters if f.op != "==")]
        columns = ["name"] + [c for c in dict.fromkeys([*used, "role", "location", "start_date"])
                              if c and c != "name" and c in df.columns]
        # `matched` can hold only the selected columns, so take the full rows from the table.
        shown, columns = df.loc[matched.index], columns[:5]
    return {"title": CATALOGUE["employees.csv"]["title"], "total": len(df), "matched": len(matched),
            "filters": [_filter_words(f, df) for f in spec.filters],
            "columns": [_label(c) for c in columns],
            "rows": [[_cell(c, v) for c, v in zip(columns, row)]
                     for row in shown[columns].head(MAX_ROWS_SHOWN).itertuples(index=False)],
            "more": max(0, len(shown) - MAX_ROWS_SHOWN)}
