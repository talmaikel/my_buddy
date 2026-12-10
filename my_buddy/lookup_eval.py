"""Compare grep with semantic search on lookup questions that have a marked answer.

Both methods return their first three distinct functions or blocks; a question counts as a hit
when one of them is the marked answer.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from my_buddy import search, semantic
from my_buddy.workspace import Workspace

QUESTIONS_FILE = Path(__file__).resolve().parent.parent / "evals" / "lookup_questions.json"

_HIT = re.compile(r"^(?P<path>.*?):(?P<line>\d+): ")  # the start of a search_text result


@dataclass
class Question:
    question: str
    answer_path: str
    answer_function: str
    grep_terms: list[str]
    wording: str


@dataclass
class Lookup:
    """What one method returned for one question, and how long it took."""

    blocks: list[semantic.Block]
    seconds: float
    scores: list[float] | None = None  # semantic search only


def load_questions(path: Path) -> list[Question]:
    """Read the questions file. Raises ValueError if it is missing something."""
    try:
        return [
            Question(q["question"], q["answer"]["path"], q["answer"]["function"], q["grep_terms"], q["wording"])
            for q in json.loads(path.read_text(encoding="utf-8"))
        ]
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"bad questions file {path}: {exc!r}") from None


def describe(block: semantic.Block, score: float | None = None) -> str:
    text = f"{block.path}:{block.start_line}-{block.end_line} {block.name}"
    return text if score is None else f"{text} ({score:.3f})"


def is_answer(block: semantic.Block, question: Question) -> bool:
    name = block.name
    return block.path == question.answer_path and (
        name == question.answer_function or name.endswith(f".{question.answer_function}")  # a method
    )


def _containing_block(blocks: list[semantic.Block], path: str, line: int) -> semantic.Block:
    """The innermost function (or block outside functions) that holds the line."""
    holding = [b for b in blocks if b.start_line <= line <= b.end_line]
    if holding:
        return min(holding, key=lambda b: b.end_line - b.start_line)
    return semantic.Block(path, "<file>", line, line, "")  # not Python: there are no functions


def grep_blocks(workspace: Workspace, terms: list[str], limit: int = semantic.TOP_K) -> list[semantic.Block]:
    """The first distinct functions or blocks with a grep hit, in the order grep reports them."""
    found: list[semantic.Block] = []
    split: dict[str, list[semantic.Block]] = {}
    for term in terms:
        for hit in search.search_text(workspace, term):  # skips secrets, Git data and so on
            match = _HIT.match(hit)
            path, line = match["path"], int(match["line"])
            if path not in split:
                text = workspace.resolve(path).read_bytes().decode("utf-8", errors="replace")
                text = text.replace("\r\n", "\n")
                split[path] = semantic.split_blocks(path, text) if path.endswith(".py") else []
            block = _containing_block(split[path], path, line)
            if block not in found:
                found.append(block)
            if len(found) == limit:
                return found
    return found


def grep_lookup(workspace: Workspace, question: Question) -> Lookup:
    start = time.perf_counter()
    blocks = grep_blocks(workspace, question.grep_terms)
    return Lookup(blocks, time.perf_counter() - start)


def semantic_lookup(workspace: Workspace, question: Question) -> Lookup:
    start = time.perf_counter()
    found = semantic.semantic_search(workspace, question.wording)
    seconds = time.perf_counter() - start
    return Lookup([block for block, _ in found], seconds, [score for _, score in found])


def prepare(workspace: Workspace) -> float:
    """Build or refresh the index and load the model, so that neither is timed as a lookup."""
    start = time.perf_counter()
    semantic.update_index(workspace)
    semantic.embed_texts(["warm up"])  # an up-to-date index does not load the model by itself
    return time.perf_counter() - start
