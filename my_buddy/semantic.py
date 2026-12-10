"""Semantic code search: find the functions whose meaning is closest to a question.

Every Python file is split into functions (and a block for each stretch of code between them), and
each block is embedded with a local model. The index is cached under .my_buddy/ with a hash of every file, so
only added or changed files are embedded again.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Callable, Sequence

import numpy as np

from my_buddy import search
from my_buddy.config import data_dir
from my_buddy.workspace import Workspace

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODULE_BLOCK = "<module>"  # name of the blocks holding code outside functions
INDEX_VERSION = 2  # raise when files are split differently, so cached blocks are rebuilt
TOP_K = 3

Embedder = Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass
class Block:
    path: str
    name: str
    start_line: int
    end_line: int
    source: str


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding  # imported here: it is slow to load and rarely needed

    # Without cache_dir the model lands in a temporary folder and is downloaded again later.
    return TextEmbedding(MODEL_NAME, cache_dir=str(data_dir() / "models"))


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed with the local model. The first call downloads it."""
    return [vector.tolist() for vector in _model().embed(texts)]


def split_blocks(path: str, text: str) -> list[Block]:
    """One block per function or method, plus one per run of consecutive lines outside them.

    A file that does not parse is kept whole, so it can still be found.
    """
    lines = text.split("\n")  # the same line numbering as read_lines
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        tree = None

    blocks: list[Block] = []
    inside: set[int] = set()  # line numbers that belong to some function

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = prefix
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}."
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                end = child.end_lineno
                source = "\n".join(lines[start - 1:end])
                blocks.append(Block(path, name[:-1], start, end, source))
                inside.update(range(start, end + 1))
            visit(child, name)

    if tree is not None:
        visit(tree, "")
    run: list[int] = []  # non-blank line numbers since the last function
    for number in range(1, len(lines) + 2):  # one past the end closes the last run
        if number <= len(lines) and number not in inside:
            if lines[number - 1].strip():
                run.append(number)
        elif run:
            start, end = run[0], run[-1]  # blank lines at either end are left out
            blocks.append(Block(path, MODULE_BLOCK, start, end, "\n".join(lines[start - 1:end])))
            run = []
    return blocks


def cache_path(workspace: Workspace):
    """One cache file per workspace, in the harness data folder (never inside the workspace)."""
    key = hashlib.sha256(str(workspace.root).encode()).hexdigest()[:16]
    return data_dir() / f"index-{key}.json"


def _load(path) -> dict:
    """The cached files, or nothing if there is no usable cache for this model and version."""
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
        current = cache["model"] == MODEL_NAME and cache["version"] == INDEX_VERSION
        return cache["files"] if current else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def update_index(workspace: Workspace, embed: Embedder | None = None) -> dict:
    """Bring the cached index up to date with the files on disk and return it.

    Returns {path: {"hash": ..., "blocks": [{...Block fields, "vector": [...]}]}}.
    """
    embed = embed or embed_texts
    path = cache_path(workspace)
    cached = _load(path)
    files: dict = {}
    new_blocks: list[dict] = []
    for rel in search.visible_files(workspace):  # skips what the text search skips
        if not rel.endswith(".py"):
            continue
        data = workspace.resolve(rel).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if rel in cached and cached[rel]["hash"] == digest:
            files[rel] = cached[rel]
            continue
        # Universal newlines, as ast counts them.
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        blocks = [asdict(block) for block in split_blocks(rel, text)]
        files[rel] = {"hash": digest, "blocks": blocks}
        new_blocks += blocks

    if new_blocks:
        texts = [f"{b['path']} {b['name']}\n{b['source']}" for b in new_blocks]
        for block, vector in zip(new_blocks, embed(texts), strict=True):
            block["vector"] = [float(x) for x in vector]
    if files != cached:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"model": MODEL_NAME, "version": INDEX_VERSION, "files": files}), encoding="utf-8")
        temporary.replace(path)  # never leaves a half-written cache
    return files


def semantic_search(
    workspace: Workspace, query: str, embed: Embedder | None = None, top_k: int = TOP_K
) -> list[tuple[Block, float]]:
    """The blocks closest in meaning to `query`, best first, with their cosine similarity."""
    embed = embed or embed_texts
    blocks = [block for entry in update_index(workspace, embed).values() for block in entry["blocks"]]
    if not blocks:
        return []
    vectors = np.array([block["vector"] for block in blocks])
    target = np.array(embed([query])[0], dtype=float)
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(target)
    scores = vectors @ target / np.where(norms == 0, 1, norms)
    best = np.argsort(-scores, kind="stable")[:top_k]
    return [
        (Block(**{k: v for k, v in blocks[i].items() if k != "vector"}), float(scores[i]))
        for i in best
    ]
