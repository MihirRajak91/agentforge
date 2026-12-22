"""Index Python standard library docstrings and test context removal locally."""

import argparse
import ast
import asyncio
import sysconfig
import tokenize
from pathlib import Path
from platform import python_version

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import inspect
from sqlalchemy.schema import CreateSchema

from app.core.config import get_settings
from app.rag.embeddings import LocalEmbeddings
from app.rag.hybrid import HybridRetriever
from app.rag.multi_query import search as multi_search
from app.rag.rerank import CrossEncoder
from app.rag.store import VectorStore, vector_engine
from scripts.compare_queries import focus_query

SCHEMA = "stdlib_search"
SOURCE = f"python-{python_version()}-stdlib"
EXCLUDE = {"site-packages", "dist-packages", "test", "tests", "__pycache__"}


def definitions(tree, name):
    yield name, tree
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            yield from definitions(node, f"{name}.{node.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{name}.{node.name}", node


def passages(root: Path, *, parents=None):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
    index = 0
    for directory, folders, files in root.walk():
        folders[:] = sorted(set(folders) - EXCLUDE)
        for filename in sorted(files):
            path = directory / filename
            if path.suffix != ".py" or path.is_symlink():
                continue
            relative = path.relative_to(root)
            parts = relative.with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            with tokenize.open(path) as stream:
                tree = ast.parse(stream.read(), filename=str(relative))
            for name, node in definitions(tree, module):
                doc = ast.get_docstring(node)
                if not doc:
                    continue
                # PostgreSQL text cannot store literal NULs from Python escapes.
                text = doc.replace("\0", r"\x00")
                origin = {
                    "source": SOURCE,
                    "symbol": name,
                    "file": relative.as_posix(),
                    "line": node.body[0].lineno,
                }
                if parents is not None:
                    parents.append(
                        Document(page_content=f"{name}\n{text}", metadata=origin)
                    )
                for part, content in enumerate(splitter.split_text(text)):
                    yield Document(
                        page_content=f"{name}\n{content}",
                        metadata={**origin, "chunk_index": index, "part": part},
                    )
                    index += 1


def parent_key(doc):
    meta = doc.metadata
    return meta["source"], meta["file"], meta["symbol"], meta["line"]


class ContextIndex:
    """Expand each ranked seed within its own definition, preserving first-hit priority."""

    def __init__(self, documents, *, root=None):
        self.parts = {}
        for doc in documents:
            key = parent_key(doc), doc.metadata["part"]
            if key in self.parts:
                raise ValueError("Duplicate docstring part")
            self.parts[key] = doc
        self.parents = {}
        if root is not None:
            parents = []
            count = 0
            for doc in passages(root, parents=parents):
                if self.parts.get((parent_key(doc), doc.metadata["part"])) != doc:
                    raise ValueError(
                        "Local source differs from index. Rebuild with --index."
                    )
                count += 1
            if count != len(self.parts):
                raise ValueError("Stale index. Rebuild with --index.")
            self.parents = {parent_key(doc): doc for doc in parents}

    def expand(self, seeds, mode):
        if mode == "top3":
            return list(seeds)
        if mode not in ("neighbors", "parent"):
            raise ValueError("Unknown expansion mode")
        groups = {}
        for doc in seeds:
            key = parent_key(doc)
            part = doc.metadata["part"]
            if self.parts.get((key, part)) != doc:
                raise ValueError("Seed differs from index")
            groups.setdefault(key, set()).update((part - 1, part, part + 1))
        if mode == "parent":
            if not self.parents and groups:
                raise ValueError("Parent expansion requires the standard library root")
            return [self.parents[key] for key in groups]
        return [
            self.parts[key, i]
            for key, parts in groups.items()
            for i in sorted(parts)
            if (key, i) in self.parts
        ]


async def index_library(store, model):
    docs = list(passages(Path(sysconfig.get_path("stdlib"))))
    print(
        f"{SOURCE} | {len(docs)} passages | {len({d.metadata['file'] for d in docs})} files",
        flush=True,
    )
    vectors = []
    for start in range(0, len(docs), 256):
        batch = docs[start : start + 256]
        vectors.extend(await model.aembed_documents([d.page_content for d in batch]))
    await store.replace_source(docs, vectors)
    print("Index committed.")


async def compare(retriever):
    for module in ("gzip", "bz2", "lzma"):
        question = (
            f"I use the {module} module. How do I open a compressed file in text mode?"
        )
        target = f"{module}.open"
        print(f"\n{question}")
        for label, query in (
            ("original", question),
            ("rewrite", focus_query(question)),
        ):
            hits = await retriever.search(query, candidates=10, limit=20)
            names = [h.document.metadata["symbol"] for h in hits]
            rank = names.index(target) + 1 if target in names else "absent"
            print(f"{label} | {target} rank {rank} | top three {', '.join(names[:3])}")


async def run(args):
    engine = vector_engine(get_settings().database_url)
    try:
        if not args.index:
            async with engine.connect() as conn:
                if not await conn.run_sync(
                    lambda db: inspect(db).has_table("document_chunks", schema=SCHEMA)
                ):
                    raise SystemExit(
                        "Run with --index to create the standard library index."
                    )
        model = LocalEmbeddings()
        store = VectorStore(
            engine.execution_options(schema_translate_map={None: SCHEMA})
        )
        if args.index:
            async with engine.begin() as conn:
                await conn.execute(CreateSchema(SCHEMA, if_not_exists=True))
            await store.initialize()
            await index_library(store, model)
        if args.compare or args.query:
            async with HybridRetriever.open(store, model, SOURCE) as retriever:
                if not retriever.index.documents:
                    raise SystemExit("Run with --index for this Python version first.")
                if args.compare:
                    await compare(retriever)
                if args.query:
                    if args.multi:
                        focused = focus_query(args.query)
                        print(
                            f"Second query: {focused}"
                            if focused != args.query
                            else "Single query (no rewrite)"
                        )
                        hits = await multi_search(
                            retriever, CrossEncoder(), args.query, focused
                        )
                    elif args.context:
                        pool = await retriever.search(
                            args.query, candidates=10, limit=10
                        )
                        hits = CrossEncoder().rerank(args.query, pool)[:3]
                    else:
                        hits = await retriever.search(args.query)
                    docs = [hit.document for hit in hits]
                    if args.context:
                        root = (
                            Path(sysconfig.get_path("stdlib"))
                            if args.context == "parent"
                            else None
                        )
                        docs = ContextIndex(
                            retriever.index.documents, root=root
                        ).expand(docs, args.context)
                    for i, doc in enumerate(docs, 1):
                        meta = doc.metadata
                        label = (
                            f"part {meta['part'] + 1}"
                            if "part" in meta
                            else "full docstring"
                        )
                        print(f"\n{i}. {meta['file']}:{meta['line']} ({label})")
                        print(doc.page_content)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--index", action="store_true", help="Replace this Python version's index"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Test three context-sensitive queries"
    )
    parser.add_argument("query", nargs="?")
    parser.add_argument(
        "--multi",
        action="store_true",
        help="Fuse original and focused searches and rerank with the original question",
    )
    parser.add_argument(
        "--context",
        choices=("top3", "neighbors", "parent"),
        help="Rerank and optionally expand the best three passages",
    )
    args = parser.parse_args()
    if (args.multi or args.context) and not args.query:
        parser.error("--multi and --context require a question")
    if not (args.index or args.compare or args.query):
        parser.error("Provide --index, --compare or a question.")
    asyncio.run(run(args))
