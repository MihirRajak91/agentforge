"""Measure docstring evidence coverage and context size on the Step 9 queries."""

import argparse
import asyncio
import json
import sysconfig
from pathlib import Path

from app.rag.rerank import MODEL, REVISION
from app.rag.store import MODEL_ID
from scripts.benchmark_evidence import PROBES, retrieve_cases
from scripts.benchmark_multi_query import collect
from scripts.stdlib_search import SOURCE, ContextIndex

MODES = ("top3", "neighbors", "parent")
TARGETS = ("gzip.open", "asyncio.tasks.sleep", "shutil.copytree", "base64.b64encode")
REFERENCES = {
    q: (symbol, phrase)
    for (q, phrase), symbol in zip(PROBES["answerable"], TARGETS, strict=True)
}


def describe(docs, question, tokenizer):
    text = "\n\n".join(d.page_content for d in docs)
    result = {
        "passages": len(docs),
        "characters": len(text),
        "tokens": len(
            tokenizer.encode(
                text, add_special_tokens=False, truncation=False, verbose=False
            )
        ),
        "sources": [
            {
                "symbol": d.metadata["symbol"],
                "line": d.metadata["line"],
                "chunk": d.metadata.get("chunk_index"),
            }
            for d in docs
        ],
    }
    if question in REFERENCES:
        symbol, phrase = REFERENCES[question]
        result["found"] = any(
            d.metadata["symbol"] == symbol and phrase in d.page_content for d in docs
        )
    return result


async def measure(retriever, encoder):
    count, cases = await retrieve_cases(retriever, encoder)
    index = ContextIndex(
        retriever.index.documents, root=Path(sysconfig.get_path("stdlib"))
    )
    rows = []
    for case, hits in cases:
        question = case["question"]
        row = {"question": question, "group": case["group"]}
        seeds = [h.document for h in hits]
        for mode in MODES:
            row[mode] = describe(index.expand(seeds, mode), question, encoder.tokenizer)
        rows.append(row)
    return {
        "source": SOURCE,
        "chunks": count,
        "embeddings": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "rows": rows,
    }


def report(data):
    rows = data["rows"]
    print(
        f"{data['chunks']} chunks | {len(rows)} questions | passage text only, reranker tokenizer"
    )
    print("Tokens by method (+ reference found, - missing, blank unscored)")
    print(" ".join(f"{mode:>10}" for mode in MODES))
    for row in rows:
        cells = []
        for mode in MODES:
            result = row[mode]
            flag = {True: "+", False: "-", None: " "}[result.get("found")]
            cells.append(f"{result['tokens']:9}{flag}")
        print(*cells, row["question"])
    for mode in MODES:
        results = [r[mode] for r in rows]
        flags = [r["found"] for r in results if "found" in r]
        tokens = sum(r["tokens"] for r in results)
        print(
            f"{mode}: {sum(flags)}/{len(flags)} references | {tokens} tokens | {tokens / len(rows):.1f} mean"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", type=Path)
    group.add_argument("--save", type=Path)
    args = parser.parse_args()
    data = (
        json.loads(args.replay.read_text(encoding="utf-8"))
        if args.replay
        else asyncio.run(collect(measure))
    )
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    report(data)
