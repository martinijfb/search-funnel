"""TREC-format run and qrels IO.

Run line:   qid Q0 docid rank score tag
Qrels line: qid 0 docid gain

In memory a run is {qid: {docid: score}} and qrels are {qid: {docid: gain}}, the
same shape ranx and pytrec_eval use. Rank is always derived from score (see
`ranked`), so the two can never disagree.
"""

from collections.abc import Iterable
from pathlib import Path

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, float]]


def ranked(docs: dict[str, float]) -> list[str]:
    """Doc ids by descending score. Ties break on doc id so ranking is deterministic."""
    return sorted(docs, key=lambda d: (-docs[d], d))


def write_run(run: Run, path: Path, tag: str, depth: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid in sorted(run):
            order = ranked(run[qid])[:depth]
            for rank, docid in enumerate(order, start=1):
                f.write(f"{qid} Q0 {docid} {rank} {run[qid][docid]:.6f} {tag}\n")


def read_run(path: Path, depth: int | None = None) -> Run:
    """`depth` keeps only the file's top ranks, so deep runs don't have to fit in memory."""
    run: Run = {}
    with open(path) as f:
        for line in f:
            qid, _, docid, rank, score, _ = line.split()
            if depth is None or int(rank) <= depth:
                run.setdefault(qid, {})[docid] = float(score)
    return run


def write_qrels(qrels: Qrels, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for qid in sorted(qrels):
            for docid in sorted(qrels[qid]):
                f.write(f"{qid} 0 {docid} {qrels[qid][docid]:g}\n")


def read_qrels(path: Path) -> Qrels:
    qrels: Qrels = {}
    with open(path) as f:
        for line in f:
            qid, _, docid, gain = line.split()
            qrels.setdefault(qid, {})[docid] = float(gain)
    return qrels


def qrels_from_rows(rows: Iterable[tuple[str, str, float]]) -> Qrels:
    qrels: Qrels = {}
    for qid, docid, gain in rows:
        qrels.setdefault(str(qid), {})[str(docid)] = float(gain)
    return qrels
