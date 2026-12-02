"""Evaluate exact cosine retrieval and calibrate a score threshold on a disjoint split."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = "BAAI/bge-small-zh-v1.5"
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
TOP_K = 3


def load_encoder(allow_download=False, model_path=None):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(4)
    if model_path:
        return SentenceTransformer(str(model_path), local_files_only=True, device="cpu")
    return SentenceTransformer(MODEL, revision=REVISION, local_files_only=not allow_download, device="cpu")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class Retriever:
    def __init__(self, documents, embedder, prefix=QUERY_PREFIX):
        self.prefix = prefix
        self.documents = documents
        self.embedder = embedder
        inputs = [row["title"] + "。" + row["text"] for row in documents]
        self.vectors = embedder.encode(inputs, normalize_embeddings=True)

    def rank_many(self, questions):
        queries = self.embedder.encode(
            [self.prefix + question for question in questions],
            normalize_embeddings=True,
        )
        return [self._rank(similarity) for similarity in queries @ self.vectors.T]

    def _rank(self, similarities):
        indices = np.argsort(-similarities, kind="stable")[:TOP_K]
        return [
            {
                **self.documents[index],
                "source": "data/knowledge.jsonl#" + self.documents[index]["id"],
                "score": float(similarities[index]),
            }
            for index in indices
        ]


def rank_cases(retriever, cases):
    ranked = retriever.rank_many([case["question"] for case in cases])
    return [
        {
            **case,
            "first_score": hits[0]["score"],
            "top_ids": [hit["id"] for hit in hits],
        }
        for case, hits in zip(cases, ranked, strict=True)
    ]


def calibrate(rows):
    positives = [row["first_score"] for row in rows if row["expected_id"] is not None]
    negatives = [row["first_score"] for row in rows if row["expected_id"] is None]
    boundaries = sorted(set(positives + negatives))
    thresholds = [0.0, *[(a + b) / 2 for a, b in zip(boundaries, boundaries[1:])], 1.0]

    def balanced_accuracy(threshold):
        coverage = np.mean(np.asarray(positives) >= threshold)
        specificity = np.mean(np.asarray(negatives) < threshold)
        return float((coverage + specificity) / 2)

    threshold = max(thresholds, key=lambda value: (balanced_accuracy(value), value))
    return threshold, balanced_accuracy(threshold)


def summarize(rows):
    result = {}
    for kind in ["answerable", "direct", "paraphrase", "unanswerable"]:
        group = (
            [row for row in rows if row["expected_id"] is not None]
            if kind == "answerable"
            else [row for row in rows if row["kind"] == kind]
        )
        result[kind] = {"total": len(group)}
        if kind == "unanswerable":
            result[kind]["rejected"] = sum(not row["accepted"] for row in group)
            continue
        reciprocals = [
            1 / (row["top_ids"].index(row["expected_id"]) + 1) if row["expected_id"] in row["top_ids"] else 0.0
            for row in group
        ]
        result[kind].update(
            {
                "mrr_at_3": sum(reciprocals) / len(group),
                "recall_at_3": sum(score > 0 for score in reciprocals) / len(group),
                "top1_hit_raw": sum(row["expected_id"] == row["top_ids"][0] for row in group),
                "top3_hit_raw": sum(row["expected_id"] in row["top_ids"] for row in group),
                "top1_hit_with_gate": sum(
                    row["accepted"] and row["expected_id"] == row["top_ids"][0]
                    for row in group
                ),
                "rejected": sum(not row["accepted"] for row in group),
            }
        )
    return result


def run_variant(retriever, cases):
    calibration = rank_cases(retriever, [r for r in cases if r["split"] == "calibration"])
    threshold, calibration_score = calibrate(calibration)
    evaluation = rank_cases(retriever, [r for r in cases if r["split"] == "evaluation"])
    evaluation = [{**row, "accepted": row["first_score"] >= threshold} for row in evaluation]
    return {"threshold": threshold, "calibration_balanced_accuracy": calibration_score,
            "metrics": summarize(evaluation), "calibration_cases": calibration, "evaluation_cases": evaluation}


def evaluate(allow_download=False, model_path=None):
    documents = read_jsonl(ROOT / "data/knowledge.jsonl")
    cases = read_jsonl(ROOT / "data/questions.jsonl")
    ids = {row["id"] for row in documents}
    if len(documents) != len(ids) or len({row["question"] for row in cases}) != len(cases):
        raise ValueError("Documents and questions must have unique identifiers and query text.")
    if any(row["expected_id"] is not None and row["expected_id"] not in ids for row in cases):
        raise ValueError("A gold document is absent from the corpus.")
    retriever = Retriever(documents, load_encoder(allow_download, model_path))
    prefixed = run_variant(retriever, cases)
    retriever.prefix = ""
    plain = run_variant(retriever, cases)
    return {"model": "custom-local-model" if model_path else MODEL,
            "revision": None if model_path else REVISION, "document_count": len(documents),
            "dimensions": int(retriever.vectors.shape[1]), "top_k": TOP_K,
            "with_query_instruction": prefixed, "without_query_instruction": plain}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-download", action="store_true", help="Download the pinned BGE revision if missing.")
    parser.add_argument("--model-path", type=Path, help="Use an existing local embedding model.")
    parser.add_argument("--output", type=Path, required=True, help="Create a new JSON file with both variants.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output file.")
    report = evaluate(args.allow_download, args.model_path)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for key in ["with_query_instruction", "without_query_instruction"]:
        print(key, json.dumps(report[key]["metrics"], indent=2))
