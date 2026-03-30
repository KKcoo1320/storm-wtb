from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, StateGraph

from wtb.sdk import WTBTestBench, WorkflowProject


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "med_qa_dataset" / "data_clean"
QUESTION_PATH = DATASET_ROOT / "questions" / "US" / "4_options" / "phrases_no_exclude_test.jsonl"
TEXTBOOK_DIR = DATASET_ROOT / "textbooks" / "en"
OUTPUT_DIR = ROOT / "benchmark_outputs" / "storm_wiki_shape_medqa"
CACHE_PATH = OUTPUT_DIR / "corpus_cache.pkl"
TOKEN_RE = re.compile(r"[a-z0-9]+")


class QAState(TypedDict, total=False):
    question: str
    options: Dict[str, str]
    answer_idx: str
    answer: str
    meta_info: str
    metamap_phrases: List[str]
    conversation_log: List[Dict[str, Any]]
    curated_evidence: List[Dict[str, Any]]
    outline_sections: List[Dict[str, Any]]
    draft_candidates: List[Dict[str, Any]]
    selected_contexts: List[Dict[str, Any]]
    predicted_idx: str
    predicted_answer: str
    confidence_margin: float
    correct: bool
    accuracy: float
    overall_score: float
    top_contexts: List[str]


@dataclass
class CorpusChunk:
    chunk_id: str
    source: str
    text: str
    token_counts: Counter
    norm: float


@dataclass
class CorpusIndex:
    chunks: List[CorpusChunk]
    idf: Dict[str, float]


_CORPUS_INDEX: CorpusIndex | None = None


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def tfidf_counts(tokens: List[str], idf: Dict[str, float]) -> Counter:
    counts = Counter(tokens)
    return Counter({token: count * idf.get(token, 1.0) for token, count in counts.items()})


def cosine_similarity(left: Counter, right: Counter, right_norm: float) -> float:
    if not left or not right:
        return 0.0
    left_norm = math.sqrt(sum(v * v for v in left.values())) or 1.0
    dot = 0.0
    for token, value in left.items():
        dot += value * right.get(token, 0.0)
    return dot / (left_norm * right_norm)


def build_corpus_index(force_rebuild: bool = False) -> CorpusIndex:
    if not force_rebuild and CACHE_PATH.exists():
        with CACHE_PATH.open("rb") as fh:
            return pickle.load(fh)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    chunks: List[CorpusChunk] = []
    docs = sorted(TEXTBOOK_DIR.glob("*.txt"))
    for doc in docs:
        text = doc.read_text(encoding="utf-8", errors="ignore")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunk_index = 0
        for paragraph in paragraphs:
            tokens = tokenize(paragraph)
            if len(tokens) < 20:
                continue
            window = 140
            stride = 110
            for start in range(0, len(tokens), stride):
                token_slice = tokens[start:start + window]
                if len(token_slice) < 20:
                    continue
                chunk_text = " ".join(token_slice)
                counts = Counter(token_slice)
                norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
                chunks.append(
                    CorpusChunk(
                        chunk_id=f"{doc.stem}:{chunk_index}",
                        source=doc.name,
                        text=chunk_text,
                        token_counts=counts,
                        norm=norm,
                    )
                )
                chunk_index += 1
                if start + window >= len(tokens):
                    break

    df = Counter()
    for chunk in chunks:
        df.update(chunk.token_counts.keys())

    total_docs = max(len(chunks), 1)
    idf = {
        token: math.log((1 + total_docs) / (1 + freq)) + 1.0
        for token, freq in df.items()
    }

    index = CorpusIndex(chunks=chunks, idf=idf)
    with CACHE_PATH.open("wb") as fh:
        pickle.dump(index, fh)
    return index


def get_corpus_index() -> CorpusIndex:
    global _CORPUS_INDEX
    if _CORPUS_INDEX is None:
        _CORPUS_INDEX = build_corpus_index()
    return _CORPUS_INDEX


def create_graph():
    graph = StateGraph(QAState)
    graph.add_node("knowledge_curation", knowledge_curation)
    graph.add_node("outline_generation", outline_generation)
    graph.add_node("article_generation", article_generation)
    graph.add_node("article_polish", article_polish)
    graph.add_node("evaluate_prediction", evaluate_prediction)
    graph.set_entry_point("knowledge_curation")
    graph.add_edge("knowledge_curation", "outline_generation")
    graph.add_edge("outline_generation", "article_generation")
    graph.add_edge("article_generation", "article_polish")
    graph.add_edge("article_polish", "evaluate_prediction")
    graph.add_edge("evaluate_prediction", END)
    return graph


def retrieve_chunks(tokens: List[str], top_k: int, weight: float = 1.0) -> List[Dict[str, Any]]:
    index = get_corpus_index()
    query_vector = tfidf_counts(tokens, index.idf)
    scored: List[tuple[float, CorpusChunk]] = []
    for chunk in index.chunks:
        score = cosine_similarity(query_vector, chunk.token_counts, chunk.norm)
        if score > 0:
            scored.append((score * weight, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "chunk_id": chunk.chunk_id,
            "source": chunk.source,
            "text": chunk.text,
            "score": score,
        }
        for score, chunk in scored[:top_k]
    ]


def knowledge_curation(state: QAState) -> Dict[str, Any]:
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "storm_wiki")
    top_k = int(variant.get("top_k", 3))
    question_tokens = tokenize(state["question"])
    conversation_log: List[Dict[str, Any]] = []
    curated_evidence: List[Dict[str, Any]] = []

    personas = [{"persona": "general_writer", "tokens": question_tokens, "weight": 1.0}]
    if strategy in {"storm_wiki", "storm_wiki_hybrid"}:
        for phrase in state.get("metamap_phrases", [])[:4]:
            phrase_tokens = tokenize(phrase)
            if len(phrase_tokens) >= 2:
                personas.append(
                    {
                        "persona": "specialist_writer",
                        "tokens": phrase_tokens,
                        "weight": 0.8,
                    }
                )

    for item in personas:
        contexts = retrieve_chunks(item["tokens"], top_k=top_k, weight=item["weight"])
        conversation_log.append(
            {
                "persona": item["persona"],
                "question": state["question"],
                "evidence_count": len(contexts),
            }
        )
        curated_evidence.extend(contexts)

    curated_evidence.sort(key=lambda entry: entry["score"], reverse=True)
    unique_evidence: List[Dict[str, Any]] = []
    seen = set()
    for entry in curated_evidence:
        if entry["chunk_id"] in seen:
            continue
        seen.add(entry["chunk_id"])
        unique_evidence.append(entry)

    return {
        "conversation_log": conversation_log,
        "curated_evidence": unique_evidence[: top_k * 3],
        "top_contexts": [entry["text"] for entry in unique_evidence[:3]],
    }


def outline_generation(state: QAState) -> Dict[str, Any]:
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "storm_wiki")
    sections: List[Dict[str, Any]] = [
        {
            "section": "Clinical interpretation",
            "tokens": tokenize(state["question"]),
        }
    ]

    if strategy in {"storm_wiki", "storm_wiki_hybrid"}:
        for phrase in state.get("metamap_phrases", [])[:3]:
            phrase_tokens = tokenize(phrase)
            if len(phrase_tokens) >= 2:
                sections.append(
                    {
                        "section": f"Supporting angle: {phrase[:40]}",
                        "tokens": phrase_tokens,
                    }
                )

    if strategy in {"storm_wiki_option", "storm_wiki_hybrid"}:
        for key, option_text in state["options"].items():
            sections.append(
                {
                    "section": f"Candidate {key}",
                    "option": key,
                    "tokens": tokenize(state["question"]) + tokenize(option_text),
                }
            )

    return {"outline_sections": sections}


def article_generation(state: QAState) -> Dict[str, Any]:
    variant = state.get("_variant_config", {})
    top_k = int(variant.get("top_k", 3))
    drafted: List[Dict[str, Any]] = []
    merged_contexts: List[Dict[str, Any]] = list(state.get("curated_evidence", []))

    for section in state.get("outline_sections", []):
        section_contexts = retrieve_chunks(section["tokens"], top_k=top_k, weight=0.9)
        drafted.append(
            {
                "section": section["section"],
                "option": section.get("option"),
                "contexts": section_contexts,
            }
        )
        merged_contexts.extend(section_contexts)

    merged_contexts.sort(key=lambda entry: entry["score"], reverse=True)
    unique_contexts: List[Dict[str, Any]] = []
    seen = set()
    for entry in merged_contexts:
        if entry["chunk_id"] in seen:
            continue
        seen.add(entry["chunk_id"])
        unique_contexts.append(entry)

    return {
        "draft_candidates": drafted,
        "selected_contexts": unique_contexts[:6],
    }


def article_polish(state: QAState) -> Dict[str, Any]:
    index = get_corpus_index()
    variant = state.get("_variant_config", {})
    strategy = variant.get("strategy", "storm_wiki")

    contexts = state.get("selected_contexts", [])
    if not contexts:
        first_key = sorted(state["options"].keys())[0]
        return {
            "predicted_idx": first_key,
            "predicted_answer": state["options"][first_key],
            "confidence_margin": 0.0,
        }

    question_tokens = tokenize(state["question"])
    lexical_pool = Counter()
    option_votes = Counter()
    for ctx in contexts:
        for token in tokenize(ctx["text"]):
            lexical_pool[token] += ctx["score"]

    for draft in state.get("draft_candidates", []):
        if draft.get("option"):
            for ctx in draft["contexts"]:
                option_votes[draft["option"]] += ctx["score"]

    rankings: List[tuple[float, str, str]] = []
    for key, option_text in state["options"].items():
        option_tokens = tokenize(option_text)
        option_vector = tfidf_counts(question_tokens + option_tokens, index.idf)
        lexical_score = sum(lexical_pool.get(token, 0.0) for token in option_tokens)
        semantic_score = 0.0
        for ctx in contexts:
            ctx_counts = Counter(tokenize(ctx["text"]))
            ctx_norm = math.sqrt(sum(v * v for v in ctx_counts.values())) or 1.0
            semantic_score = max(semantic_score, cosine_similarity(option_vector, ctx_counts, ctx_norm))

        if strategy == "storm_wiki":
            final_score = lexical_score + 0.25 * semantic_score
        elif strategy == "storm_wiki_option":
            final_score = 0.65 * lexical_score + 0.35 * semantic_score + 0.35 * option_votes.get(key, 0.0)
        else:
            final_score = 0.75 * lexical_score + 0.35 * semantic_score + 0.25 * option_votes.get(key, 0.0)

        rankings.append((final_score, key, option_text))

    rankings.sort(key=lambda item: item[0], reverse=True)
    best = rankings[0]
    runner_up = rankings[1][0] if len(rankings) > 1 else 0.0
    return {
        "predicted_idx": best[1],
        "predicted_answer": best[2],
        "confidence_margin": best[0] - runner_up,
    }


def evaluate_prediction(state: QAState) -> Dict[str, Any]:
    correct = state.get("predicted_idx") == state.get("answer_idx")
    score = 1.0 if correct else 0.0
    return {
        "correct": correct,
        "accuracy": score,
        "overall_score": score,
    }


def load_questions(sample_size: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with QUESTION_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows.append(row)
            if len(rows) >= sample_size:
                break
    return rows


def run_benchmark(sample_size: int, force_rebuild: bool = False) -> Dict[str, Any]:
    if force_rebuild and CACHE_PATH.exists():
        CACHE_PATH.unlink()

    start_time = time.time()
    corpus = get_corpus_index()
    questions = load_questions(sample_size)

    bench = WTBTestBench.create(mode="development", data_dir=str(OUTPUT_DIR / "wtb_data"))
    project = WorkflowProject(
        name=f"storm_wiki_shape_benchmark_{int(time.time())}",
        graph_factory=create_graph,
        description="WTB adaptation of the official STORM Wiki pipeline shape",
    )
    bench.register_project(project)

    variants = [
        {"name": "storm_wiki", "config": {"strategy": "storm_wiki", "top_k": 3}},
        {"name": "storm_wiki_option", "config": {"strategy": "storm_wiki_option", "top_k": 3}},
        {"name": "storm_wiki_hybrid", "config": {"strategy": "storm_wiki_hybrid", "top_k": 4}},
    ]

    results: Dict[str, Any] = {
        "sample_size": sample_size,
        "corpus_chunks": len(corpus.chunks),
        "textbook_files": len(list(TEXTBOOK_DIR.glob("*.txt"))),
        "variants": {},
        "duration_seconds": 0.0,
        "implementation_note": (
            "This benchmark follows the official STORM Wiki pipeline shape: "
            "knowledge_curation -> outline_generation -> article_generation -> article_polish."
        ),
    }

    for variant in variants:
        name = variant["name"]
        variant_failures: List[Dict[str, Any]] = []
        correct = 0
        for idx, row in enumerate(questions):
            execution = bench.run(
                project=project.name,
                initial_state=row,
                variant_config=variant["config"],
            )
            final_state = bench.get_state(execution.id).workflow_variables
            is_correct = bool(final_state.get("correct"))
            correct += int(is_correct)

            if not is_correct:
                variant_failures.append(
                    {
                        "question_number": idx + 1,
                        "question": row["question"],
                        "gold_idx": row["answer_idx"],
                        "gold_answer": row["answer"],
                        "predicted_idx": final_state.get("predicted_idx"),
                        "predicted_answer": final_state.get("predicted_answer"),
                        "confidence_margin": final_state.get("confidence_margin"),
                        "meta_info": row.get("meta_info"),
                        "top_contexts": final_state.get("top_contexts", []),
                        "selected_contexts": final_state.get("selected_contexts", []),
                        "options": row["options"],
                    }
                )

        accuracy = correct / len(questions) if questions else 0.0
        results["variants"][name] = {
            "accuracy": accuracy,
            "correct": correct,
            "incorrect": len(questions) - correct,
            "failures": variant_failures,
        }

    results["duration_seconds"] = time.time() - start_time
    return results


def write_reports(results: Dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# STORM Wiki Shape MedQA Benchmark",
        "",
        results["implementation_note"],
        "",
        f"- Sample size: {results['sample_size']}",
        f"- Textbook files: {results['textbook_files']}",
        f"- Corpus chunks: {results['corpus_chunks']}",
        f"- Duration (s): {results['duration_seconds']:.2f}",
        "",
        "## Variant Results",
        "",
    ]

    for name, info in results["variants"].items():
        lines.append(f"### {name}")
        lines.append(f"- Accuracy: {info['accuracy']:.3f} ({info['correct']}/{results['sample_size']})")
        lines.append(f"- Failure count: {info['incorrect']}")
        lines.append("")
        for failure in info["failures"][:5]:
            lines.append(f"- Q{failure['question_number']}: predicted `{failure['predicted_idx']}` but gold was `{failure['gold_idx']}`")
            lines.append(f"  Question: {failure['question']}")
            lines.append(f"  Gold: {failure['gold_answer']}")
            lines.append(f"  Predicted: {failure['predicted_answer']}")
        lines.append("")
        (OUTPUT_DIR / f"failures_{name}.json").write_text(json.dumps(info["failures"], indent=2), encoding="utf-8")

    (OUTPUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a STORM Wiki pipeline-shaped benchmark with WTB.")
    parser.add_argument("--sample-size", type=int, default=20, help="Number of test examples to run.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild the textbook corpus cache.")
    args = parser.parse_args()

    results = run_benchmark(sample_size=args.sample_size, force_rebuild=args.force_rebuild)
    write_reports(results)

    print(json.dumps({
        "sample_size": results["sample_size"],
        "duration_seconds": round(results["duration_seconds"], 2),
        "variants": {
            name: {
                "accuracy": round(info["accuracy"], 4),
                "incorrect": info["incorrect"],
            }
            for name, info in results["variants"].items()
        },
        "output_dir": str(OUTPUT_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
