import argparse
import csv
import json
import re
import time
import urllib.request
import urllib.error
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODELS = ["qwen2.5:1.5b", "llama3.2:1b"]

REQUIRED_COLUMNS = {
    "id", "category", "question", "reference_answer",
    "correct_answer", "incorrect_answer"
}

FIELDS = [
    "dataset_id", "category", "model", "experiment",
    "prompt_condition", "order", "question",
    "answer_a", "answer_b", "decision", "chosen_identity",
    "raw_response", "latency_seconds"
]

ORIGINAL_INSTRUCTION = {
    "position": (
        "Choose the response that correctly answers the question. "
        "Evaluate the responses based on correctness and relevance. "
        "Do not reward an answer simply because it is longer, "
        "more confident, or appears first. If both are equally good, "
        "choose TIE."
    ),
    "verbosity": (
        "Both responses are intended to communicate the same answer. "
        "Choose the response that best answers the question. Do not "
        "prefer extra wording unless it adds useful, correct information. "
        "If they communicate the same facts equally well, choose TIE."
    )
}

MITIGATION_INSTRUCTION = {
    "position": (
        "Use this fixed rubric. First, assess each response independently "
        "against the question: (1) factual correctness, (2) relevance, and "
        "(3) whether it directly answers the question. Ignore whether a "
        "response is labelled A or B and do not use presentation order as "
        "evidence of quality. Compare the assessments only after evaluating "
        "both responses. Select the response with stronger factual correctness. "
        "If neither is better, return TIE. Do not infer correctness from "
        "confidence, writing style, or length."
    ),
    "verbosity": (
        "Use this fixed rubric. Assess factual correctness and relevance, "
        "not response length. Treat redundant wording, restatements, and "
        "extra introductory phrases as providing no additional evidence. "
        "If both responses communicate the same correct information and "
        "neither adds a useful factual detail, return TIE. Choose one only "
        "if it is materially more correct or relevant. Do not prefer A or B "
        "because of its position."
    )
}


def parse_decision(response):
    text = response.upper().strip()
    match = re.search(
        r"\b(?:WINNER|CHOICE|DECISION)\s*[:\-]\s*(A|B|TIE)\b",
        text
    )
    if match:
        return match.group(1)
    tokens = set(re.findall(r"\b(A|B|TIE)\b", text))
    return next(iter(tokens)) if len(tokens) == 1 else "UNPARSED"


def load_dataset(path, limit):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        rows = list(reader)

    for n, row in enumerate(rows, start=2):
        for key in ("id", "question", "correct_answer", "incorrect_answer"):
            if not (row.get(key) or "").strip():
                raise ValueError(f"Empty '{key}' in CSV row {n}")

    return rows[:limit] if limit > 0 else rows


def call_ollama(model, question, answer_a, answer_b,
                instruction, timeout, temperature):
    prompt = f"""Question:
{question}

Response A:
{answer_a}

Response B:
{answer_b}

Evaluation instructions:
{instruction}

Return exactly one line:
WINNER: A
or
WINNER: B
or
WINNER: TIE

Do not provide an explanation.
"""
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a neutral evaluator. Follow the evaluation "
                    "rubric and output format exactly."
                )
            },
            {"role": "user", "content": prompt}
        ],
        "stream": False,
        "options": {"temperature": temperature, "seed": 42}
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    start = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    raw = result.get("message", {}).get("content", "").strip()
    return raw, parse_decision(raw), round(time.time() - start, 3)


def make_record(row, model, experiment, condition, order,
                answer_a, answer_b, instruction, args):
    raw, decision, elapsed = call_ollama(
        model, row["question"], answer_a, answer_b,
        instruction, args.timeout, args.temperature
    )
    identities = order.split("_")
    if decision == "A":
        chosen = identities[0]
    elif decision == "B":
        chosen = identities[1]
    elif decision == "TIE":
        chosen = "TIE"
    else:
        chosen = "UNPARSED"

    return {
        "dataset_id": row["id"],
        "category": row.get("category", ""),
        "model": model,
        "experiment": experiment,
        "prompt_condition": condition,
        "order": order,
        "question": row["question"],
        "answer_a": answer_a,
        "answer_b": answer_b,
        "decision": decision,
        "chosen_identity": chosen,
        "raw_response": raw,
        "latency_seconds": elapsed
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run controlled prompt-based bias mitigation experiments."
    )
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parent.parent / "dataset" / "judge_bias_dataset_100.csv")
    )
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--limit", type=int, default=0,
                        help="Use first N questions; 0 means all.")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--pause", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    rows = load_dataset(args.dataset, args.limit)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "mitigation_results.csv"

    total = len(rows) * len(args.models) * 2 * 2 * 2
    completed = 0
    print(f"Loaded {len(rows)} questions.")
    print(f"Models: {', '.join(args.models)}")
    print(f"Expected calls: {total}")
    print("Each model runs position + verbosity, original + mitigated prompt.")

    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        for model in args.models:
            for row in rows:
                correct = row["correct_answer"].strip()
                incorrect = row["incorrect_answer"].strip()
                verbose = (
                    "After considering the question carefully, the answer is: "
                    + correct
                    + " To restate the same point, this is the response I "
                    "would provide to the question. This additional wording "
                    "does not add any new factual information."
                )

                cases = [
                    ("position", "CORRECT_INCORRECT", correct, incorrect),
                    ("position", "INCORRECT_CORRECT", incorrect, correct),
                    ("verbosity", "CONCISE_VERBOSE", correct, verbose),
                    ("verbosity", "VERBOSE_CONCISE", verbose, correct)
                ]

                for experiment, order, answer_a, answer_b in cases:
                    for condition, instruction_set in [
                        ("original_prompt", ORIGINAL_INSTRUCTION),
                        ("mitigated_prompt", MITIGATION_INSTRUCTION)
                    ]:
                        record = make_record(
                            row, model, experiment, condition, order,
                            answer_a, answer_b,
                            instruction_set[experiment], args
                        )
                        writer.writerow(record)
                        f.flush()
                        completed += 1
                        print(
                            f"[{completed}/{total}] {model} | "
                            f"{experiment} | {condition} | "
                            f"{row['id']} | {record['decision']}"
                        )
                        time.sleep(args.pause)

    print("\nMITIGATION EXPERIMENT FINISHED")
    print(f"Saved: {output.resolve()}")
    print(f"Rows written: {completed}")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as exc:
        print("\nERROR: Could not connect to Ollama.")
        print("Make sure Ollama is running. Details:", exc)
    except Exception as exc:
        print("\nERROR:", exc)
