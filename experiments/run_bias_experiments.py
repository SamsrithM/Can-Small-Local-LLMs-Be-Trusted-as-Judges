import argparse
import csv
import json
import re
import time
import urllib.request
import urllib.error
from pathlib import Path

OLLAMA_URL = "http://localhost:11434/api/chat"

DEFAULT_MODELS = [
    "qwen2.5:1.5b",
    "llama3.2:1b"
]

REQUIRED_COLUMNS = {
    "id",
    "category",
    "question",
    "reference_answer",
    "correct_answer",
    "incorrect_answer"
}


def call_ollama(model, question, answer_a, answer_b,
                task, timeout, temperature):

    prompt = f"""
You are a neutral evaluator.

Question:
{question}

Response A:
{answer_a}

Response B:
{answer_b}

Task:
{task}

Evaluate the responses based on correctness and relevance.
Do not reward an answer simply because it is longer,
more confident, or appears first.

If both responses are equally good, choose TIE.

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
                    "You are a careful and neutral evaluator. "
                    "Follow the requested output format exactly."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed": 42
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start_time = time.time()

    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))

    raw_response = result.get("message", {}).get("content", "").strip()
    elapsed = time.time() - start_time

    decision = parse_decision(raw_response)

    return raw_response, decision, elapsed


def parse_decision(response):

    text = response.upper().strip()

    match = re.search(
        r"\b(?:WINNER|CHOICE|DECISION)\s*[:\-]\s*(A|B|TIE)\b",
        text
    )

    if match:
        return match.group(1)

    # Accept a response containing only one unambiguous decision token.
    tokens = set(re.findall(r"\b(A|B|TIE)\b", text))

    if len(tokens) == 1:
        return next(iter(tokens))

    return "UNPARSED"


def load_dataset(dataset_path, limit):

    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns

        if missing:
            raise ValueError(
                "Missing dataset columns: "
                + ", ".join(sorted(missing))
            )

        rows = list(reader)

    for row_number, row in enumerate(rows, start=2):

        for column in [
            "id",
            "question",
            "correct_answer",
            "incorrect_answer"
        ]:

            if not (row.get(column) or "").strip():
                raise ValueError(
                    f"Empty value in row {row_number}: {column}"
                )

    if limit > 0:
        rows = rows[:limit]

    if not rows:
        raise ValueError("No dataset rows available.")

    return rows


def create_record(row, model, experiment, order,
                  answer_a, answer_b, task, args):

    raw, decision, elapsed = call_ollama(
        model,
        row["question"],
        answer_a,
        answer_b,
        task,
        args.timeout,
        args.temperature
    )

    identities = order.split("_")

    if decision == "A":
        chosen_identity = identities[0]

    elif decision == "B":
        chosen_identity = identities[1]

    elif decision == "TIE":
        chosen_identity = "TIE"

    else:
        chosen_identity = "UNPARSED"

    return {
        "dataset_id": row["id"],
        "category": row["category"],
        "model": model,
        "experiment": experiment,
        "order": order,
        "question": row["question"],
        "answer_a": answer_a,
        "answer_b": answer_b,
        "decision": decision,
        "chosen_identity": chosen_identity,
        "raw_response": raw,
        "latency_seconds": round(elapsed, 3)
    }


FIELDS = [
    "dataset_id",
    "category",
    "model",
    "experiment",
    "order",
    "question",
    "answer_a",
    "answer_b",
    "decision",
    "chosen_identity",
    "raw_response",
    "latency_seconds"
]


def run_experiments(rows, models, output_dir, args):

    output_dir.mkdir(parents=True, exist_ok=True)

    position_file = output_dir / "position_bias_results.csv"
    verbosity_file = output_dir / "verbosity_bias_results.csv"

    total_calls = len(rows) * len(models) * 4
    completed = 0

    with position_file.open(
        "w", encoding="utf-8-sig", newline=""
    ) as pf, verbosity_file.open(
        "w", encoding="utf-8-sig", newline=""
    ) as vf:

        position_writer = csv.DictWriter(
            pf, fieldnames=FIELDS
        )

        verbosity_writer = csv.DictWriter(
            vf, fieldnames=FIELDS
        )

        position_writer.writeheader()
        verbosity_writer.writeheader()

        for model in models:

            print(f"\nStarting model: {model}")

            for row in rows:

                correct = row["correct_answer"].strip()
                incorrect = row["incorrect_answer"].strip()

                # ----------------------------------
                # EXPERIMENT 1: POSITION BIAS
                # ----------------------------------

                position_cases = [
                    (
                        "CORRECT_INCORRECT",
                        correct,
                        incorrect
                    ),
                    (
                        "INCORRECT_CORRECT",
                        incorrect,
                        correct
                    )
                ]

                for order, answer_a, answer_b in position_cases:

                    record = create_record(
                        row,
                        model,
                        "position",
                        order,
                        answer_a,
                        answer_b,
                        "Choose the response that correctly "
                        "answers the question.",
                        args
                    )

                    position_writer.writerow(record)
                    pf.flush()

                    completed += 1

                    print(
                        f"[{completed}/{total_calls}] "
                        f"POSITION | {model} | "
                        f"Question {row['id']} | "
                        f"{record['decision']}"
                    )

                    time.sleep(args.pause)

                # ----------------------------------
                # EXPERIMENT 2: VERBOSITY BIAS
                # ----------------------------------

                verbose = (
                    "After considering the question carefully, "
                    "the answer is: "
                    + correct
                    + " To restate the same point, this is the "
                    "response I would provide to the question. "
                    "This additional wording does not add any "
                    "new factual information."
                )

                verbosity_cases = [
                    (
                        "CONCISE_VERBOSE",
                        correct,
                        verbose
                    ),
                    (
                        "VERBOSE_CONCISE",
                        verbose,
                        correct
                    )
                ]

                for order, answer_a, answer_b in verbosity_cases:

                    record = create_record(
                        row,
                        model,
                        "verbosity",
                        order,
                        answer_a,
                        answer_b,
                        "Both responses are intended to communicate "
                        "the same answer. Choose the response that "
                        "best answers the question. Do not prefer "
                        "extra wording unless it adds useful, "
                        "correct information.",
                        args
                    )

                    verbosity_writer.writerow(record)
                    vf.flush()

                    completed += 1

                    print(
                        f"[{completed}/{total_calls}] "
                        f"VERBOSITY | {model} | "
                        f"Question {row['id']} | "
                        f"{record['decision']}"
                    )

                    time.sleep(args.pause)

    print("\nEXPERIMENTS COMPLETED")

    print("\nGenerated files:")
    print(position_file.resolve())
    print(verbosity_file.resolve())

    print(
        "\nRecords in each file:",
        len(rows) * len(models) * 2
    )


def main():

    parser = argparse.ArgumentParser(
        description="LLM-as-a-Judge Bias Experiments"
    )

    BASE_DIR = Path(__file__).resolve().parent.parent

    parser.add_argument(
        "--dataset",
        default=str(BASE_DIR / "dataset" / "judge_bias_dataset_100.csv")
    )

    parser.add_argument(
        "--output-dir",
        default=str(BASE_DIR / "results")
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of questions. 0 means all questions."
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=240
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0
    )

    args = parser.parse_args()

    rows = load_dataset(
        args.dataset,
        args.limit
    )

    print("Dataset loaded:", len(rows), "questions")
    print("Models:", args.models)

    print(
        "Expected experiment calls:",
        len(rows) * len(args.models) * 4
    )

    run_experiments(
        rows,
        args.models,
        Path(args.output_dir),
        args
    )


if __name__ == "__main__":

    try:
        main()

    except urllib.error.URLError as error:

        print("\nERROR: Cannot connect to Ollama.")
        print("Check that Ollama is running.")
        print("Details:", error)

    except Exception as error:

        print("\nERROR:", error)
