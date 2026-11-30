# Can Small Local LLMs Be Trusted as Judges? A Study of Position and Verbosity Bias

Project In **Generative AI**

**Authors:** Samsrith  

LLM-as-a-Judge means using a language model to decide which of two answers is better. This project asks whether two **small models that run locally on a laptop** can do that job without being swayed by presentation. We hold answer quality fixed and change only the *position* of an answer (first or second) or its *verbosity* (plain or padded), then check whether the verdict changes. We also test whether a rubric-style prompt reduces the effect.

No model is trained or fine-tuned. Everything runs locally through [Ollama](https://ollama.com), with no external API.

---

## Experiments

| Experiment | What changes | What stays fixed |
|---|---|---|
| **1. Position bias** | Order of a correct and an incorrect answer (C–I vs I–C) | The two answers |
| **2. Verbosity bias** | Plain answer vs the same answer padded with a filler sentence (both orders) | The information in the answer |
| **3. Mitigation** | Original instruction vs a stricter rubric prompt | Question, answers, output format |

- **Judges:** `qwen2.5:1.5b` and `llama3.2:1b`
- **Dataset:** 100 hand-made questions (25 each: General Knowledge, Mathematics, Science, Logical Reasoning), each with a reference answer, a correct answer and a plausible incorrect answer
- **Settings:** temperature 0, seed 42, one-line output (`WINNER: A`, `WINNER: B` or `WINNER: TIE`)
- **Records:** 2,400 judgements (400 position + 400 verbosity + 1,600 mitigation)

## Main findings

- Both judges choose the correct answer in roughly 70% of decisive cases, but accuracy is only 56–60% when the correct answer is first and 80–84% when it is second. The position effect is statistically significant (exact McNemar test, p = 0.002 for Llama, p = 0.006 for Qwen).
- In the verbosity test the choice follows **position more than length**. Llama answered TIE in all 200 baseline cases; Qwen mostly picked slot A.
- The rubric prompt **moved** the bias instead of removing it. Llama shifted from a preference for slot B to slot A. Qwen answered TIE far less often in the position test, and its overall accuracy (ties counted as wrong) rose from 62.5% to 75.5% (p < 0.001). Llama did not change significantly (p = 0.78).
- Decisive accuracy alone can mislead. Report accuracy, tie rate and slot preference together.

The full analysis, tables and limitations are in the report (`report/`).

## Repository structure

```
.
├── dataset/
│   └── judge_bias_dataset_100.csv        # 100 questions
├── scripts/
│   ├── run_bias_experiments.py           # Experiments 1 and 2 (baselines)
│   ├── run_mitigation_experiments.py     # Experiment 3 (original vs mitigated prompt)
│   └── generate_graphs.py                # summaries and figures from the raw CSVs
├── results/
│   ├── position_bias_results.csv
│   ├── verbosity_bias_results.csv
│   └── mitigation_results.csv            # raw model replies, decisions, latency
├── analysis/
│   ├── step4_*.csv / step4_*.png         # baseline summaries and graphs
│   └── mitigation_*.csv / mitigation_*.png
├── report/
│   ├── GenAI_IIITDM2026.tex              # report source (ACM sigconf template)
│   ├── references.bib
│   └── figures/
└── README.md
```

> The scripts locate the dataset relative to their own folder (`scripts/../dataset/`). Keep this layout, and run commands from the project root.

## Reproducing the results

### 1. Requirements

- Python 3.9+
- [Ollama](https://ollama.com) installed and running
- `pandas` and `matplotlib` (only for the graph script)

```bash
pip install pandas matplotlib
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
```

The experiment scripts use only the Python standard library and call Ollama at `http://localhost:11434`. We ran them on a Windows laptop (Intel i5-13420H, 16 GB RAM, RTX 2050 4 GB).

### 2. Run the baselines (position and verbosity)

```bash
python scripts/run_bias_experiments.py
```

Writes `results/position_bias_results.csv` and `results/verbosity_bias_results.csv` (400 records each). Useful options:

| Option | Meaning | Default |
|---|---|---|
| `--limit N` | use only the first N questions (0 = all) | 0 |
| `--models ...` | Ollama models to test | `qwen2.5:1.5b llama3.2:1b` |
| `--temperature` | sampling temperature | 0.0 |
| `--timeout`, `--pause` | request timeout / pause between calls (s) | 240 / 0.2 |

Tip: try `--limit 5` first to check that everything works.

### 3. Run the mitigation experiment

```bash
python scripts/run_mitigation_experiments.py
```

Writes `results/mitigation_results.csv` (1,600 records: both models × both experiments × original and mitigated prompt × both orders). Run it from the project root so the output goes to `results/`.

### 4. Generate summaries and graphs

```bash
python scripts/generate_graphs.py --results-dir results
```

Run `python scripts/generate_graphs.py --help` to see the options for input files and output folder.

## Result file format

Each row of the raw result files contains:

| Column | Meaning |
|---|---|
| `dataset_id`, `category` | question id and category |
| `model` | judge model |
| `experiment` | `position` or `verbosity` |
| `prompt_condition` | `original_prompt` or `mitigated_prompt` (mitigation file only) |
| `order` | e.g. `CORRECT_INCORRECT`, `INCORRECT_CORRECT`, `CONCISE_VERBOSE`, `VERBOSE_CONCISE` |
| `answer_a`, `answer_b` | the two candidates as shown to the judge |
| `decision` | parsed slot: `A`, `B`, `TIE` or `UNPARSED` |
| `chosen_identity` | which *answer* was chosen (correct/incorrect or concise/verbose), `TIE` or `UNPARSED` |
| `raw_response`, `latency_seconds` | original model reply and time taken |

**Metrics used in the report:** *decisive accuracy* = correct / (correct + incorrect), ignoring ties; *overall accuracy* = correct / all evaluations, counting ties and unparsed outputs as errors. Uncertainty uses 95% Wilson intervals and exact two-sided McNemar tests on paired outcomes.

## Limitations

- Small, hand-made dataset with one clearly wrong distractor per question.
- The "verbose" answer is a synthetic padding sentence that states it adds no new information, which may encourage ties.
- Each setting was run once (temperature 0, one seed), so sampling variance is not measured.
- The "original" instruction in the mitigation run is worded differently from the baseline prompt, so those two runs are not directly comparable.
- 10 of 1,600 mitigation replies were labelled `UNPARSED` because Qwen wrote a tie in its own format. Counting them as ties would not change any conclusion.
- Results apply to these two models and this probe set, not to LLM judges in general.
