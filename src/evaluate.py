"""Regenerate the mT5 predictions, score ROUGE and draw the README chart."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from summarize import MODEL_ID, MODEL_REVISION, Summarizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MODEL/labeled_validation_dataset.csv"
METRICS = ("rouge-1", "rouge-2", "rouge-l")


def score(predictions, references):
    from rouge import Rouge

    if not predictions or len(predictions) != len(references):
        raise ValueError("Expected the same nonzero number of predictions and references.")
    if any(not reference.strip() for reference in references):
        raise ValueError("Reference summaries must not be empty.")
    sums = {metric: dict.fromkeys(("f", "p", "r"), 0.0) for metric in METRICS}
    rouge = Rouge()
    for prediction, reference in zip(predictions, references):
        if not prediction.strip().strip(".").strip():
            continue  # Keep empty predictions in the denominator, with zero overlap.
        result = rouge.get_scores(prediction, reference)[0]
        for metric in METRICS:
            for key in sums[metric]:
                sums[metric][key] += result[metric][key]
    return {metric: {k: v / len(predictions) for k, v in s.items()} for metric, s in sums.items()}


def plot(report, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.4, 4.1), facecolor="#f4f7fb", dpi=160)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((.19, .20, .73, .55), facecolor="#f4f7fb")
    values = [report["scores"][key]["f"] for key in METRICS]
    bars = ax.barh(["ROUGE-1", "ROUGE-2", "ROUGE-L"], values, height=.49,
                   color=["#175cad", "#298183", "#495bb2"], zorder=2)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.31 or .1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d6e0ed")
    ax.tick_params(length=0, pad=7, labelcolor="#273952")
    ax.bar_label(bars, labels=[f"{n:.4f}" for n in values], padding=6,
                 fontsize=11, color="#172a45", fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.08, .88, "Arabic summarization: mT5-base", fontsize=20,
             weight="bold", color="#172a45")
    fig.text(.08, .80, f"Competition validation  /  {report['rows']} of {report['validation_rows']} pairs  /  ROUGE F1",
             fontsize=11, color="#435670")
    fig.text(.08, .08, "Measured from regenerated predictions  |  Macro average (0–1 scale)",
             fontsize=9, color="#435670")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned checkpoint")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/rouge.json")
    parser.add_argument("--predictions", type=Path, help="Optional output JSONL of row-ordered predictions")
    parser.add_argument("--plot", type=Path, default=ROOT / "docs/images/mt5-rouge.png")
    parser.add_argument("--sample-size", type=int, help="Evaluate evenly spaced rows instead of the full set")
    parser.add_argument("--checkpoint", type=Path, help="Resume a run using this JSONL checkpoint")
    parser.add_argument("--max-new-rows", type=int, help="Stop after this many new predictions; requires --checkpoint")
    args = parser.parse_args()
    if args.max_new_rows is not None and (args.max_new_rows < 1 or not args.checkpoint):
        parser.error("--max-new-rows must be positive and requires --checkpoint.")
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    full_count = len(rows)
    if args.sample_size is not None and not 1 <= args.sample_size <= full_count:
        parser.error(f"--sample-size must be from 1 to {full_count}.")
    size = args.sample_size or full_count
    row_indices = [i * full_count // size for i in range(size)]
    rows = [rows[i] for i in row_indices]
    data_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    run = {"dataset_sha256": data_hash, "model_revision": MODEL_REVISION,
           "row_numbers": [i + 1 for i in row_indices], "inference": "cpu-int8-v1"}
    predictions = []
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if args.checkpoint.exists():
            with args.checkpoint.open(encoding="utf-8") as handle:
                if json.loads(next(handle)) != run:
                    parser.error("Checkpoint belongs to a different evaluation run.")
                for expected, line in zip(run["row_numbers"], handle):
                    item = json.loads(line)
                    if item["row"] != expected or not isinstance(item["summary"], str):
                        parser.error("Checkpoint predictions do not match the selected rows.")
                    predictions.append(item["summary"])
        else:
            with args.checkpoint.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(run) + "\n")
    start = len(predictions)
    stop = min(start + (args.max_new_rows or len(rows)), len(rows))
    if start < stop:
        summarizer = Summarizer(args.model_dir)
        for index in range(start, stop):
            prediction = summarizer(rows[index]["input_text"])
            predictions.append(prediction)
            if args.checkpoint:
                with args.checkpoint.open("a", encoding="utf-8") as handle:
                    item = {"row": run["row_numbers"][index], "summary": prediction}
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            if (index + 1) % 4 == 0 or index + 1 == stop:
                print(f"Summarized {index + 1}/{len(rows)}", flush=True)
    if len(predictions) < len(rows):
        print(f"Checkpoint saved: {len(predictions)}/{len(rows)}. Resume with the same command.")
        return
    report = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "dataset": str(DATA.relative_to(ROOT)),
        "dataset_sha256": data_hash,
        "rows": len(rows),
        "validation_rows": full_count,
        "row_numbers": [i + 1 for i in row_indices],
        "empty_predictions": sum(not text for text in predictions),
        "device": "cpu",
        "dtype": "float32 with dynamically quantized int8 linear layers",
        "scorer": "rouge==1.0.1",
        "scores": score(predictions, [row["target_text"] for row in rows]),
    }
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("w", encoding="utf-8") as handle:
            for i, prediction in zip(report["row_numbers"], predictions):
                handle.write(json.dumps({"row": i, "summary": prediction}, ensure_ascii=False) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8")
    plot(report, args.plot)
    print(text, end="")


if __name__ == "__main__":
    main()
