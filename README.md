# Arabic Abstractive Summarization with mT5

Summarize an Arabic paragraph from the command line using the same fine-tuned mT5-base checkpoint as the competition notebook.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Setup](#setup)
- [Demo](#demo)
- [Results](#results)
- [Contributing](#contributing)
- [Author](#author)

## Overview

This project was developed for the [Artificial Intelligence Competition (AIC)](https://aic.conferences.ekb.eg/), the AI track of the [International Competition of Military Technical College (ICMTC)](https://www.mtc.edu.eg/mtcwebsite/Competition.aspx). The original notebooks, validation data, and competition artifacts remain in the repository.

## Key Features

- Summarize Arabic text directly or read a UTF-8 text file.
- Run on an x86-64 CPU with a pinned [`eslamxm/mt5-base-arabic` checkpoint](https://huggingface.co/eslamxm/mt5-base-arabic) and dynamically quantized linear layers. No GPU or API key is required.
- Regenerate the validation predictions, ROUGE report, and results chart with the evaluation script.

## Setup

From the repository root on Linux x86-64 with Python 3.10:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/summarize.py --text 'افتتحت المكتبة العامة في المدينة قاعة جديدة للقراءة. وتوفر القاعة كتبا للأطفال ومقاعد للدراسة، كما تستضيف أنشطة أسبوعية مجانية لتشجيع القراءة بين طلاب المدارس.'
```

For a file, use `python src/summarize.py --input paragraph.txt`. The first run downloads about 2.3 GB of model weights. The model can omit or invent details, so check summaries against the original text before using them.

## Demo

[![Terminal recording showing the Arabic summarization command and its output](docs/media/demo-poster.png)](docs/media/demo.mp4)

The same recording is on YouTube at [youtu.be/mLFL4D4SiIw](https://youtu.be/mLFL4D4SiIw).

The [Hugging Face Space](https://huggingface.co/spaces/elsayedelmandoh/arabic-summarization-mt5) is a placeholder and does not run the summarizer.

The video shows the raw model output. In this example, the model adds details that are not in the input.

## Results

![Measured macro ROUGE F1 on all 154 validation pairs: ROUGE-1 0.1033, ROUGE-2 0.0220, ROUGE-L 0.0822.](docs/images/mt5-rouge.png)

The chart reports a fresh run on all 154 pairs in the [competition validation set](MODEL/labeled_validation_dataset.csv). The historical [notebook](main_mT5.ipynb) and its [original results figure](docs/figures/fig-aic.png) record a separate run; their numbers are not used in this chart.

```bash
python src/evaluate.py --predictions docs/results/validation-predictions.jsonl
```

See the [raw metrics](docs/results/rouge.json), [predictions](docs/results/validation-predictions.jsonl), and [evaluation notes](docs/evaluation.md). Add `--checkpoint progress.jsonl` to resume a CPU run if it is interrupted.

## Contributing

Issues and pull requests are welcome. Run `python -m unittest discover -s tests` before submitting changes.

## Author

Elsayed Elmandoh, NLP/LLM Engineer. [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
