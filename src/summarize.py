"""Run the competition notebook's Arabic mT5 checkpoint."""

import argparse
import sys
from pathlib import Path

MODEL_ID = "eslamxm/mt5-base-arabic"
MODEL_REVISION = "16fa82f4facb900388ce38930cf304ced4c6702c"


class Summarizer:
    def __init__(self, model_dir=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        # CPU inference: quantize linear layers to keep generation practical.
        self.torch = torch
        torch.set_num_threads(1)
        source = str(model_dir) if model_dir else MODEL_ID
        options = {"local_files_only": True} if model_dir else {"revision": MODEL_REVISION}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            source, torch_dtype=torch.float32, weights_only=True,
            use_safetensors=False, attn_implementation="eager", **options,
        ).eval()
        torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)

    def __call__(self, paragraph):
        if not paragraph.strip():
            raise ValueError("Provide a nonempty paragraph.")
        # mT5 uses relative position biases. Keep the whole paragraph, as the
        # notebook does, rather than silently dropping the end.
        inputs = self.tokenizer(paragraph.strip(), return_tensors="pt")
        with self.torch.inference_mode():
            ids = self.model.generate(
                **inputs, max_length=100, num_beams=4, early_stopping=True,
            )
        return self.tokenizer.decode(ids[0], skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="Arabic paragraph")
    inputs.add_argument("--input", type=Path, help="Read a UTF-8 paragraph from a file")
    parser.add_argument("--model-dir", type=Path, help="Use a local copy of the pinned checkpoint")
    args = parser.parse_args()
    try:
        text = args.text if args.text is not None else args.input.read_text(encoding="utf-8")
        if not text.strip():
            parser.error("Provide a nonempty paragraph.")
        print(Summarizer(args.model_dir)(text))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Could not summarize: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
