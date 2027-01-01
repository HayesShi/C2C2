import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .api import C2C2, TASKS


def main():
    p = argparse.ArgumentParser(description="C2C² inference")
    p.add_argument("task", choices=TASKS)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--scorer", type=Path)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", default=42, type=int)
    args = p.parse_args()
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device
    )
    with contextlib.redirect_stdout(sys.stderr):
        engine = C2C2(model, tok, args.task, args.checkpoint, args.scorer)
    with args.input.open(encoding="utf-8") as rows:
        for i, row in enumerate(rows, 1):
            if not row.strip():
                continue
            sample = json.loads(row)
            key = sample.pop("id", i)
            print(
                json.dumps(
                    dict(id=key, **engine.predict(**sample)), ensure_ascii=False
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
