# C2C² · Cache-to-Choice Communication

Receiver-guided KV communication for group decisions and document QA.

| Table | Python interface | Task | Transfer | Projector layers |
|---|---|---|---|---|
| 1 | `hiddenbench` | `hiddenbench` | Full KV | 12, 24, 34 |
| 2 | `two_agent_qa` | `quasar-t`, `cwq`, `strategyqa` | Full KV | 11, 19, 26 |
| 3 | `three_agent_qa` | `hotpotqa`, `musique`, `qasper` | Sparse INT8 | 11, 19, 26 |

## Setup

Use Python 3.11 and a BF16-capable GPU. Install the [C2C projector](https://github.com/thu-nics/C2C) alongside this repository.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/thu-nics/C2C.git ../C2C
git -C ../C2C checkout 5eac72b90faf7b3dc2638e874fe7cba1e74c8bcf
export PYTHONPATH="$PWD/../C2C:$PYTHONPATH"
```

## Checkpoints

Save the checkpoint for your backbone in `checkpoints/`. Each file includes the report scorer.

| Backbone | Task | Checkpoint |
|---|---|---|
| Qwen3-8B | HiddenBench | [qwen3-8b.pt](https://github.com/HayesShi/C2C2/releases/download/v1.0.0/qwen3-8b.pt) |
| Qwen3-14B | HiddenBench | [qwen3-14b.pt](https://github.com/HayesShi/C2C2/releases/download/v1.0.0/qwen3-14b.pt) |
| Qwen2.5-7B-Instruct | Two-agent QA | [qwen2.5-7b-instruct.pt](https://github.com/HayesShi/C2C2/releases/download/v1.0.0/qwen2.5-7b-instruct.pt) |
| Qwen3-4B | Three-agent QA | [qwen3-4b.pt](https://github.com/HayesShi/C2C2/releases/download/v1.0.0/qwen3-4b.pt) |

## Inference

```bash
python -m c2c2 hiddenbench --model Qwen/Qwen3-8B \
  --checkpoint checkpoints/qwen3-8b.pt --input data/hiddenbench.jsonl

python -m c2c2 quasar-t --model Qwen/Qwen2.5-7B-Instruct \
  --checkpoint checkpoints/qwen2.5-7b-instruct.pt \
  --input data/quasar-t.jsonl

python -m c2c2 musique --model Qwen/Qwen3-4B \
  --checkpoint checkpoints/qwen3-4b.pt \
  --input data/musique.jsonl
```

Each JSONL line contains one input. An optional `id` identifies the example.

- **HiddenBench** · `description` and `agents`. Each of three or four agents supplies its rendered `system` message, voting `prompt`, visible `facts` and optional zero-based sender order `peers`.
- **Two-agent QA** · `question` and six ordered `passages`. Agents take alternating passages and answer in both directions.
- **Three-agent QA** · `question` and ordered `passages`. Each sender receives half of the passages. The receiver starts with the question.

The CLI writes one JSON object per line with `id`, decoded `outputs` in receiver order and `communication_bytes` summed over requests, replies and span headers. The default seed is 42.

## Python

```python
from c2c2 import C2C2

agent = C2C2(model, tokenizer, "musique", checkpoint)
prediction = agent.three_agent_qa(question, passages)
```

Use `agent.predict(**example)` for the corresponding JSONL input schema.

## Tests

```bash
python -m unittest discover -s tests
```
