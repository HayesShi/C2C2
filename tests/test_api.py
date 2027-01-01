"""CPU smoke tests with random weights and a synthetic tokenizer."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from c2c2 import C2C2
from c2c2.communicator import CommunicationConfig
from c2c2.reader import JointReader


class Tokenizer:
    def get_vocab(self):
        return {"<|im_end|>": 1}

    def convert_tokens_to_ids(self, token):
        return self.get_vocab()[token]

    def __call__(self, text, **kwargs):
        return SimpleNamespace(
            input_ids=torch.tensor([[3, 4, 5 if "Fact:" in text else 6]])
        )

    def apply_chat_template(self, *args, **kwargs):
        return torch.tensor([[2, 3, 4, 1, 5]])

    def decode(self, ids, **kwargs):
        return str(ids.tolist())


class InferenceTest(unittest.TestCase):
    def test_interfaces(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=35,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=2048,
        )
        model = Qwen3ForCausalLM(cfg).bfloat16().eval()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "weights.pt"
            for task in ("hiddenbench", "quasar-t", "qasper"):
                layers = (12, 24, 34) if task == "hiddenbench" else (11, 19, 26)
                ch = JointReader(model, CommunicationConfig(layers=layers))
                params = {
                    k: v
                    for k, v in ch.state_dict().items()
                    if not k.startswith("model.")
                }
                torch.save(
                    {
                        "modules": params,
                        "focus": {
                            "prior": torch.zeros(1, 32),
                            "gain": torch.ones(1),
                            "bias": torch.ones(1),
                        },
                    },
                    path,
                )
                engine = C2C2(model, Tokenizer(), task, path)
                engine.limit = engine.reader.read_budget = 1
                docs = [f"report {i}" for i in range(6)]
                if task == "hiddenbench":
                    agents = [
                        {"system": doc, "prompt": "vote", "facts": [doc]}
                        for doc in docs[:3]
                    ]
                    prediction = engine.hiddenbench("choose", agents)
                else:
                    engine.reader.read_budget = 0
                    prediction = engine.predict(question="question", passages=docs)
                self.assertEqual(len(prediction["outputs"]), 4 - engine.table)
                self.assertGreater(prediction["communication_bytes"], 1024)
                if task == "qasper":
                    self.assertEqual(
                        prediction["communication_bytes"], 2048 + 6 * (3 * 1040 + 55298)
                    )


if __name__ == "__main__":
    unittest.main()
