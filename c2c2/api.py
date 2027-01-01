"""Inference interfaces for Tables 1–3."""

import torch

from .channel import encode_peer
from .communicator import CommunicationConfig
from .encoding import words
from .reader import JointReader
from .sparse import SparseReader

STOP = {
    "a",
    "an",
    "the",
    "is",
    "was",
    "are",
    "were",
    "been",
    "be",
    "by",
    "do",
    "does",
    "did",
    "have",
    "had",
    "has",
    "how",
    "which",
    "what",
    "where",
    "why",
    "when",
    "who",
    "whose",
    "of",
    "at",
    "with",
    "and",
    "or",
    "on",
    "for",
    "in",
    "to",
    "from",
    "that",
    "this",
    "these",
    "those",
    "their",
    "it",
    "they",
    "as",
    "there",
    "any",
    "some",
    "can",
    "could",
    "used",
    "use",
    "using",
    "paper",
    "authors",
    "study",
    "proposed",
    "approach",
    "method",
    "model",
    "task",
}
TASKS = {
    "hiddenbench": (1, 512),
    "quasar-t": (2, 256),
    "cwq": (2, 256),
    "strategyqa": (2, 256),
    "hotpotqa": (3, 2048),
    "musique": (3, 2048),
    "qasper": (3, 2048),
}


class C2C2:
    def __init__(self, model, tokenizer, task, checkpoint, scorer=None):
        self.task = task
        self.table, self.limit = TASKS[task]
        self.tokenizer = tokenizer
        cfg = CommunicationConfig(
            layers=(12, 24, 34) if self.table == 1 else (11, 19, 26)
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        metadata = state.get("communication") or state.get("manifest", {}).get(
            "communication", {}
        )
        for k in ("slots", "layers", "projector_width", "latent_size"):
            if k in metadata and (
                tuple(metadata[k]) if k == "layers" else metadata[k]
            ) != getattr(cfg, k):
                raise ValueError(f"Checkpoint mismatch: {k}")
        reader = SparseReader if self.table == 3 else JointReader
        self.reader = reader(model, cfg).to(model.device).eval()
        self.reader.load_modules(state["modules"])
        weights = (
            torch.load(scorer, map_location="cpu", weights_only=True)
            if scorer
            else state["focus"]
        )
        for k in ("prior", "bias", "gain"):
            setattr(self.reader, k, weights[k].to(model.device))
        self.reader.read_budget = 192 if self.table == 1 else 0

    @torch.inference_mode()
    def _answer(self, system, prompt, known, description, banks):
        ch = self.reader
        tok = self.tokenizer
        model = ch.model
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(model.device)
        peers = [encode_peer(tok, model.device, description, bank) for bank in banks]
        state = ch.exchange(tok, ids, known, peers)
        tokens = ch.generate(state, self.limit, model.generation_config.eos_token_id)
        return tok.decode(tokens[0], skip_special_tokens=True), sum(
            x["communication_bytes"] for x in state.rounds
        )

    def hiddenbench(self, description, agents):
        """One assignment. Each agent supplies its own rendered view and visible facts."""
        if self.table != 1 or len(agents) not in (3, 4):
            raise ValueError("HiddenBench requires three or four agents")
        outputs = []
        traffic = 0
        for i, agent in enumerate(agents):
            others = [j for j in range(len(agents)) if j != i]
            order = agent.get("peers", others)
            if sorted(order) != others:
                raise ValueError("Invalid sender order")
            reply, size = self._answer(
                agent["system"],
                agent["prompt"],
                agent["facts"],
                description,
                [agents[j]["facts"] for j in order],
            )
            outputs.append(reply)
            traffic += size
        return {"outputs": outputs, "communication_bytes": traffic}

    def two_agent_qa(self, question, passages):
        if self.table != 2 or len(passages) != 6:
            raise ValueError("Two-agent QA requires six passages")
        form = "yes or no" if self.task == "strategyqa" else "a short answer"
        prompt = f"{question}\nUse the available evidence. Return only {form} in the form \\boxed{{answer}} without explanation."
        outputs = []
        traffic = 0
        for i in range(2):
            local = passages[i::2]
            docs = "".join(f"Document {j}: {doc}\n" for j, doc in enumerate(local, 1))
            system = f"Question: {question}\nHere is some relevant information:\n{docs}"
            reply, size = self._answer(
                system, prompt, [question, *local], question, [passages[1 - i :: 2]]
            )
            outputs.append(reply)
            traffic += size
        return {"outputs": outputs, "communication_bytes": traffic}

    def three_agent_qa(self, question, passages):
        if self.table != 3 or len(passages) < 2:
            raise ValueError("Three-agent QA requires two nonempty document banks")
        mid = len(passages) // 2
        self.reader.count_terms = [" ".join(sorted(words(question) - STOP))]
        system = f"Question: {question}\nUse the received evidence. Give only the shortest complete answer, without explanation."
        prompt = f"{question}\n\nGive the final answer on the last line prefixed with Answer:."
        reply, size = self._answer(
            system,
            prompt,
            [question],
            "Private documents",
            [passages[:mid], passages[mid:]],
        )
        return {"outputs": [reply], "communication_bytes": size}

    def predict(self, **example):
        return (self.hiddenbench, self.two_agent_qa, self.three_agent_qa)[
            self.table - 1
        ](**example)
