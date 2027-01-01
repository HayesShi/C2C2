"""Identity-preserving C2C message path for equal-backbone HiddenBench agents."""

from dataclasses import dataclass
from hashlib import blake2b

import torch
from transformers import DynamicCache

from c2c2.communicator import Communicator, ReceiverState, copy_cache


@dataclass
class Peer:
    prefix: torch.Tensor

    facts: tuple

    spans: tuple


def positions(fact, size):

    normalized = " ".join(fact.casefold().split()).encode()

    digest = blake2b(normalized, digest_size=16).digest()

    return [int.from_bytes(digest[i : i + 4], "big") % size for i in range(0, 16, 4)]


def end_token(tokenizer):
    return "<|eot_id|>" if "<|eot_id|>" in tokenizer.get_vocab() else "<|im_end|>"


def encode_peer(tokenizer, device, description, facts):

    # Each sender tokenizes only its own local view. No hidden/shared labels.

    def ids(text):
        return tokenizer(
            text, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(device)

    start = "<|im_start|>system\n"
    if end_token(tokenizer) == "<|eot_id|>":
        start = tokenizer.bos_token + "<|start_header_id|>system<|end_header_id|>\n\n"
    prefix = ids(start + description + "\n" + "\n".join(facts))

    spans = tuple(ids("\nFact: " + fact + "\n") for fact in facts)

    return Peer(prefix, tuple(facts), spans)


def split_vote(tokenizer, ids):

    # Insert evidence inside the system message, before the vote instruction.

    ends = (ids[0] == tokenizer.convert_tokens_to_ids(end_token(tokenizer))).nonzero()

    if not len(ends):
        raise ValueError("Missing system-message boundary")

    cut = ends[0].item()

    return ids[:, :cut], ids[:, cut:]


class EvidenceChannel(Communicator):
    def __init__(self, model, config):
        super().__init__(model, config)
        self.control = "active"
        self.read_budget = 0
        self.read_tokens = 0

    def read_evidence(self, cache, tokenizer):
        """Let the receiver integrate constraints privately before the vote."""

        def encode(text):

            return tokenizer(
                text, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(self.model.device)

        instruction = (
            "<|im_end|>\n<|im_start|>user\nBefore deciding, privately cross-check each option. "
            "Connect facts referring to the same entity. For each option identify the decisive "
            "constraint or contradiction and conclude with the best remaining choice. "
            "Use only the supplied evidence. Be concise.<|im_end|>\n<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )
        if end_token(tokenizer) == "<|eot_id|>":
            instruction = (
                instruction.replace("<|im_end|>", "<|eot_id|>")
                .replace(
                    "<|im_start|>user\n", "<|start_header_id|>user<|end_header_id|>\n\n"
                )
                .replace(
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    "<|start_header_id|>assistant<|end_header_id|>\n\n",
                )
            )
        read = self.model.model(
            encode(instruction), past_key_values=cache, use_cache=True
        )
        state = ReceiverState(
            read.past_key_values, read.last_hidden_state[:, -1:], [], [], []
        )
        stops = self.model.generation_config.eos_token_id
        stops = (stops,) if isinstance(stops, int) else (stops or ())
        tokens = self.generate(state, self.read_budget, stops)
        self.read_tokens = tokens.shape[1]
        if tokens.shape[1] and tokens[0, -1].item() in stops:
            tokens = tokens[:, :-1]
        if tokens.shape[1]:
            return self.model.model(
                tokens, past_key_values=read.past_key_values, use_cache=True
            ).past_key_values
        return read.past_key_values

    def request(self, cache, known):
        provisional = self.model.model(
            inputs_embeds=self._slot_embeddings(self.receiver_slots, self.config.slots),
            past_key_values=copy_cache(cache),
            use_cache=True,
        )
        hidden = provisional.last_hidden_state
        query = self.query_encoder(hidden.float()).to(hidden.dtype)
        # Four vectors only. Magnitudes are learned and signs encode a Bloom
        # filter of the receiver's local facts. No sender annotations enter it.
        mask = torch.zeros(query.numel(), dtype=torch.bool, device=query.device)
        for fact in known:
            mask[positions(fact, mask.numel())] = True
        magnitude = query.abs().clamp_min(1e-4)
        encoded = torch.where(mask.view_as(query), magnitude, -magnitude)
        return encoded, provisional.past_key_values.to_legacy_cache()

    def append(self, cache, provisional, response):
        raw, offset = response
        length = raw[0][0].shape[-2]
        device = raw[0][0].device
        index = torch.arange(length, device=device).unsqueeze(0)
        target_start = cache.get_seq_length()
        # Keep the full native KV path and
        # learn only C2C corrections at the configured projector layers.
        merged = []
        for layer, ((key, value), (base_k, base_v)) in enumerate(
            zip(raw, cache.to_legacy_cache(), strict=True)
        ):
            key = self._position(key, index + offset, index + target_start, layer)

            if layer in self.config.layers:
                refs = tuple(
                    t[:, :, -self.config.slots :]
                    .mean(2, keepdim=True)
                    .expand(-1, -1, length, -1)
                    .float()
                    for t in provisional[layer]
                )

                pk, pv = self.projectors[str(layer)]((key.float(), value.float()), refs)

                key = (key.float() + pk - refs[0]).to(key.dtype)

                value = (value.float() + pv - refs[1]).to(value.dtype)

            merged.append(
                (torch.cat([base_k, key], dim=2), torch.cat([base_v, value], dim=2))
            )
        return DynamicCache.from_legacy_cache(tuple(merged))
