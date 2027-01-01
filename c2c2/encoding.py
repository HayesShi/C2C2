"""Four signed slots, evidence-conditioned prefill and contextual KV fusion."""

import math
import re
from hashlib import blake2b

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from c2c2.channel import EvidenceChannel, positions
from c2c2.communicator import copy_cache


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def indices(word):
    return [
        i * 128 + j % 128
        for i, j in enumerate(blake2b(word.encode(), digest_size=4).digest())
    ]


def sketch(facts):
    # Positive count sketch. Four independent coordinates per term.
    counts = [0.0] * 512
    for word in set().union(*(words(f) for f in facts)):
        for i in indices(word):
            counts[i] += 1.0
    return counts


def features(fact):
    terms = sorted(words(fact))
    return [indices(w) for w in terms] or [[0, 128, 256, 384]]


class FocusChannel(EvidenceChannel):
    def __init__(self, model, config):
        super().__init__(model, config)
        self.mix = 0.10
        self.count_terms = None
        self._bank = None

    def request(self, cache, known):
        # Preserve the shared deduplication filter in sign bits.
        old, ref = super().request(cache, known)
        facts = self.count_terms if self.count_terms is not None else known
        hint = torch.tensor(sketch(facts), device=old.device).view_as(old)
        # Retain the learned receiver states in the sub-unit residual.
        probe = 0.25 * torch.tanh(old.float().abs())
        mag = 1.0 + hint + probe
        return (old.sign() * mag).to(old.dtype), ref

    def respond(self, peer, query):
        bits = (query.flatten() > 0).tolist()
        novel = [
            i
            for i, f in enumerate(peer.facts)
            if not all(bits[j] for j in positions(f, len(bits)))
        ]
        if not novel:
            return None, []
        mag = query.float().abs().flatten()
        # Remove the sender's own shared terms before looking for a private match.
        shared = [f for i, f in enumerate(peer.facts) if i not in novel]
        local = (
            torch.floor(mag - 1.0) - torch.tensor(sketch(shared), device=mag.device)
        ).clamp(0, 1)
        scores = []
        for i in novel:
            fact = peer.facts[i]
            idx = torch.tensor(features(fact), device=mag.device)
            hits = local[idx].amin(-1).sum()
            ids = self.tok(
                " " + fact, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(mag.device)
            prior = self.model.get_input_embeddings()(ids).float().mean(1)
            quality = F.linear(F.normalize(prior), self.prior, self.bias).squeeze()

            scores.append(quality + self.gain.reshape(()) * hits)
        scores = torch.stack(scores)
        weights = scores.sigmoid()
        marker_weights = weights
        emb = self.model.get_input_embeddings()

        def marker(s):
            ids = self.tok(
                s, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(mag.device)
            return emb(ids)

        neutral, positive = marker("\nFact:"), marker("\nKey:")
        assert neutral.shape == positive.shape
        chunks = []
        for w, i in zip(marker_weights, novel):
            cue = torch.lerp(neutral, positive, w.to(neutral.dtype))
            chunks.extend([cue, emb(peer.spans[i])])
        evidence = torch.cat(chunks, 1)
        src = self.model.model(peer.prefix, use_cache=True)
        direction = mag.view_as(query) - 1.0
        slots = self._sender_slots(direction.to(query.dtype))
        # Soft attention over private facts changes the computation before all KV are produced.
        bank = torch.cat([emb(peer.spans[i]).float().mean(1) for i in novel])
        context = (
            F.normalize(scores.softmax(0) @ bank, dim=0)
            * math.sqrt(bank.shape[1])
            * self.model.config.initializer_range
        )
        slots = slots + (context[None, None] * weights.max()).to(slots.dtype)
        out = self.model.model(
            inputs_embeds=torch.cat([slots, evidence], 1),
            past_key_values=src.past_key_values,
            use_cache=True,
        )
        n = evidence.shape[1]
        raw = tuple(
            (k[:, :, -n:], v[:, :, -n:])
            for k, v in out.past_key_values.to_legacy_cache()
        )
        return (raw, peer.prefix.shape[1] + 4), novel

    def align(self, v):
        # A tied soft vocabulary projection of first-layer V. No sender IDs,
        # plaintext, labels or sender-side hidden states reach the receiver.
        emb = self.model.get_input_embeddings().weight
        layer = self.model.model.layers[0]
        if self._bank is None:
            self._bank = torch.cat(
                [
                    F.normalize(
                        layer.self_attn.v_proj(layer.input_layernorm(x)).float(), dim=-1
                    ).to(v.dtype)
                    for x in emb.split(4096)
                ]
            )
        x = F.normalize(v.transpose(1, 2).flatten(2).float(), dim=-1).to(v.dtype)
        out = []
        for chunk in x.split(96, dim=1):
            score, idx = (chunk @ self._bank.T).float().topk(8)
            out.append(
                ((score * 18.0).softmax(-1).unsqueeze(-1) * emb[idx].float())
                .sum(-2)
                .to(v.dtype)
            )
        return torch.cat(out, 1)

    def append(self, cache, provisional, response):
        fused = super().append(cache, provisional, response)
        v = response[0][0][1]
        aligned = self.model.model(
            inputs_embeds=self.align(v),
            past_key_values=copy_cache(cache),
            use_cache=True,
        )
        n = v.shape[2]
        result = []
        for local, remote in zip(
            aligned.past_key_values.to_legacy_cache(),
            fused.to_legacy_cache(),
            strict=True,
        ):
            result.append(
                tuple(
                    torch.cat(
                        [
                            a[:, :, :-n],
                            torch.lerp(a[:, :, -n:], b[:, :, -n:], self.mix),
                        ],
                        2,
                    )
                    for a, b in zip(local, remote)
                )
            )
        return DynamicCache.from_legacy_cache(tuple(result))
