"""Cross-sender evidence readout. Salience is measured from the received V, not sender labels."""

import torch
import torch.nn.functional as F

from c2c2.encoding import FocusChannel


class JointReader(FocusChannel):
    def exchange(self, tokenizer, receiver, known, peers):
        from .channel import split_vote
        from .communicator import ReceiverState

        self.tok = self.tokenizer = tokenizer
        self.headers = []
        self.memory = []
        prefix, suffix = split_vote(tokenizer, receiver)
        cache = self.model.model(prefix, use_cache=True).past_key_values
        events = []
        for peer in peers:
            query, ref = self.request(cache, known)
            reply, _ = self.respond(peer, query)
            size = query.nbytes + 2 * len(self.headers[-1])
            if reply is not None:
                size += sum(t.nbytes for pair in reply[0] for t in pair)
                cache = self.append(cache, ref, reply)
            events.append({"communication_bytes": size})
        cache = self.reread(cache)
        if self.read_budget:
            cache = self.read_evidence(cache, tokenizer)
        out = self.model.model(suffix, past_key_values=cache, use_cache=True)
        return ReceiverState(
            out.past_key_values, out.last_hidden_state[:, -1:], events, [], []
        )

    def respond(self, peer, query):
        response, selected = super().respond(peer, query)
        spans = [peer.spans[i].shape[1] for i in selected]
        assert all(0 < x < 65536 for x in spans)
        self.headers.append(spans)
        return response, selected

    def embed(self, text):
        ids = self.tokenizer(
            text, add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.model.device)
        return self.model.get_input_embeddings()(ids)

    def append(self, cache, provisional, response):
        memory, response = self.fuse_reply(cache, provisional, response)
        raw = response[0][0][1].transpose(1, 2).flatten(2)
        layer = self.model.model.layers[0]

        def proto(text):

            return layer.self_attn.v_proj(
                layer.input_layernorm(self.embed(text))
            ).float()

        k, n = proto("\nKey:"), proto("\nFact:")
        size = k.shape[1]
        idx = int((k - n).norm(dim=-1)[0].argmax())
        cursor = 0
        for span_id, length in enumerate(self.headers[-1]):
            token = raw[:, cursor + idx].float()

            dk = F.cosine_similarity(k[:, idx], token)

            dn = F.cosine_similarity(n[:, idx], token)

            confidence = ((1 - dn) / (2 - dk - dn).clamp_min(1e-6)).item()

            cursor += size

            self.memory.append(
                (confidence, response[0][0][1][:, :, cursor : cursor + length])
            )

            cursor += length
        assert cursor == raw.shape[1]
        return memory

    def fuse_reply(self, cache, provisional, response):
        return super().append(cache, provisional, response), response

    def reread(self, memory):
        if not self.memory:
            return memory
        ranked = sorted(self.memory, key=lambda z: z[0], reverse=True)
        if ranked[0][0] < 0.70:
            return memory
        shortlist = [self.align(v) for score, v in ranked[:3] if score >= 0.70]
        cue = self.embed(
            "\nEvidence most relevant to my requirement (verify against all constraints):"
        )
        end = self.embed(
            "\nUse the other records to resolve any references before choosing.\n"
        )
        return self.model.model(
            inputs_embeds=torch.cat([cue, *shortlist, end], 1),
            past_key_values=memory,
            use_cache=True,
        ).past_key_values
