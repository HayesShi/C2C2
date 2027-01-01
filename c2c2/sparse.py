"""Sparse INT8 transport for three-agent QA."""

import torch

from .communicator import copy_cache
from .reader import JointReader


def spans(lengths, device):
    m = []
    c = []
    d = []
    j = 0
    for n in lengths:
        m.extend(range(j, j + 3))
        d.extend([j, j + 1, j + 2, j + 2 + n])
        c.extend(range(j + 3, j + 3 + n))
        j += n + 3
    return [torch.tensor(t, device=device) for t in (m, c, d)]


class SparseReader(JointReader):
    def respond(self, peer, query):
        response, sel = super().respond(peer, query)
        if response is None:
            return None, sel
        raw, offset = response
        value = raw[0][1]
        assert value.dtype == torch.bfloat16 and value.shape[1::2] == (8, 128)
        m, c, d = spans(self.headers[-1], value.device)
        assert c.numel() + m.numel() == value.shape[2]
        x = value.index_select(2, c).float()
        scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half()
        q = (x / scale.float()).round().clamp(-127, 127).to(torch.int8)
        marker = value.index_select(2, m)
        # Make every data component contiguous with its own storage.
        packet = [(q.contiguous(), scale.contiguous()), (marker,)]
        for layer in self.config.layers:
            packet.append(tuple(y.index_select(2, d) for y in raw[layer]))
        assert all(
            t.is_contiguous() and t.untyped_storage().nbytes() == t.nbytes
            for pair in packet
            for t in pair
        )
        return (packet, offset), sel

    def fuse_reply(self, cache, provisional, response):
        packet, offset = response
        (q, scale), (marker,), *deep = packet
        m, c, d = spans(self.headers[-1], q.device)
        n = m.numel() + c.numel()
        v = marker.new_empty(1, 8, n, 128)
        v.index_copy_(2, m, marker)
        v.index_copy_(2, c, (q.float() * scale.float()).to(v.dtype))
        start = cache.get_seq_length()
        # Omitted states are reconstructed locally from received V. Neither
        # untransmitted deep states nor sender token IDs are available here.
        local = self.model.model(
            inputs_embeds=self.align(v),
            past_key_values=copy_cache(cache),
            use_cache=True,
        ).past_key_values
        pairs = local.to_legacy_cache()
        first = pairs[0][1][:, :, -n:]
        first.copy_(torch.lerp(first, v, self.mix))
        for layer, (key, val) in zip(self.config.layers, deep, strict=True):
            k = self._position(key, d[None] + offset, d[None] + start, layer)
            refs = tuple(
                t[:, :, -self.config.slots :]
                .mean(2, keepdim=True)
                .expand(-1, -1, d.numel(), -1)
                .float()
                for t in provisional[layer]
            )
            pk, pv = self.projectors[str(layer)]((k.float(), val.float()), refs)
            for a, raw, p, r in zip(pairs[layer], (k, val), (pk, pv), refs):
                y = (raw.float() + p - r).to(raw.dtype)
                a.index_copy_(
                    2, d + start, torch.lerp(a.index_select(2, d + start), y, self.mix)
                )
        return local, (((None, v),), offset)
