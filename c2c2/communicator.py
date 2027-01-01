"""Query-conditioned communication through the official Rosetta C2C projector."""

import math
from dataclasses import dataclass

import torch
from rosetta.model.projector import C2CProjector
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache


@dataclass(frozen=True)
class CommunicationConfig:
    slots: int = 4
    latent_size: int = 128
    layers: tuple[int, ...] = (11, 19, 26)
    projector_width: int = 256


@dataclass
class ReceiverState:
    cache: DynamicCache
    hidden: torch.Tensor
    rounds: list[dict]
    messages: list[dict]
    queries: list[torch.Tensor]


def copy_cache(cache):
    return DynamicCache.from_legacy_cache(cache.to_legacy_cache())


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


class Communicator(nn.Module):
    """Reuse one frozen decoder, with a separate private cache per agent."""

    def __init__(self, model, config):
        super().__init__()
        self.model = model.requires_grad_(False).eval()
        self.config = config
        width = model.config.hidden_size
        layers = config.layers
        if (
            not layers
            or tuple(sorted(set(layers))) != tuple(layers)
            or layers[0] < 0
            or layers[-1] >= model.config.num_hidden_layers
        ):
            raise ValueError(
                "Selected layers must be unique, ascending decoder layer indices"
            )
        if config.slots < 1 or config.latent_size < 1 or config.projector_width < 1:
            raise ValueError("Slots and trainable widths must be positive")
        self.query_encoder = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, config.latent_size),
            nn.GELU(),
            nn.LayerNorm(config.latent_size),
        )
        self.query_adapter = nn.Linear(config.latent_size, width, bias=False)
        self.receiver_slots = nn.Parameter(torch.empty(config.slots, width))
        self.sender_slots = nn.Parameter(torch.empty(config.slots, width))
        head_dim = (
            getattr(model.config, "head_dim", None)
            or width // model.config.num_attention_heads
        )
        kv_heads = model.config.num_key_value_heads
        self.projectors = nn.ModuleDict(
            {
                str(layer): C2CProjector(
                    source_dim=head_dim,
                    target_dim=head_dim,
                    source_num_heads=kv_heads,
                    target_num_heads=kv_heads,
                    intermediate_dim=config.projector_width,
                    hidden_dim=config.projector_width,
                    dropout=0.0,
                    zero_init=True,
                )
                for layer in layers
            }
        )
        nn.init.normal_(self.receiver_slots, std=model.config.initializer_range)
        nn.init.normal_(self.sender_slots, std=model.config.initializer_range)
        for projector in self.projectors.values():
            # Use the same open gate in train and eval for this adaptation.
            projector.use_gumbel = False
            for gate in (projector.key_gate_logit, projector.value_gate_logit):
                gate.detach().fill_(1)
                gate.requires_grad_(False)
            # A small nonzero path exposes query gradients on the first update.
            for projection in (projector.key_proj_out, projector.value_proj_out):
                nn.init.normal_(projection.weight, std=0.001)

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    def load_modules(self, state):
        expected = {k for k in self.state_dict() if not k.startswith("model.")}
        if expected != state.keys():
            raise ValueError(
                f"Unexpected checkpoint keys: {expected.symmetric_difference(state)}"
            )
        self.load_state_dict(state, strict=False)

    def _position(self, key, source, target, layer):
        # Rebase the sender keys to their positions in the receiver cache.
        if not getattr(self.model.model.layers[layer].self_attn, "use_rope", True):
            return key
        rotation = self.model.model.rotary_emb(key, target - source)
        if torch.is_tensor(rotation) and rotation.is_complex():
            z = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
            return (
                torch.view_as_real(z * rotation.reshape(1, 1, key.size(2), -1))
                .flatten(-2)
                .to(key.dtype)
            )
        cosine, sine = rotation
        cosine = cosine.unsqueeze(1)
        sine = sine.unsqueeze(1)
        return key * cosine + rotate_half(key) * sine

    def _slot_embeddings(self, slots, length):
        return slots[:length].unsqueeze(0).to(self.model.dtype)

    def _sender_slots(self, query):
        direction = F.normalize(self.query_adapter(query.float()), dim=-1)
        scale = math.sqrt(direction.shape[-1]) * self.model.config.initializer_range
        return (self.sender_slots[None] + direction * scale).to(self.model.dtype)

    def generate(self, state, max_new_tokens, eos_token_ids):
        if isinstance(eos_token_ids, int):
            eos_token_ids = (eos_token_ids,)
        eos_token_ids = set(eos_token_ids or ())
        hidden = state.hidden
        cache = copy_cache(state.cache)
        tokens = []
        for _ in range(max_new_tokens):
            token = self.model.lm_head(hidden).argmax(dim=-1)
            tokens.append(token)
            if token.item() in eos_token_ids:
                break
            output = self.model.model(token, past_key_values=cache, use_cache=True)
            hidden = output.last_hidden_state
        return (
            torch.cat(tokens, dim=1)
            if tokens
            else hidden.new_empty((1, 0), dtype=torch.long)
        )
