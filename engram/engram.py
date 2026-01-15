"""
Engram Module

Conditional memory module that retrieves static n-gram embeddings
and fuses them with dynamic hidden states via context-aware gating.

Supports multi-branch architecture (mHC) as described in Section 2.4:
- Single shared embedding table and Value projection
- Per-branch Key projections for branch-specific gating
"""

import math
import torch
import torch.nn as nn

from .ngram_hash import NgramHashMapping
from .short_conv import ShortConv


class Engram(nn.Module):
    """Engram conditional memory module with multi-branch support."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        max_ngram_size: int = 3,
        n_head: int = 4,
        engram_embed_dim: int = 128,
        vocab_multiplier: int = 2,
        conv_zero_init: bool = True,
        num_streams: int = 1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.max_ngram_size = max_ngram_size
        self.n_head = n_head
        self.engram_embed_dim = engram_embed_dim
        self.vocab_multiplier = vocab_multiplier
        self.num_streams = num_streams

        self.hash_mapping = NgramHashMapping(
            vocab_size=vocab_size,
            max_ngram_size=max_ngram_size,
            n_head=n_head,
            vocab_multiplier=vocab_multiplier
        )

        total_heads = self.hash_mapping.total_heads
        self.embeddings = nn.ModuleList([
            nn.Embedding(self.hash_mapping.prime_mods[i], engram_embed_dim)
            for i in range(total_heads)
        ])

        total_engram_dim = total_heads * engram_embed_dim

        # Shared value projection (Section 2.4 Eq. 3: v_t = W_V e_t)
        self.value_proj = nn.Linear(total_engram_dim, n_embd)

        # Per-stream Key and Query projections for branch-specific gating (Section 2.4 Eq. 6)
        # α_t^{(m)} = σ(RMSNorm(h_t^{(m)})^T RMSNorm(W_K^{(m)} e_t) / √d)
        self.key_projs = nn.ModuleList([
            nn.Linear(total_engram_dim, n_embd) for _ in range(num_streams)
        ])
        self.norm_ks = nn.ModuleList([
            nn.RMSNorm(n_embd, eps=1e-8) for _ in range(num_streams)
        ])
        self.norm_qs = nn.ModuleList([
            nn.RMSNorm(n_embd, eps=1e-8) for _ in range(num_streams)
        ])

        self.short_conv = ShortConv(
            hidden_size=n_embd,
            kernel_size=4,
            dilation=max_ngram_size,
            zero_init=conv_zero_init
        )

    def _retrieve_memory(self, input_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Retrieve n-gram memory embeddings from hash table."""
        hash_input = input_ids.cpu().numpy()

        hash_ids_np = self.hash_mapping.hash(hash_input)
        hash_ids = torch.from_numpy(hash_ids_np).long().to(device)

        memory_embeds = [
            embed_layer(hash_ids[:, :, i])
            for i, embed_layer in enumerate(self.embeddings)
        ]
        return torch.cat(memory_embeds, dim=-1)

    def _compute_gate(
        self,
        hidden_states: torch.Tensor,
        memory: torch.Tensor,
        stream_idx: int,
    ) -> torch.Tensor:
        """Compute branch-specific gate α_t^{(m)}."""
        key = self.norm_ks[stream_idx](self.key_projs[stream_idx](memory))
        query = self.norm_qs[stream_idx](hidden_states)

        D = hidden_states.shape[-1]
        gate_scores = (query * key).sum(dim=-1, keepdim=True) / math.sqrt(D)
        return torch.sigmoid(gate_scores)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        stream_idx: int = 0,
    ) -> torch.Tensor:
        """
        Forward pass for Engram.

        Args:
            hidden_states: [B, L, D] or [B*M, L, D] for multi-stream
            input_ids: [B, L] shared across streams
            stream_idx: Which stream index to process (for multi-branch)

        Returns:
            output: [B, L, D] gated value convolution output
        """
        B, L, D = hidden_states.shape
        device = hidden_states.device

        # Retrieve memory embeddings (shared across all streams)
        memory = self._retrieve_memory(input_ids, device)

        # Shared value projection (Section 2.4 Eq. 3)
        value = self.value_proj(memory)  # [B, L, D]

        # Branch-specific gating (Section 2.4 Eq. 6)
        gate = self._compute_gate(hidden_states, memory, stream_idx)
        gated_value = gate * value

        # Apply short convolution: Y = SiLU(Conv1D(RMSNorm(Ṽ))) + Ṽ
        return self.short_conv(gated_value)

    @property
    def num_parameters(self) -> int:
        total = 0
        for embed in self.embeddings:
            total += sum(p.numel() for p in embed.parameters())
        for key_proj in self.key_projs:
            total += sum(p.numel() for p in key_proj.parameters())
        total += sum(p.numel() for p in self.value_proj.parameters())
        total += sum(p.numel() for p in self.short_conv.parameters())
        return total
