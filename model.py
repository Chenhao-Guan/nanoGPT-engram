"""
GPT Language Model with mHC and Engram Support

Based on nanoGPT with:
1) Manifold-Constrained Hyper-Connections (mHC)
2) Engram conditional memory module

References:
1) nanoGPT: https://github.com/karpathy/nanoGPT
2) mHC: https://arxiv.org/abs/2409.19606
3) Engram: https://arxiv.org/abs/2512.24880
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from engram import Engram, get_init_and_expand_reduce_stream_functions


class LayerNorm(nn.Module):
    """LayerNorm with optional bias."""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer Block with mHC and optional Engram module."""

    def __init__(self, config, layer_idx, init_hc):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

        num_streams = config.hc_num_streams if config.hc_num_streams > 1 else 1

        # Engram integration
        self.engram = None
        self.engram_enabled = False
        if (
            getattr(config, 'engram_enabled', False)
            and layer_idx in getattr(config, 'engram_layer_ids', [])
        ):
            self.engram = Engram(
                vocab_size=config.vocab_size,
                n_embd=config.n_embd,
                max_ngram_size=getattr(config, 'engram_max_ngram', 3),
                n_head=getattr(config, 'engram_n_head', 4),
                engram_embed_dim=getattr(config, 'engram_embed_dim', 128),
                vocab_multiplier=getattr(config, 'engram_vocab_multiplier', 2),
                conv_zero_init=getattr(config, 'engram_conv_zero_init', True),
                num_streams=num_streams
            )
            self.engram_enabled = True

        # mHC configuration
        hc_kwargs = dict(
            mhc=config.mhc,
            sinkhorn_iters=config.sinkhorn_iters,
            sinkhorn_tau=config.sinkhorn_tau,
            mhc_h_res_proj=config.mhc_h_res_proj,
            ns_steps=config.ns_steps,
            ns_eps=config.ns_eps,
            ns_coeffs=config.ns_coeffs,
        )

        self.hc_attn = init_hc(
            dim=config.n_embd,
            branch=nn.Sequential(self.ln_1, self.attn),
            layer_index=layer_idx * 2,
            **hc_kwargs,
        )

        self.hc_mlp = init_hc(
            dim=config.n_embd,
            branch=nn.Sequential(self.ln_2, self.mlp),
            layer_index=layer_idx * 2 + 1,
            **hc_kwargs,
        )

    def _apply_engram(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Apply Engram to each stream with branch-specific gating."""
        if not self.engram_enabled:
            return x

        num_streams = self.engram.num_streams
        outputs = []

        for stream_idx in range(num_streams):
            h_stream = x[stream_idx::num_streams]
            out_stream = self.engram(
                hidden_states=h_stream,
                input_ids=input_ids,
                stream_idx=stream_idx
            )
            outputs.append(out_stream)

        return torch.cat(outputs, dim=0)

    def forward(self, x, input_ids=None):
        # Apply Engram before attention and MLP
        if self.engram_enabled:
            assert input_ids is not None, "input_ids required for Engram"
            x = x + self._apply_engram(x, input_ids)

        # Apply mHC-wrapped attention and MLP
        x = self.hc_attn(x)
        x = self.hc_mlp(x)
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True

    # mHC configuration
    hc_num_streams: int = 1
    hc_num_fracs: int = 1
    hc_disable: bool = False
    mhc: bool = False
    sinkhorn_iters: int = 10
    sinkhorn_tau: float = 0.05
    mhc_h_res_proj: str = "sinkhorn"
    ns_steps: int = 5
    ns_eps: float = 1e-7
    ns_coeffs: tuple = (3.0, -3.2, 1.2)

    # Engram config
    engram_enabled: bool = False
    engram_layer_ids: list = None
    engram_max_ngram: int = 3
    engram_n_head: int = 4
    engram_embed_dim: int = 128
    engram_vocab_multiplier: int = 2
    engram_conv_zero_init: bool = True


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # Initialize mHC
        init_hc, expand_stream, reduce_stream = get_init_and_expand_reduce_stream_functions(
            config.hc_num_streams,
            num_fracs=config.hc_num_fracs,
            disable=config.hc_disable,
        )

        self.expand_stream = expand_stream
        self.reduce_stream = reduce_stream

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config, i, init_hc) for i in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        n_params = self.get_num_params()
        print(f"total parameters: {n_params/1e6:.2f}M")

        # Count mHC parameters
        mhc_params = sum(
            p.numel() for name, p in self.named_parameters()
            if 'H_' in name or 'h_' in name
        )
        print(f"mHC parameters: {mhc_params/1e6:.2f}M ({mhc_params/n_params*100:.1f}%)")

        if config.engram_enabled:
            engram_params = sum(
                block.engram.num_parameters
                for block in self.transformer.h
                if block.engram is not None
            )
            print(f"engram parameters: {engram_params/1e6:.2f}M ({engram_params/n_params*100:.1f}%)")

    def get_num_params(self, non_embedding=True):
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)

        # Expand to multi-stream for mHC
        x = self.expand_stream(x)

        # Pass through blocks
        for block in self.transformer.h:
            x = block(x, input_ids=idx)

        x = self.transformer.ln_f(x)

        # Reduce from multi-stream
        x = self.reduce_stream(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {}
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024),
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280),
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600),
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257
        config_args['block_size'] = 1024
        config_args['bias'] = True
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')]

        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')]
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')]
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        engram_embed_params = []
        engram_other_params = []
        mhc_params = []
        backbone_decay_params = []
        backbone_nodecay_params = []

        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}

        for pn, p in param_dict.items():
            if 'engram' in pn:
                if 'embeddings' in pn:
                    engram_embed_params.append(p)
                else:
                    engram_other_params.append(p)
            elif 'H_pre' in pn or 'H_res' in pn or 'H_post' in pn:
                mhc_params.append(p)
            elif p.dim() >= 2:
                backbone_decay_params.append(p)
            else:
                backbone_nodecay_params.append(p)

        print(f"Engram embedding params: {len(engram_embed_params)}, {sum(p.numel() for p in engram_embed_params):,} parameters")
        print(f"Engram other params: {len(engram_other_params)}, {sum(p.numel() for p in engram_other_params):,} parameters")
        print(f"mHC params: {len(mhc_params)}, {sum(p.numel() for p in mhc_params):,} parameters")
        print(f"Backbone decay params: {len(backbone_decay_params)}, {sum(p.numel() for p in backbone_decay_params):,} parameters")
        print(f"Backbone no-decay params: {len(backbone_nodecay_params)}, {sum(p.numel() for p in backbone_nodecay_params):,} parameters")

        optim_groups = []
        if backbone_decay_params:
            optim_groups.append({'params': backbone_decay_params, 'weight_decay': weight_decay})
        if backbone_nodecay_params:
            optim_groups.append({'params': backbone_nodecay_params, 'weight_decay': 0.0})
        if mhc_params:
            optim_groups.append({'params': mhc_params, 'weight_decay': 0.0})
        if engram_other_params:
            optim_groups.append({'params': engram_other_params, 'lr': learning_rate * 5.0, 'weight_decay': 0.0})
        if engram_embed_params:
            optim_groups.append({'params': engram_embed_params, 'lr': learning_rate * 5.0, 'weight_decay': 0.0})

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()

        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0/dt)
        flops_promised = 312e12  # A100 bfloat16 peak
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
