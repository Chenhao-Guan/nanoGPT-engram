"""
Manifold-Constrained Hyper-Connections (mHC) for Engram

Paper reference: https://arxiv.org/abs/2409.19606

This module provides multi-branch architecture support for Engram,
implementing Manifold-Constrained Hyper-Connections as described in the paper.

Simplified from the original hyper_connections repository to include only
the mHC functionality needed for Engram.
"""

from typing import Callable
from functools import partial
from random import randrange
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Module
from torch.utils._pytree import tree_flatten, tree_unflatten

from einops import rearrange, einsum
from einops.layers.torch import Rearrange, Reduce


# ============================================================================
# Helper Functions
# ============================================================================

def exists(v):
    return v is not None


def divisible_by(num, den):
    return (num % den) == 0


def default(v, d):
    return v if exists(v) else d


def add(x, y):
    return x + y


def sinkhorn_log(logits, num_iters=10, tau=0.05):
    """Sinkhorn algorithm for doubly stochastic matrix."""
    n = logits.shape[-1]
    Z = logits / tau
    log_marginal = torch.full((n,), -math.log(n), device=logits.device, dtype=logits.dtype)
    u = v = torch.zeros(n, device=Z.device, dtype=Z.dtype)

    for _ in range(num_iters):
        u = log_marginal - torch.logsumexp(Z + v.unsqueeze(0), dim=1)
        v = log_marginal - torch.logsumexp(Z + u.unsqueeze(1), dim=0)

    return torch.exp(Z + u.unsqueeze(1) + v.unsqueeze(0)) * n


def zeropower_via_newtonschulz(X, steps=5, eps=1e-7, coeffs=(3.0, -3.2, 1.2)):
    """Newton-Schulz iteration for matrix zero-power."""
    a, b, c = coeffs
    X = X / (X.norm() + eps)
    transpose = X.shape[0] > X.shape[1]
    if transpose:
        X = X.T

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    return X.T if transpose else X


def orthostochastic_project(logits, ns_steps=5, ns_eps=1e-7, ns_coeffs=(3.0, -3.2, 1.2)):
    """Project to orthostochastic matrix using Newton-Schulz."""
    O = zeropower_via_newtonschulz(logits, steps=ns_steps, eps=ns_eps, coeffs=ns_coeffs)
    return O.square()


# ============================================================================
# Stream Functions
# ============================================================================

def get_expand_reduce_stream_functions(
    num_streams, add_stream_embed=False, dim=None, disable=False
):
    """Get expand and reduce functions for multi-stream processing."""
    if num_streams == 1 or disable:
        return (nn.Identity(), nn.Identity())

    if add_stream_embed:
        assert exists(dim)
        expand_fn = StreamEmbed(num_streams, dim, expand_to_streams=True)
    else:
        expand_fn = Reduce(
            pattern="b ... -> (b s) ...", reduction="repeat", s=num_streams
        )

    reduce_fn = Reduce(pattern="(b s) ... -> b ...", reduction="sum", s=num_streams)

    return expand_fn, reduce_fn


def get_init_and_expand_reduce_stream_functions(
    num_streams, num_fracs=1, dim=None, add_stream_embed=False, disable=None
):
    """Get init function and expand/reduce stream functions."""
    disable = default(disable, num_streams == 1 and num_fracs == 1)

    hyper_conn_klass = HyperConnections if not disable else Residual

    init_hyper_conn_fn = partial(hyper_conn_klass, num_streams, num_fracs=num_fracs)
    expand_reduce_fns = get_expand_reduce_stream_functions(
        num_streams, add_stream_embed=add_stream_embed, dim=dim, disable=disable
    )

    if exists(dim):
        init_hyper_conn_fn = partial(init_hyper_conn_fn, dim=dim)

    return (init_hyper_conn_fn, *expand_reduce_fns)


# ============================================================================
# Base Classes
# ============================================================================

class Residual(Module):
    """Standard residual connection (no hyper-connections)."""

    def __init__(
        self,
        *args,
        branch: Module | None = None,
        residual_transform: Module | None = None,
        **kwargs,
    ):
        super().__init__()
        self.branch = branch
        self.residual_transform = default(residual_transform, nn.Identity())

    def width_connection(self, residuals):
        return residuals, residuals, dict()

    def depth_connection(self, branch_output, residuals):
        return branch_output + self.residual_transform(residuals)

    def forward(self, residuals, *branch_args, **branch_kwargs):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)
            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        return add_residual_fn(branch_output)


class StreamEmbed(Module):
    """Learnable stream embeddings for multi-stream processing."""

    def __init__(self, num_streams, dim, expand_to_streams=True):
        super().__init__()
        self.num_streams = num_streams
        self.dim = dim
        self.expand_to_streams = expand_to_streams
        self.stream_embeddings = nn.Parameter(torch.zeros(num_streams, dim))
        nn.init.normal_(self.stream_embeddings, std=0.02)

    def forward(self, x):
        if self.expand_to_streams:
            stream_embeds = repeat(self.stream_embeddings, 's d -> s b d', b=x.shape[0] // self.num_streams)
            return rearrange(x, '(b s) ... -> b s ...', s=self.num_streams) + stream_embeds
        else:
            return x + self.stream_embeddings


# ============================================================================
# Hyper-Connections with mHC Support
# ============================================================================

class HyperConnections(Module):
    """
    Hyper-Connections with Manifold-Constrained (mHC) support.

    Paper: https://arxiv.org/abs/2409.19606
    """

    def __init__(
        self,
        num_residual_streams,
        *,
        dim,
        branch: Module | None = None,
        layer_index=None,
        tanh=True,
        channel_first=False,
        dropout=0.0,
        residual_transform: Module | None = None,
        add_branch_out_to_residual=True,
        num_input_views=1,
        depth_residual_fn=add,
        num_fracs=1,
        mhc=False,
        sinkhorn_iters=10,
        sinkhorn_tau=0.05,
        mhc_h_res_proj="sinkhorn",
        ns_steps=5,
        ns_eps=1e-7,
        ns_coeffs=(3.0, -3.2, 1.2),
    ):
        super().__init__()

        self.branch = branch
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_tau = sinkhorn_tau

        assert num_fracs >= 1
        assert num_fracs == 1, "`num_fracs` must be 1 for current implementation"

        self.num_fracs = num_fracs
        self.has_fracs = num_fracs > 1

        assert divisible_by(dim, num_fracs)
        dim //= num_fracs

        assert num_residual_streams > 0

        self.num_residual_streams = num_residual_streams
        init_residual_index = (
            default(layer_index, randrange(num_residual_streams)) % num_residual_streams
        )

        assert num_input_views >= 1
        assert num_input_views == 1
        self.num_input_views = num_input_views

        self.add_branch_out_to_residual = add_branch_out_to_residual

        # Width connection
        if mhc:
            init_h_res = torch.full((num_residual_streams, num_residual_streams), -8.0)
            init_h_res.fill_diagonal_(0.0)
            if mhc_h_res_proj == "sinkhorn":
                self.H_res_logits = nn.Parameter(init_h_res)
            elif mhc_h_res_proj == "orthostochastic":
                self.H_res_logits = nn.Parameter(init_h_res)
                self.register_buffer('_cached_H_res', torch.eye(num_residual_streams))
        else:
            self.H_res_logits = None

        init_h_pre = torch.full((num_input_views, num_residual_streams), -8.0)
        init_h_pre[:, init_residual_index] = 0.0
        self.H_pre_logits = nn.Parameter(init_h_pre)

        if add_branch_out_to_residual:
            self.H_post_logits = nn.Parameter(
                torch.zeros(num_input_views, num_residual_streams)
            )

        self.dropout = nn.Dropout(dropout)
        self.channel_first = channel_first
        self.residual_transform = default(residual_transform, nn.Identity())
        self.depth_residual_fn = depth_residual_fn

        self.mhc = mhc
        self.mhc_h_res_proj = mhc_h_res_proj
        self.ns_steps = ns_steps
        self.ns_eps = ns_eps
        self.ns_coeffs = ns_coeffs

    def width_connection(self, residuals):
        """Width connection: mix residuals across streams."""
        streams = self.num_residual_streams
        maybe_transformed_residuals = self.residual_transform(residuals)

        if self.channel_first:
            residuals = rearrange(residuals, "b d ... -> b ... d")
            maybe_transformed_residuals = rearrange(
                maybe_transformed_residuals, "b d ... -> b ... d"
            )

        # Apply mHC if enabled
        if self.mhc and self.H_res_logits is not None:
            if self.mhc_h_res_proj == "sinkhorn":
                h_res = sinkhorn_log(
                    self.H_res_logits, num_iters=self.sinkhorn_iters, tau=self.sinkhorn_tau
                )
            elif self.mhc_h_res_proj == "orthostochastic":
                cached = getattr(self, '_cached_H_res', None)
                if cached is None or self.training:
                    h_res = orthostochastic_project(
                        self.H_res_logits, ns_steps=self.ns_steps, eps=self.ns_eps, coeffs=self.ns_coeffs
                    )
                else:
                    h_res = cached
        else:
            h_res = None

        # Standard connection if no mHC
        if h_res is None:
            residuals_out = maybe_transformed_residuals
        else:
            if self.channel_first:
                residuals = rearrange(residuals, "b ... d -> b d ...")
                maybe_transformed_residuals = rearrange(
                    maybe_transformed_residuals, "b ... d -> b d ..."
                )
            # Reshape residuals to separate batch and stream dimensions
            if self.channel_first:
                residuals_out = einsum(
                    h_res, maybe_transformed_residuals, "s t, b ... s d -> b ... t d"
                )
            else:
                # Separate stream dimension: (b*s) ... d -> b s ... d
                maybe_transformed_residuals = rearrange(
                    maybe_transformed_residuals, "(b s) ... d -> b s ... d", s=self.num_residual_streams
                )
                # Apply h_res mixing: s t, b s ... d -> b t ... d
                residuals_out = einsum(
                    h_res, maybe_transformed_residuals, "s t, b s ... d -> b t ... d"
                )
                # Merge back: b t ... d -> (b*t) ... d
                residuals_out = rearrange(
                    residuals_out, "b t ... d -> (b t) ... d"
                )
            if self.channel_first:
                residuals_out = rearrange(residuals_out, "b d ... -> b ... d")

        h_pre = self.H_pre_logits.softmax(dim=-1)
        if self.channel_first:
            branch_input = einsum(h_pre, residuals, "v s, b ... s d -> b ... v d")
        else:
            # Separate stream dimension
            residuals_rearranged = rearrange(
                residuals, "(b s) ... d -> b s ... d", s=self.num_residual_streams
            )
            branch_input = einsum(h_pre, residuals_rearranged, "v s, b s ... d -> b ... v d")

        h_post = None
        if self.add_branch_out_to_residual:
            h_post = self.H_post_logits.softmax(dim=-1)

        if self.num_input_views == 1:
            branch_input = branch_input[..., 0, :]
        else:
            branch_input = rearrange(branch_input, "b ... v d -> v b ... d")

        if self.channel_first:
            branch_input = rearrange(branch_input, "b ... d -> b d ...")

        return branch_input, residuals_out, dict(beta=h_post)

    def depth_connection(self, branch_output, residuals, *, beta):
        """Depth connection: add branch output back to residuals."""
        assert self.add_branch_out_to_residual
        assert beta is not None

        if self.channel_first:
            branch_output = rearrange(branch_output, "b d ... -> b ... d")

        if beta.ndim == 2:
            beta = beta[0]

        output = einsum(branch_output, beta, "b ... d, s -> b ... s d")
        output = rearrange(output, "b ... s d -> (b s) ... d")

        if self.channel_first:
            output = rearrange(output, "b ... d -> b d ...")

        residuals = self.depth_residual_fn(output, residuals)
        return self.dropout(residuals)

    def forward(self, residuals, *branch_args, **branch_kwargs):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            if not self.add_branch_out_to_residual:
                return branch_out

            (branch_out, *rest), tree_spec = tree_flatten(branch_out)
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)
            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        return add_residual_fn(branch_output)


# Make function static method for compatibility
HyperConnections.get_expand_reduce_stream_functions = staticmethod(
    get_expand_reduce_stream_functions
)
HyperConnections.get_init_and_expand_reduce_stream_functions = staticmethod(
    get_init_and_expand_reduce_stream_functions
)
