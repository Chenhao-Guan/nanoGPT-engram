"""
Engram Module for nanoGPT

Conditional memory via scalable n-gram lookup.

Paper reference: https://arxiv.org/abs/2512.24880

Components:
- Engram: Main conditional memory module with multi-branch support
- NgramHashMapping: N-gram to hash index mapping
- ShortConv: Depthwise separable causal convolution
- mHC: Manifold-Constrained Hyper-Connections (multi-branch architecture)
"""

from .engram import Engram
from .ngram_hash import NgramHashMapping
from .short_conv import ShortConv
from .mhc import (
    HyperConnections,
    Residual,
    StreamEmbed,
    get_init_and_expand_reduce_stream_functions,
    get_expand_reduce_stream_functions,
)

__all__ = [
    'Engram',
    'NgramHashMapping',
    'ShortConv',
    'HyperConnections',
    'Residual',
    'StreamEmbed',
    'get_init_and_expand_reduce_stream_functions',
    'get_expand_reduce_stream_functions',
]
