"""
N-gram Hash Mapping for Engram

Implements deterministic hashing of n-gram contexts to embedding indices.
"""

import numpy as np
from sympy import nextprime


class NgramHashMapping:
    """N-gram hash mapping with multiplicative XOR hashing and prime modulus."""

    def __init__(self, vocab_size: int, max_ngram_size: int = 3, n_head: int = 4, seed: int = 42, vocab_multiplier: int = 2):
        self.vocab_size = vocab_size
        self.max_ngram_size = max_ngram_size
        self.n_head = n_head
        self.vocab_multiplier = vocab_multiplier

        self.prime_mods = []
        for n in range(2, max_ngram_size + 1):
            for h in range(n_head):
                base_size = max(vocab_size, 100)
                target_per_head = int(base_size * 1.5)
                prime = nextprime(target_per_head + h * 100)
                self.prime_mods.append(prime)

        np.random.seed(seed)
        self.multipliers = np.random.randint(1, 10000, size=(max_ngram_size, max_ngram_size)) * 2 + 1
        self.pad_id = 0

    def _get_shifted_tokens(self, x, k):
        if k == 0:
            return x
        return np.pad(x, ((0, 0), (k, 0)), mode='constant', constant_values=self.pad_id)[:, :x.shape[1]]

    def _compute_ngram_hash(self, tokens, ngram_idx):
        n = len(tokens)
        hash_result = tokens[0] * self.multipliers[0, ngram_idx]
        for k in range(1, n):
            hash_result = np.bitwise_xor(hash_result, tokens[k] * self.multipliers[k, ngram_idx])
        return hash_result

    def hash(self, input_ids: np.ndarray) -> np.ndarray:
        x = np.asarray(input_ids, dtype=np.int64)
        all_hashes = []

        for n in range(2, self.max_ngram_size + 1):
            ngram_tokens = [self._get_shifted_tokens(x, k) for k in range(n)]
            ngram_idx = n - 2
            hash_result = self._compute_ngram_hash(ngram_tokens, ngram_idx)

            for h in range(self.n_head):
                head_idx = ngram_idx * self.n_head + h
                mod = self.prime_mods[head_idx]
                all_hashes.append(hash_result % mod)

        return np.stack(all_hashes, axis=2)

    @property
    def total_heads(self) -> int:
        return (self.max_ngram_size - 1) * self.n_head
