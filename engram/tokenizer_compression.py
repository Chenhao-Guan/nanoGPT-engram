"""
Tokenizer Compression for Engram

Implements vocabulary compression to merge semantically equivalent tokens.
Based on NFKC normalization, lowercasing, and other text normalization techniques.
Achieves ~23% reduction in effective vocabulary size for 128k tokenizers.

Paper reference: Section 2.2, Appendix C

Note: For character-level tokenizers (like Shakespeare), compression is not needed.
Use this only with subword tokenizers (e.g., GPT-2, BPE).
"""

import unicodedata
import numpy as np
from typing import Tuple


class AdvancedTokenizerCompressor:
    """
    Advanced Tokenizer Compression for subword tokenizers.

    Implements full normalization pipeline:
    - NFKC normalization
    - NFD decomposition
    - Strip accents
    - Lowercasing
    - Whitespace normalization

    This reduces effective vocabulary size by ~23% for 128k tokenizers.

    Args:
        tokenizer: HuggingFace tokenizer instance
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        # Build compression lookup table
        self.lookup_table, self.num_new_tokens = self._build_compression()
        self.compression_ratio = self.num_new_tokens / len(tokenizer)

    def _build_compression(self) -> Tuple[np.ndarray, int]:
        """
        Build compression lookup table using full normalization pipeline.

        Pipeline (following paper Section 2.2):
        1. NFKC normalization
        2. NFD decomposition (for accent stripping)
        3. Strip accents
        4. Lowercasing
        5. Whitespace normalization

        Returns:
            (lookup_table, num_unique_tokens)
        """
        old2new = {}
        key2new = {}
        new_tokens = []

        vocab_size = len(self.tokenizer)
        for tid in range(vocab_size):
            # Decode token to text
            text = self.tokenizer.decode([tid], skip_special_tokens=False)

            # Full normalization pipeline (as described in paper)
            if "" in text:
                # For bytes/unknown tokens, use the token string directly
                normalized = self.tokenizer.convert_ids_to_tokens(tid)
            else:
                # Step 1: NFKC normalization
                normalized = unicodedata.normalize('NFKC', text)

                # Step 2: NFD decomposition (for accent handling)
                normalized = unicodedata.normalize('NFD', normalized)

                # Step 3: Strip accents (combining diacritical marks)
                normalized = ''.join(
                    c for c in normalized
                    if not unicodedata.combining(c)
                )

                # Step 4: Lowercasing
                normalized = normalized.lower()

                # Step 5: Whitespace normalization (collapse multiple spaces)
                if normalized.isspace():
                    normalized = ' '
                else:
                    parts = normalized.split()
                    normalized = ' '.join(parts) if parts else normalized

            # Map to new ID
            nid = key2new.get(normalized)
            if nid is None:
                nid = len(new_tokens)
                key2new[normalized] = nid
                new_tokens.append(normalized)

            old2new[tid] = nid

        # Create lookup array
        lookup = np.empty(vocab_size, dtype=np.int64)
        for tid in range(vocab_size):
            lookup[tid] = old2new[tid]

        # Print compression statistics
        compression_ratio = len(new_tokens) / vocab_size
        print(f"Tokenizer Compression: {vocab_size} -> {len(new_tokens)} "
              f"({compression_ratio*100:.2f}%, reduction: {(1-compression_ratio)*100:.2f}%)")

        return lookup, len(new_tokens)

    def compress(self, input_ids: np.ndarray) -> np.ndarray:
        """Compress input token IDs"""
        arr = np.asarray(input_ids, dtype=np.int64)
        pos_mask = arr >= 0
        out = arr.copy()
        valid_ids = arr[pos_mask]
        out[pos_mask] = self.lookup_table[valid_ids]
        return out

    @property
    def compressed_vocab_size(self) -> int:
        """Return the compressed vocabulary size"""
        return self.num_new_tokens
