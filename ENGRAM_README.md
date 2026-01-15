# Engram for nanoGPT

> **Conditional Memory via Scalable Lookup** integrated into nanoGPT
>
> Paper: https://arxiv.org/abs/2512.24880

This is **nanoGPT** with Engram + mHC (Manifold-Constrained Hyper-Connections) support.

## What's New

### Added Components

```
nanoGPT/
├── engram/                    # Engram module
│   ├── __init__.py
│   ├── engram.py             # Main Engram module with multi-branch support
│   ├── ngram_hash.py         # N-gram to hash index mapping
│   ├── short_conv.py         # Depthwise separable causal convolution
│   ├── tokenizer_compression.py  # Advanced tokenizer compression
│   └── mhc.py                # Manifold-Constrained Hyper-Connections
├── model.py                   # Updated with Engram + mHC support
├── test_model.py             # Test suite
├── config_engram/            # Engram configurations
│   ├── train_shakespeare_char.py
│   └── train_shakespeare_engram.py
└── model.py.backup           # Original nanoGPT model (backup)
```

## Architecture

### Engram Section 2.4: Multi-Branch Integration

```
Input Tokens
    ↓
Embedding
    ↓
expand_stream → [B, L, D] → [B×M, L, D]  (M=4 streams)
    ↓
┌─────────────────────────────────────────────────┐
│  Block with Engram + mHC                         │
│                                                  │
│  1. Engram (per-layer, optional)                 │
│     - N-gram hash lookup (2-gram, 3-gram)       │
│     - Multi-head embedding tables               │
│     - Shared value projection                   │
│     - Per-branch key projections                │
│     - Context-aware gating                      │
│     - Short convolution                         │
│                                                  │
│  2. Attention (mHC wrapped)                      │
│     - Standard self-attention                   │
│     - Hyper-connections mixing                  │
│                                                  │
│  3. MLP (mHC wrapped)                            │
│     - Feed-forward network                      │
│     - Hyper-connections mixing                  │
└─────────────────────────────────────────────────┘
    ↓
reduce_stream → [B×M, L, D] → [B, L, D]
    ↓
LM Head → Logits
```

### Key Features

1. **Engram Conditional Memory**
   - O(1) n-gram lookup via hashing
   - Multi-branch gating (Section 2.4 Eq. 6)
   - Shared embedding + value, per-branch keys

2. **mHC Multi-Branch Architecture**
   - M=4 parallel streams
   - Sinkhorn-learned mixing weights
   - Newton-Schulz orthostochastic projection

3. **Optimizer Configuration**
   - Engram embeddings: 5× learning rate
   - No weight decay on Engram parameters

## Quick Start

### 1. Test the Installation

```bash
cd nanoGPT
python test_model.py
```

Expected output:
```
✅ All tests passed!
  - Baseline Transformer: ✓
  - mHC (M=4 streams): ✓
  - Engram (single stream): ✓
  - Engram + mHC (Section 2.4): ✓
  - Text generation: ✓
```

### 2. Prepare Data

```bash
python data/shakespeare_char/prepare.py
```

### 3. Train Models

**Baseline (standard Transformer)**:
```bash
python train.py config_engram/train_shakespeare_char.py
```

**Engram (no mHC)**:
```bash
python train.py config_engram/train_shakespeare_engram.py \
    --hc_num_streams=1 --hc_disable=True
```

**Engram + mHC (full paper architecture)**:
```bash
python train.py config_engram/train_shakespeare_engram.py
```

### 4. Generate Text

```bash
python sample.py \
    --config_engram/train_shakespeare_engram.py \
    --out_dir=out-shakespeare-engram
```

## Configuration

### Engram Parameters

```python
# Enable/disable Engram
engram_enabled = True

# Which layers get Engram
engram_layer_ids = [1, 4]  # Layer 2 and 5

# N-gram configuration
engram_max_ngram = 3        # Use 2-gram and 3-gram
engram_n_head = 4           # 4 heads per n-gram
engram_embed_dim = 128      # Embedding dimension per head
engram_vocab_multiplier = 2 # Vocab size multiplier
engram_conv_zero_init = True # Zero-init conv for identity mapping
```

### mHC Parameters

```python
# Multi-branch architecture
hc_num_streams = 4          # M=4 streams
hc_disable = False          # Set to True for standard Transformer
mhc = True                  # Enable Manifold-Constrained constraints

# Sinkhorn configuration
sinkhorn_iters = 10         # Number of Sinkhorn iterations
sinkhorn_tau = 0.05         # Temperature parameter
```

## Model Variants

| Model | Engram | mHC | Streams | Params |
|-------|--------|-----|---------|--------|
| Baseline | ❌ | ❌ | 1 | 10.65M |
| mHC only | ❌ | ✅ | 4 | 10.68M |
| Engram only | ✅ | ❌ | 1 | 12.85M |
| **Engram + mHC** | ✅ | ✅ | 4 | **15.21M** |

## Comparison to Paper

| Component | Paper (Engram-27B) | This Implementation |
|-----------|-------------------|---------------------|
| N-gram types | {2, 3} | {2, 3} ✓ |
| Num heads | 8 | 4 (MVP) |
| Embed dim | 1280 | 128 (MVP) |
| Vocab multiplier | ~5 | 2 (MVP) |
| mHC streams | 4 | 4 ✓ |
| Sinkhorn | ✓ | ✓ |
| Conv zero-init | ✓ | ✓ |
| Optimizer (Engram) | Adam, 5× LR | AdamW, 5× LR ✓ |

## File Changes

### Modified from Original nanoGPT

1. **model.py** - Added Engram + mHC support
   - New classes: `Engram`, `EngramModule`, `AttnBranch`
   - Updated `Block` with Engram integration
   - Updated `configure_optimizers()` for Engram parameters
   - Added mHC expand/reduce stream functions

2. **config/** - Added `config_engram/` folder with Engram configs

### New Files

1. **engram/** - Engram module (6 files)
2. **test_model.py** - Test suite
3. **config_engram/** - Configuration files

## Architecture Validation

The implementation follows the paper:

- ✅ Section 2.2: Sparse Retrieval via Hashed N-grams
- ✅ Section 2.3: Context-aware Gating
- ✅ Section 2.4: Multi-branch Integration (mHC)
- ✅ Section 2.5: System Efficiency (optimizer config)
- ✅ Appendix: Tokenizer compression (AdvancedTokenizerCompressor)

## References

- **Paper**: https://arxiv.org/abs/2512.24880
- **nanoGPT**: https://github.com/karpathy/nanoGPT
- **mHC Paper**: https://arxiv.org/abs/2409.19606

## License

Same as nanoGPT (MIT)
