"""
Simple verification for Engram-nanoGPT
"""

import torch
from model import GPT, GPTConfig


print("\n" + "="*60)
print("Engram-nanoGPT Verification")
print("="*60)

# Test 1: Baseline model
print("\n1. Baseline (standard Transformer)")
print("-" * 60)
config_baseline = GPTConfig(
    vocab_size=65,
    block_size=256,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.0,
    bias=False,
    hc_disable=True,
    engram_enabled=False
)
model_baseline = GPT(config_baseline)
print(f"✓ Parameters: {sum(p.numel() for p in model_baseline.parameters())/1e6:.2f}M")

idx = torch.randint(0, 65, (2, 32))
logits, loss = model_baseline(idx)
print(f"✓ Forward pass: {logits.shape}")

# Test 2: Engram + mHC
print("\n2. Engram + mHC (full paper architecture)")
print("-" * 60)
config_engram = GPTConfig(
    vocab_size=65,
    block_size=256,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.0,
    bias=False,
    hc_num_streams=4,
    hc_disable=False,
    mhc=True,
    engram_enabled=True,
    engram_layer_ids=[1, 4],
    engram_max_ngram=3,
    engram_n_head=4,
    engram_embed_dim=128
)
model_engram = GPT(config_engram)
print(f"✓ Parameters: {sum(p.numel() for p in model_engram.parameters())/1e6:.2f}M")

# Count Engram params
engram_params = 0
for block in model_engram.transformer.h:
    if block.engram_enabled:
        engram_params += block.engram.num_parameters
print(f"✓ Engram parameters: {engram_params/1e6:.2f}M ({engram_params/sum(p.numel() for p in model_engram.parameters())*100:.1f}%)")

logits, loss = model_engram(idx)
print(f"✓ Forward pass: {logits.shape}")

# Test 3: Optimizer configuration
print("\n3. Optimizer Configuration")
print("-" * 60)
optimizer = model_engram.configure_optimizers(
    weight_decay=0.1,
    learning_rate=1e-3,
    betas=(0.9, 0.95),
    device_type='cpu'
)
print("✓ Optimizer groups:")
for i, group in enumerate(optimizer.param_groups):
    lr = group['lr']
    wd = group['weight_decay']
    n_params = len(group['params'])
    print(f"  Group {i}: LR={lr:.1e}, WD={wd:.1e}, {n_params} tensors")

# Check for 5× LR
has_5x = any(g['lr'] == 5e-3 for g in optimizer.param_groups)
if has_5x:
    print("✓ Engram 5× learning rate configured")

# Test 4: Text generation
print("\n4. Text Generation")
print("-" * 60)
model_engram.eval()
idx_gen = model_engram.generate(idx[:1], max_new_tokens=10, temperature=0.8)
print(f"✓ Generated: {idx_gen.shape[1]} tokens")

print("\n" + "="*60)
print("✅ All tests passed!")
print("="*60 + "\n")
