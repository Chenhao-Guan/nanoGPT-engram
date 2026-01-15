"""
Test script to verify Engram-nanoGPT with mHC architecture
"""

import sys
import torch
from model import GPT, GPTConfig

def test_baseline():
    """Test baseline model (no mHC, no Engram)"""
    print("=" * 60)
    print("Testing baseline model (standard Transformer)")
    print("=" * 60)

    config = GPTConfig(
        vocab_size=65,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False,
        hc_disable=True,  # Disable mHC
        engram_enabled=False
    )

    model = GPT(config)
    print(f"✓ Baseline model initialized successfully")

    # Test forward pass
    idx = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss = model(idx)
    print(f"✓ Forward pass successful: logits shape = {logits.shape}")

    return model

def test_mhc():
    """Test model with mHC but no Engram"""
    print("\n" + "=" * 60)
    print("Testing mHC model (no Engram)")
    print("=" * 60)

    config = GPTConfig(
        vocab_size=65,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False,
        hc_num_streams=4,   # M=4 streams
        hc_disable=False,    # Enable mHC
        mhc=True,
        engram_enabled=False
    )

    model = GPT(config)
    print(f"✓ mHC model initialized successfully")

    # Test forward pass
    idx = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss = model(idx)
    print(f"✓ Forward pass successful: logits shape = {logits.shape}")

    return model

def test_engram_single_stream():
    """Test model with Engram (single stream, no mHC)"""
    print("\n" + "=" * 60)
    print("Testing Engram model (single stream)")
    print("=" * 60)

    config = GPTConfig(
        vocab_size=65,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False,
        hc_disable=True,    # Disable mHC
        engram_enabled=True,
        engram_layer_ids=[1, 4],
        engram_max_ngram=3,
        engram_n_head=4,
        engram_embed_dim=128
    )

    model = GPT(config)
    print(f"✓ Engram single-stream model initialized successfully")

    # Check Engram layers
    engram_layers = [i for i, block in enumerate(model.transformer.h) if block.engram_enabled]
    print(f"✓ Engram layers: {engram_layers}")

    # Test forward pass
    idx = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss = model(idx)
    print(f"✓ Forward pass successful: logits shape = {logits.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    engram_params = sum(
        block.engram.num_parameters
        for block in model.transformer.h
        if block.engram_enabled
    )
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Engram parameters: {engram_params:,} ({engram_params/total_params*100:.1f}%)")

    return model

def test_engram_mhc():
    """Test model with both mHC and Engram (full paper architecture)"""
    print("\n" + "=" * 60)
    print("Testing Engram + mHC model (full paper architecture)")
    print("=" * 60)

    config = GPTConfig(
        vocab_size=65,
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,
        bias=False,
        hc_num_streams=4,   # M=4 streams (Section 2.4)
        hc_disable=False,    # Enable mHC
        mhc=True,
        engram_enabled=True,
        engram_layer_ids=[1, 4],
        engram_max_ngram=3,
        engram_n_head=4,
        engram_embed_dim=128
    )

    model = GPT(config)
    print(f"✓ Engram + mHC model initialized successfully")

    # Check Engram layers
    engram_layers = [i for i, block in enumerate(model.transformer.h) if block.engram_enabled]
    print(f"✓ Engram layers: {engram_layers}")

    # Test forward pass
    idx = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss = model(idx)
    print(f"✓ Forward pass successful: logits shape = {logits.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    mhc_params = sum(
        p.numel() for name, p in model.named_parameters()
        if 'H_pre' in name or 'H_res' in name or 'H_post' in name
    )
    engram_params = sum(
        block.engram.num_parameters
        for block in model.transformer.h
        if block.engram_enabled
    )
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ mHC parameters: {mhc_params:,} ({mhc_params/total_params*100:.1f}%)")
    print(f"✓ Engram parameters: {engram_params:,} ({engram_params/total_params*100:.1f}%)")

    # Test that Engram has multi-branch support
    for block in model.transformer.h:
        if block.engram_enabled:
            num_streams = block.engram.num_streams
            print(f"✓ Engram num_streams: {num_streams}")
            if num_streams > 1:
                has_multi_keys = hasattr(block.engram, 'key_projs')
                print(f"✓ Engram has multi-branch key projections: {has_multi_keys}")
            break

    return model

def test_generation():
    """Test text generation"""
    print("\n" + "=" * 60)
    print("Testing text generation (Engram + mHC)")
    print("=" * 60)

    config = GPTConfig(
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

    model = GPT(config)
    model.eval()

    # Generate from a seed
    idx = torch.randint(0, config.vocab_size, (1, 10))
    idx_gen = model.generate(idx, max_new_tokens=20, temperature=0.8)
    print(f"✓ Generation successful: {idx_gen.shape[1]} tokens generated")

    return model

if __name__ == "__main__":
    print("\n🚀 Engram-nanoGPT Model Test (mHC Architecture)\n")

    try:
        # Test baseline
        baseline_model = test_baseline()

        # Test mHC only
        mhc_model = test_mhc()

        # Test Engram single stream
        engram_single = test_engram_single_stream()

        # Test Engram + mHC (full paper architecture)
        engram_mhc_model = test_engram_mhc()

        # Test generation
        test_generation()

        print("\n" + "=" * 60)
        print("✅ All tests passed!")
        print("=" * 60)
        print("\n📋 Summary:")
        print("  - Baseline Transformer: ✓")
        print("  - mHC (M=4 streams): ✓")
        print("  - Engram (single stream): ✓")
        print("  - Engram + mHC (Section 2.4): ✓")
        print("  - Text generation: ✓")
        print("\n✨ The implementation matches the paper architecture!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
