"""5c wiring test: tiny random Qwen3-TTS on CPU, LoRA attached exactly like train_llm.py,
one loss + backward step. Catches API/shape breakage before burning Kaggle GPU hours.
Skipped unless the `llm` extra (qwen-tts, peft) is installed."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("qwen_tts")
pytest.importorskip("peft")


def tiny_model():
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration

    h = 64
    cfg = Qwen3TTSConfig(
        tts_model_type="base",
        talker_config=dict(
            vocab_size=256,
            hidden_size=h,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            text_hidden_size=2 * h,  # 0.6B: text 2048 vs hidden 1024 -> needs text_projection
            text_vocab_size=512,
            num_code_groups=16,
            codec_eos_token_id=250,
            codec_pad_id=251,
            codec_bos_id=252,
            codec_think_id=253,
            codec_nothink_id=254,
            codec_think_bos_id=248,
            codec_think_eos_id=249,
            spk_id={},
            spk_is_dialect={},
            codec_language_id={},
            rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "interleaved": True},
            code_predictor_config=dict(
                vocab_size=256,
                hidden_size=h,
                intermediate_size=128,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_code_groups=16,
            ),
        ),
        speaker_encoder_config=dict(enc_dim=h),
    )
    torch.manual_seed(0)
    return Qwen3TTSForConditionalGeneration(cfg).eval()


def fake_batch(b=2, t=24, mel_frames=40, n_mels=128):
    g = torch.Generator().manual_seed(0)
    codec_mask = torch.zeros(b, t, dtype=torch.bool)
    codec_mask[:, 10:-2] = True
    labels = torch.full((b, t), -100)
    codec_ids = torch.randint(0, 240, (b, t, 16), generator=g)
    labels[codec_mask] = codec_ids[:, :, 0][codec_mask]
    return {
        "input_ids": torch.stack([torch.randint(0, 500, (b, t), generator=g), codec_ids[:, :, 0]], -1),
        "ref_mels": torch.randn(b, mel_frames, n_mels, generator=g),
        "attention_mask": torch.ones(b, t, dtype=torch.long),
        "text_embedding_mask": torch.ones(b, t, 1),
        "codec_embedding_mask": torch.ones(b, t, 1),
        "codec_0_labels": labels,
        "codec_ids": codec_ids,
        "codec_mask": codec_mask,
    }


def test_lora_targets_and_one_step():
    from train_llm import add_lora, compute_loss

    tl = dict(lora_r=4, lora_alpha=8, lora_dropout=0.0, train_text_embeddings=True)
    model = add_lora(tiny_model(), tl)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any("talker.model.layers.0.self_attn.q_proj.lora_A" in n for n in names), names[:10]
    assert any("mlp.down_proj.lora_B" in n for n in names)
    assert any("text_embedding" in n for n in names)
    assert not any("code_predictor" in n and "lora" in n for n in names)  # LoRA only on the talker LM

    m = model.base_model.model
    m.train()
    loss, spk = compute_loss(m, fake_batch(), torch.float32)
    assert torch.isfinite(loss) and spk.shape[0] == 2
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
    assert grads and all(g is not None for g in grads)


def test_trainable_params_are_fp32_for_grad_scaler():
    """The real base is loaded in fp16/4-bit; GradScaler refuses fp16 grads, so add_lora must upcast."""
    from train_llm import add_lora

    tl = dict(lora_r=4, lora_alpha=8, lora_dropout=0.0, train_text_embeddings=True)
    model = add_lora(tiny_model().half(), tl)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.dtype == torch.float32 for p in trainable)
    assert any(p.dtype == torch.float16 for p in model.parameters() if not p.requires_grad)
