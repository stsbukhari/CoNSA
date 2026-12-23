"""Mechanics of TinyLLM with a randomly initialised 2-layer model (no download).
Runs only when the optional dependencies (pip install consa[llm]) are installed."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from consa.language import TinyLLM, build_prompt  # noqa: E402


def tiny_model(texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    t = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[EOS]"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    cfg = Qwen2Config(vocab_size=tok.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg), tok


def test_remember_consolidate_gate():
    prompts = [build_prompt(u, ["cup", "book"], [0.5, 0.4, 0.1], ["drink -UsedFor-> cup", "read -UsedFor-> book"])
               for u in ("I am thirsty", "I am bored")]
    model, tok = tiny_model([p for p, _ in prompts] + ['{"choice": "none", "evidence": [0, 1], "reason": "x"}'])
    llm = TinyLLM(model=model, tokenizer=tok, every=4, max_new_tokens=8, device="cpu")
    assert isinstance(llm(prompts[0][0]), str)
    for i in range(5):
        p, n = prompts[i % 2]
        llm.remember(p, ["cup", "book"], n, "cup" if i % 2 == 0 else "book")
    assert llm.ready() and llm.fill == 1.0
    row = llm.consolidate()
    assert set(row) >= {"acc_before", "acc_after", "accepted"} and not llm.ready()
