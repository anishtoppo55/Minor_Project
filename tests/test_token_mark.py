import numpy as np
import pytest
import torch

from semwm.encoders.sentence_encoder import HashingEncoder
from semwm.keys import derive_subkeys, key_file_text, key_id, mode_keys, parse_key_text, validate_key
from semwm.kgw import make_kgw_config
from semwm.kgw.processor import GreenListProcessor
from semwm.rewrite.compose import compose_document
from semwm.rewrite.pipeline import RewriteConfig

KEY = "token-mark-test-key-123"
WORDS = "amber birch cedar delta ember fable grove harbor island jasper kettle lantern meadow".split()


# ---------------------------------------------------------------- sub-keys
def test_subkeys_are_deterministic_separate_and_valid():
    a, t = derive_subkeys(KEY)
    assert (a, t) == derive_subkeys(KEY)
    assert len({a, t, KEY}) == 3
    assert derive_subkeys(KEY + "x") != (a, t)
    assert validate_key(a) == a and validate_key(t) == t


def test_old_key_files_still_parse_and_ids_do_not_change():
    text = key_file_text(KEY)
    assert parse_key_text(text) == KEY
    assert len(key_id(KEY)) == 12 and key_id(KEY) not in derive_subkeys(KEY)
    assert f"Fingerprint: {key_id(KEY)}" in text


def test_mode_keys_keep_raw_key_for_sentence_only():
    assert mode_keys(KEY, "sentence") == (KEY, None)
    assert mode_keys(KEY, "token") == derive_subkeys(KEY)
    assert mode_keys(KEY, "both") == derive_subkeys(KEY)
    with pytest.raises(ValueError):
        mode_keys(KEY, "nope")


# ---------------------------------------------------------------- processor
def cfg(delta=2.0, **kw):
    return make_kgw_config(secret_key="proc-key", delta=delta, **kw)


def test_processor_adds_delta_to_green_ids_only():
    c, vocab = cfg(3.0), 64
    from watermark import context_seed, get_green_mask_np

    ids = torch.tensor([[5, 6, 7, 8, 9], [1, 2, 3, 4, 5]])
    scores = torch.randn(2, vocab)
    out = GreenListProcessor(c)(ids, scores.clone())
    for b in range(2):
        mask = get_green_mask_np(vocab, context_seed(ids[b, -4:].tolist(), c.secret_key, c.hash_mode), c.green_fraction)
        diff = (out[b] - scores[b]).numpy()
        assert np.allclose(diff[mask], 3.0, atol=1e-6) and np.allclose(diff[~mask], 0.0)


def test_processor_is_noop_without_delta_or_config():
    ids, scores = torch.tensor([[1, 2, 3, 4]]), torch.randn(1, 32)
    assert torch.equal(GreenListProcessor(cfg(0.0))(ids, scores.clone()), scores)
    assert torch.equal(GreenListProcessor(None)(ids, scores.clone()), scores)


def test_generated_ids_are_mostly_green():
    from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessorList

    c = cfg(6.0)
    from detect import detect_token_ids

    torch.manual_seed(0)
    vocab = 400
    model = GPT2LMHeadModel(GPT2Config(vocab_size=vocab, n_layer=1, n_embd=16, n_head=2, n_positions=256)).eval()
    prompt = torch.tensor([[11, 12, 13, 14]])
    kw = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=120, pad_token_id=0)
    marked = model.generate(prompt, logits_processor=LogitsProcessorList([GreenListProcessor(c)]), **kw)[0].tolist()
    plain = model.generate(prompt, **kw)[0].tolist()
    # detection sees the prompt as context for the first new token, like kgw_baseline/generate.py
    rm = detect_token_ids(marked, vocab, c)["green_ratio"]
    rp = detect_token_ids(plain, vocab, c)["green_ratio"]
    assert rm > 0.75 and rp < 0.65


# ---------------------------------------------------------------- pipeline plumbing
class Words:
    def __init__(self, seed=0, token_cfg=None):
        self.rng, self.token_cfg = np.random.default_rng(seed), token_cfg

    def candidates(self, context, n):
        return [" ".join(self.rng.choice(WORDS, 6)).capitalize() + "." for _ in range(n)]


def run(tmp_path, mode):
    seen = []

    def make(seed, token_cfg=None):
        seen.append(token_cfg)
        return Words(seed, token_cfg)

    rc = RewriteConfig(n_bits=4, margin=0.0, candidates_per_call=8, write_pdf=False, mode=mode)
    r = compose_document("Write a story.", tmp_path, KEY, make_generator=make, encoder=HashingEncoder(32), cfg=rc,
                         n_sentences=12, log=lambda m: None)
    return r, seen


def test_default_mode_passes_no_token_config_and_uses_raw_key(tmp_path):
    r, seen = run(tmp_path, "sentence")
    assert seen == [None] and r["checks"]["as_saved"]["detected"]
    assert RewriteConfig().mode == "sentence" and RewriteConfig().token_cfg(KEY) is None


def test_both_mode_passes_token_key_and_delta(tmp_path):
    r, seen = run(tmp_path, "both")
    tc = seen[0]
    assert tc is not None and tc.delta == 2.0 and tc.secret_key == derive_subkeys(KEY)[1]
    assert r["checks"]["as_saved"]["detected"] and r["config"]["mode"] == "both"


def test_token_mode_accepts_first_candidate(tmp_path):
    r, seen = run(tmp_path, "token")
    assert seen[0] is not None
    assert r["generation"]["total_attempts"] == r["sentences"] == 12
