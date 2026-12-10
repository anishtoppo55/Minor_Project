"""Probe: do paraphrases of one sentence reach different SemStamp LSH regions?

For 14 sentences, draws 16 paraphrases each and counts LSH regions reachable by paraphrases that
pass the 0.02 margin and keep cosine similarity >= 0.8 (eval encoder). Run from "semantic watermark"
with PYTHONPATH=src. Output: results/logs/probe.log
"""
import json, glob, time, numpy as np, torch
from semwm.common import config as C
from semwm.common.text import split_sentences
from semwm.encoders.sentence_encoder import SentenceEncoder
from semwm.semstamp import LSHPartition
from semwm.generation import load_lm
sents = []
for f in sorted(glob.glob(str(C.REPO_ROOT / "outputs" / "normal" / "*.jsonl"))):
    for line in open(f):
        sents += [s for s in split_sentences(json.loads(line)["text"]) if 8 <= len(s.split()) <= 35]
sents = list(dict.fromkeys(sents))[::7][:14]
model, tok = load_lm(C.GENERATOR_PATH)
enc, ev = SentenceEncoder(C.ENCODER_PATH), SentenceEncoder(C.EVAL_ENCODER_PATH)
part = LSHPartition(enc.dimension, C.SemStampConfig(secret_key="probe"))
rows = []
for s in sents:
    msg = [{"role": "user", "content": "Paraphrase this sentence. Keep the meaning. Output one sentence only.\n\n" + s}]
    p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    e = tok(p, return_tensors="pt", add_special_tokens=False)
    t = time.time()
    with torch.inference_mode():
        out = model.generate(**e, do_sample=True, temperature=1.0, top_p=0.95, max_new_tokens=60, num_return_sequences=16, pad_token_id=tok.pad_token_id)
    cands = [" ".join(x.split()) for x in tok.batch_decode(out[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]
    cands = [c for c in cands if c and len(split_sentences(c)) == 1]
    E = enc.encode([s] + cands); sv = ev.encode([s] + cands)
    sim = sv[1:] @ sv[0] / (np.linalg.norm(sv[1:], axis=1) * np.linalg.norm(sv[0]))
    st = part.states(E); m = part.margin_ok(E)
    good = [(int(st[i+1])) for i in range(len(cands)) if sim[i] >= 0.8 and m[i+1]]
    regions = set(good) | ({int(st[0])} if m[0] else set())
    rows.append((len(cands), len(good), len(regions)))
    print(f"{time.time()-t:4.1f}s cands={len(cands):2d} good={len(good):2d} regions={sorted(regions)} orig={int(st[0])} sim_med={np.median(sim):.2f}", flush=True)
r = np.array(rows)
print("mean good per 16:", r[:,1].mean(), " mean distinct usable regions:", r[:,2].mean())
# chance that a random valid set of 2 of 8 regions intersects the usable regions
print("P(sentence can satisfy a random 2-of-8 valid set):", np.mean([1 - (1 - k/8) * (1 - k/7) if k else 0 for k in r[:,2]]))
