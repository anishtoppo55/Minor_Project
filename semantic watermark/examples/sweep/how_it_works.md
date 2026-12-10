# How the V0 Watermark Works, and How We Got These Results

This document explains the method end to end. It starts with the idea, then covers the code path for generation and detection, the statistics, how the experiments were run, and why the numbers came out the way they did. Every number here comes from experiments/*.csv or from a run shown below.

# ---

# 1. The idea in one paragraph

An LLM writes text one token at a time. Before each token it produces a score, called a logit, for all 151,936 tokens in its vocabulary. We hide a signal in which tokens it picks. At every step we use a secret key to split the vocabulary into two halves: green and red. Green tokens get a small bonus δ added to their logits. The model still writes naturally, but it leans slightly toward green tokens. Normal text lands on green about 50% of the time by chance. Watermarked text lands on green noticeably more often. Anyone who has the key can rebuild the same green/red split for every token and count. Too many green tokens is statistical evidence of the watermark.

# ---

# 2. Generation: what happens at every token

# 2.1 Context → seed (watermark.context_seed)

SHA-256, not Python's hash(): Python salts its hash per process, so the seed would change between runs. SHA-256 gives the same seed on any machine at any time. tests/test_hashing.py pins this.

Commas between ids: they keep [1, 23] and [12, 3] from hashing to the same message.

Why the key matters: without it, nobody can reproduce the seeds, so nobody can tell which tokens were green.

# 2.2 Seed → green list (watermark.get_green_mask)

The seed initialises NumPy's random generator. The generator makes a random permutation of all 151,936 token ids, and the first int(151936 × 0.5) = 75,968 ids become green. The result is a boolean mask with one True/False per token. The same seed always gives the same mask, and a different context gives an unrelated mask. The test checks that two different contexts share about 50% of their green tokens, which is what independent random halves should do.

Because the context changes at every step, the green list changes at every step. No token is always favoured, so the watermark cannot be spotted by simple word counts.

# 2.3 Bias → sample (watermark.apply_watermark, generate.sample_next_token)

Every step has a different seed.

Exactly half the vocabulary is green.

Only green tokens moved, by exactly +2.0.

Step 5 picked the red token " Global". After "GPS, which stands for", the model is so sure of " Global" that a +2 bonus on other tokens could not beat it. This is the main limit on watermark strength, covered in section 5.2.
