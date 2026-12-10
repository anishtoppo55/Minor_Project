Normal generation uses the same loop with the watermark turned off, so the two conditions are directly comparable.

# ---

# 3. Detection: how we find the watermark (detect.py)

The detector needs only three things: the text, the secret key, and the tokenizer with its vocabulary size. It does not need the LLM itself.

Skipping the first 4 tokens: during generation, the first few tokens were seeded partly by prompt tokens. The detector never sees the prompt, so it cannot score those positions.

Detecting from text, not stored ids: the detector works like a real one would. It gets text only and re-tokenises it. Decoding and re-encoding gave back the exact generated ids in 98–99% of samples. The rest differ by a token or two, which barely affects the score.

# 3.1 The z-test

If the text is not watermarked, the writer knew nothing about the green lists. Each scored token is then green with probability γ = 0.5, independently:

# $$G \sim \text{Binomial}(n,\gamma), \qquad z = \frac{G - n\gamma}{\sqrt{n\gamma(1-\gamma)}}$$

The z-score counts how many standard deviations the green count sits above chance. We flag the text when z ≥ 4. Under the null hypothesis, a false positive at that threshold has probability about 3 × 10⁻⁵.

The detector returns every intermediate value (n, G, ratio, expected ratio, z, p-value, verdict), not just True or False.

# ---

# 4. How the experiments were run (evaluate.py)

These stayed the same in every experiment: model Qwen2.5-0.5B-Instruct (fp32, CPU), T = 0.8, top-p = 0.95, context width 4, max 200 new tokens (400 for the length sweep), and threshold z ≥ 4. Only the variable under test changed, as the guide's Section 51 asks.

Compute its perplexity: how surprised the unwatermarked model is by the generated tokens, given the prompt. Lower means more natural to the model.

Compute its 3-gram repetition rate, a cheap check for degenerate, looping text.

Decode, re-tokenise and detect.

Measuring rates: the detection rate (TPR) is the share of watermarked samples with z ≥ 4. The false-positive rate (FPR) is the same share among normal samples.

Length sweep: EOS was blocked so every sample reached 400 tokens. We then scored the first 25, 50, 100, 200 and 400 tokens of the same samples. Every length therefore compares the same texts.

Every sample is one row in experiments/<name>_results.csv, alongside the metadata files that record the setup.

# ---

# 5. Results and why they look this way

# 5.1 The null model holds: normal text scores z ≈ 0

# z distribution

On 100 normal samples, the mean z was 0.03 with standard deviation 1.04, and the highest was 2.29. A standard normal distribution N(0, 1) predicts almost exactly this. So the assumption that normal text is green half the time is correct for this tokenizer and hashing scheme. Across all normal samples in every experiment, none reached z ≥ 4. This rules out Failure Mode 2 in the guide ("normal text has high z-scores").
