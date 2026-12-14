# Review: how_it_works.txt

**WATERMARK DETECTED: 11 of 12 transitions valid (chance 25%), p = 2.21e-06, alpha = 0.01**

Mean paragraph similarity 0.91; fallback rate 8%. Check every paragraph for changed or missing facts before using the rewrite.

## Paragraph 1: similarity 0.88

**Source**

This document explains the method end to end. It starts with the idea, then covers the code path for generation and detection, the statistics, how the experiments were run, and why the numbers came out the way they did. Every number here comes from experiments/*.csv or from a run shown below.

**Rewrite**

This document outlines the end-to-end methodology. It starts with the idea, then covers the code path for generation and detection, the statistics, how the experiments were run, and the reasons behind the outcomes. Every number here comes from experiments/*.csv or from the run shown below.

## Paragraph 2: similarity 0.93

**Source**

An LLM writes text one token at a time. Before each token it produces a score, called a logit, for all 151,936 tokens in its vocabulary. We hide a signal in which tokens it picks. At every step we use a secret key to split the vocabulary into two halves: green and red. Green tokens get a small bonus δ added to their logits. The model still writes naturally, but it leans slightly toward green tokens. Normal text lands on green about 50% of the time by chance. Watermarked text lands on green noticeably more often. Anyone who has the key can rebuild the same green/red split for every token and count. Too many green tokens is statistical evidence of the watermark.

**Rewrite**

An LLM writes text one token at a time before each token, producing a score called a logit for all 151,936 tokens in its vocabulary. We hide a signal in which tokens it picks when writing. Before each token, an LLM generates scores for each of the 151,936 tokens in its vocabulary. Green tokens receive a small bonus δ added to their logits before writing. Anyone with the secret key can recreate the green/red split for every token and tally the counts. Normal text lands on green slightly more often than usual, with approximately 50% of instances appearing in the green region. We use a secret key to split the vocabulary into green and red halves. The model still writes naturally, but it leans slightly toward green tokens when watermarked text lands on green. Watermarked text lands on green much more frequently than normal text. Too many green tokens indicate the presence of a watermark.
