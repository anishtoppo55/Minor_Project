# Review: how_it_works.txt

**WATERMARK DETECTED: 11 of 12 transitions valid (chance 25%), p = 2.21e-06, alpha = 0.01**

Mean paragraph similarity 0.79; fallback rate 8%. Check every paragraph for changed or missing facts before using the rewrite.

## Paragraph 1: similarity 0.82

**Source**

This document explains the method end to end. It starts with the idea, then covers the code path for generation and detection, the statistics, how the experiments were run, and why the numbers came out the way they did. Every number here comes from experiments/*.csv or from a run shown below.

**Rewrite**

This document outlines the end-to-end methodology. It begins with the idea followed by details on the code execution path, statistical analysis, experiments conducted, and the reasons behind the observed numbers. Every number presented in this document originates from experiments/*.csv or from a run shown below.

## Paragraph 2: similarity 0.76

**Source**

An LLM writes text one token at a time. Before each token it produces a score, called a logit, for all 151,936 tokens in its vocabulary. We hide a signal in which tokens it picks. At every step we use a secret key to split the vocabulary into two halves: green and red. Green tokens get a small bonus δ added to their logits. The model still writes naturally, but it leans slightly toward green tokens. Normal text lands on green about 50% of the time by chance. Watermarked text lands on green noticeably more often. Anyone who has the key can rebuild the same green/red split for every token and count. Too many green tokens is statistical evidence of the watermark.

**Rewrite**

Normal text lands about 50% of the time on green by chance. Watermarked text lands on green significantly more often than any other color. An LLM, a large language model, generates text one token at a time. Before each token, the language model generates a score for each token, known as a logit. We add a signal to each token when it chooses it, as part of a process of hidden Markov model (HMM) generation. We split the vocabulary into green and red halves using a secret key at every step, hiding a signal within these halves to influence the production of a score for all 151,936 tokens. Each green token receives a small bonus δ added to its logits before being chosen for writing text. The model leans slightly toward green tokens, writing naturally despite maintaining accuracy of natural language generation. Anyone with access to the key can recreate the green/red split for every token, tallying the results and analyzing them statistically. Too many green tokens indicate a watermarked version of the language model.
