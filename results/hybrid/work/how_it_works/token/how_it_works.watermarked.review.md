# Review: how_it_works.txt

**NOT DETECTED: 2 of 12 transitions valid (chance 25%), p = 8.42e-01, alpha = 0.01**

Mean paragraph similarity 0.79; fallback rate 0%. Check every paragraph for changed or missing facts before using the rewrite.

## Paragraph 1: similarity 0.69 (CHECK)

**Source**

This document explains the method end to end. It starts with the idea, then covers the code path for generation and detection, the statistics, how the experiments were run, and why the numbers came out the way they did. Every number here comes from experiments/*.csv or from a run shown below.

**Rewrite**

This document outlines the end-to-end methodology. It begins with an introduction, covering the generation and detection steps, statistical analysis of experiments conducted, and explaining the methodology used to achieve the expected results. Every statistic, metric, or piece of data provided here was specifically derived from either the experiments/*.csv file, which is a dataset collected for generating and detecting, or an experiment that demonstrated the results through a specific visualization or analysis.

## Paragraph 2: similarity 0.89 (CHECK)

Numbers missing from the rewrite: 50

**Source**

An LLM writes text one token at a time. Before each token it produces a score, called a logit, for all 151,936 tokens in its vocabulary. We hide a signal in which tokens it picks. At every step we use a secret key to split the vocabulary into two halves: green and red. Green tokens get a small bonus δ added to their logits. The model still writes naturally, but it leans slightly toward green tokens. Normal text lands on green about 50% of the time by chance. Watermarked text lands on green noticeably more often. Anyone who has the key can rebuild the same green/red split for every token and count. Too many green tokens is statistical evidence of the watermark.

**Rewrite**

An LLM writes its content word by word, starting with one token at a time. Before each token, the LLM generates a score known as a logit for each of the 151,936 tokens in its vocabulary. We create a signal by hiding a token selection strategy in which model tokens are chosen randomly from 151,936 potential tokens in the LLM's vocabulary. At every step, we employ a secret key to demarcate two distinct portions – the green and the red segments – within our lexicon. Green tokens receive a small bonus δ, added to their_logits. The model retains a natural style but selectively favors green tokens. Normal text lands significantly more frequently on green than white in the model's system, influenced by the existence of a watermark signal. Watermarked text lands on green more often than natural text, while normal text typically remains green, with very few occurrences occurring due to chance. Anyone who knows the secret key can rebuild the same green-red division for every token and tally up the results statistically. Too many green tokens may indicate the presence of a watermark in an LLM's text.
