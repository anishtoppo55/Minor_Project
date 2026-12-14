# Review: literature_review.txt

**NOT DETECTED: 2 of 13 transitions valid (chance 25%), p = 8.73e-01, alpha = 0.01**

Mean paragraph similarity 0.91; fallback rate 0%. Check every paragraph for changed or missing facts before using the rewrite.

## Paragraph 1: similarity 0.95

**Source**

The first candidate is a detector for existing fixed-size green-list watermarks. It conditions on the repeated contexts and tokens in a passage, then tests whether the observed watermark score is unusually high for that passage. It can be piloted using the existing Qwen outputs with the tokenizer and key. The paper question is whether this calibration controls false positives on repetitive text while recovering more detections than n-gram deduplication at the same operating point.

**Rewrite**

A first candidate is a detector designed to detect green-listed fixed-size watermarks in passages, conditional on the presence of repeating contexts and tokens within those passages. A detector for existing fixed-size green-list watermarks checks repeated contexts and tokens in a passage to determine if it has a score unusually high. It is possible to pilot the use of the existing Qwen outputs with the tokenizer and key in order to test their effects on false positive detection and overall detection capabilities for repeating text. This calibration controls false positives on repetitive text by detecting more detections than n-gram deduplication in the same operating point.

## Paragraph 2: similarity 0.85 (CHECK)

Numbers missing from the rewrite: 0

**Source**

Scope covers publicly available LLM output watermarking and detection work through November 2026. Time estimates assume one developer starting from V0 and refer to a first reproducible pilot. Larger data collection, multi-model validation, and writing are additional work.

**Rewrite**

In October 2026, our research team aims to develop publicly accessible LLM (large language model) output watermarking and detection capabilities. Time estimates assume one developer taking an initial role, and refer to a first reproducible pilot. Larger data collection, multi-model validation, and writing are additional tasks that developers will need to complete in order to cover the scope of publicly available LLM output watermarking and detection work until November 2026.

## Paragraph 3: similarity 0.94 (CHECK)

Numbers missing from the rewrite: 3.3

**Source**

The closest watermark baselines. Kirchenbauer et al. introduce the green-list test, explain how repeats affect the null, and propose skipping repeated n-grams. Fernandez et al. improve finite-sample tail calculations and study multi-bit detection. Xie et al. explain why distinct followers of a repeated context still carry signal and score each full context-token tuple once. The collision preprint derives rules for Gumbel-max and inverse-transform watermarks. Signature Filtering selects informative n-grams and studies the risks of filtering. The proposed prototype uses the fixed-size mask distribution to measure the evidence carried by different multiplicities. KGW, Three Bricks, Xie et al., §3.3, Pseudorandom Collision, Signature Filtering

**Rewrite**

The closest watermark baselines introduce the green-list test, which explains the effects of repeated n-gram repetitions and proposes skipping such repetitions for accuracy. Kirchenbauer et al. introduce the green-list test, which explains the impact of repeats on the null hypothesis, and suggests skipping repeated n-grams. Fernandez et al. enhance finite-sample tail estimation and investigate multi-bit detection capabilities. Xie et al. present a proposal that different-sized n-grams influence whether distinct followers of a context consistently capture signal and count them in every token of the same context twice. The collision preprint presents new rules for Gumbel-max and inverse-transform watermark generation. Signature Filtering selects informative n-grams to evaluate the risks of filtering. The proposed prototype utilizes the fixed-size mask distribution to assess the evidence carried by various multiplicity levels.
