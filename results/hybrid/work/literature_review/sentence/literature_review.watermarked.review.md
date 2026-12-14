# Review: literature_review.txt

**WATERMARK DETECTED: 11 of 13 transitions valid (chance 25%), p = 1.11e-05, alpha = 0.01**

Mean paragraph similarity 0.93; fallback rate 15%. Check every paragraph for changed or missing facts before using the rewrite.

## Paragraph 1: similarity 0.96

**Source**

The first candidate is a detector for existing fixed-size green-list watermarks. It conditions on the repeated contexts and tokens in a passage, then tests whether the observed watermark score is unusually high for that passage. It can be piloted using the existing Qwen outputs with the tokenizer and key. The paper question is whether this calibration controls false positives on repetitive text while recovering more detections than n-gram deduplication at the same operating point.

**Rewrite**

The first candidate is a detector designed to identify existing fixed-size green-list watermarks. The first candidate uses a detector to evaluate a fixed-size green-list watermark by checking repeated contexts and tokens in a passage. It can be tested using the existing Qwen output with the tokenizer and key. The paper aims to determine if this calibration method controls false positives on repetitive text compared to n-gram deduplication, thereby improving detection accuracy at the same operating point.

## Paragraph 2: similarity 0.90

**Source**

Scope covers publicly available LLM output watermarking and detection work through November 2026. Time estimates assume one developer starting from V0 and refer to a first reproducible pilot. Larger data collection, multi-model validation, and writing are additional work.

**Rewrite**

Time estimates suggest that one developer will start from V0, aiming for a first reproducible pilot. Scope includes LLM output watermarking and detection activities until November 2026, with potential for larger data collections, multi-model validation, and writing required. Additional work involves larger data collection, multi-model validation, and writing.

## Paragraph 3: similarity 0.91 (CHECK)

Numbers missing from the rewrite: 3.3

**Source**

The closest watermark baselines. Kirchenbauer et al. introduce the green-list test, explain how repeats affect the null, and propose skipping repeated n-grams. Fernandez et al. improve finite-sample tail calculations and study multi-bit detection. Xie et al. explain why distinct followers of a repeated context still carry signal and score each full context-token tuple once. The collision preprint derives rules for Gumbel-max and inverse-transform watermarks. Signature Filtering selects informative n-grams and studies the risks of filtering. The proposed prototype uses the fixed-size mask distribution to measure the evidence carried by different multiplicities. KGW, Three Bricks, Xie et al., §3.3, Pseudorandom Collision, Signature Filtering

**Rewrite**

Fernandez et al. enhance finite-sample tail calculations and explore multi-bit detection techniques. The closest watermark baselines refer to specific patterns or characteristics that can be used to identify similar data within a dataset or sequence. Xie et al. demonstrate that distinct followers of a repeated context still carry signal and score each full context-token tuple once, even when the repetition creates multiple copies. The collision preprint provides rules for Gumbel-max and inverse-transform watermark generation. Signature Filtering selects informative n-grams and investigates the consequences of filter operations. The proposed prototype utilizes the fixed-size mask distribution to assess the evidence carried by varying multiplicities of informative n-grams. Kirchenbauer et al. introduce the green-list test, explain how repeated n-grams impact the null hypothesis, and propose skipping these n-grams.
