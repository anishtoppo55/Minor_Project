# Review: literature_review.txt

**WATERMARK DETECTED: 13 of 13 transitions valid (chance 25%), p = 1.49e-08, alpha = 0.01**

Mean paragraph similarity 0.86; fallback rate 0%. Check every paragraph for changed or missing facts before using the rewrite.

## Paragraph 1: similarity 0.90

**Source**

The first candidate is a detector for existing fixed-size green-list watermarks. It conditions on the repeated contexts and tokens in a passage, then tests whether the observed watermark score is unusually high for that passage. It can be piloted using the existing Qwen outputs with the tokenizer and key. The paper question is whether this calibration controls false positives on repetitive text while recovering more detections than n-gram deduplication at the same operating point.

**Rewrite**

A first candidate is a detector designed to detect green-listed fixed-size watermarks in passages, conditional on the presence of repeating contexts and tokens within those passages. It tests whether the observed watermark score for a given passage is unusually high when comparing repeated contexts and tokens in the text. It is possible to pilot the candidate using the existing Qwen outputs with the tokenizer and key. The paragraph discusses the first candidate's ability to accurately identify repeating text passages while minimizing false positives compared to using n-gram techniques for text analysis.

## Paragraph 2: similarity 0.83

**Source**

Scope covers publicly available LLM output watermarking and detection work through November 2026. Time estimates assume one developer starting from V0 and refer to a first reproducible pilot. Larger data collection, multi-model validation, and writing are additional work.

**Rewrite**

In October 2026, our research team aims to develop publicly accessible LLM (large language model) output watermarking and detection capabilities. Time estimates include one developer beginning from V0 and indicate the existence of a first reproducible pilot. Larger data collection, multi-model validation, and writing are additional tasks that developers will need to complete in order to cover the scope of publicly available LLM output watermarking and detection work until November 2026.

## Paragraph 3: similarity 0.87 (CHECK)

Numbers missing from the rewrite: 3.3

**Source**

The closest watermark baselines. Kirchenbauer et al. introduce the green-list test, explain how repeats affect the null, and propose skipping repeated n-grams. Fernandez et al. improve finite-sample tail calculations and study multi-bit detection. Xie et al. explain why distinct followers of a repeated context still carry signal and score each full context-token tuple once. The collision preprint derives rules for Gumbel-max and inverse-transform watermarks. Signature Filtering selects informative n-grams and studies the risks of filtering. The proposed prototype uses the fixed-size mask distribution to measure the evidence carried by different multiplicities. KGW, Three Bricks, Xie et al., §3.3, Pseudorandom Collision, Signature Filtering

**Rewrite**

Fernandez et al. enhance finite-sample tail analysis using multi-bit detection techniques. The closest watermark baselines were introduced by Kirchenbauer et al., whose research found that repeats affect null probabilities, and it was further refined by Fernandez et al., who investigated multi-bit detection methods. Kirchenbauer et al. introduce the green-list test, provide insights into the effect of repeated n-grams on the null hypothesis, and propose the use of skipped repeated n-grams to enhance data analysis. Xie et al. reveal that despite being repeated, distinct followers of a specific context retain the ability to carry significant information and contribute to the detection process once per token. The collision preprint introduces rules for generating Gumbel-max and inverse-transform watermarks using the same methodology as previously discussed. The proposed prototype employs a fixed-size mask distribution to quantify the evidence associated with various vocabulary sizes in the data corpus. Signature Filtering selects informative n-grams when filtering irrelevant or redundant information in text.
