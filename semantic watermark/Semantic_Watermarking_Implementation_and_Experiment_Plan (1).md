# Semantic Watermarking for LLM-Generated Text

## Detailed Implementation and Experimental Plan

**Project stage:** Semantic watermarking implementation\
**Primary methods:** SemStamp and k-SemStamp\
**Comparison baseline:** KGW-style token-level watermark (V0)\
**Main evaluation focus:** Paraphrasing, sentence-level transformations,
and document-conversion workflows

------------------------------------------------------------------------

# 1. Project purpose

This document is the implementation blueprint for adding semantic
watermarking to the LLM watermarking project.

The immediate objective is to reproduce an established semantic
watermarking method, understand its generator and detector, and compare
it with the existing KGW-style V0 implementation.

Proceed in this order:

1.  Reproduce the official SemStamp implementation.
2.  Reproduce its detection pipeline on watermarked and unwatermarked
    text.
3.  Understand and document the major components.
4.  Implement an independent version only after the official baseline
    works.
5.  Add k-SemStamp as a second semantic partitioning approach.
6.  Compare KGW, SemStamp, and k-SemStamp under controlled experiments.
7.  Evaluate robustness against paraphrasing, sentence restructuring,
    and document conversion.

**Do not start by inventing a new semantic watermark.** First reproduce
published methods. This establishes a trustworthy baseline and prevents
implementation errors from being mistaken for research findings.

# 2. Research questions

## Primary research question

> Can sentence-level semantic watermarking preserve reliable detection
> when LLM-generated text is paraphrased, restructured, or passed
> through common document-sharing workflows?

## Supporting questions

1.  How well can SemStamp distinguish watermarked text from
    unwatermarked text?
2.  How does SemStamp compare with token-level KGW watermarking?
3.  Does k-SemStamp improve on LSH-based semantic partitioning?
4.  How does paraphrasing affect semantic watermark detection?
5.  How do sentence splitting, merging, deletion, and reordering affect
    detection?
6.  Do DOCX/PDF conversion, text extraction, and OCR alter detection
    performance?
7.  What are the quality, generation-latency, and rejection-sampling
    costs?

## Scope boundary

The initial implementation is a reproduction and comparison study. It
does not claim a new watermarking algorithm.

A possible later contribution may concern document-workflow robustness,
sentence-boundary recovery, adaptive semantic margins, or a hybrid
token/semantic method. Select such a contribution only after baseline
experiments reveal a concrete limitation.

# 3. Methods to implement

## 3.1 KGW-style token watermark --- existing V0

KGW-style watermarking modifies token-generation logits using a
context-dependent green-list partition.

At generation step (t):

1.  Derive a pseudorandom seed from the secret key and preceding token
    context.
2.  Use the seed to select a green list from the vocabulary.
3.  Add a logit bias (`\delta`{=tex}) to green tokens.
4.  Sample the next token from the modified distribution.

A simplified rule is:

\[ z'*{t,i}=z*{t,i}+`\delta`{=tex}`\mathbb{1}`{=tex}(i`\in `{=tex}G_t)
\]

The detector reconstructs the green list at each token position and
measures green-token excess.

KGW is the token-level comparison baseline. Keep its implementation and
configuration separate from SemStamp.

## 3.2 SemStamp --- primary semantic method

SemStamp is a sentence-level semantic watermarking method based on
sentence embeddings, locality-sensitive hashing (LSH), keyed selection
of valid semantic regions, rejection sampling, and a margin condition.

Paper: *SemStamp: A Semantic Watermark with Paraphrastic Robustness for
Text Generation*, NAACL 2024.

Official repository:

-   https://github.com/abehou/SemStamp

Use the paper and current repository as the implementation authority.
Repository commands, checkpoint names, and package versions can change;
follow the current README and configuration files.

### Conceptual generation pipeline

``` text
Prompt
  |
  v
LLM generates candidate sentence
  |
  v
Sentence segmentation / candidate extraction
  |
  v
Sentence embedding model
  |
  v
Semantic signature (LSH)
  |
  v
Keyed valid-region selection
  |
  v
Margin check
  |
  +---- accepted ----> append sentence
  |
  +---- rejected ----> generate another candidate
  |
  v
Continue until document is complete
```

The watermark decision is based on a sentence's semantic representation
rather than simply the identity of individual tokens.

### Conceptual detector pipeline

``` text
Received text
  |
  v
Sentence segmentation
  |
  v
Sentence embeddings
  |
  v
Semantic signatures
  |
  v
Reconstruct keyed valid regions
  |
  v
Count valid transitions
  |
  v
Statistical detection decision
```

The detector needs the correct key and compatible model/configuration
artifacts. It should not need the original generation-time logits.

### Semantic embedding

A sentence encoder maps a sentence to a vector:

\[ v=E(s)`\in`{=tex}`\mathbb{R}`{=tex}\^{h} \]

The embedding is used to determine a semantic region. Use the encoder
checkpoint and preprocessing specified by the method; do not silently
substitute a different embedding model in a reproduction experiment.

### LSH signature

A conceptual random-hyperplane signature uses hyperplane normal vectors
(n_i):

\[ b_i=`\mathbb{1}`{=tex}(n_i\^`\top `{=tex}v`\geq 0`{=tex}) \]

The binary signature is:

\[ SIG(v)=(b_1,b_2,`\ldots`{=tex},b_d) \]

The exact signature construction, normalization, seed derivation, and
bit ordering must follow the paper and official implementation.

### Keyed valid-region selection

The method uses a secret-key-dependent process to determine which
semantic regions are valid for a sentence transition.

Conceptually:

\[ G_t=f(K,SIG(s\_{t-1}),`\gamma`{=tex}) \]

where (K) is the secret key and (`\gamma`{=tex}) is a method parameter
controlling the valid-region proportion.

A candidate is evaluated against the valid-region condition specified by
SemStamp.

### Margin condition

The margin is intended to avoid embedding points close to LSH decision
boundaries. Points near a boundary can change signature after small
embedding changes.

A conceptual normalized distance to a hyperplane is:

\[ d_i(v)=`\frac{|n_i^\top v|}{\|n_i\|\|v\|}`{=tex} \]

The paper's exact margin condition must be implemented as specified. Do
not substitute a generic distance calculation unless it is
mathematically equivalent to the official definition.

### Rejection sampling

Candidates that fail the watermark condition or margin requirement are
rejected and regenerated. This can increase generation time.

Record every candidate attempt, including rejected candidates. Set a
maximum-attempt limit and follow the paper's documented fallback
behavior. Never silently accept an invalid candidate.

## 3.3 k-SemStamp --- second semantic method

k-SemStamp replaces the LSH semantic partition with a clustering-based
partition, using K-means in semantic embedding space.

Paper: *k-SemStamp: A Clustering-Based Semantic Watermark*.

Use the paper and official SemStamp repository for the exact procedure.

Conceptually:

``` text
Training corpus
  |
  v
Sentence embeddings
  |
  v
Fit K-means
  |
  v
Freeze cluster centroids
  |
  v
Assign candidate sentence to cluster
  |
  v
Keyed valid-cluster selection
  |
  v
Accept / reject candidate
```

The cluster model must be fitted using a designated training corpus and
frozen before test evaluation. Do not fit clusters using test
generations.

Do not assume k-SemStamp is simply "SemStamp with K-means." Reproduce
all method-specific details, including cluster selection, keying,
detector, and any margin or rejection rules.

# 4. Repository and project structure

Keep official reproduction separate from the independent implementation
and from the KGW baseline.

``` text
semantic-watermarking/
|
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
|
├── configs/
│   ├── semstamp_official.yaml
│   ├── semstamp_reproduction.yaml
│   ├── ksemstamp.yaml
│   ├── kgw_baseline.yaml
│   └── evaluation.yaml
|
├── official/
│   └── SemStamp/
|
├── src/
│   ├── common/
│   │   ├── config.py
│   │   ├── seed.py
│   │   ├── data_io.py
│   │   └── logging_utils.py
│   |
│   ├── models/
│   │   ├── generation_model.py
│   │   └── sentence_encoder.py
│   |
│   ├── semstamp/
│   │   ├── generation.py
│   │   ├── detection.py
│   │   ├── semantic_signature.py
│   │   └── statistics.py
│   |
│   ├── ksemstamp/
│   │   ├── clustering.py
│   │   ├── generation.py
│   │   ├── detection.py
│   │   └── statistics.py
│   |
│   ├── kgw/
│   │   ├── generation.py
│   │   └── detection.py
│   |
│   ├── attacks/
│   │   ├── paraphrase.py
│   │   ├── synonym_replacement.py
│   │   ├── sentence_reorder.py
│   │   ├── sentence_delete.py
│   │   ├── sentence_split_merge.py
│   │   └── normalize_text.py
│   |
│   ├── documents/
│   │   ├── txt_docx.py
│   │   ├── docx_pdf.py
│   │   ├── pdf_extract.py
│   │   └── pdf_ocr.py
│   |
│   └── evaluation/
│       ├── detection_metrics.py
│       ├── quality_metrics.py
│       ├── latency_metrics.py
│       ├── run_experiments.py
│       └── plots.py
|
├── data/
│   ├── prompts/
│   ├── raw/
│   ├── normal/
│   ├── watermarked/
│   ├── transformed/
│   └── manifests/
|
├── artifacts/
│   ├── encoders/
│   ├── generation_models/
│   └── cluster_models/
|
├── results/
│   ├── tables/
│   ├── figures/
│   └── logs/
|
└── tests/
    ├── test_reproducibility.py
    ├── test_semantic_encoder.py
    ├── test_semstamp.py
    ├── test_ksemstamp.py
    └── test_evaluation.py
```

Do not commit large model checkpoints, private keys, or sensitive
generated data. Use Git LFS or an external model/dataset store where
appropriate.

# 5. Environment setup

## 5.1 Recommended environment

Use a separate environment so dependency conflicts in the KGW project do
not break semantic watermarking.

Recommended starting point:

-   Python version supported by the upstream repository (Python 3.10 may
    be a practical starting point).
-   PyTorch compatible with the installed CUDA runtime, if using an
    NVIDIA GPU.
-   Transformers version specified by the upstream repository.
-   Sentence Transformers and embedding dependencies specified by the
    upstream repository.
-   NumPy, SciPy, scikit-learn, pandas, matplotlib.
-   PDF/DOCX/OCR libraries added only when the document stage begins.

Do not blindly upgrade every package. Reproduction requires compatible
versions.

## 5.2 Clone the upstream repository

``` bash
git clone --recurse-submodules \
  https://github.com/abehou/SemStamp.git

cd SemStamp
```

Inspect the repository:

``` bash
ls
find . -maxdepth 2 -type f | sort | head -200
```

Read:

-   README.
-   Environment or requirements files.
-   Model/checkpoint download instructions.
-   Generation scripts.
-   Detection scripts.
-   Evaluation scripts.
-   Configuration files.
-   Submodule instructions.

Create the environment using the repository's documented procedure. If
it provides a Conda environment file, prefer that.

## 5.3 Hardware strategy

Start with the smallest supported configuration.

  -----------------------------------------------------------------------
  Hardware                            Suggested use
  ----------------------------------- -----------------------------------
  CPU-only laptop                     Code inspection, small embedding
                                      tests, detector debugging

  Laptop GPU                          Small-scale generation and
                                      embedding

  NVIDIA T4 16 GB                     Practical reproduction and moderate
                                      experiments

  A100                                Larger-scale experiments and faster
                                      sweeps
  -----------------------------------------------------------------------

Semantic watermarking can be slower than KGW because candidate sentences
may be rejected and regenerated, and sentence embeddings must be
computed.

Record GPU memory, generation latency, and rejection attempts. Do not
assume that the generation model and embedding model can both remain on
GPU if memory is limited.

# 6. Phase 1 --- Reproduce the official SemStamp method

**Goal:** Obtain a working official generator and detector before
writing an independent implementation.

## Tasks

1.  Clone the official repository.
2.  Install the documented environment.
3.  Download or configure the generation model checkpoint.
4.  Download or configure the semantic encoder checkpoint.
5.  Run the smallest documented generation example.
6.  Save generated watermarked text.
7.  Run the official detector on that text.
8.  Generate a normal, unwatermarked control set.
9.  Run the detector on the control set.
10. Save all configurations and outputs.

## First smoke test

Use a small number of prompts and short outputs. The purpose is to
verify execution, not produce publication-quality statistics.

Example prompts:

``` text
Explain gradient descent in simple terms.
Describe how solar panels generate electricity.
Explain the purpose of database indexing.
Describe the role of attention in transformer models.
Explain how weather forecasting works.
```

For each prompt, produce:

-   A normal generation.
-   A watermarked generation.

Use the same generation model and comparable decoding settings wherever
the official implementation permits.

## Record these fields

``` text
sample_id
prompt_id
method
watermarked
generation_model
embedding_model
generation_config
watermark_config
secret_key_id
generated_text
sentence_count
generation_time_seconds
candidate_attempts
detector_score
detector_decision
```

Never store the actual secret key in the results CSV. Store a non-secret
key identifier or configuration ID.

## Phase 1 completion criteria

-   [ ] Official environment installs.
-   [ ] Generation model loads.
-   [ ] Sentence encoder loads.
-   [ ] Official watermarked generation completes.
-   [ ] Official detector executes.
-   [ ] Normal control text can be evaluated.
-   [ ] Outputs and configurations are saved.
-   [ ] Generation attempts and latency are recorded.

Do not move to an independent implementation until this phase works.

# 7. Phase 2 --- Understand and independently implement SemStamp

**Goal:** Reproduce the core method in a modular implementation and
validate it against the official implementation.

The functions below are architectural interfaces, not replacements for
the exact equations and procedure in the paper.

## 7.1 Sentence encoder

Create:

``` python
def encode_sentences(sentences, encoder, batch_size=32):
    # Convert sentences into embeddings.
    # Return one embedding vector per sentence.
    ...
```

Requirements:

-   Use the specified SemStamp encoder for reproduction.
-   Apply the same preprocessing as the official method.
-   Record model name and revision.
-   Record embedding dimension.
-   Normalize embeddings only if the method specifies it.
-   Avoid silently changing pooling or normalization.

Tests:

-   Same input produces the same embedding within expected numerical
    tolerance.
-   Output shape is correct.
-   Empty or malformed sentences are handled explicitly.
-   Encoder output is finite (no NaN/Inf).

## 7.2 LSH semantic signature

Create:

``` python
def semantic_signature(embedding, hyperplanes):
    # Produce the LSH signature using the exact
    # convention in the SemStamp paper/implementation.
    ...
```

A conceptual random-hyperplane signature is:

\[ b_i = `\mathbb{1}`{=tex}(n_i\^`\top `{=tex}v `\geq 0`{=tex}) \]

where (v) is the sentence embedding and (n_i) is a hyperplane normal.

The signature is a binary vector:

\[ SIG(v)=(b_1,`\ldots`{=tex},b_d) \]

Implementation checks:

-   Hyperplanes are generated deterministically from the appropriate
    seed/key procedure.
-   The same embedding and hyperplanes yield the same signature.
-   The detector uses the same hyperplanes as the generator.
-   The exact bit ordering is consistent.
-   The implementation follows the paper/code convention.

Do not independently invent a hyperplane seed derivation and call it a
SemStamp reproduction. Document any deviation as a modified variant.

## 7.3 Keyed valid-region selection

Create an interface such as:

``` python
def get_valid_regions(previous_signature, key, config):
    # Reconstruct valid semantic regions according
    # to the method specification.
    ...
```

The generator and detector must use exactly the same:

-   Secret-key handling.
-   Signature serialization.
-   Hash/PRNG procedure.
-   Valid-region ratio.
-   Bit ordering.
-   Context-transition convention.

Test reproducibility:

``` text
same key + same previous signature
                  |
                  v
          same valid regions
```

Also test that a different key changes the valid-region selection with
high probability.

## 7.4 Margin check

Create:

``` python
def check_semantic_margin(embedding, hyperplanes, margin, config):
    # Implement the paper's margin condition exactly.
    ...
```

The margin is intended to avoid embedding points close to LSH decision
boundaries.

Record:

-   Margin value.
-   Fraction of candidates passing the margin check.
-   Number of candidates rejected due to margin.
-   Generation overhead caused by the margin.

Do not substitute a generic distance calculation unless it matches the
paper's definition.

## 7.5 Candidate acceptance

Create:

``` python
def is_candidate_accepted(
    candidate_sentence,
    previous_state,
    watermark_state,
    config
):
    # Encode candidate, compute semantic signature,
    # apply the valid-region and margin rules.
    ...
```

The exact acceptance rule must follow the official algorithm.

## 7.6 Rejection-sampling generation

The generation process should:

1.  Ask the LLM for a candidate sentence.
2.  Extract the candidate sentence according to the official
    sentence-generation procedure.
3.  Encode the candidate.
4.  Compute its semantic signature.
5.  Reconstruct valid regions from the previous state and secret key.
6.  Check the watermark condition and margin.
7.  Accept or reject.
8.  Continue until the document is complete or the method's stopping
    rule is reached.

Record every candidate attempt, including rejected candidates. This is
necessary to understand generation overhead.

### Rejection-sampling safety

A candidate loop must have a maximum-attempt limit.

If the limit is reached:

-   Apply the fallback rule specified by the method, if one exists.
-   Otherwise mark the sample as a failed generation or use a clearly
    documented fallback variant.
-   Never silently accept an invalid candidate.
-   Record fallback frequency separately.

Fallback behavior can materially affect watermark strength and must be
included in the experiment report.

# 8. Phase 3 --- Implement the SemStamp detector

The detector receives the final text, key, and the method's required
model/configuration artifacts.

Conceptual procedure:

1.  Segment the document into sentences.
2.  Encode each sentence.
3.  Generate semantic signatures.
4.  Reconstruct the valid-region selection for each transition.
5.  Determine whether each transition satisfies the watermark condition.
6.  Calculate the method's detection statistic.
7.  Return a score and decision.

Create:

``` python
def detect_semstamp(text, key, config):
    # Run the official SemStamp detection procedure.
    # Return score, decision, evaluated transitions,
    # valid transitions, and diagnostic information.
    ...
```

## 8.1 Detection output

A useful output schema:

``` json
{
  "sample_id": "sample_001",
  "method": "SemStamp",
  "sentence_count": 20,
  "evaluated_transitions": 19,
  "valid_transitions": 14,
  "valid_ratio": 0.7368,
  "detection_score": null,
  "p_value": null,
  "detected": null,
  "sentence_segmentation_status": "success"
}
```

The null values are placeholders. Use the exact score, test, and
threshold defined by the implementation/paper. Do not substitute the KGW
token-level z-score formula for the SemStamp detector unless the paper
explicitly specifies that statistic.

## 8.2 Important detector checks

-   Same key and same text should give reproducible output.
-   Wrong key should not systematically produce positive detections.
-   Normal text should be used to measure false positives.
-   Very short text should be reported as insufficient evidence if the
    method's minimum evidence requirement is not met.
-   Sentence segmentation must be logged.
-   Detector configuration must match the generator configuration.

## 8.3 Threshold calibration

Do not choose a threshold after looking only at watermarked samples.

Use a calibration set of unwatermarked samples to estimate a threshold
at a target false-positive rate. Then evaluate on a separate held-out
test set.

Report:

-   TPR.
-   FPR.
-   Precision.
-   Recall.
-   F1.
-   ROC-AUC, where the detector provides a continuous score.
-   Confidence intervals.

Keep calibration and test prompts separate where feasible.

# 9. Phase 4 --- Implement k-SemStamp

**Goal:** Add the clustering-based semantic method as a second semantic
watermark.

## 9.1 Prepare clustering data

Use a designated corpus to fit K-means centroids.

Steps:

1.  Select a representative sentence corpus.
2.  Remove malformed or empty records.
3.  Apply the same sentence encoder used by the chosen k-SemStamp setup.
4.  Generate embeddings.
5.  Fit K-means using the method's prescribed settings.
6.  Save centroids and preprocessing metadata.
7.  Freeze the cluster model.
8.  Use the frozen model for all generation and evaluation samples.

Do not refit K-means separately on each test set.

## 9.2 Cluster assignment

Conceptually:

\[ c(s)=`\arg`{=tex}`\min`{=tex}\_j \|E(s)-`\mu`{=tex}\_j\|\^2 \]

where (`\mu`{=tex}\_j) is the centroid for cluster (j).

Use the exact distance, normalization, and assignment procedure required
by the paper and implementation.

## 9.3 Keyed cluster selection

Create:

``` python
def get_valid_clusters(previous_cluster, key, config):
    ...
```

The detector must reproduce the same valid-cluster selection.

## 9.4 k-SemStamp generation and detection

Implement separate modules:

``` python
def generate_ksemstamp(prompt, config):
    ...

def detect_ksemstamp(text, key, config):
    ...
```

Keep k-SemStamp-specific cluster artifacts separate from SemStamp LSH
artifacts.

## 9.5 k-SemStamp completion criteria

-   [ ] Clustering data is separate from test data.
-   [ ] Centroids are saved and frozen.
-   [ ] Cluster assignments are reproducible.
-   [ ] Generator and detector agree on cluster assignments.
-   [ ] Wrong-key and normal-text controls are evaluated.
-   [ ] Rejection attempts and generation time are recorded.

# 10. Experimental design

Use a staged evaluation rather than running every attack immediately.

## 10.1 Methods in comparison

At minimum:

1.  No watermark (normal generation).
2.  KGW V0.
3.  SemStamp.
4.  k-SemStamp.

Use each method's own detector. Do not compare raw KGW z-scores directly
with SemStamp scores; compare calibrated detection outcomes and ROC
curves.

## 10.2 Control groups

  Group   Description
  ------- --------------------------------------------------
  C0      Normal LLM-generated text
  C1      Watermarked text, correct key
  C2      Watermarked text, wrong key
  C3      Human-written text, if available and appropriate

Human-written text is a useful additional negative control, but it
should not replace normal LLM-generated text as the main control.

## 10.3 Initial sample size

For a smoke test:

-   10 prompts.
-   1--2 generations per prompt and method.

For an initial controlled study:

-   50 prompts.
-   5 generations per prompt and method.

This gives 250 samples per method, subject to successful generation and
resource limits.

For final results, determine sample size based on variability, target
confidence intervals, and available compute. These initial numbers are
not a guarantee of statistical power.

## 10.4 Prompt dataset

Use diverse topics:

-   Science.
-   Technology.
-   Education.
-   History.
-   Environment.
-   Economics.
-   Everyday explanations.

Avoid prompts that systematically force extremely short or formulaic
responses.

Store prompts in JSONL:

``` json
{"prompt_id":"p001","topic":"science","prompt":"Explain how photosynthesis works."}
{"prompt_id":"p002","topic":"technology","prompt":"Explain how database indexing works."}
{"prompt_id":"p003","topic":"education","prompt":"Describe the purpose of formative assessment."}
```

Use the same prompt set across methods.

## 10.5 Generation controls

Keep the following as comparable as the method permits:

-   Base generation model.
-   Prompt.
-   Maximum document length.
-   Sampling temperature.
-   Top-p.
-   Stop conditions.
-   Sentence count target.

Some official methods may require a specific fine-tuned generation model
or decoding procedure. Do not force an identical configuration if doing
so would invalidate reproduction. Document differences and run an
additional controlled comparison where feasible.

# 11. Experiment 1 --- Baseline detection

**Research question:** Can each method distinguish watermarked from
unwatermarked text?

Procedure:

1.  Generate normal text.
2.  Generate KGW text.
3.  Generate SemStamp text.
4.  Generate k-SemStamp text.
5.  Run the appropriate detector for each method.
6.  Calibrate thresholds using a held-out negative set.
7.  Evaluate on a held-out test set.

Report:

-   TPR.
-   FPR.
-   Precision.
-   Recall.
-   F1.
-   ROC-AUC.
-   Detection score distributions.
-   Minimum text length for reliable detection.

Do not select a threshold using the test set.

# 12. Experiment 2 --- Paraphrasing robustness

**Priority: very high**

Research question:

> Does semantic watermarking retain detection performance when the text
> is rewritten while preserving its meaning?

Create attack levels:

  Level   Transformation
  ------- ----------------------------
  P0      Original text
  P1      Light paraphrase
  P2      Moderate paraphrase
  P3      Strong paraphrase
  P4      Human rewrite, if feasible

Use a paraphrasing model or human annotators. The paraphraser must not
receive the secret key, detector scores, or watermark feedback.

For each sample:

1.  Preserve the original text.
2.  Generate a transformed version.
3.  Record the paraphraser/model and settings.
4.  Calculate semantic similarity.
5.  Run all relevant detectors.
6.  Save the transformed text and results.

Example:

Original:

> The proposed algorithm improves the efficiency of electricity demand
> forecasting.

Paraphrase:

> The suggested method makes predicting electricity consumption more
> efficient.

Measure:

-   Detection score before and after.
-   TPR after transformation.
-   FPR on transformed normal controls.
-   Semantic similarity.
-   Text length change.

Do not claim a paraphrase is meaning-preserving solely because an
embedding similarity score is high. Check a subset through human
evaluation or a suitable semantic-equivalence protocol.

# 13. Experiment 3 --- Semantic similarity versus detection

This experiment examines whether watermark detection degrades as meaning
changes.

For each original watermarked text, create transformations at different
strengths.

Calculate:

\[ S=`\cos`{=tex}(E(x),E(x')) \]

where (x) is the original text, (x') is the transformed text, and (E) is
a fixed semantic embedding model.

Plot:

-   X-axis: semantic similarity.
-   Y-axis: detector score or detection probability.

Important:

-   Use an evaluation embedding model that is not necessarily the
    watermark encoder.
-   Report which model computes similarity.
-   Inspect examples where high similarity coincides with detection
    failure.
-   Inspect examples where low similarity still produces detection.

This can reveal limitations in the semantic representation.

# 14. Experiment 4 --- Sentence-level structural transformations

Semantic watermarking depends on sentence representations and
transitions. Test:

1.  Sentence reordering.
2.  Sentence deletion.
3.  Sentence duplication.
4.  Sentence splitting.
5.  Sentence merging.
6.  Paragraph boundary changes.
7.  Punctuation changes.
8.  Sentence segmentation errors.

Example:

``` text
Original:
S1 -> S2 -> S3 -> S4 -> S5

Reordered:
S1 -> S3 -> S2 -> S4 -> S5
```

Measure:

-   Detector score.
-   Detection decision.
-   Number of valid transitions.
-   Number of evaluated transitions.
-   Sentence count before and after.
-   Segmentation errors.

The detector may depend on the preceding sentence. Reordering or
deleting a sentence can therefore affect more than the modified sentence
itself.

Do not assume automatic resynchronization. Test it explicitly if the
method provides such a mechanism; otherwise report loss of alignment.

# 15. Experiment 5 --- Document conversion robustness

This is the main connection to the wider project.

## Transformation matrix

  ID   Transformation
  ---- ------------------------------
  D0   Original text
  D1   TXT → DOCX
  D2   DOCX → PDF
  D3   PDF → TXT
  D4   PDF → OCR
  D5   DOCX → PDF → TXT
  D6   Screenshot → OCR
  D7   Copy/paste through an editor

Pipeline:

``` text
Semantic watermark generator
          |
          v
    Watermarked text
          |
          v
    Document creation
          |
          +------ TXT
          |
          +------ DOCX
          |
          +------ PDF
          |
          +------ Screenshot
          |
          v
    Extraction / OCR
          |
          v
    Recovered text
          |
          v
    Sentence segmentation
          |
          v
    Semantic watermark detector
```

## Critical evaluation distinction

Run two detection conditions:

**Condition A --- Oracle sentence boundaries**

Use sentence boundaries verified against the original content, where
this is possible without changing the recovered text.

**Condition B --- Automatic sentence boundaries**

Use sentence segmentation produced from the extracted/OCR text.

This helps separate:

-   Loss caused by changes to sentence meaning or embedding.
-   Loss caused by sentence segmentation errors.

For OCR, record character error rate or word error rate against the
original text when a ground-truth transcript is available. Do not report
OCR accuracy without a reference transcript.

# 16. Experiment 6 --- Parameter sensitivity

For SemStamp, investigate parameters supported by the method:

-   Number of LSH hyperplanes / signature dimensions.
-   Valid-region fraction.
-   Margin.
-   Sentence encoder.
-   Maximum rejection attempts.
-   Generation model and decoding configuration.
-   Document length / number of sentences.

For k-SemStamp, additionally investigate:

-   Number of clusters.
-   Clustering initialization.
-   Training corpus size.
-   Cluster balance.
-   Distance metric, if configurable.

Use a small pilot sweep first. Avoid an exhaustive Cartesian product
because it can become computationally expensive.

For each configuration, report:

-   TPR and FPR.
-   ROC-AUC.
-   Average generation latency.
-   Candidate attempts per accepted sentence.
-   Fallback frequency.
-   Text-quality measures.

# 17. Evaluation metrics

## 17.1 Detection metrics

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  True Positive Rate (TPR)            Fraction of watermarked samples
                                      detected

  False Positive Rate (FPR)           Fraction of normal samples
                                      incorrectly flagged

  Precision                           Fraction of positive detections
                                      that are actually watermarked

  Recall                              Fraction of watermarked samples
                                      detected

  F1                                  Harmonic mean of precision and
                                      recall

  ROC-AUC                             Ranking/separation quality across
                                      thresholds
  -----------------------------------------------------------------------

Report the threshold and calibration procedure.

## 17.2 Robustness retention

A descriptive measure:

\[ R_D = `\frac{TPR_{\text{after transformation}}}`{=tex}
{TPR\_{`\text{before transformation}`{=tex}}} \]

Always report it with the corresponding FPR. A method that detects
everything, including normal text, is not robust in a useful sense.

## 17.3 Text quality

Potential measures:

-   Semantic similarity between original and transformed text.
-   BERTScore.
-   Perplexity, with a fixed evaluation model.
-   Human ratings for fluency, coherence, and meaning preservation.

Do not rely on a single automatic metric to establish text quality.

## 17.4 Computational cost

Record:

-   Total generation time.
-   Time per accepted sentence.
-   Number of candidate attempts.
-   Embedding time.
-   Detection time.
-   Peak GPU memory.
-   CPU/GPU utilization where practical.

## 17.5 Statistical uncertainty

Use confidence intervals for TPR, FPR, and other key measures.

Because multiple generations from the same prompt are related, use
prompt-level grouping or clustered bootstrap where possible rather than
treating every generation as independent.

# 18. Result storage

Use JSONL for raw generations and CSV/Parquet for tabular results.

## Generation record

``` json
{
  "sample_id": "sem_0001",
  "prompt_id": "p001",
  "method": "SemStamp",
  "watermarked": true,
  "model": "record-exact-model-name",
  "encoder": "record-exact-encoder-name",
  "config_id": "semstamp_config_01",
  "sentence_count": 12,
  "generation_time_seconds": 0.0,
  "candidate_attempts": 0,
  "fallback_count": 0,
  "text_path": "data/watermarked/sem_0001.txt"
}
```

Replace placeholder values with measured values.

## Detection record

``` json
{
  "sample_id": "sem_0001",
  "method": "SemStamp",
  "detector_version": "record-version",
  "key_id": "key_experiment_01",
  "sentence_count": 12,
  "evaluated_transitions": 11,
  "detection_score": null,
  "p_value": null,
  "threshold": null,
  "detected": null
}
```

The precise fields should match the official detector output. Keep raw
detector outputs as well as normalized evaluation records.

## Transformation record

``` json
{
  "sample_id": "sem_0001",
  "transformation_id": "D3",
  "transformation": "PDF_to_TXT",
  "tool": "record-tool-and-version",
  "input_path": "data/watermarked/sem_0001.pdf",
  "output_path": "data/transformed/sem_0001_pdf_txt.txt",
  "character_error_rate": null,
  "sentence_count_before": 12,
  "sentence_count_after": null
}
```

# 19. Figures and tables for the final report

Create at least these figures:

1.  **Detection-score distributions:** normal vs KGW vs SemStamp vs
    k-SemStamp.
2.  **Paraphrase robustness:** TPR and FPR at each paraphrase level.
3.  **Semantic similarity vs detection:** relationship between meaning
    preservation and detector score.
4.  **Document transformation heatmap:** methods against
    conversion/attack types.
5.  **Generation overhead:** latency and candidate attempts per accepted
    sentence.
6.  **Parameter sensitivity:** effect of LSH dimensions, margin,
    valid-region fraction, and cluster count.
7.  **Sentence-count sensitivity:** detection performance versus number
    of sentences.

Use the same test set and clearly state whether each plotted value is
per-sample, per-prompt, or aggregated.

# 20. Reproducibility and experiment controls

Record the following for every run:

``` text
Run ID:
Date:
Git commit:
Method:
Paper/repository version:

Generation model:
Generation model revision:
Sentence encoder:
Sentence encoder revision:
Tokenizer:
Python version:
PyTorch version:
Transformers version:

Secret key ID:
Watermark configuration:
Detector configuration:
Sentence segmentation method:

Prompt dataset version:
Random seed:
Temperature:
Top-p:
Maximum tokens / sentences:

Hardware:
CUDA version:
Generation time:
Detection time:
```

Additional controls:

-   Keep prompt sets fixed across methods.
-   Separate calibration and test prompts.
-   Do not use test data to fit K-means.
-   Do not tune thresholds on the test set.
-   Keep the secret key out of source control and result files.
-   Record rejected candidates and fallback behavior.
-   Keep original and transformed text immutable.
-   Version every configuration.

# 21. Common implementation pitfalls

## Pitfall 1 --- Treating SemStamp as a token-level green-list method

SemStamp's semantic decision is sentence-level. Do not reuse KGW's
token-level detector or z-score formula as though it were SemStamp's
detector.

## Pitfall 2 --- Incorrect sentence segmentation

The generator and detector must use compatible sentence segmentation
conventions. Document conversion and OCR may change punctuation and
sentence boundaries. Log segmentation output.

## Pitfall 3 --- Generator/detector mismatch

The following must agree:

-   Encoder checkpoint.
-   Embedding preprocessing.
-   LSH hyperplanes or cluster centroids.
-   Key derivation.
-   Signature serialization.
-   Valid-region selection.
-   Margin convention.
-   Sentence ordering.

## Pitfall 4 --- Ignoring rejection-sampling cost

Record every candidate attempt. Report latency per accepted sentence,
not just total generation time.

## Pitfall 5 --- Silent fallback

A fallback after repeated rejection can change the effective watermark.
Record it and follow the method's documented behavior.

## Pitfall 6 --- Comparing incomparable scores

KGW and SemStamp use different detection mechanisms. Compare calibrated
TPR/FPR and ROC curves, not raw score magnitudes.

## Pitfall 7 --- Claiming robustness from embedding similarity alone

High cosine similarity does not guarantee preservation of every factual
detail. Include human checks or a more rigorous semantic-equivalence
protocol on a subset.

## Pitfall 8 --- Data leakage in k-SemStamp

Fit and freeze clusters using training data. Do not use test outputs to
fit or tune cluster centroids.

# 22. Six-week implementation schedule

This is a planning estimate, not a guaranteed completion time.

  -----------------------------------------------------------------------
  Week                    Work                    Deliverable
  ----------------------- ----------------------- -----------------------
  1                       Read SemStamp paper,    Official SemStamp
                          clone repo, set up      generation
                          environment, run smoke  
                          test                    

  2                       Run official detector,  Reproduced baseline
                          generate controls,      
                          understand              
                          implementation          

  3                       Build independent       Independent
                          SemStamp modules and    implementation
                          tests                   

  4                       Implement/reproduce     Three-method pipeline
                          k-SemStamp; compare     
                          baseline methods        

  5                       Run paraphrasing and    Text-robustness results
                          sentence-structure      
                          experiments             

  6                       Run document conversion Initial research report
                          pilot, analyze and      
                          visualize               
  -----------------------------------------------------------------------

If official checkpoints or dependencies are difficult to obtain, extend
the setup phase rather than silently replacing the method with an
approximation.

# 23. Definition of done

## Official SemStamp reproduction

-   [ ] Repository and version recorded.
-   [ ] Environment installs.
-   [ ] Generation model loads.
-   [ ] Sentence encoder loads.
-   [ ] Watermarked generation succeeds.
-   [ ] Official detector succeeds.
-   [ ] Normal controls are evaluated.
-   [ ] Configuration and output artifacts are saved.

## Independent SemStamp

-   [ ] Encoder wrapper implemented.
-   [ ] Semantic signature module implemented.
-   [ ] Keyed valid-region logic implemented.
-   [ ] Margin condition implemented.
-   [ ] Rejection sampling implemented.
-   [ ] Detector implemented.
-   [ ] Unit tests pass.
-   [ ] Outputs agree with official implementation on controlled cases,
    within expected numerical and procedural differences.

## k-SemStamp

-   [ ] Training corpus prepared.
-   [ ] Cluster model fitted on training data.
-   [ ] Centroids saved and frozen.
-   [ ] Cluster assignment tested.
-   [ ] Keyed cluster selection tested.
-   [ ] Generator and detector implemented.
-   [ ] Normal and wrong-key controls evaluated.

## Experiments

-   [ ] Baseline detection experiment.
-   [ ] Paraphrasing experiment.
-   [ ] Semantic similarity experiment.
-   [ ] Sentence reordering/deletion experiment.
-   [ ] Document conversion experiment.
-   [ ] Parameter sensitivity experiment.
-   [ ] TPR/FPR and confidence intervals reported.
-   [ ] Generation overhead reported.
-   [ ] Quality measures reported.
-   [ ] Figures and tables generated.

# 24. Research contribution opportunities after reproduction

Do not choose a novel contribution before baseline results are
available. Use the experiments to identify where existing methods fail.

## A. Semantic watermark survival under document conversion

Study PDF extraction, OCR, and multi-stage format conversion. Separate
semantic changes from sentence-segmentation errors.

## B. Sentence-boundary recovery

Investigate whether robust sentence segmentation or boundary recovery
can improve detection after OCR and document extraction. Evaluate it
without using secret-key feedback.

## C. Adaptive semantic margin

Investigate whether the margin can be adjusted based on local embedding
stability. Measure the trade-off between candidate rejection rate,
generation quality, and post-paraphrase detection.

## D. Hybrid token/semantic watermarking

Explore whether a token-level signal and semantic-level signal
complement each other. Measure interference, false positives, quality,
and robustness. Combining methods does not automatically improve
security.

## E. Multi-stage transformation benchmark

Create a reproducible benchmark where watermarked text passes through
realistic workflows, such as:

``` text
LLM generation
   -> DOCX
   -> PDF
   -> text extraction
   -> OCR correction
   -> paraphrasing
   -> detection
```

This may provide a more distinctive experimental contribution than
simply rerunning standard paraphrasing attacks.

# 25. Immediate next actions

Start with the official SemStamp repository.

1.  Read the paper's method and experimental sections.
2.  Clone the official repository.
3.  Inspect its README, environment files, scripts, and checkpoints.
4.  Create a clean environment.
5.  Run the smallest documented watermarked-generation example.
6.  Run the official detector on that output.
7.  Generate normal control text and run the same detector.
8.  Save the outputs, exact configurations, model revisions, and logs.

**Do not begin k-SemStamp, document conversion, or a new semantic
algorithm until the official SemStamp generator and detector work.**

The first milestone is a reproducible official SemStamp run, not a large
experiment.

# 26. Expected project outcome

At the end of this implementation stage, the project should contain:

1.  A reproduced SemStamp generator and detector.
2.  An independent SemStamp implementation validated against the
    official version.
3.  A reproduced k-SemStamp pipeline.
4.  A comparable KGW V0 baseline.
5.  A controlled dataset of normal and watermarked text.
6.  Paraphrasing and sentence-structure robustness results.
7.  Initial document-conversion and OCR results.
8.  Reproducible metrics, configurations, plots, and analysis.

The broader research direction is:

> **A comparative study of token-level and semantic-level LLM text
> watermarking under paraphrasing, sentence restructuring, and realistic
> document-sharing transformations.**

The strongest contribution should emerge from experimental evidence.
Distinguish clearly between reproduced methods, modified
implementations, and genuinely new proposals.
