# SemStamp reproduction plan review

The plan gives the project a concrete next experiment. Its strongest element is the oracle-versus-automatic sentence-boundary comparison on identical recovered text. The token-level pilot already shows that reading order and line-break reconstruction can recover watermark evidence. The semantic follow-up can measure how much further loss comes from sentence segmentation versus changes to the sentences themselves. Oracle boundaries should annotate an aligned recovered transcript without replacing OCR characters or restoring missing words.

# Verify the official baseline first

Start with the authors’ released C4 artifacts. The upstream README documents detector runs using its released generations and paraphrases, AbeHou/SemStamp-c4-sbert, and a GPU. Verify a small known result before running fresh generation. The official setup uses AbeHou/opt-1.3b-semstamp for its C4 generation example. Match KGW on the same generator and calibration corpus for the controlled comparison. The current Qwen V0 runs are a separate reference. Official SemStamp repository at the inspected commit

Use an isolated upstream environment. The pinned source uses Torch 2.3.0 and Transformers 4.35.2, directly requests CUDA, and lists two conflicting openai versions in requirements.txt. Resolve and record the smallest dependency changes first. The main detection.py path also accesses para_sents after a conditional assignment, so a fresh text-only dataset may fail in that CLI. The released data or the official detect_lsh function gives a cleaner first smoke test. Requirements, Detection entry point

Log eligibility, trial counts, and cap behavior explicitly. The LSH sampler checks the margin before the cap but unconditionally skips candidates outside the valid region. Its printed cap message can therefore describe a different outcome from what the code actually emits. Freeze the source revision and measure this path before introducing a hard cap or different fallback. The upstream key multiplier is a fixed code constant. Treat any configurable-key experiment as a documented adaptation. LSH sampler, Key configuration

Reuse both official modes. The same source supports SemStamp and k-SemStamp, and specifies released centroids for the eight-cluster C4 configuration. An adapter around the official detector is enough to run the document experiment once outputs and labels are available. Reimplement core code only if a measured research question requires changing it. SemStamp, k-SemStamp

# Make the experiment distinguishable

Use the same source-document split for raw extraction, one fixed external parser, and automatic boundary recovery. Include the oracle as a diagnostic upper reference and report boundary precision/recall, OCR character and word errors, retained semantic transitions, and detection at fixed false-positive rates. Segment positive and negative text with the same parser and sentence rules. Use source documents or prompts as the resampling unit because each original has several derived versions.
