# SemStamp reproduction and OCR boundary pilot

The reproduction uses the authors’ released C4 samples for clean watermarked text, its Pegasus paraphrases, and human-written controls. It uses the official C4 sentence encoder and the upstream `SBERTLSHModel` class, with three LSH bits and a valid-region fraction of 0.25. The implementation reproduces the published transition score. On the CPU-only host, it reconstructs the eight fixed C4 masks from the Philox and radix-sort logic used by PyTorch 2.3.0 CUDA `randperm`. The script can also check all eight masks against the upstream GPU function when CUDA is available. This run uses CPU inference with newer PyTorch, Transformers, and NLTK versions. [SemStamp paper](https://aclanthology.org/2024.naacl-long.226/), [upstream implementation](https://github.com/abehou/SemStamp/tree/97db73d11fd80f376a02b0a604d500627622f7e6), [released data](https://github.com/abehou/semstamp-data/tree/bd6e948de2a6fc30f7670dfad347c2b79e252687), [PyTorch CUDA implementation](https://github.com/pytorch/pytorch/blob/v2.3.0/aten/src/ATen/native/cuda/Randperm.cu)

The OCR pilot uses the first eight paired rows in which both the watermarked passage and the human control contain four to twenty source segments. Each of the 16 passages was rasterized at 150 and 96 DPI, recognized with Windows OCR, and reconstructed in column order. Punkt and the reviewed boundaries split the same OCR transcript. The reviewed splits restore the released segmentation, including fragments the authors scored separately. Source-to-OCR alignment supplied candidate offsets. Review of the disagreements corrected 18 offsets to include the opening quote in the following segment. The review file binds all offsets to the recognized transcript using SHA-256. No characters are restored, and the detector receives the same recognized words and punctuation under both segmentations. The detection threshold is fitted on the remaining clean human passages and reused for all OCR conditions.

## Results

The detector scored 1,000 clean watermarked passages, their 1,000 Pegasus paraphrases, and 1,000 human controls. At up to 1% empirical false positives, detection was 94.7% for clean text and 83.9% for Pegasus. Table 1 reports 93.9% and 83.7% for the RealNews configurations. [Full baseline scores](experiments/semstamp_c4_baseline.json), [SemStamp Table 1](https://aclanthology.org/2024.naacl-long.226.pdf#page=6)

| Condition | AUROC on CPU | Published AUROC |
| --- | ---: | ---: |
| Clean watermarked text | 99.26% | 99.2% |
| Pegasus paraphrases | 97.99% | 97.8% |

The OCR pilot used a strict `z > 1.722` threshold, with 48 of 992 remaining clean human controls above it. Across all 32 OCR variants, the reviewed boundaries changed zero detection decisions. Both methods detected 7 of 8 watermarked passages at each resolution and flagged 0 of 8 human passages at each resolution. The mean z-score recovered part of the loss at both resolutions. [Paired OCR scores](experiments/semstamp_ocr.json), [Reviewed boundaries](experiments/semstamp_boundary_review.json)

| Watermarked text | Mean z with automatic boundaries | Mean z with reviewed boundaries |
| --- | ---: | ---: |
| 150 DPI | 4.11 | 4.26 |
| 96 DPI | 3.93 | 4.14 |

The pre-OCR mean z-score was 4.26. Punkt found 92 of 97 reviewed watermarked boundaries at each resolution. Mean character error was 0.19% at 150 DPI and 0.34% at 96 DPI for watermarked passages. These are controlled rasterizations of eight marked and eight human English documents, with each source repeated across resolutions. The observed detection counts describe this cohort.

## Reproduction commands

The scoring stage uses the project’s Python environment plus `datasets`, `nltk`, `scikit-learn`, `rapidfuzz`, `sentence-transformers==3.0.1`, `NearPy==1.0.0`, and `bitarray==2.9.2`. Install the `punkt_tab` resource for NLTK 3.9. The preparation stage uses the document dependencies and Windows OCR prerequisites in [the document pilot](DOCUMENT_ROUNDTRIP.md). Use the encoder revision `a77dce8530e100ac1101981e4be390546c1cb282`. [Published encoder](https://huggingface.co/AbeHou/SemStamp-c4-sbert/tree/a77dce8530e100ac1101981e4be390546c1cb282)

```powershell
git clone https://github.com/abehou/SemStamp.git .roundtrip-work/SemStamp
git -C .roundtrip-work/SemStamp checkout 97db73d11fd80f376a02b0a604d500627622f7e6
git -C .roundtrip-work/SemStamp submodule update --init -- semstamp-data
hf download AbeHou/SemStamp-c4-sbert --revision a77dce8530e100ac1101981e4be390546c1cb282 --local-dir .roundtrip-work/semstamp-encoder
python -m nltk.downloader punkt_tab

python evaluate_semstamp.py baseline --upstream .roundtrip-work/SemStamp --encoder .roundtrip-work/semstamp-encoder --batch-size 48 --threads 8 --output experiments/semstamp_c4_baseline.json
python evaluate_semstamp.py sources --upstream .roundtrip-work/SemStamp --output .roundtrip-work/semstamp-sources.json --limit 8
python prepare_semstamp_ocr.py --sources .roundtrip-work/semstamp-sources.json --font "$env:WINDIR/Fonts/arial.ttf" --output .roundtrip-work/semstamp-ocr.json
python evaluate_semstamp.py ocr --upstream .roundtrip-work/SemStamp --encoder .roundtrip-work/semstamp-encoder --fixtures .roundtrip-work/semstamp-ocr.json --review experiments/semstamp_boundary_review.json --baseline experiments/semstamp_c4_baseline.json --output experiments/semstamp_ocr.json
```

Rerunning OCR with a different engine build can shift recognized characters. A hash mismatch requires reviewing the new transcript offsets before scoring. The recorded results contain scores and offsets, with the source text and recognized text kept in the ignored working directory.
