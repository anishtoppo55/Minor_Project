# Semantic watermarking (CPU study)

Implementation of SemStamp (LSH) and k-SemStamp (k-means) next to the token-level KGW watermark
(V0/V2 in the parent project), plus attacks, document conversions and evaluation. Everything runs on CPU.
The plan this follows is `Semantic_Watermarking_Implementation_and_Experiment_Plan (1).md`.

## Layout

```
src/semwm/
  common/        config, sentence splitting, statistics, JSONL helpers
  encoders/      SentenceEncoder (SentenceTransformer wrapper, cached), HashingEncoder (tests only)
  core.py        shared detect + rejection-sampling generation loop for both semantic methods
  semstamp/      LSHPartition (signature, valid set, margin)
  ksemstamp/     KMeansPartition + cluster fitting / loading
  kgw/           adapter to the parent project's KGW generator and detectors
  generation.py  LM sentence-candidate generator (Qwen2.5-0.5B-Instruct on CPU)
  attacks/       reorder, delete, duplicate, split, merge, punctuation, synonym, rule and LLM paraphrase,
                 simulated OCR noise
  documents/     TXT/DOCX/PDF conversion (python-docx, LibreOffice, reportlab, pdftotext, pypdf) and real OCR
  evaluation/    metrics, plots, experiment driver
tests/           unit tests
scripts/         setup_assets.py (models, NLTK data, official clone)
kaggle/          semwm_kaggle.ipynb (GPU run)
official/        clone of abehou/SemStamp (reference only, git-ignored)
data/, results/  generated corpora, tables, figures
```

## Setup

```bash
cd "semantic watermark"
../.venv/bin/pip install -r requirements.txt
../.venv/bin/python scripts/setup_assets.py     # models, NLTK data, official SemStamp clone
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
../.venv/bin/python -m pytest tests
```

`setup_assets.py` puts `Qwen2.5-0.5B-Instruct`, `SemStamp-c4-sbert` (the official encoder),
`all-MiniLM-L6-v2` (a separate encoder for similarity) and `nltk_data` in `../models/`, and clones the
official repository at commit `97db73d` into `official/`. None of these are stored in git.

## Run

The driver has four stages. Each reads and writes files under `data/` and `results/`, so stages can run
on different machines.

| Stage | Does | Where |
|---|---|---|
| `generate` | normal, SemStamp, k-SemStamp and KGW corpora, with perplexity and every candidate attempt | GPU (Kaggle) |
| `transform --parts attacks paraphrase` | structural and lexical attacks, LLM paraphrase P1 to P3 | GPU for paraphrase |
| `transform --parts documents` | DOCX, PDF, pdftotext, OCR conversions | local (LibreOffice) |
| `detect`, `report` | scores, tables in `results/tables`, figures in `results/figures` | anywhere |

### On a Kaggle GPU

Upload `kaggle/semwm_kaggle.ipynb` to Kaggle (*File -> Import Notebook*), turn on a GPU and Internet,
and use *Save Version -> Save & Run All*. It clones the `parth-v2` branch, installs the libraries,
downloads the models, runs `generate`, the attacks and paraphrase, and a first `detect` and `report`,
then writes `semwm_outputs.zip`. Unzip that inside `semantic watermark/` and continue locally:

```bash
../.venv/bin/python -u -m semwm.evaluation.run_experiments transform --parts documents --document-docs 8
../.venv/bin/python -u -m semwm.evaluation.run_experiments detect
../.venv/bin/python -u -m semwm.evaluation.run_experiments report
```

### On CPU only

It works, but SemStamp generation with the official margin takes about 17 minutes per document on the
development laptop (see Limits). For a quick pipeline check use small settings and margin 0:

```bash
../.venv/bin/python -u -m semwm.evaluation.run_experiments generate --num-prompts 2 --sentences 6 \
    --candidates-per-call 4 --semstamp-margin 0 --ksemstamp-margin 0
```

## How it follows the official code

Checked against `abehou/SemStamp` commit `97db73d`.

| Piece | Official | Here |
|---|---|---|
| LSH hyperplanes | nearpy `RandomBinaryProjections(rand_seed=1234)` | `RandomState(1234).randn(bits, dim)` (same draw) |
| Signature | bit = `normal . v > 0`, string read as binary int | identical, tested against the string form |
| Margin (SemStamp) | `min_i abs(cos(v, n_i)) >= margin` | identical |
| k-means distance and margin | cosine distance; `2nd - 1st > margin` | identical; official C4 centroids load |
| Detection statistic | `z = (k - lmbd n)/sqrt(n lmbd (1-lmbd))`, first sentence excluded | same z, plus an exact binomial p-value used for decisions |
| Valid set | first `int(n_states * lmbd)` of a seeded permutation | same, **different PRNG** (see below) |

### Deviations (this is a modified variant, not a bit-exact reproduction)

1. **PRNG for the valid set.** Upstream uses `torch.randperm` on a CUDA generator. That stream cannot be
   reproduced on CPU, so the valid sets here come from numpy `default_rng`. Generator and detector agree with
   each other. They do **not** agree with the authors' released watermarked text, so the released data cannot be
   scored with this code.
2. **Secret key.** Upstream has no secret: the hash key `15485863` and LSH seed `1234` are public constants,
   so anyone can forge or strip that watermark. This code accepts `secret_key` and the study uses one.
3. **Rejection sampling at the trial cap.** In the upstream LSH loop a candidate outside the valid set triggers
   `continue` before the `max_trials` fallback can run, so the documented fallback is unreachable. Here
   the cap works as documented, and every fallback is flagged and counted (`fallback="accept"` or `"stop"`).
4. **Generator.** Qwen2.5-0.5B-Instruct with sentence-level candidates replaces upstream's OPT-1.3B, so results
   are not comparable to the paper's numbers.
5. **Detection decision.** Exact binomial `p <= alpha` with at least 4 scored transitions, not the `z > 2.33`
   fallback used upstream.

## Limits

* The official generation pipeline (OPT-1.3B) was not run. Only the official source and centroids were used.
* On the development CPU, the first SemStamp document with the official margin (0.02) needed 426 candidates and
  17.5 minutes, and 4 of its 7 constrained sentences hit the 100-candidate cap. Candidates drawn from one context
  are near-paraphrases, so they tend to share an LSH region and fail together. The Kaggle run uses 16 candidates
  per call and the official repetition penalty (1.05); check `fallback_count` in `generation_overhead.csv`.
* Human-written text (control C3) is not included: no corpus was available offline.
* Sample sizes are small (see the results section), so most intervals are wide. Treat results as a pilot.
* OCR uses RapidOCR (ONNX), not tesseract. `ocr_sim_*` attacks are a character-confusion model and are labelled simulated.
* LLM paraphrase uses a 0.5B model, which makes weaker paraphrases than the models used in published attacks.
