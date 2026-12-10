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
  rewrite/       watermark and verify your own documents (DOCX/PDF/TXT/MD), CLI: python -m semwm.rewrite
tests/           unit tests
scripts/         setup_assets.py (models, NLTK data, official clone), kaggle_watermark.py (submit documents to Kaggle),
                 make_pilot_docs.py, probe_paraphrase_regions.py
kaggle/          semwm_kaggle.ipynb (experiment run), watermark_document_kernel.py (document watermarking job)
examples/        sample and pilot input documents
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

## Watermark your own documents

`semwm.rewrite` rewrites a document with a SemStamp watermark and verifies it.

```bash
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 SEMWM_KEY="a long private key, kept secret"
../.venv/bin/python -m semwm.rewrite watermark report.docx --out-dir out/      # needs a GPU to be practical
../.venv/bin/python -m semwm.rewrite verify out/report.watermarked.docx --roundtrip pdf ocr
```

**How it works.** SemStamp's mark lives in sentence meaning and is built to survive paraphrase, so
paraphrasing a sentence almost never moves it into a valid region (`scripts/probe_paraphrase_regions.py`:
9 of 14 sentences had no usable paraphrase). The document is therefore *rewritten with the source as
grounding*: for each paragraph the model writes the same number of sentences, sentence by sentence, and the
official SemStamp rejection sampler keeps a candidate whose LSH signature is valid and passes the margin.
Meaning is preserved per paragraph, not per sentence.

* **Inputs:** `.docx` (rewritten in place: styles, tables, images, headers and footers are kept), `.pdf`, `.txt`, `.md`
  (layout is not kept; output is a new plain DOCX).
* **Which sentences carry the mark:** sentences of at least 4 words ending in `.`, `!` or `?` inside prose paragraphs
  (`rewrite/chain.py`). Headings, tables, captions, lists of fragments and code are copied unchanged and carry no mark.
* **Candidate filters:** single complete sentence; does not merge with the previous sentence when re-split; not a repeat;
  no number that is absent from the source paragraph; similarity to the source paragraph of at least 0.5.
  If no usable candidate appears within 100 tries, the source sentence is kept and counted as a fallback.
* **Outputs per document:** `*.watermarked.docx|pdf|txt`, `*.report.json` and `*.review.md`
  (source and rewrite side by side, paragraphs with low similarity or missing numbers marked CHECK).
* **The report contains:** detection on the saved DOCX read back from disk, the PDF text, the source document
  (negative control), a wrong key (negative control), reorder/delete/synonym/simulated-OCR attacks, optional LLM
  paraphrase P1/P2, fallback rate, paragraph similarity, file SHA-256 hashes, and a key fingerprint. The key itself is never written.

**Read the rewrite before using it.** A small model can drop or change facts. The number check catches only invented numbers.

**First CPU result** (`examples/sample_solar.md`, 6 sentences, Qwen2.5-0.5B, margin 0.02, cap lowered to 48 candidates):
115 of 158 candidates failed the margin, 3 landed in an invalid region, 34 were filtered; 2 of 5 constrained sentences
fell back, so only 3 of 5 transitions were valid (p = 0.10, not detected). Paragraph similarity was 0.90, yet the rewrite
reversed one fact ("efficiency improves as the temperature increases") and added a clause. Similarity does not catch
this; the review file is the safeguard. Six sentences is also too short: every transition must be valid below about
ten sentences.

### On Kaggle from your machine

```bash
pip install kaggle                       # plus an API token in ~/.kaggle/kaggle.json
export SEMWM_KEY="the same long private key"
../.venv/bin/python scripts/kaggle_watermark.py submit report.docx --wait
```

`submit` uploads the files as a private dataset `semwm-input`, pushes `kaggle/watermark_document_kernel.py` as a private
GPU notebook `semwm-watermark` (default model Qwen2.5-3B-Instruct, official settings), waits, downloads the outputs to
`kaggle_output/` and verifies them locally. Settings can be overridden with `--set margin=0.01 --set candidates=32`.

The key must also be a Kaggle secret. The first run stops with a message: open the notebook on kaggle.com, use
*Add-ons -> Secrets* to add `SEMWM_KEY` and attach it to the notebook, then run `submit` again.

**Pilot.** `examples/pilot/` holds five documents of about 30 sentences (three Markdown, one DOCX, one PDF) built by
`scripts/make_pilot_docs.py`. Run them first and read `fallback_rate` in each report:
`scripts/kaggle_watermark.py submit examples/pilot/* --wait`.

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
