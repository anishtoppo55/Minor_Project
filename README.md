# Semantic watermarking (CPU study)

New to the project? Start with [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md): what it does, how it works, results and limits.

Implementation of SemStamp (LSH) and k-SemStamp (k-means) next to the token-level KGW watermark
(V0/V2, in `kgw_baseline/`), plus attacks, document conversions and evaluation. Everything runs on CPU.
The plan this follows is `Semantic_Watermarking_Implementation_and_Experiment_Plan (1).md`.

## Layout

```
src/semwm/
  common/        config, sentence splitting, statistics, JSONL helpers
  encoders/      SentenceEncoder (SentenceTransformer wrapper, cached), HashingEncoder (tests only)
  core.py        shared detect + rejection-sampling generation loop for both semantic methods
  semstamp/      LSHPartition (signature, valid set, margin)
  ksemstamp/     KMeansPartition + cluster fitting / loading
  kgw/           adapter to the KGW generator and detectors in kgw_baseline/
  generation.py  LM sentence-candidate generator (Qwen2.5-0.5B-Instruct on CPU)
  attacks/       reorder, delete, duplicate, split, merge, punctuation, synonym, rule and LLM paraphrase,
                 simulated OCR noise
  documents/     TXT/DOCX/PDF conversion (python-docx, LibreOffice, reportlab, pdftotext, pypdf) and real OCR
  evaluation/    metrics, plots, experiment driver
  rewrite/       watermark and verify your own documents (DOCX/PDF/TXT/MD), CLI: python -m semwm.rewrite
  app.py         web app (Gradio): add a watermark / check for a watermark
tests/           unit tests
kgw_baseline/    token-level KGW watermark (V0/V2): watermark, generate, detect, calibrated, config
prompts/         prompts for the experiments
docs/            explainer card, source texts of the pilot and sweep documents
scripts/         setup_assets.py (models, NLTK data, official clone), kaggle_watermark.py (submit documents to Kaggle),
                 make_pilot_docs.py, probe_paraphrase_regions.py
colab/          semwm_app_colab.ipynb (web app on a Colab GPU)
kaggle/          semwm_kaggle.ipynb (experiment run), watermark_document_kernel.py (document watermarking job),
                 semwm_app_kaggle.ipynb (web app on a Kaggle GPU), semwm_eval_kaggle.ipynb (repeated hybrid evaluation; Colab twin in colab/), stage_a_pools_kernel.py (sweep Stage A)
examples/        sample and pilot input documents
official/        clone of abehou/SemStamp (reference only, git-ignored)
models/          downloaded models (git-ignored)
data/, results/  generated corpora, tables, figures
```

## Setup

```bash
git clone -b hybrid https://github.com/anishtoppo55/Minor_Project.git semstamp && cd semstamp
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0   # CPU build; skip on a GPU machine
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/setup_assets.py     # models, NLTK data, official SemStamp clone
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
.venv/bin/python -m pytest tests
```

`setup_assets.py` puts `Qwen2.5-0.5B-Instruct`, `SemStamp-c4-sbert` (the official encoder),
`all-MiniLM-L6-v2` (a separate encoder for similarity) and `nltk_data` in `models/`, and clones the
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
and use *Save Version -> Save & Run All*. It clones the `hybrid` branch, installs the libraries,
downloads the models, runs `generate`, the attacks and paraphrase, and a first `detect` and `report`,
then writes `semwm_outputs.zip`. Unzip that in the repository root and continue locally:

```bash
.venv/bin/python -u -m semwm.evaluation.run_experiments transform --parts documents --document-docs 8
.venv/bin/python -u -m semwm.evaluation.run_experiments detect
.venv/bin/python -u -m semwm.evaluation.run_experiments report
```

### On CPU only

It works, but SemStamp generation with the official margin takes about 17 minutes per document on the
development laptop (see Limits). For a quick pipeline check use small settings and margin 0:

```bash
.venv/bin/python -u -m semwm.evaluation.run_experiments generate --num-prompts 2 --sentences 6 \
    --candidates-per-call 4 --semstamp-margin 0 --ksemstamp-margin 0
```

## Web app

`semwm.app` is a web page with three tools and a **Key** page (generate a random key and download it as a key file, load a saved key file or paste a key, optionally remember it in this browser; the file also works with `--key-file` on the command line): **Generate with watermark** (type a prompt such as "write a short story
about ..."; the model writes the text sentence by sentence and SemStamp keeps only sentences in valid regions, which is
the published method; optional unwatermarked version of the same prompt as a control; DOCX, PDF and TXT downloads),
**Add watermark** (upload DOCX, PDF, TXT or Markdown; download the watermarked DOCX,
PDF, TXT and report, with the checks and a side-by-side review) and **Check for watermark** (upload any document;
verdict, p-value and every sentence coloured by whether its transition is valid). Default settings are the demo
settings from the replay: 4 LSH bits, lambda 0.25, margin 0.

**On a Kaggle GPU (model stays loaded):** import `kaggle/semwm_app_kaggle.ipynb`, set *GPU T4 x2* and *Internet on*,
add the secret `SEMWM_KEY` (and optionally `SEMWM_APP_PASSWORD`), and *Run All* in an interactive session. The last
cell prints a public `gradio.live` link and the login (user `semwm`). The app runs as long as the session runs, so
keep the notebook open; *Save Version* would stop it when the last cell finishes.

**On Google Colab:** open `colab/semwm_app_colab.ipynb` (or the badge below), choose *Runtime → Change runtime
type → T4 GPU*, add `SEMWM_KEY` in the 🔑 Secrets panel with *Notebook access* on, and *Run all*. The last cell
prints the link and login, as on Kaggle.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anishtoppo55/Minor_Project/blob/hybrid/colab/semwm_app_colab.ipynb)

**Locally:** checking is fast on CPU; watermarking works but takes about a minute per sentence with the 0.5B model.

```bash
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 SEMWM_KEY="$(cat ~/.semwm_key)"
.venv/bin/python -m semwm.app            # http://127.0.0.1:7860
```

Tested in a browser on CPU: **Generate** wrote a 10-sentence story ("a lighthouse keeper who finds a message in a
bottle") in 316 s with 3.6 candidates per sentence and no fallbacks; 9 of 9 transitions valid (p = 3.8e-6), wrong key
2/9 and the unwatermarked version of the same prompt 1/9, both not detected. **Add watermark** on an 8-sentence Markdown file: watermark added in 380 s (6 of 7 transitions valid,
p = 0.0013; original 1/7 and wrong key 0/7 not detected), and the downloaded PDF was detected on the Check tab
with the same counts.

### Hybrid: token mark plus sentence mark

On the `hybrid` branch Generate and Add watermark can also write the token (red/green list) watermark while the model
generates, so SemStamp's sentence selection runs on candidates that already carry the token mark. The **Watermark type** selector
(both, SemStamp only, token only; default both) appears on Generate and Add watermark, and Check has a matching
**Watermark to check for** selector (auto-detect by default). The strength delta defaults to 2.0 (`Settings.token_delta`, range
0.5 to 5). Two sub-keys are derived from your key file (`semwm.keys.derive_subkeys`), so existing key files keep
working. The Check page shows token, sentence and combined rows (combined p = 2 x the smaller p, Bonferroni), and
for PDFs a "best region" box from Parth's page/window search. Under "Examples from Parth's token watermark" two
buttons run the Spotify A/B pair (`examples/spotify/`) and his edit-and-bury pipeline (a reworded, shortened passage
hidden in a 30 page PDF); both use his example key. `kgw_baseline/` is a copy of Parth's token code, and
`tests/test_kgw_parth.py` checks that our seeds equal his.

Measured on CPU at reduced scale (details and caveats in `results/hybrid/RESULTS.md`): 3 of the 11 documents, first
12 to 14 sentences each, written sentence only, token only and both. Without attack all three modes detected 3/3.
After reordering 100% of sentences or deleting 40%, the sentence mark detected 0/3 while token only and both kept 3/3.
PDF export: 3/3, 2/3, 3/3. OCR: 2/3, 1/3, 1/3. Buried in 30 pages: 0/3, 2/3, 1/3. False positives: 0 of 3 originals per
mode, 1 of 30 wrong-key checks for the sentence test alone and 0 of 30 for the others. Mean perplexity 41.3 (sentence),
35.8 (token), 35.7 (both); candidates per sentence 24.1, 1.6, 17.1. With 3 documents a rate moves in steps of 33
points, and the documents are short, so treat these as a first indication.

Known limits of the combined test. The combined p-value is a Bonferroni correction (twice the smaller p). When one mark
is diluted, as the sentence mark is in a 30-page PDF, the correction costs detections that the strong mark would make
alone (buried PDF: combined 1/3 for "both" files, token region test alone 3/3). The Check page therefore also shows
the best-region callout next to the headline. In "auto" mode the sentence p is doubled for the two key tries (raw and
derived) and the combination doubles it again; a document written without a token mark pays that factor for nothing.
The first four tokens of each sentence are hashed against the prompt tail while generating but against the previous
sentence when detecting, so about 4 of 20 to 30 tokens per sentence carry a bias the detector does not see. Measured
token p-values stay at 1e-5 to 1e-15 on about 300 tokens, so this dilutes the signal and does not break it. The long
generation measurement was not rerun after the processor was reused across `generate()` calls.

### Repeated GPU evaluation (valid metrics)

The CPU numbers above come from 3 documents and one key, which is too little to quote. `scripts/run_hybrid_eval.py`
now repeats the whole measurement and reports uncertainty. Two notebooks run it end to end on a GPU:
[`kaggle/semwm_eval_kaggle.ipynb`](kaggle/semwm_eval_kaggle.ipynb) (T4 x2, two worker processes, 5 repetitions by default)
and [`colab/semwm_eval_colab.ipynb`](colab/semwm_eval_colab.ipynb) (one T4, 3 repetitions, progress kept on Google Drive).
Import one, turn on a GPU and Internet, and *Run All* (Kaggle: *Save Version -> Save & Run All*). Set `SMOKE = True` in the
settings cell first to check the pipeline on 2 documents (about 20 to 40 minutes). The full run is expected to take about
3 to 5 hours on Kaggle and 4 to 6 hours on Colab with Qwen2.5-3B; these are estimates, not measured yet. If the session stops,
rerun the notebook (Colab with Drive) or set `RESUME_FROM` to the saved `semwm_eval_full.zip` (Kaggle). Finished outputs are skipped.
The notebooks write `semwm_eval_results.zip` (report files and caches) and `semwm_eval_full.zip` (also the generated documents and logs).

Each repetition `r` uses a fresh key (`hybrid-eval-secret-key-001-repNN`), generator seed `r`, different attack seeds and a
different burying position; repetition 0 is the original single run. The same thing from a shell, for example on two GPUs:

```bash
for i in 0 1; do CUDA_VISIBLE_DEVICES=$i .venv/bin/python scripts/run_hybrid_eval.py generate --device cuda \
    --model Qwen2.5-3B-Instruct --reps 5 --shard $i/2 --max-sentences 40 & done; wait
# the same loop with `evaluate`, then:
.venv/bin/python scripts/run_hybrid_eval.py report
```

Reading `RESULTS.md` (also `metrics.json`, `detection_table.csv`):

- **Detection tables.** `rate (hits/n) [low, high]` at alpha 0.01. The interval resamples whole documents, because rows from
  one document are correlated; `detection_table.csv` also has the Wilson interval, which treats rows as independent and is
  narrower. With 11 documents the document-level intervals stay wide, and adding documents narrows them more than adding repetitions.
- **False positives.** The same rate on negatives (original text, 10 wrong keys per output, Parth's unmarked texts). If it is
  clearly above 1%, the p-values are optimistic for that test and the nominal alpha should not be trusted.
- **Calibrated detection.** The threshold is set from the negatives' own scores (-log10 p), so the FPR is fixed by construction.
  Reports ROC-AUC and TPR at 5% and 1% FPR. A target FPR below 1/negatives (marked `*`) cannot be resolved on that sample.
- **Quality and cost.** Perplexity of the output against the source, candidates per sentence, fallback rate, seconds per sentence.

Limits: repetitions change the key and seeds but reuse the same 11 source documents; negatives from wrong keys on one output
are correlated with each other; the calibrated rows use the same negatives to set and to check the threshold, so they are
optimistic for the FPR they report. Statistics code is in `src/semwm/evaluation/multirun.py` (tests in `tests/test_multirun.py`).

## Watermark your own documents

`semwm.rewrite` rewrites a document with a SemStamp watermark and verifies it.

```bash
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1 SEMWM_KEY="a long private key, kept secret"
.venv/bin/python -m semwm.rewrite watermark report.docx --out-dir out/      # needs a GPU to be practical
.venv/bin/python -m semwm.rewrite verify out/report.watermarked.docx --roundtrip pdf ocr
```

**How it works.** SemStamp's mark lives in sentence meaning and is built to survive paraphrase, so
paraphrasing a sentence almost never moves it into a valid region (`scripts/probe_paraphrase_regions.py`:
9 of 14 sentences had no usable paraphrase). The document is therefore rewritten *fact by fact*: every source
sentence of a paragraph is a fact, each rewritten sentence restates exactly one fact, and the order inside the
paragraph is free. Each batch of candidates targets one uncovered fact (round robin), and the official SemStamp
rejection sampler keeps the first candidate whose LSH signature is valid and passes the margin. Different facts
fall in different regions, which gives the sampler real choices. The prompt shows the paragraph and the one fact
and does not depend on earlier output, so offline candidate pools (sweep Stage A) match what an online run draws.

* **Inputs:** `.docx` (rewritten in place: styles, tables, images, headers and footers are kept), `.pdf`, `.txt`, `.md`
  (layout is not kept; output is a new plain DOCX).
* **Which sentences carry the mark:** sentences of at least 4 words ending in `.`, `!` or `?` inside prose paragraphs
  (`rewrite/chain.py`). Headings, tables, captions, lists of fragments and code are copied unchanged and carry no mark.
* **Candidate filters:** single complete sentence; not a verbatim copy of the source sentence (a copy keeps the
  original's region, so the unwatermarked source would partly test positive); does not merge with the previous
  sentence when re-split; not a repeat; no number that is absent from the source paragraph; similarity to the fact it restates of at least 0.6.
  Rejection reasons are counted in the report (`filter_reasons`). If no valid candidate appears within 100 tries,
  the source sentence of an uncovered fact is kept and counted as a fallback.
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
.venv/bin/python scripts/kaggle_watermark.py submit report.docx --wait
```

`submit` uploads the files as a private dataset `semwm-input`, pushes `kaggle/watermark_document_kernel.py` as a private
GPU notebook `semwm-watermark` (default model Qwen2.5-3B-Instruct, official settings), waits, downloads the outputs to
`kaggle_output/` and verifies them locally. Settings can be overridden with `--set margin=0.01 --set candidates=32`.

The key must also be a Kaggle secret. The first run stops with a message: open the notebook on kaggle.com, use
*Add-ons -> Secrets* to add `SEMWM_KEY` and attach it to the notebook, then run `submit` again.

**Pilot.** `examples/pilot/` holds five documents of about 30 sentences (three Markdown, one DOCX, one PDF) built by
`scripts/make_pilot_docs.py`. Run them first and read `fallback_rate` in each report:
`scripts/kaggle_watermark.py submit examples/pilot/* --wait`.

**First Kaggle pilot** (5 documents of about 30 sentences, Qwen2.5-3B, official settings, *previous* generator that
kept the source sentence order): 1 of 5 detected (14/27 valid, p = 0.002); fallback rates 63 to 90 %. Only 1 to 13 % of
margin-passing candidates were in a valid region, against 25 % by chance, because candidates for one fixed sentence share
its region. All 10 negative controls (sources and wrong keys) were correctly not detected. This led to the fact-by-fact
generator above, longer token limits, per-fact similarity, the Markdown fix and paragraph-wise paraphrase checks.

## Parameter sweep (in progress)

Like the V0 sweeps over delta, gamma and length, but replayed offline so that one GPU run covers the whole grid.

* **Stage A (Kaggle GPU, no key):** for each of the 301 facts in `examples/sweep/` (10 documents), sample rewrites at
  temperatures 0.7, 0.9 and 1.1 (64, 128 and 64 candidates) and store text, filter reasons, SemStamp embeddings and
  similarities. Uses both GPUs on T4 x2.
  ```bash
  .venv/bin/python scripts/kaggle_watermark.py submit examples/sweep/* --job pools --wait
  ```
  The download is unpacked to `kaggle_output_pools/pools/`; `summary.jsonl` lists, per document, the filter mix
  and how many LSH regions each fact can reach at margins 0, 0.01 and 0.02.
* **Preview of Stage B** (`scripts/preview_replay.py`, Stage A pools from commit `6d34df3`, 10 documents x 10 keys,
  cap 100, alpha 0.01, no attacks; candidates cut by the old stop rule removed):

  | bits | lambda | margin | detected | valid share | fallback share | false positives on sources |
  |---|---|---|---|---|---|---|
  | 3 | 0.25 | 0.02 (official) | 16 % | 34 % | 81 % | 3 % |
  | 3 | 0.25 | 0.01 | 45 % | 44 % | 64 % | 3 % |
  | 3 | 0.25 | 0 | 82 % | 56 % | 48 % | 3 % |
  | 3 | 0.5 | 0 | 73 % | 78 % | 30 % | 1 % |
  | **4** | **0.25** | **0** | **93 %** | 62 % | 42 % | 1 % |

  Margin 0 trades robustness to edits for embedding success; four bits give more regions to choose from.
  False positives are from 100 source-document scores, so 1 to 3 % has a wide interval; use alpha 0.001 for claims.
* **Stage B (local CPU):** replay SemStamp selection over LSH bits {2, 3, 4}, lambda {0.25, 0.5}, margin
  {0, 0.005, 0.01, 0.02}, candidate cap {25, 50, 100, 200} and temperature, with 20 or more keys per setting; calibrate
  detection thresholds on negatives at 1 % and 0.1 % FPR; score attacks and document lengths.
* **Stage C (Kaggle GPU):** confirm the best settings with real runs, LLM paraphrase and OCR.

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

1. **PRNG for the valid set.** Upstream uses `torch.randperm` on a CUDA generator. The valid sets here come
   from numpy `default_rng` instead. Generator and detector agree with each other, but they do **not** agree with
   the authors' released watermarked text, so this code cannot score the released data. The CUDA stream *can* be
   reproduced on CPU: `evaluate_semstamp.py` on the `parth-v2` branch rebuilds the eight official masks from the
   Philox generator and radix sort and reproduces the published AUROC (99.26% clean, 97.99% Pegasus).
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
