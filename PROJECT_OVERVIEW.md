# Watermarking text written by a language model

This project hides a secret, checkable signal (a *watermark*) in text produced by a language model, and detects it
later with a secret key. It covers two kinds of watermark:

* a **token-level** watermark ("red/green tokens", called KGW or V0/V2 in this repository), and
* a **sentence-level, meaning-based** watermark (**SemStamp**), which this folder implements and adapts so it can be
  added to existing documents.

A web app ties it together: generate a watermarked text from a prompt, add a watermark to an uploaded DOCX or PDF,
or check any document for the watermark. The language model runs on a free Kaggle GPU.

---

## 1. Why watermark text?

A watermark lets the owner of a key show, with a measurable level of confidence, that a piece of text came out of
their watermarking process. Typical uses are tracing where a document came from, or marking machine-written text.

A watermark result says *"this text was produced with this key"*. It does not prove who wrote the underlying content,
and anyone holding the key could produce the same mark, so the key must stay private.

---

## 2. The two methods

### 2.1 Red/green tokens (KGW, V0 and V2)

A language model writes one token (a word piece) at a time. Before each token, the key and the previous four tokens
split the vocabulary into a *green* half and a *red* half, and a small bonus δ is added to the green tokens. The text
still reads naturally, but it uses green tokens more often than the 50 % expected by chance. A detector with the key
rebuilds the same split for every token and counts green hits.

Measured in this project (Qwen2.5-0.5B-Instruct, about 180 tokens per text, 30 texts per setting):

| δ (bonus) | Green share | Detected | Perplexity (normal text 2.06) |
|---|---|---|---|
| 1.0 | 62 % | 27 % | 2.23 |
| 2.0 | 72 % | 93 % | 2.59 |
| 2.5 | 76 % | 97 % | 2.90 |

None of the 30 unwatermarked texts was flagged. V2 added an order-insensitive *min-hash* context, an entropy-adaptive
bonus and a sliding-window scan for watermarked passages inside longer documents.

Strengths: every token carries evidence, embedding is cheap, and it runs on a laptop.
Weakness: it depends on the exact tokens, so rewording, retokenising or OCR errors destroy the evidence locally.

### 2.2 SemStamp (meaning-based)

![How SemStamp works: read the meaning, cut it with the key, write by the rule, check by counting](docs/semstamp_card.png)

(Slide-ready card: `docs/semstamp_card.png`, or `docs/semstamp_card.svg` for any size; regenerate with
`scripts/make_semstamp_card.py`.)

SemStamp (Hou et al., NAACL 2024) works on whole sentences instead of tokens. It is the main subject of this folder.

**Step 1: turn each sentence into a region number.** A sentence encoder (the official `AbeHou/SemStamp-c4-sbert`)
turns a sentence into 768 numbers that describe its meaning. The key chooses a few random dividing planes through
this space. Each plane gives one yes/no bit, so *b* planes cut the space into 2ᵇ regions. With 4 bits, every sentence
lands in one of 16 regions.

**Step 2: the key marks some next regions as valid.** For each region, the key picks a quarter (λ = 0.25) of all
regions as *valid* next steps. With 16 regions, 4 are valid after any given region.

**Step 3: write only sentences that follow the rule.** The model proposes several candidate next sentences. Each is
embedded and its region found. The first candidate whose region is valid for the previous sentence is kept. If none
fits within 100 tries, one is kept anyway and counted as a *fallback*.

**Step 4: detect by counting valid transitions.** The checker splits a document into sentences, finds every region,
and counts how many neighbouring pairs follow the rule. Text without the watermark follows it about 25 % of the time
by chance. The p-value is the probability of reaching the observed count by chance (an exact binomial test); below the
threshold α = 0.01 the document is reported as watermarked.

```
 sentence 1 ──► region 7 ──► key says next must be in {2, 9, 11, 14}
 sentence 2 ──► region 9   ✓ valid
 sentence 3 ──► region 3   ✗ not valid (allowed by chance 25 % of the time)
 ...
 detector:  "37 of 53 transitions valid; chance would give about 13; p = 9e-12"
```

An optional *margin* rejects sentences that lie very close to a dividing plane, because a small edit could push such
a sentence into another region. The official value 0.02 makes the mark more robust to paraphrase but much harder to
embed (see section 4).

Strengths: detection depends on meaning, not exact characters, so formatting changes, PDF conversion and small OCR
errors matter little. Detection needs only the sentence encoder and the key, not the generating model or its tokenizer.
Weakness: each sentence gives only a little evidence, so short texts cannot be proven, and embedding needs many
candidate sentences (a GPU helps).

---

## 3. What the app can do

The web app (`src/semwm/app.py`) has three tools.

| Tab | Input | What happens | Output |
|---|---|---|---|
| **Generate with watermark** | A prompt, e.g. "Write a short story about ..." | The model writes the text sentence by sentence, keeping only sentences in valid regions (the published SemStamp use). Optionally the same prompt is also written without a watermark as a control. | Text on screen, DOCX, PDF, TXT, report |
| **Add watermark** | A DOCX, PDF, TXT or Markdown file | The document is rewritten fact by fact (below); only prose paragraphs change, DOCX layout, headings and tables stay. | Watermarked DOCX, PDF, TXT, report, side-by-side review |
| **Check for watermark** | Any DOCX, PDF, TXT or Markdown file | Sentences are scored with the key. | Verdict, p-value, z-score, every sentence coloured green (valid) or red (not valid) |

Every watermarking run also checks its own output: the saved file read back from disk, its PDF copy, the original
document and a wrong key (both controls should be "not detected"), and simple attacks (sentence reordering and
deletion, synonym swaps, simulated OCR errors).

**Key page.** Generate a random 256-bit key and download it as a small text file, or load a key file you saved
earlier (or paste the key). The same key is used for generating, watermarking and checking, and the file also
works on the command line (`--key-file`). *Remember on this device* keeps the key in the browser's local storage;
leave it off on shared computers. A key set as a Kaggle or Colab secret is only a fallback.

### 3.1 How an existing document is watermarked ("fact by fact")

Paraphrasing a fixed sentence almost never moves it to another region; that is exactly why SemStamp resists
paraphrase. The first attempts failed for this reason (section 4). The working approach treats each original sentence
of a paragraph as a *fact*:

1. For the next position in a paragraph, pick one fact that has not been written yet (cycling through them).
2. Ask the model for several rewordings of that fact, given the whole paragraph as context.
3. Filter out bad candidates: not one complete sentence, a verbatim copy of the original, a number that is not in the
   original, too different in meaning (similarity below 0.6), a repeat, or a sentence that would merge with its
   neighbour when the document is re-read.
4. Keep the first remaining candidate whose region is valid. Different facts mean different things and fall in
   different regions, which gives the sampler real choices.

Every fact appears exactly once, but the order inside a paragraph may change.

### 3.2 Where things run

* **Kaggle GPU** (`kaggle/semwm_app_kaggle.ipynb`): Qwen2.5-3B-Instruct stays loaded, and the app is reached through a
  password-protected `gradio.live` link. The key is a Kaggle secret and is never displayed; pages show only a short
  fingerprint of it.
* **Google Colab GPU** (`colab/semwm_app_colab.ipynb`): the same app on a free Colab T4; the key goes in Colab's
  Secrets panel with *Notebook access* on.
* **Your PC**: checking is fast on CPU; generating and rewriting work with the 0.5B model but take about 25 to 60
  seconds per sentence.
* **Batch jobs** (`scripts/kaggle_watermark.py`): upload documents, run on a Kaggle GPU, download and verify locally.

---

### 3.3 Hybrid: token mark plus sentence mark

On the `hybrid` branch the app can write with two watermarks at once. The token mark is the red/green list of
section 2.1: while the model writes, a logits processor adds delta (default 2.0) to the score of every "green" token,
where the green list depends on the previous four tokens and a secret key. The sentence mark is SemStamp, unchanged:
its rejection sampling picks, among candidates that already carry the token mark, the one whose region is valid.
Generate and Add watermark have a **Watermark type** selector (both, SemStamp only or token only; default both) and a delta input. Check has a **Watermark to check for** selector (auto-detect, both, SemStamp only, token only).

- **Two sub-keys.** The user's key file is expanded into one key per mark (`derive_subkeys` in `src/semwm/keys.py`),
  so existing key files keep working and one mark's key reveals nothing about the other's.
- **Check page.** Three rows: token mark (calibrated whole-text test), sentence mark (SemStamp count), and the combined
  verdict, p = 2 x the smaller p-value (Bonferroni over two tests). For PDFs the token mark also gets a page/window
  search and the strongest region is highlighted, which finds a short marked passage inside a long document.
- **Parth's examples.** The Check page has two buttons under "Examples from Parth's token watermark":
  the Spotify A/B pair (`examples/spotify/`, document B marked and A unmarked) and his edit-and-bury pipeline
  (`kgw_baseline/demo_pipeline.py`), which rewords and shortens the marked text and hides it in a 30 page PDF. Both
  use his example key, not yours.
- **Credit.** `kgw_baseline/` is a copy of Parth's token-level code (not a submodule); the seed function is the same as
  his, and `tests/test_kgw_parth.py` checks that our seeds equal his.

## 4. Results so far

### 4.1 SemStamp reproduction (teammate's work, released data)

On the SemStamp authors' released C4 texts, with the official settings and masks rebuilt on CPU
(`evaluate_semstamp.py`, on the `parth-v2` branch): AUROC 99.26 % for clean watermarked text and 97.99 % after Pegasus
paraphrasing, matching the paper (99.2 % and 97.8 %). At 1 % false positives, 94.7 % of clean and 83.9 % of
paraphrased texts were detected.

### 4.2 Watermarking existing documents

| Stage | What was tried | Result |
|---|---|---|
| First pilot | Sentence-by-sentence paraphrase in the original order, official settings, 5 documents | 1 of 5 detected; 63 to 90 % fallbacks, because rewordings of one sentence stay in its region |
| Candidate study (Stage A) | 77,056 candidate rewrites for 301 facts in 10 documents, collected in 1.7 hours on two Kaggle T4 GPUs | With the official margin 0.02, only 59 % of facts had any usable candidate; with margin 0, 86 % |
| Offline replay | The fact-by-fact selection replayed on those candidates, 10 documents x 10 keys | Official settings (3 bits, margin 0.02): 16 % detected. 3 bits, margin 0: 82 %. **4 bits, margin 0: 93 %**, 1 % false positives on the originals |

### 4.3 The presentation document

`examples/demo/rainwater_harvesting.docx` (54 sentences, original text) rewritten on a Kaggle T4 with Qwen2.5-3B,
4 bits and margin 0, in 13 minutes:

| Check | Valid transitions | p-value | Detected |
|---|---|---|---|
| Watermarked DOCX | 34 / 53 | 2.1 × 10⁻⁹ | yes |
| Same document as PDF text | 32 / 53 | 5.2 × 10⁻⁸ | yes |
| Original document (control) | 12 / 53 | 0.70 | no |
| Wrong key (control) | 11 / 53 | 0.81 | no |
| 30 % of sentences reordered | 26 / 53 | 1.4 × 10⁻⁴ | yes |
| 20 % of sentences deleted | 24 / 42 | 9.2 × 10⁻⁶ | yes |
| 10 % of words replaced by synonyms | 24 / 53 | 0.001 | yes |
| Simulated OCR errors | 22 / 53 | 0.006 | yes |
| LLM paraphrase, light / moderate | 13 / 51, 11 / 53 | 0.52, 0.81 | no |

A later run of the same document through the app gave 37 of 53 valid (p = 9.1 × 10⁻¹²). The layout, headings, table
and bullet list were unchanged, and mean similarity between original and rewritten paragraphs was 0.93.

### 4.4 Generating from a prompt (app, CPU, 0.5B model)

"Write a short story about a lighthouse keeper who finds a message in a bottle", 10 sentences: 9 of 9 transitions
valid (p = 3.8 × 10⁻⁶), 3.6 candidates per sentence, no fallbacks. The wrong key scored 2 of 9 and the same prompt
without the watermark 1 of 9; neither was detected.

---
### 4.5 Hybrid measurement (CPU, reduced scale)

`results/hybrid/RESULTS.md` has the full tables. Qwen2.5-0.5B-Instruct on CPU, delta 2.0, gamma 0.5, alpha 0.01.
Only **3 of the 11 documents** were run (the first 12 to 14 sentences of the rainwater demo, `how_it_works` and
`literature_review`), each written three ways (sentence only, token only, both), so 9 generated documents. CPU
generation took 30 to 100 s per sentence, so the rest were not run. Documents are short (roughly 250 to 350 tokens)
and three documents make each rate move in steps of 33 points. Read the numbers as a first indication.

| Attack | sentence only | token only | both |
|---|---|---|---|
| none | 3/3 | 3/3 | 3/3 |
| PDF | 3/3 | 2/3 | 3/3 |
| OCR | 2/3 | 1/3 | 1/3 |
| reorder 100% | 0/3 | 3/3 | 3/3 |
| delete 40% | 0/3 | 3/3 | 3/3 |
| synonyms 30% | 0/3 | 1/3 | 2/3 |
| Parth's reword and shorten | 3/3 | 3/3 | 3/3 |
| buried in 30 pages | 0/3 | 2/3 | 1/3 |

- The token mark survives reordering and deletion that break the sentence mark; the sentence mark helps most after
  PDF export and light edits. OCR hurts both marks.
- False positives: 0 of 3 unmarked originals in each mode; 1 of 30 wrong-key checks for the sentence test alone and
  0 of 30 for the token and combined tests; 0 of 100 unmarked texts from Parth's baseline set for the token test.
  These samples are too small to show a rate under a few percent.
- Perplexity (scored by the same small model, so only comparable between modes): 41.3 sentence, 35.8 token,
  35.7 both; the source text scored 63.1.
- Candidates per sentence: 24.1 sentence, 1.6 token, 17.1 both. Seconds per sentence: 71.8, 35.4, 58.0.
- In the buried PDF row the combined test needs a token region p of 0.005 or less, because the sentence test covers
  all 30 pages and adds nothing; the token region test alone detected more files than the combined verdict.


## 5. Reading a result

Example: *"37 of 53 sentence transitions are valid (chance level 25 %). p-value 9.14e-12, z-score 7.53."*

* **Transitions:** pairs of neighbouring sentences (54 sentences give 53 pairs).
* **Chance level:** without the watermark about 25 % of pairs are valid, here about 13 of 53.
* **z-score:** how many standard deviations the count is above chance; above 4 is already very unusual.
* **p-value:** the probability that text without this watermark would score at least this high by accident,
  here about 1 in 100 billion.
* **α:** the threshold fixed in advance (0.01). Below it, the app says "Watermark detected".
* **Colours on the Check tab:** green sentences arrived through a valid transition, red ones did not. About a quarter
  of sentences in any text are green by chance, so only the overall count is evidence.

---

## 6. Limits

* **Rewriting changes the wording.** The model can repeat a fact inside a summary sentence or move sentences in a way
  that reads oddly. Always read the review file before using a rewritten document.
* **Paraphrase robustness was traded for embedding.** The demo settings (margin 0) survive PDF conversion, small edits
  and OCR noise, but not a full LLM paraphrase. The official margin resists paraphrase but rarely embeds in rewrites.
* **Short texts cannot be proven.** Below about ten sentences almost every transition must be valid. Use fifteen or
  more.
* **False positives are estimated from small samples.** The originals were wrongly detected in 1 to 3 % of 100
  replay scores at α = 0.01. For formal claims use a stricter threshold such as α = 0.001.
* **Not a bit-exact SemStamp reproduction.** This implementation uses its own random generator for the valid regions
  and a secret key instead of the paper's public constants, so it cannot score the authors' released data (the
  teammate's reproduction can).
* **A detection identifies the key, not the author.**

---

## 7. Project map

```
hybrid branch (repository root)
├── PROJECT_OVERVIEW.md                               this file
├── README.md                                         setup, commands, detailed results
├── src/semwm/
│   ├── semstamp/, ksemstamp/, core.py                SemStamp and k-SemStamp: regions, valid sets, sampling, detection
│   ├── rewrite/                                      documents: reading/writing, fact-by-fact rewrite, verify, compose
│   ├── app.py, keys.py                               web app (Gradio) and key files
│   ├── attacks/, documents/, evaluation/             attacks, DOCX/PDF/OCR conversions, metrics and plots
│   └── kgw/                                          bridge to the token-level watermark
├── kgw_baseline/                                     token-level watermark (V0/V2): watermark, generate, detect
├── kaggle/                                           notebooks and job scripts for the Kaggle GPU
├── colab/                                            the app notebook for Google Colab
├── scripts/                                          setup, Kaggle submit, demo and pilot documents, replay preview
├── examples/                                         demo, pilot and sweep documents
├── docs/                                             explainer card, source texts of the example documents
└── tests/                                            unit tests
```
The V0/V2 experiments, their saved results and the teammate's SemStamp reproduction (`evaluate_semstamp.py`)
are on the `parth-v2` branch.

## 8. Quick start

**On Kaggle (recommended):** import `kaggle/semwm_app_kaggle.ipynb`, choose *GPU T4 x2* and *Internet on*, optionally add the
secret `SEMWM_KEY` and tick its checkbox (or set a key in the app's Key page later), then *Run All* in an interactive session. Open the
printed link and log in as `semwm` with the printed password.

**Locally:**

```bash
git clone -b hybrid https://github.com/anishtoppo55/Minor_Project.git semstamp && cd semstamp
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0   # CPU build
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/setup_assets.py
export PYTHONPATH=$PWD/src HF_HUB_OFFLINE=1
.venv/bin/python -m semwm.app                    # http://127.0.0.1:7860, then set a key on the Key page
```

Make a private key once with `python3 -c "import secrets; print(secrets.token_urlsafe(32))" > ~/.semwm_key`, keep a
copy in a password manager, and use the same value as the Kaggle secret.

## 9. Glossary

| Term | Meaning |
|---|---|
| Watermark | A hidden statistical pattern that only the key holder can check |
| Key | Secret string that fixes the dividing planes and the valid regions |
| Embedding | The list of numbers a sentence encoder produces for a sentence's meaning |
| LSH region | Which side of each key-chosen plane an embedding lies on; 4 planes give 16 regions |
| Valid transition | The next sentence's region is one of those the key allows after the previous region |
| Candidate | One of several possible next sentences proposed by the model |
| Fallback | A sentence kept without a valid region because no candidate fitted in time |
| Margin | Minimum distance from every plane; larger is more robust but rejects more candidates |
| p-value | Probability of the observed count in text without the watermark |
| Control | A check that should come out negative (original document, wrong key, unwatermarked text) |
