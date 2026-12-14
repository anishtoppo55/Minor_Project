# Hybrid watermark measurement (CPU)

Settings: Qwen2.5-0.5B-Instruct on CPU, 4 LSH bits, lambda 0.25, margin 0, token delta 2.0, gamma 0.5, context width 4, alpha 0.01. Sentence key = derived sub-key in token/both modes, raw key in sentence mode.

Documents evaluated (3): how_it_works, literature_review, rainwater_harvesting

Sentences written per mode: sentence 39, token 39, both 39

## Detection by the mode's own test (combined of the marks that mode carries)

sentence mode = sentence test, token mode = token test, both = Bonferroni combination (2 x smaller p).

| Attack | sentence | token | both |
|---|---|---|---|
| none | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| pdf | 3/3 (100%) | 2/3 (67%) | 3/3 (100%) |
| ocr | 2/3 (67%) | 1/3 (33%) | 1/3 (33%) |
| reorder_30 | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) |
| reorder_100 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| delete_20 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| delete_40 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| synonym_10 | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) |
| synonym_30 | 0/3 (0%) | 1/3 (33%) | 2/3 (67%) |
| edit_reword | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| edit_shorten | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| edit_reorder | 1/3 (33%) | 3/3 (100%) | 3/3 (100%) |
| bury_30_pages | 0/3 (0%) | 2/3 (67%) | 1/3 (33%) |

## Detection by the token test alone

Whole-text calibrated detector (region search for the buried PDF).

| Attack | sentence | token | both |
|---|---|---|---|
| none | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| pdf | 0/3 (0%) | 2/3 (67%) | 2/3 (67%) |
| ocr | 0/3 (0%) | 1/3 (33%) | 1/3 (33%) |
| reorder_30 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| reorder_100 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| delete_20 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| delete_40 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| synonym_10 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| synonym_30 | 0/3 (0%) | 1/3 (33%) | 2/3 (67%) |
| edit_reword | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| edit_shorten | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| edit_reorder | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| bury_30_pages | 0/3 (0%) | 2/3 (67%) | 3/3 (100%) |

## Detection by the sentence test alone

Whole-document SemStamp test (for the buried PDF it covers all 30 pages).

| Attack | sentence | token | both |
|---|---|---|---|
| none | 3/3 (100%) | 0/3 (0%) | 3/3 (100%) |
| pdf | 3/3 (100%) | 0/3 (0%) | 3/3 (100%) |
| ocr | 2/3 (67%) | 0/3 (0%) | 0/3 (0%) |
| reorder_30 | 2/3 (67%) | 0/3 (0%) | 2/3 (67%) |
| reorder_100 | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) |
| delete_20 | 3/3 (100%) | 0/3 (0%) | 3/3 (100%) |
| delete_40 | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) |
| synonym_10 | 2/3 (67%) | 0/3 (0%) | 3/3 (100%) |
| synonym_30 | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) |
| edit_reword | 3/3 (100%) | 0/3 (0%) | 3/3 (100%) |
| edit_shorten | 3/3 (100%) | 0/3 (0%) | 3/3 (100%) |
| edit_reorder | 1/3 (33%) | 0/3 (0%) | 3/3 (100%) |
| bury_30_pages | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) |

## Detection by combining both tests (any mode)

Shows what the combined check reports for each file regardless of which marks were written.

| Attack | sentence | token | both |
|---|---|---|---|
| none | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| pdf | 3/3 (100%) | 2/3 (67%) | 3/3 (100%) |
| ocr | 2/3 (67%) | 1/3 (33%) | 1/3 (33%) |
| reorder_30 | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) |
| reorder_100 | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) |
| delete_20 | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| delete_40 | 0/3 (0%) | 2/3 (67%) | 3/3 (100%) |
| synonym_10 | 1/3 (33%) | 3/3 (100%) | 3/3 (100%) |
| synonym_30 | 0/3 (0%) | 1/3 (33%) | 2/3 (67%) |
| edit_reword | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| edit_shorten | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| edit_reorder | 1/3 (33%) | 3/3 (100%) | 3/3 (100%) |
| bury_30_pages | 0/3 (0%) | 2/3 (67%) | 1/3 (33%) |

## False positives

| Control | sentence | token | both |
|---|---|---|---|
| Original (unwatermarked) text, own test | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) |
| Original text, token test | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) |
| Original text, sentence test | 0/3 (0%) | 0/3 (0%) | 0/3 (0%) |
| Wrong key, own test (10 keys) | 1/30 (3%) | 0/30 (0%) | 0/30 (0%) |
| Wrong key, combined of both marks (10 keys) | 0/30 (0%) | 0/30 (0%) | 0/30 (0%) |

Entries are false positives out of tests run.

Extra token-test control: 0 of 100 unmarked texts from Parth's baseline set (experiments/baseline_results.csv, condition 'normal') flagged at alpha 0.01.

## Quality and cost

| Metric | sentence | token | both |
|---|---|---|---|
| Mean perplexity of the output (scored by Qwen2.5-0.5B) | 41.33 | 35.75 | 35.73 |
| Mean perplexity of the source text (reference) | 63.07 | 63.07 | 63.07 |
| Mean candidates per sentence | 24.09 | 1.63 | 17.12 |
| Mean constrained fallback rate | 7.9% | 0.0% | 2.8% |
| Seconds per sentence | 71.8 | 35.4 | 58.0 |

## Per document (combined p of the mode's own test, no attack)

| Document | sentence | token | both |
|---|---|---|---|
| how_it_works | 2.2e-06 | 4.7e-15 | 5.1e-07 |
| literature_review | 1.1e-05 | 1.0e-05 | 3.0e-08 |
| rainwater_harvesting | 2.4e-07 | 9.5e-06 | 1.6e-09 |

## Caveats

- Scale: 3 of the 11 documents were written and measured (rainwater demo first 12 of 54 sentences; how_it_works first 13 of 30; literature_review first 14 of 31), each in all three modes, so 9 generated documents. Generating on CPU costs 30 to 100 s per sentence and a 30 minute tool limit killed jobs between calls, so the other 8 documents were not run. One attempt on semstamp_reproduction (sentence mode, 15 sentences) did not finish within 30 minutes and was discarded.
- Documents are short (12 to 14 sentences, roughly 250 to 350 tokens), which is little text for the token test at delta 2.0. Detection rates over 3 documents are coarse: one document is 33 points.
- False-positive rates come from 9 outputs x 10 wrong keys, 3 originals per mode and 100 unmarked texts from Parth's baseline set, so they cannot show a rate below a few percent.
- Perplexity is scored by the generation model itself on the first 600 words under a generic prompt, so it favours text the model likes; use it to compare modes, not as an absolute quality number.
- Candidates per sentence is the mean number of generated candidates per accepted sentence (SemStamp rejection sampling). Token only mode has no sentence constraint, so its count reflects the grounding filter only.
- Buried PDF: the watermarked text is split over consecutive pages (170 words per page, starting at page 11) of a 30 page PDF whose other pages are Parth's unmarked 'normal' texts. Token p is Parth's page/window search (adjusted p). The sentence mark has no region search, so its p covers all 30 pages and is diluted.
- Parth's reword, shorten and reorder edits (apply_edit, seed 1) are applied to the whole text. The sentence-level attacks use seed 1 as well. One seed, so no variance estimate.
- In the buried-PDF row the combined test of the both mode is 2 x the token region p (the diluted sentence p adds nothing), so it needs a token region p of 0.005 or less and detects fewer files than the token test alone.
- OCR uses rapidocr on 150 dpi renders of the PDF.
