# Recovering LLM watermark evidence after document conversion

This pilot tests whether reconstructing document text restores evidence for the existing V0 green-list watermark. It compares raw extraction, a deterministic whitespace reflow, a fixed coordinate-based reconstruction, and a document-level test that searches several reconstructions. The fixed layout method is the main comparator for judging the value of statistical search.

## Design

The paired inputs are the 100 unwatermarked and 100 watermarked Qwen2.5-0.5B-Instruct passages already committed in `experiments/baseline_results.csv`. The watermark strength is `δ = 1`, the context width is four tokens, and the green fraction is one half. The evaluator verifies the saved token and green counts from the original texts before comparing any conversions. The same passage can appear in several conditions. Each format comparison uses the same 100 controls and 100 positives, and counts are reported per format.

| Input | Conversion and raw extraction | Reconstruction |
| --- | --- | --- |
| Original | UTF-8 text from the committed CSV | Raw text is the reference |
| DOCX | Write and reopen an actual OOXML document with `python-docx` | Text reflow and Unicode normalization |
| Single-column PDF | Draw wrapped lines, header, and page number with ReportLab. Extract text with `pypdf` | Body crop and reflow using PDF text coordinates |
| Two-column PDF | Draw in physical row order, with columns that read down the page. Extract the text stream with `pypdf` | Read the left and then the right column. Use vertical gaps to preserve breaks |
| Raster OCR | Rasterize the two-column PDF with Poppler at 150 DPI. Recognize resulting PNG pixels using Windows OCR `en-US` | Reconstruct from recognized word positions and line gaps |

The reconstruction code sees only extracted text and geometry. It uses simple rules suited to this fixture layout, including midpoint columns, margin cropping, and line-gap heuristics. It has no access to the source text or the watermark key. The image path uses the PDF raster output and the OCR engine's lines and word bounding boxes. [Windows OCR API](https://learn.microsoft.com/en-us/uwp/api/windows.media.ocr.ocrengine), [Poppler `pdftoppm` manual](https://manpages.debian.org/stable/poppler-utils/pdftoppm.1.en.html)

## Calibration

A view is a set of distinct `(context, next token)` pairs. Fixed-view scores use the upper tail of the number of green pairs, with uniform draws without replacement for distinct follower tokens sharing a fixed-size green list. Views with identical pair sets share one statistic. For each of 4,095 null simulations, the detector draws one mask per context and reuses the same simulated colors across all views of the document. It repeats the view search under every simulated mask assignment. The reported p-value is the rank of the observed minimum p-value among the observed and simulated minima, with ties counted inclusively. The smallest reportable value is `1 / 4096`.

The rank test is finite-sample valid over ideal random masks and independent simulation draws when the document is independent of the key. The shared masks preserve the dependence from overlapping token evidence. The guarantee covers one prespecified family of views for one document. The saved run with the V0 placeholder key estimates empirical behavior in this cohort. Evaluation also includes the unadjusted minimum as a diagnostic and a deterministic discrete union bound over the same views. [Randomization test precedent](https://arxiv.org/abs/2307.15593), [Discrete multiple testing](https://arxiv.org/abs/1711.08147), [Band-specific exact null](https://arxiv.org/abs/2610.32205)

The primary threshold is `α = 0.01` with a secondary threshold of `0.001`. The evaluator reports detections, the fraction of original distinct pairs that survive, and paired differences with bootstrap intervals that resample prompts. The intervals describe this repeated-prompt pilot and will be wide in strata with few changes.

## Results at the one percent nominal threshold

Each entry reports detections among 100 watermarked passages, followed by flags among 100 controls. The detector could recover much of the signal lost by extraction. A single fixed layout reconstruction had higher observed detection than the joint search for all three PDF-derived inputs.

| Input | Raw | Plain reflow | Fixed layout | Joint search |
| --- | ---: | ---: | ---: | ---: |
| Original | 67 / 1 | 67 / 1 | 67 / 1 | 67 / 1 |
| DOCX | 67 / 1 | 63 / 0 | 67 / 1 | 66 / 1 |
| Single-column PDF | 38 / 1 | 62 / 2 | 64 / 0 | 63 / 2 |
| Two-column PDF | 8 / 2 | 25 / 0 | 64 / 0 | 59 / 0 |
| OCR at 150 DPI | 11 / 0 | 55 / 0 | 59 / 0 | 56 / 0 |

Fixed reconstruction retained 97.8% of the original distinct pairs in marked two-column PDFs, compared with 42.8% for raw extraction. For OCR it retained 92.5%, compared with 39.0% for raw OCR. Relative to fixed layout, the joint test changed detection by −5 percentage points on two-column PDFs and −3 points on OCR. The prompt-bootstrap intervals are −11 to 0 and −7 to +1 points respectively. The deterministic union bound was more conservative in this pilot. It detected 53 two-column PDF passages and 50 OCR passages at the same threshold.

For a paired resolution check, 25 positives and 25 controls were rasterized again at 96 DPI. At the same threshold, raw OCR detected 2 positives at each resolution. Fixed layout detected 12 at 150 DPI and 11 at 96 DPI. Joint search detected 11 at each resolution. None of the three methods flagged a control in this subset. [150 DPI results](experiments/roundtrip_pilot.json), [96 DPI results](experiments/roundtrip_96dpi.json)

This is a single-model, single-key pilot on controlled English layouts and clean rasterizations. Its document conversions preserve the content by construction, and the PDF fixtures render directly from text. Real scans, Word-to-PDF exports, tables, and multilingual pages are open evaluation conditions. The observed control counts are too small to establish a population false-positive rate at either threshold.

## Reusing existing implementations

The experiment uses the existing V0 watermark, `python-docx` and ReportLab for fixture creation, `pypdf` for extraction, Poppler for rasterization, and Windows OCR for recognition. The coordinate rule is a transparent comparator for controlled layouts. The external-parser run evaluates OpenDataLoader PDF 2.5.24 with its default XY-cut reading order and PyMuPDF4LLM 0.2.2 with PyMuPDF 1.26.6. Both are scored as fixed single views and as additional candidates in the joint test on the same two-column PDFs. PyMuPDF4LLM uses a comparable body crop and its open-source Markdown extraction path. [OpenDataLoader documentation](https://opendataloader.org/docs/reference/python-convert-options), [PyMuPDF4LLM](https://github.com/pymupdf/pymupdf4llm)

The cloned Three Bricks implementation already provides distinct context-token scoring and a binomial detector. MarkLLM provides KGW and semantic method adapters. Their KGW implementations use different seed and vocabulary permutation logic from the saved V0 outputs, so the V0 scorer remains the reference for those outputs. MarkLLM can supply independent baselines for newly generated corpora. OmniDocBench provides reading-order annotations to evaluate parser choices on more varied layouts. [Three Bricks at the inspected commit](https://github.com/facebookresearch/three_bricks/blob/d16ad0666e1a2349c6cd7d229eb6e02d86f31155/wm/detector.py), [MarkLLM KGW](https://github.com/THU-BPM/MarkLLM/blob/main/watermark/kgw/kgw.py), [OmniDocBench](https://github.com/opendatalab/OmniDocBench)

| Two-column PDF method | Distinct pairs retained on watermarked text | Positives detected out of 100 at `α = 0.01` | False flags out of 100 |
| --- | ---: | ---: | ---: |
| Raw pypdf | 42.8% | 8 | 2 |
| OpenDataLoader PDF | 53.8% | 19 | 0 |
| PyMuPDF4LLM | 46.3% | 14 | 0 |
| Fixed coordinate reconstruction | 97.8% | 64 | 0 |
| Joint search including the two external parsers | — | 55 | 0 |

Both external extractors interleaved columns on the inspected two-column example. The simple coordinate rule was designed for left-aligned columns like these fixtures. The result shows why parser reading order belongs in a watermark benchmark, and its scope is this fixture design and the tested package configurations. The extra views reduced joint detections from 59 to 55, with zero control flags in each joint run. [External parser results](experiments/roundtrip_pdf_parsers.json)

## Reproduction

From the repository root on Windows, use a Python runtime with ReportLab, `python-docx`, and `pypdf` for the fixture stage. The script also needs `pdftoppm` on `PATH` and the Windows `en-US` OCR language pack. The scoring stage uses the project's Python dependencies and the saved Qwen tokenizer revision. The OCR step uses Windows PowerShell 5.1. This experiment requires no model-weight download.

```powershell
New-Item -ItemType Directory -Force .roundtrip-work | Out-Null
python prepare_roundtrip.py --font "$env:WINDIR/Fonts/arial.ttf" --output .roundtrip-work/fixtures.json
python evaluate_roundtrip.py --fixtures .roundtrip-work/fixtures.json --output experiments/roundtrip_pilot.json
python -m pytest -q tests
```

The document stage accepts `--per-condition 1` for a smoke test and `--qa-dir .roundtrip-work/qa` to keep one representative fixture. The score file includes source IDs, retention, and p-values while the working directory holds the generated extracts. You can also try the detector on a raw UTF-8 extract and an optional coordinate-ordered version.

The reference fixture run used Python-docx 1.2.0, pypdf 6.21.4, ReportLab 4.4.9, Poppler 26.11.0, and Arial. DOCX extraction reproduced all 200 source passages byte-for-byte as UTF-8 text.

The optional external-parser run needs Java 11 or later on `PATH` and a Python 3.11 or later document environment with OpenDataLoader PDF, PyMuPDF, and PyMuPDF4LLM. The scoring command can run under the existing detector environment. The reference run used a portable Temurin JRE 17.0.21.1 and the pinned parser versions above.

```powershell
python -m pip install opendataloader-pdf==2.5.24 pymupdf==1.26.6 pymupdf4llm==0.2.2
python prepare_pdf_baselines.py --fixtures .roundtrip-work/fixtures.json --font "$env:WINDIR/Fonts/arial.ttf" --output .roundtrip-work/external-pdf.json
python evaluate_roundtrip.py --fixtures .roundtrip-work/external-pdf.json --formats pdf_columns --output experiments/roundtrip_pdf_parsers.json
```

```powershell
python roundtrip_detect.py --file raw.txt --layout-file layout.txt
```

Set `WATERMARK_SECRET_KEY` and the matching tokenizer and context parameters for text generated under a different V0 configuration. Treat `joint_randomization` or `discrete_union` as the document p-value. `uncorrected_minimum` is included for comparison.
