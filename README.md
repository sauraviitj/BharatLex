# BharatLex

**A Bilingual Hindi–English Retrieval Benchmark for the Bharatiya Sanhitas 2023**

BharatLex is a parallel Hindi–English corpus and retrieval benchmark built from the three Bharatiya Sanhitas (2023):
the Bharatiya Nyaya Sanhita (BNS), the Bharatiya Nagarik Suraksha Sanhita (BNSS) and the Bharatiya Sakshya Adhiniyam (BSA).
Paper: *BharatLex: A Bilingual Hindi–English Retrieval Benchmark for the Bharatiya Sanhitas 2023* (ICON 2026).

## Contents

| | Count |
|---|---|
| Bilingual section pairs | 1,059 (BNS 358, BNSS 531, BSA 170) |
| Subsections extracted | 2,586 |
| Aligned Hindi subsection queries (Task 2) | 2,364 |
| Natural-language questions with answer spans | 3,610 (English 2,364, Hindi 1,246) |

Questions per act (English / Hindi): BNS 993 / 575, BNSS 912 / 213, BSA 459 / 458.
Hindi questions on BNSS are few (213), so per-act Hindi results for BNSS are weak.

## Tasks

| Task | Query → collection |
|---|---|
| T1 | Hindi section → English sections |
| T2 | Hindi clause (subsection) → English sections |
| T3 | English section → English sections (sanity check, must score 100) |
| T4 | English section → Hindi sections |
| T5 | English question → English sections |
| T6 | Hindi question → English sections |
| T7 | Hindi question → Hindi sections |
| T3-2 | Hindi section → Hindi sections (sanity check) |
| T2H | Hindi clause → Hindi sections |

Metrics: MRR@10 and R@1 (also R@5, R@10), reported ×100.

## Main results (MRR@10)

| Model | T1 | T2 | T4 | T5 | T6 | T7 |
|---|---|---|---|---|---|---|
| BM25 | 20.8 | 9.4 | 20.1 | 70.5 | 1.3 | 81.1 |
| NLLB + BM25 | 95.6 | 82.4 | – | – | 24.6 | – |
| mBERT | 6.4 | 9.3 | 12.5 | 20.0 | 2.2 | 15.0 |
| MuRIL | 58.4 | 11.1 | 47.7 | 15.9 | 4.3 | 21.6 |
| LaBSE-512 | 99.7 | 45.8 | 99.7 | 36.0 | 24.2 | 47.5 |
| mE5-large | 98.7 | 38.1 | 97.1 | 72.9 | 44.4 | 75.4 |
| BGE-M3 | 99.2 | 50.0 | 97.4 | 74.0 | 48.8 | 76.2 |

Findings:
- T1 and T4 are nearly solved by LaBSE, BGE-M3 and mE5.
- T2 is hard for dense encoders (best 50.0) but not for lexical methods: translate-then-BM25 gets 82.4 and BM25 on the Hindi-only task T2H gets 93.9.
- T6 (Hindi question → English section) is the hardest task.
- On T5 and T7 the best method depends on the act: dense retrieval wins on BNS, BM25 on BNSS and BSA.

## Caveats

- Many English questions are template-based and contain the section title, so BM25 on T5 and T7 partly reflects that by construction.
- A BM25 that sees only section numbers scores 33.9 on T1 (`NUMBERS-ONLY` control), so numerals are a shortcut for lexical systems.
- Nine BNSS sections (§64, 81, 117, 130, 171, 240, 352, 359, 527) have a Hindi/English length mismatch that is not yet resolved manually.
- The Hindi text was repaired against an OCR reference; about 0.7% of BNS Hindi tokens still differ from the OCR.
- Subsection alignment is not guaranteed for every section.

## Repository layout

```
data/
  bns_aligned_fixed.json        BNS sections (Hindi + English + subsections)
  BNSS_sections_fixed.json      BNSS sections
  IEA_sections_fixed.json       BSA sections (file name kept from an earlier release)
  bharatlex_qa_full_fixed.json  Questions with answer spans, grouped by section
  qa_task5_en_nl.jsonl          T5 queries (2,364)
  qa_task6_hi_nl_en.jsonl       T6 queries (1,246)
  qa_task7_hi_nl_hi.jsonl       T7 queries (1,246)
scripts/
  bharatlex_sections_run.py     T1–T4, T3-2, T2H
  bharatlex_qa_run.py           T5–T7
  repair_*.py, fix_*.py, strip_headers.py, verify_fixed_files.py   data cleaning
bharatlex_pipeline.ipynb        full annotated pipeline
```

Each section file is a dict keyed by section with the fields
`section_number, hindi, english, hindi_words, english_words, aligned, subsections`.
Each query line holds `doc_id, act, section_number, question, language, question_type, answer_span`.

## Quick start

Run the experiments on the released data (a GPU is recommended for the dense models):

```bash
pip install rank_bm25 sentence-transformers transformers sentencepiece accelerate

# Section tasks: T1, T2, T3, T4, T3-2, T2H
BHARATLEX_INPUT=data BHARATLEX_OUT=runs/sections BHARATLEX_SKIP_PIP=1 \
  python scripts/bharatlex_sections_run.py

# Question tasks: T5, T6, T7
BHARATLEX_INPUT=data BHARATLEX_OUT=runs/qa BHARATLEX_SKIP_PIP=1 \
  python scripts/bharatlex_qa_run.py
```

Subsets: `BHARATLEX_MODELS="BM25,BGE-M3"` and `BHARATLEX_TASKS="T1,T2"`.
Outputs are `results.json` and `per_query_top20.json`. T3 and T3-2 must be exactly 100 for every model.
The QA script stops with an error if the number of queries is not 2,364 / 1,246 / 1,246, which means an old query file was picked up.

Systems evaluated: BM25, numbers-only BM25, NLLB-200-distilled-600M + BM25, LaBSE (256 and 512 tokens), multilingual-e5-large, BGE-M3, mBERT, MuRIL. All dense models are used zero-shot.

## Data source and license

The statutory text comes from the official e-Gazette of India (Act Nos. 45–47 of 2023;
Notification No. CG-DL-E-27032024-253386), a public-domain publication of the Government of India.
The BharatLex annotations, alignments and questions are released under CC BY 4.0. Code is released under the MIT license.
<!-- TODO: confirm both licenses before release -->

## Citation

To be updated

## Contact

Saurav Chowdhury, sauravchowdury16.sc@gmail.com · Ramanux Labs, Guwahati, Assam, India
