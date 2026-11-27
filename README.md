# BharatLex

**A Bilingual Hindi–English Retrieval Benchmark for the Bharatiya Sanhitas 2023**

BharatLex is a parallel Hindi–English corpus and retrieval benchmark built from the three Bharatiya Sanhitas (2023): the Bharatiya Nyaya Sanhita (BNS), the Bharatiya Nagarik Suraksha Sanhita (BNSS) and the Bharatiya Sakshya Adhiniyam (BSA, stored as `IEA` in the files).

- Paper: *BharatLex: A Bilingual Hindi–English Retrieval Benchmark for the Bharatiya Sanhitas 2023* (ICON 2026)
- Interactive explorer: https://ramanuxlabs.github.io/bharatlex/
- Data license: CC BY 4.0 (see `LICENSE-DATA.md`) · Code license: MIT (see `LICENSE`)

## What is in the benchmark

| | Count |
|---|---|
| Aligned section pairs | 1,059 (BNS 358, BNSS 531, BSA 170) |
| Subsections extracted | 2,586 |
| Hindi subsection queries used in T2 | 2,364 |
| Questions with verified answer spans | 3,610 (English 2,364, Hindi 1,246) |

222 subsections are left out of the clause tasks: 195 BNSS subsections with no Hindi text and 27 flagged as not aligned.

## Tasks

| Task | Query → collection |
|---|---|
| T1 | Hindi section → English sections |
| T2 | Hindi clause → English sections |
| T2H | Hindi clause → Hindi sections |
| T3 / T3-2 | Self-retrieval sanity checks (English / Hindi); every system must score 100 |
| T4 | English section → Hindi sections |
| T5 | English question → English sections |
| T6 | Hindi question → English sections |
| T7 | Hindi question → Hindi sections |

Metrics: MRR@10 and R@1 (also R@5, R@10), reported ×100.

## Main results (MRR@10 ×100)

| Model | T1 | T2 | T2H | T4 | T5 | T6 | T7 |
|---|---|---|---|---|---|---|---|
| BM25 | 20.8 | 9.4 | **93.9** | 20.1 | 70.5 | 1.3 | **81.1** |
| Numbers-only BM25 | 33.9 | – | 12.6 | – | 6.2 | – | – |
| NLLB + BM25 | 95.6 | **82.4** | – | – | – | 24.6 | – |
| mBERT | 6.4 | 9.3 | 19.2 | 12.5 | 20.0 | 2.2 | 15.0 |
| MuRIL | 58.4 | 11.1 | 35.4 | 47.7 | 15.9 | 4.3 | 21.6 |
| mE5-large | 98.7 | 38.1 | 54.8 | 97.1 | 72.9 | 44.4 | 75.4 |
| BGE-M3 | 99.2 | 50.0 | 63.6 | 97.4 | **74.0** | **48.8** | 76.2 |
| LaBSE-256 | 99.5 | 47.6 | 52.9 | 99.5 | 37.7 | 25.1 | 49.6 |
| LaBSE-512 | **99.7** | 45.8 | 60.9 | **99.7** | 36.0 | 24.2 | 47.5 |

"–" means not run or not applicable. NLLB + BM25 translates Hindi queries, so it applies only to T1, T2 and T6. Full numbers (R@1, R@5, R@10, per-act and per-question-type) are in `results/`.

Findings:
- Section-level cross-lingual retrieval (T1, T4) is nearly solved by LaBSE, BGE-M3 and mE5.
- Clause-level retrieval (T2) is hard for dense encoders (best 50.0). Translate-then-BM25 reaches 82.4, and BM25 on the Hindi-only version (T2H) reaches 93.9.
- T6 (Hindi question → English section) is the hardest task.
- On T5 and T7, dense retrieval wins on BNS while BM25 wins on BNSS and BSA.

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
  alignment/                    LaBSE cosine scores and Qwen / Mistral judge outputs
  cleaning_report.json, verify_report.json
results/                        Final per-model, per-task results (JSON)
scripts/
  bharatlex_sections_run.py     T1–T4, T3-2, T2H
  bharatlex_qa_run.py           T5–T7
  bharatlex_alignment_run.py    LaBSE cosine and LLM-as-Judge analysis
  run_mistral_v2.py             Mistral judge on 2 × T4 GPUs (fp16)
  make_venn_scratch.py          Vocabulary-overlap figure
  data_cleaning/                Scripts used to repair and verify the corpus
notebooks/bharatlex_pipeline.ipynb   Annotated pipeline
```

**Data format.** Each section file is a dict keyed by section number with the fields `section_number, hindi, english, hindi_words, english_words, aligned, subsections`. Each query line holds `doc_id, act, section_number, question, language, question_type, answer_span`.

## Quick start

A GPU is recommended for the dense models.

```bash
pip install rank_bm25 sentence-transformers transformers sentencepiece accelerate

# Section tasks: T1, T2, T3, T4, T3-2, T2H
BHARATLEX_INPUT=data BHARATLEX_OUT=runs/sections BHARATLEX_SKIP_PIP=1 \
  python scripts/bharatlex_sections_run.py

# Question tasks: T5, T6, T7
BHARATLEX_INPUT=data BHARATLEX_OUT=runs/qa BHARATLEX_SKIP_PIP=1 \
  python scripts/bharatlex_qa_run.py
```

Subsets: `BHARATLEX_MODELS="BM25,BGE-M3"` and `BHARATLEX_TASKS="T1,T2"`. T3 and T3-2 must be exactly 100 for every model. All dense models are used zero-shot.

The Mistral judge in the paper was run with `scripts/run_mistral_v2.py`, which splits the model across two T4 GPUs in fp16 and can resume after an interruption. `bharatlex_alignment_run.py` describes a 4-bit option for a single GPU; the paper's numbers come from the fp16 run.

## Known limitations

- Many English questions are template-based and contain the section heading, so BM25 on T5 and T7 partly reflects that by construction. Removing detected headings lowers BM25 on T7 from 81.1 to 70.7.
- A BM25 that sees only section numbers scores 33.9 on T1 (the Numbers-only control), so numerals are a shortcut for lexical systems.
- After filtering, Hindi questions on BNSS are few (213), so Hindi results on BNSS are less reliable.
- The LLM judges are guides, not ground truth. See the paper for the alignment analysis and the six sections flagged by one judge only.

BharatLex is a research dataset, not legal advice. Use the official Gazette for the authoritative text.

## Citation

```bibtex
@inproceedings{chowdhury2026bharatlex,
  title     = {BharatLex: A Bilingual Hindi--English Retrieval Benchmark for the Bharatiya Sanhitas 2023},
  author    = {Chowdhury, Saurav and Choudhury, Ankita and Gupta, Nibedita and Swami, Aroni Dipto},
  booktitle = {Proceedings of ICON 2026},
  year      = {2026}
}
```

Update the entry with the page numbers and URL once the proceedings are published.

## Contact

Ramanux Labs, Guwahati, Assam, India · ramanuxlabs@gmail.com
