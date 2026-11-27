"""
BharatLex — question tasks T5–T7 (and optionally T1–T4) on the CLEANED data.

Inputs (searched recursively under BHARATLEX_INPUT, default /kaggle/input):
    bns_aligned_fixed.json   IEA_sections_fixed.json   BNSS_sections_fixed.json
    qa_task5_en_nl.jsonl   qa_task6_hi_nl_en.jsonl   qa_task7_hi_nl_hi.jsonl
T5 English question -> English section   T6 Hindi question -> English section   T7 Hindi question -> Hindi section
Outputs in BHARATLEX_OUT (default /kaggle/working/qa_run):
    results.json, per_query_top20.json, nllb_cache.json
Tasks:  T1 Hindi section -> English section     T2 Hindi clause -> English section
        T3 English section -> English section (sanity)   T4 English section -> Hindi section
        T3H Hindi section -> Hindi section (sanity)   T2H Hindi clause -> Hindi section
All text is prefix-stripped ("Section N", "धारा N", "N.") on both sides.
Env switches:  BHARATLEX_MODELS="BM25,NLLB,LaBSE-256,..."  BHARATLEX_SKIP_PIP=1  BHARATLEX_TASKS="T1,T2"
"""
import subprocess, sys, os
if os.environ.get("BHARATLEX_SKIP_PIP") != "1":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rank_bm25",
                    "sentence-transformers", "transformers", "sentencepiece", "accelerate"], check=True)
import json, re, gc, time, hashlib, unicodedata, random
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
try:
    import torch
except Exception:
    torch = None
from rank_bm25 import BM25Okapi

INPUT_DIR = Path(os.environ.get("BHARATLEX_INPUT", "/kaggle/input"))
OUT       = Path(os.environ.get("BHARATLEX_OUT", "/kaggle/working/qa_run"))
OUT.mkdir(parents=True, exist_ok=True)
DEVICE    = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
NLLB_MODEL, NLLB_BEAMS = "facebook/nllb-200-distilled-600M", 2
DENSE_MODELS = {
    "LaBSE-256": ("sentence-transformers/LaBSE",   256, "",        "",         64),
    "LaBSE-512": ("sentence-transformers/LaBSE",   512, "",        "",         32),
    "mE5-large": ("intfloat/multilingual-e5-large", 512, "query: ", "passage: ", 32),
    "BGE-M3":    ("BAAI/bge-m3",                  1024, "",        "",         16),
    "mBERT":     ("bert-base-multilingual-cased",  512, "",        "",         32),
    "MuRIL":     ("google/muril-base-cased",       512, "",        "",         32),
}
ALL_MODELS = ["BM25", "NUMBERS-ONLY", "NLLB+BM25"] + list(DENSE_MODELS)
MODELS = [m for m in os.environ.get("BHARATLEX_MODELS", ",".join(ALL_MODELS)).replace("NLLB,", "NLLB+BM25,").split(",") if m]
TASK_LIST = os.environ.get("BHARATLEX_TASKS", "T5,T6,T7").split(",")
RNG = np.random.default_rng(0); random.seed(0)
t_start = time.time()

def banner(s): print("\n" + "=" * 72 + f"\n{s}\n" + "=" * 72, flush=True)
def free_gpu():
    gc.collect()
    if torch is not None and torch.cuda.is_available(): torch.cuda.empty_cache()

def find_file(*patterns):
    for p in patterns:
        m = sorted(INPUT_DIR.rglob(p))
        if m: return m[0]
    raise FileNotFoundError(f"None of {patterns} under {INPUT_DIR}")

def load_dataset(path):
    """Handles both a single JSON object and several concatenated objects."""
    raw = open(path, encoding="utf-8").read()
    dec, merged, idx = json.JSONDecoder(), {}, 0
    while idx < len(raw):
        chunk = raw[idx:].lstrip()
        if not chunk:
            break
        offset = len(raw[idx:]) - len(chunk)
        try:
            obj, end = dec.raw_decode(chunk)
        except json.JSONDecodeError:
            break
        merged.update(obj)
        idx += offset + end
    return merged

banner("FILES")
BNS_PATH  = find_file("bns_aligned_fixed.json")
IEA_PATH  = find_file("IEA_sections_fixed.json")
BNSS_PATH = find_file("BNSS_sections_fixed.json")
print("Using:", BNS_PATH, IEA_PATH, BNSS_PATH, sep="\n  ")
datasets = {"BNS": load_dataset(BNS_PATH), "IEA": load_dataset(IEA_PATH), "BNSS": load_dataset(BNSS_PATH)}

# ── 2. Text helpers ───────────────────────────────────────────────────────────
DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

def clean(t):
    return (t or "").replace("\x00", "").strip()

def strip_prefix(t):
    t = (t or "").strip()
    t = re.sub(r"^Section\s+\d+[A-Z]?\s*[\.\-–—:]?\s*", "", t, flags=re.I)
    t = re.sub(r"^धारा\s*[-–]?\s*\d+[A-Z]?\s*[\.\-–—:]?\s*", "", t)
    t = re.sub(r"^\d+[A-Z]?\s*[\.\-–—:]\s*", "", t)      # \d also matches Devanagari digits
    return t.strip()

def no_digits(t):
    return re.sub(r"\d+", " ", t)

def numbers(t):
    return re.findall(r"\d+", (t or "").translate(DEV_DIGITS))

def toks(t):
    return (t or "").lower().split()           # identical to the paper's BM25 tokenisation

def is_mark(ch):
    return unicodedata.category(ch) in ("Mn", "Mc")

# ── 3. Corpus, queries ────────────────────────────────────────────────────────
sections = []
for act, ds in datasets.items():
    for k, v in ds.items():
        if not isinstance(v, dict):
            continue
        sections.append({
            "doc_id": f"{act}_sec_{v.get('section_number')}", "act": act,
            "num": v.get("section_number"), "hi_raw": v.get("hindi") or "",
            "hi": clean(v.get("hindi")), "en": clean(v.get("english")),
            "aligned": bool(v.get("aligned", False)),
            "subs": v.get("subsections") or {},
        })

corpus = [s for s in sections
          if s["aligned"] and s["hi"] and s["en"] and s["hi"] != "NOT FOUND"]
DOC_IDS = [s["doc_id"] for s in corpus]
DOC_ACT = {s["doc_id"]: s["act"] for s in corpus}
SEC     = {s["doc_id"]: s for s in corpus}
print(f"Sections loaded: {len(sections)} | usable aligned corpus: {len(corpus)}")

def qtext(q):
    return clean(q.get("text") or q.get("question") or "")

T2_Q = []

T2_Q = []
for s in corpus:
    for marker, sub in s["subs"].items():
        if not isinstance(sub, dict): continue
        sub_hi = clean(sub.get("hindi"))
        if sub_hi and sub.get("aligned", True):
            T2_Q.append({"doc_id": s["doc_id"], "act": s["act"], "text": sub_hi, "marker": marker})
SEC_Q = [{"doc_id": s["doc_id"], "act": s["act"], "hi": s["hi"], "en": s["en"]} for s in corpus]
TASKS = {   # name: (queries, query_lang, doc_lang)
    "T1": ([{**q, "text": q["hi"]} for q in SEC_Q], "hi", "en"),
    "T2": (T2_Q, "hi", "en"),
    "T3": ([{**q, "text": q["en"]} for q in SEC_Q], "en", "en"),
    "T4": ([{**q, "text": q["en"]} for q in SEC_Q], "en", "hi"),
    "T3H": ([{**q, "text": q["hi"]} for q in SEC_Q], "hi", "hi"),   # Hindi section -> Hindi section (sanity)
    "T2H": (T2_Q, "hi", "hi"),                                       # Hindi clause -> Hindi section (monolingual T2)
}
def load_jsonl(path):
    with open(path, encoding="utf-8") as f: return [json.loads(l) for l in f if l.strip()]
for _t, _f in (("T5", "qa_task5_en_nl.jsonl"), ("T6", "qa_task6_hi_nl_en.jsonl"), ("T7", "qa_task7_hi_nl_hi.jsonl")):
    if _t in TASK_LIST:
        _p = find_file(_f); _q = load_jsonl(_p)
        _exp = {"T5": 2364, "T6": 1246, "T7": 1246}[_t]
        print(f"  {_t}: {_p}  ->  {len(_q)} questions" + ("" if len(_q) == _exp else f"   !!! EXPECTED {_exp} — this is the OLD qa file, delete it from the Kaggle input"))
        assert len(_q) == _exp, f"{_p} has {len(_q)} questions, expected {_exp}. Remove the old qa_task*.jsonl from /kaggle/input."
        for q in _q: q["text"] = clean(q.get("question") or q.get("text"))
        TASKS[_t] = (_q, "en" if _t == "T5" else "hi", "hi" if _t == "T7" else "en")
TASK_LIST = [t for t in TASK_LIST if t in TASKS]
for t in TASK_LIST: print(f"  {t}: {len(TASKS[t][0]):5d} queries ({TASKS[t][1]}->{TASKS[t][2]})")

def docs(lang, mode="strip"):
    out = []
    for s in corpus:
        t = s[lang]
        if mode in ("strip", "nodigit"):
            t = strip_prefix(t)
        if mode == "nodigit":
            t = no_digits(t)
        out.append(t)
    return out

def qtexts(task, mode="strip"):
    out = []
    for q in TASKS[task][0]:
        t = q["text"]
        if mode in ("strip", "nodigit"):
            t = strip_prefix(t)
        if mode == "nodigit":
            t = no_digits(t)
        out.append(t)
    return out

# ── 4. Ranking + metrics ──────────────────────────────────────────────────────
def rank(S, k=20):
    """S: n_queries x n_docs scores. Tiny noise breaks ties randomly instead of by doc order."""
    S = np.asarray(S, dtype=np.float64) + RNG.uniform(0, 1e-9, S.shape)
    top = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(S, top, 1).argsort(axis=1)[:, ::-1]
    top = np.take_along_axis(top, order, 1)
    return [[DOC_IDS[j] for j in row] for row in top]

def metrics(ranked, gold):
    n = len(gold)
    if n == 0:
        return {}
    mrr = r1 = r5 = r10 = 0.0
    for r, g in zip(ranked, gold):
        top = r[:10]
        if g in top:
            p = top.index(g) + 1
            mrr += 1 / p; r1 += p == 1; r5 += p <= 5; r10 += 1
    return {"MRR@10": round(100 * mrr / n, 2), "R@1": round(100 * r1 / n, 2),
            "R@5": round(100 * r5 / n, 2), "R@10": round(100 * r10 / n, 2), "n": n}

def evaluate(task, ranked):
    qs = TASKS[task][0]
    gold = [q["doc_id"] for q in qs]
    res = {"all": metrics(ranked, gold)}
    for key in ("act", "question_type"):
        groups = defaultdict(lambda: ([], []))
        for r, q in zip(ranked, qs):
            if key in q:
                groups[q[key]][0].append(r); groups[q[key]][1].append(q["doc_id"])
        if groups:
            res["by_" + key] = {g: metrics(a, b)["MRR@10"] for g, (a, b) in sorted(groups.items())}
    return res

def bm25_rank(queries, documents):
    bm = BM25Okapi([toks(d) for d in documents])
    return rank(np.vstack([bm.get_scores(toks(q)) for q in queries]))

def bm25_numbers_rank(queries, documents):
    """BM25 over digit tokens only: measures how much section numbers alone give away."""
    dt = [numbers(d) or ["<none>"] for d in documents]
    bm = BM25Okapi(dt)
    return rank(np.vstack([bm.get_scores(numbers(q)) for q in queries]))

# ── 5. Dense encoder wrapper ──────────────────────────────────────────────────
class Encoder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        hf, msl, self.qp, self.dp, self.bs = DENSE_MODELS[name]
        self.name, self.msl = name, msl
        self.m = SentenceTransformer(hf, device=DEVICE)
        self.m.max_seq_length = msl
        if DEVICE == "cuda" and name in ("BGE-M3", "mE5-large"):
            self.m.half()

    def enc(self, texts, prefix):
        return self.m.encode([prefix + t for t in texts], batch_size=self.bs,
                             normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False).astype(np.float32)

    def trunc_rate(self, texts, prefix):
        tk = self.m.tokenizer
        lens = [len(tk(prefix + t, add_special_tokens=True)["input_ids"]) for t in texts]
        return round(100 * float(np.mean([l > self.msl for l in lens])), 1)

    def close(self):
        del self.m
        free_gpu()

def save(name, obj):
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f"  -> saved {OUT / name}")

def translate_hi_en(texts, cache_path=OUT / "nllb_cache.json"):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    cache = json.load(open(cache_path, encoding="utf-8")) if cache_path.exists() else {}
    key = lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()
    pieces, owner = [], []
    for i, t in enumerate(texts):
        for s in re.split(r"(?<=[।?;:])\s+|\n+", t):
            w = s.split()
            for j in range(0, len(w), 80):                 # keep pieces under NLLB's comfort zone
                p = " ".join(w[j:j + 80]).strip()
                if p:
                    pieces.append(p); owner.append(i)
    todo = sorted({p for p in pieces if key(p) not in cache}, key=len)
    print(f"  NLLB: {len(pieces)} pieces, {len(todo)} not cached")
    if todo:
        tk = AutoTokenizer.from_pretrained(NLLB_MODEL, src_lang="hin_Deva")
        mt = AutoModelForSeq2SeqLM.from_pretrained(
            NLLB_MODEL, torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE).eval()
        bos = tk.convert_tokens_to_ids("eng_Latn")
        bs = 32
        t0 = time.time()
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            x = tk(batch, return_tensors="pt", padding=True, truncation=True, max_length=200).to(DEVICE)
            with torch.no_grad():
                y = mt.generate(**x, forced_bos_token_id=bos, num_beams=NLLB_BEAMS, max_new_tokens=220)
            for p, o in zip(batch, tk.batch_decode(y, skip_special_tokens=True)):
                cache[key(p)] = o
            if (i // bs) % 50 == 0:
                print(f"    {i + len(batch)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
                json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(cache, open(cache_path, "w", encoding="utf-8"), ensure_ascii=False)
        del mt
        free_gpu()
    out = [""] * len(texts)
    for p, i in zip(pieces, owner):
        out[i] += " " + cache[key(p)]
    return [o.strip() for o in out]


# ══ RUN ═══════════════════════════════════════════════════════════════════════
base, per_query = {}, {}
def run_bm25(name, fn):
    base[name] = {}
    for task in TASK_LIST:
        r = fn(qtexts(task), docs(TASKS[task][2]))
        base[name][task] = evaluate(task, r); per_query[f"{name}/{task}"] = [x[:20] for x in r]
        print(f"  {name} {task} {base[name][task]['all']}")
    save("results.json", base)

if "BM25" in MODELS:
    banner("BM25 (whitespace tokens, stripped)"); run_bm25("BM25", bm25_rank)
if "NUMBERS-ONLY" in MODELS:
    banner("NUMBERS-ONLY BM25 (what section numbers alone give away)"); run_bm25("NUMBERS-ONLY", bm25_numbers_rank)
if "NLLB+BM25" in MODELS:
    banner("NLLB translate-then-BM25 (Hindi queries only)")
    base["NLLB+BM25"] = {}; en_docs = docs("en")
    for task in [t for t in TASK_LIST if TASKS[t][1] == "hi" and TASKS[t][2] == "en"]:
        tq = translate_hi_en(qtexts(task)); r = bm25_rank(tq, en_docs)
        base["NLLB+BM25"][task] = evaluate(task, r); per_query[f"NLLB+BM25/{task}"] = [x[:20] for x in r]
        print(f"  {task} {base['NLLB+BM25'][task]['all']}")
    save("results.json", base)
for name in [m for m in MODELS if m in DENSE_MODELS]:
    banner(name); t0 = time.time(); enc = Encoder(name); _qc = {}
    D = {"en": enc.enc(docs("en"), enc.dp), "hi": enc.enc(docs("hi"), enc.dp)}
    base[name] = {"doc_truncation_pct": {l: enc.trunc_rate(docs(l), enc.dp) for l in ("en", "hi")}}
    print("  truncation:", base[name]["doc_truncation_pct"])
    for task in TASK_LIST:
        _qt = qtexts(task); _k = hashlib.md5("\n".join(_qt).encode("utf-8")).hexdigest()
        if _k not in _qc: _qc[_k] = enc.enc(_qt, enc.qp)
        Q = _qc[_k]; r = rank(Q @ D[TASKS[task][2]].T)
        base[name][task] = evaluate(task, r); per_query[f"{name}/{task}"] = [x[:20] for x in r]
        print(f"  {task} {base[name][task]['all']}")
    enc.close(); print(f"  ({time.time()-t0:.0f}s)"); save("results.json", base)
save("results.json", base); save("per_query_top20.json", per_query)
banner("SUMMARY  MRR@10 / R@1")
print(f"{'model':14s}" + "".join(f"{t:>16s}" for t in TASK_LIST))
for model, res in base.items():
    row = f"{model:14s}"
    for t in TASK_LIST:
        a = res.get(t, {}).get("all"); row += f"{(str(a['MRR@10'])+' / '+str(a['R@1'])) if a else '-':>16s}"
    print(row)
print(f"\nDone in {(time.time()-t_start)/60:.1f} min. Files in {OUT}")
