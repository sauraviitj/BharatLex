"""
BharatLex - alignment-quality analysis on the CLEANED corpus
=============================================================
Reproduces, on the cleaned section JSONs, everything in paper Section 3.3 / Table 7 and Figure 1:

  A. LaBSE cosine similarity between every Hindi section and its English twin (per act: mean, std, % < 0.85, max)
  B. LLM-as-Judge with Qwen2.5-3B-Instruct and Mistral-7B-Instruct-v0.2 (same prompt as Appendix A of the paper)
     -> per act: % well aligned (score >= 4), partial, low (score <= 2); agreement between the two judges;
        the sections both judges score <= 2 ("flagged" sections)
  C. Vocabulary overlap between the three acts (unique word types >= 3 chars, Jaccard) + figure

Run on a Kaggle/Colab GPU (T4 16 GB is enough: Mistral is loaded in 4-bit).
Put the three cleaned JSONs in one folder and set BHARATLEX_INPUT (default /kaggle/input/bharatlex-final).

  python bharatlex_alignment_run.py              # everything
  python bharatlex_alignment_run.py --selftest   # CPU-only check of the parsing/statistics code (no models)

Environment switches:
  BHARATLEX_INPUT   folder with bns_aligned_fixed.json, BNSS_sections_fixed.json, IEA_sections_fixed.json
  BHARATLEX_OUT     output folder (default /kaggle/working/alignment)
  BHARATLEX_STEPS   comma list from: cosine,qwen,mistral,vocab,report   (default all)
  BHARATLEX_LIMIT   only judge the first N sections (for a quick test)
Judge outputs are appended to jsonl files, so an interrupted run resumes where it stopped.
"""
import os, sys, re, json, string, subprocess, itertools
from collections import defaultdict

INP   = os.environ.get("BHARATLEX_INPUT", "/kaggle/input/bharatlex-final")
OUT   = os.environ.get("BHARATLEX_OUT", "/kaggle/working/alignment")
STEPS = os.environ.get("BHARATLEX_STEPS", "cosine,qwen,mistral,vocab,report").split(",")
LIMIT = int(os.environ.get("BHARATLEX_LIMIT", "0")) or None
SELFTEST = "--selftest" in sys.argv
os.makedirs(OUT, exist_ok=True)

FILES = {"BNS": "bns_aligned_fixed.json", "BSA": "IEA_sections_fixed.json", "BNSS": "BNSS_sections_fixed.json"}
# ---- LLM-judge settings: identical to paper Appendix A / B ----
SYSTEM_PROMPT = (
    "You are a bilingual legal expert fluent in Hindi and English, specialising in Indian statutory law. "
    "Evaluate whether the Hindi and English legal provisions below express the same legal rule. "
    "Official Indian legislation is paraphrastically drafted --- structural differences are expected. "
    "Judge semantic equivalence, not word-for-word match. Reply ONLY with a JSON object: "
    '{"score": <1-5>, "verdict": "<ALIGNED|PARTIAL|MISALIGNED>", "confidence": "<HIGH|MEDIUM|LOW>", '
    '"reasoning": "<one sentence>"}. '
    "Score 5 = fully equivalent; 4 = substantially equivalent; 3 = same topic, different scope; "
    "2 = related but materially different; 1 = not equivalent."
)
MAX_WORDS = 250                       # each language truncated to 250 words
GEN = dict(do_sample=True, temperature=0.1, top_p=0.9, repetition_penalty=1.1, max_new_tokens=120)
JUDGES = {
    "qwen":    dict(name="Qwen/Qwen2.5-3B-Instruct",            four_bit=False, system_role=True),
    "mistral": dict(name="mistralai/Mistral-7B-Instruct-v0.2",  four_bit=True,  system_role=False),
}

# ------------------------------------------------------------------ data
def load_sections():
    """Return a list of dicts {id, act, num, hi, en}. Same inclusion rule as the retrieval experiments."""
    rows = []
    for act, f in FILES.items():
        d = json.load(open(os.path.join(INP, f), encoding="utf-8"))
        for v in d.values():
            if isinstance(v, dict) and v.get("aligned") and v.get("hindi") and v.get("english"):
                rows.append(dict(id=f"{act}_sec_{v['section_number']}", act=act, num=v["section_number"],
                                 hi=v["hindi"], en=v["english"]))
    return rows

# ------------------------------------------------------------------ judge parsing
def extract_json(text):
    """Brace-stack extractor: return the first balanced {...} that parses as JSON, else None."""
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0: start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try: return json.loads(text[start:i + 1])
                except Exception: start = None
    return None

def parse_verdict(text):
    """Parse a judge reply into dict(score, verdict, confidence) or None. JSON first, field-level regex fallback."""
    obj = extract_json(text)
    if obj and "score" in obj:
        try:
            s = int(round(float(obj["score"])))
            if 1 <= s <= 5:
                return dict(score=s, verdict=str(obj.get("verdict", "")).upper(),
                            confidence=str(obj.get("confidence", "")).upper(), reasoning=str(obj.get("reasoning", ""))[:300])
        except Exception: pass
    m = re.search(r'"?score"?\s*[:=]\s*"?([1-5])\b', text)
    if m:
        v = re.search(r'"?verdict"?\s*[:=]\s*"?(ALIGNED|PARTIAL|MISALIGNED)', text, re.I)
        c = re.search(r'"?confidence"?\s*[:=]\s*"?(HIGH|MEDIUM|LOW)', text, re.I)
        return dict(score=int(m.group(1)), verdict=(v.group(1).upper() if v else ""),
                    confidence=(c.group(1).upper() if c else ""), reasoning="")
    return None

def truncate_words(t, n=MAX_WORDS): return " ".join(t.split()[:n])

# ------------------------------------------------------------------ A. cosine
def step_cosine(rows):
    import numpy as np, torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/LaBSE", device="cuda" if torch.cuda.is_available() else "cpu")
    m.max_seq_length = 256        # LaBSE limit used for the paper's cosine analysis
    H = m.encode([r["hi"] for r in rows], batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    E = m.encode([r["en"] for r in rows], batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    cos = (H * E).sum(1)
    json.dump({r["id"]: float(c) for r, c in zip(rows, cos)}, open(f"{OUT}/cosine.json", "w"))
    print("cosine saved:", len(rows))

# ------------------------------------------------------------------ B. judges
def step_judge(rows, key):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    cfg = JUDGES[key]; path = f"{OUT}/judge_{key}.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")}
    todo = [r for r in (rows[:LIMIT] if LIMIT else rows) if r["id"] not in done]
    print(f"[{key}] {len(done)} done, {len(todo)} to do")
    if not todo: return
    tok = AutoTokenizer.from_pretrained(cfg["name"])
    kw = dict(torch_dtype=torch.float16, device_map="auto")
    if cfg["four_bit"]:
        import importlib.util
        if importlib.util.find_spec("bitsandbytes") is None:
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "bitsandbytes>=0.46.1"], check=True)
            # transformers decides at import time whether bitsandbytes exists, so a fresh install needs a new process.
            sys.exit("bitsandbytes was just installed. RESTART the kernel/session and run the script again "
                     "(finished steps are kept and skipped).")
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(cfg["name"], **kw).eval()
    with open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo):
            user = f"Hindi provision:\n{truncate_words(r['hi'])}\n\nEnglish provision:\n{truncate_words(r['en'])}"
            msgs = ([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
                    if cfg["system_role"] else [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user}])
            # return_dict=True works in old and new transformers (new versions return a BatchEncoding, not a tensor)
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            ids = enc["input_ids"].to(model.device)
            attn = enc["attention_mask"].to(model.device) if "attention_mask" in enc else None
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=attn, pad_token_id=tok.eos_token_id, **GEN)
            reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            parsed = parse_verdict(reply)
            f.write(json.dumps(dict(id=r["id"], raw=reply, parsed=parsed), ensure_ascii=False) + "\n"); f.flush()
            if (i + 1) % 50 == 0: print(f"[{key}] {i+1}/{len(todo)}")
    del model; torch.cuda.empty_cache()

# ------------------------------------------------------------------ C. vocabulary overlap
PUNCT = string.punctuation + "।॥“”‘’—–…"
def vocab(texts):
    v = set()
    for t in texts:
        for w in t.lower().split():
            w = w.strip(PUNCT)
            if len(w) >= 3 and not w.isdigit(): v.add(w)
    return v
def jaccard(a, b): return len(a & b) / len(a | b)

def step_vocab(rows):
    res = {}
    for lang in ("en", "hi"):
        V = {a: vocab([r[lang] for r in rows if r["act"] == a]) for a in FILES}
        res[lang] = {"sizes": {a: len(V[a]) for a in V},
                     "jaccard": {f"{a}-{b}": round(jaccard(V[a], V[b]), 3) for a, b in itertools.combinations(V, 2)}}
    json.dump(res, open(f"{OUT}/vocab_overlap.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        try:
            from matplotlib_venn import venn3
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "-q", "install", "matplotlib-venn"]); from matplotlib_venn import venn3
        fig, ax = plt.subplots(1, 2, figsize=(9, 4))
        for a, lang, title in ((ax[0], "en", "English"), (ax[1], "hi", "Hindi")):
            V = {k: vocab([r[lang] for r in rows if r["act"] == k]) for k in FILES}
            venn3([V["BNS"], V["BSA"], V["BNSS"]], set_labels=("BNS", "BSA", "BNSS"), ax=a)
            a.set_title(title)
        fig.suptitle("Vocabulary overlap (unique word types, >=3 chars)", y=1.04)
        fig.savefig(f"{OUT}/vocab_overlap.png", dpi=200, bbox_inches="tight")
        print("figure saved: vocab_overlap.png")
    except Exception as e:
        print("figure skipped:", e)

# ------------------------------------------------------------------ report (paper numbers)
def load_judge(key):
    p = f"{OUT}/judge_{key}.jsonl"
    d = {}
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            j = json.loads(l); d[j["id"]] = j["parsed"]["score"] if j["parsed"] else None
    return d

def report(rows, cos, qwen, mist):
    import numpy as np
    out = {}
    acts = ["BNS", "BSA", "BNSS"]
    ids = [r["id"] for r in rows]; actof = {r["id"]: r["act"] for r in rows}
    print("\n=== A. LaBSE cosine ===")
    allc = np.array([cos[i] for i in ids if i in cos])
    print(f"all: mean {allc.mean():.3f}  std {allc.std():.3f}  max {allc.max():.3f}  % < 0.85: {100*(allc<0.85).mean():.1f}  % > 0.95: {100*(allc>0.95).mean():.1f}")
    cos_tab = {}
    for a in acts:
        c = np.array([cos[i] for i in ids if actof[i] == a and i in cos])
        cos_tab[a] = (c.mean(), 100 * (c < 0.85).mean())
        print(f"{a}: n {len(c)} mean {c.mean():.3f} std {c.std():.3f} % < 0.85: {100*(c<0.85).mean():.1f}")
    cos_tab["All"] = (allc.mean(), 100 * (allc < 0.85).mean())

    def judge_table(name, sc):
        print(f"\n=== B. {name} ===")
        valid = {i: s for i, s in sc.items() if s is not None}
        print(f"valid {len(valid)} / {len(ids)} ; parse failures {len(ids)-len(valid)}")
        tab = {}
        for a in acts + ["All"]:
            s = np.array([v for i, v in valid.items() if a == "All" or actof[i] == a])
            if len(s): tab[a] = (100 * (s >= 4).mean(), 100 * (s == 3).mean(), int((s <= 2).sum()), len(s))
            if len(s): print(f"{a}: aligned(>=4) {tab[a][0]:.1f}%  partial(3) {tab[a][1]:.1f}%  low(<=2) n={tab[a][2]}  of {tab[a][3]}")
        return tab
    qt = judge_table("Qwen2.5-3B", qwen); mt = judge_table("Mistral-7B", mist)

    common = [i for i in ids if qwen.get(i) is not None and mist.get(i) is not None]
    if common:
        q = np.array([qwen[i] for i in common]); m = np.array([mist[i] for i in common])
        print(f"\ncommon valid sections: {len(common)}; agree within 1 point: {100*(abs(q-m)<=1).mean():.1f}%; mean offset Mistral-Qwen: {(m-q).mean():+.2f}")
        both_low = [i for i in common if qwen[i] <= 2 and mist[i] <= 2]
        print(f"sections scored <= 2 by BOTH judges: {len(both_low)} -> {sorted(both_low)}")
        out["both_low"] = both_low
    print("\n=== LaTeX rows for Table 'quality' (Act & cos mean & cos<0.85 % & Qwen aligned % & Qwen low n) ===")
    for a in acts + ["All"]:
        if a in qt:
            print(f"{a} & {cos_tab[a][0]:.3f} & {cos_tab[a][1]:.1f} & {qt[a][0]:.1f} & {qt[a][2]} \\\\")
    out.update(cos_tab={k: list(v) for k, v in cos_tab.items()}, qwen=qt, mistral=mt)
    json.dump(out, open(f"{OUT}/alignment_summary.json", "w"), indent=1, default=str)
    import csv
    with open(f"{OUT}/per_section.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "act", "cosine", "qwen", "mistral"])
        for i in ids: w.writerow([i, actof[i], cos.get(i), qwen.get(i), mist.get(i)])

# ------------------------------------------------------------------ self-test (no models)
def selftest():
    cases = ['{"score": 4, "verdict": "ALIGNED", "confidence": "HIGH", "reasoning": "same rule"}',
             'Sure! ```json\n{"score": 2, "verdict": "PARTIAL", "confidence": "LOW", "reasoning": "different {scope}"}\n```',
             'score: 5, verdict: ALIGNED, confidence: HIGH', 'I cannot decide.', '{"score": 7}']
    exp = [4, 2, 5, None, None]
    got = [(parse_verdict(c) or {}).get("score") for c in cases]
    assert got == exp, (got, exp); print("parse_verdict OK", got)
    assert abs(jaccard({"a", "b"}, {"b", "c"}) - 1 / 3) < 1e-9
    assert vocab(["Abc, de 123 (fgh)."]) == {"abc", "fgh"}; print("vocab OK")
    rows = [dict(id=f"BNS_sec_{i}", act="BNS", num=i, hi="x", en="y") for i in range(1, 5)] + \
           [dict(id="BSA_sec_1", act="BSA", num=1, hi="x", en="y"), dict(id="BNSS_sec_1", act="BNSS", num=1, hi="x", en="y")]
    cos = {r["id"]: 0.8 + 0.02 * k for k, r in enumerate(rows)}
    q = {r["id"]: s for r, s in zip(rows, [5, 4, 2, 3, 2, 4])}; m = {r["id"]: s for r, s in zip(rows, [5, 5, 1, None, 2, 4])}
    report(rows, cos, q, m); print("report OK")

if __name__ == "__main__":
    if SELFTEST: selftest(); sys.exit()
    rows = load_sections(); print("sections:", len(rows))
    if "cosine" in STEPS and not os.path.exists(f"{OUT}/cosine.json"): step_cosine(rows)
    for k in ("qwen", "mistral"):
        if k in STEPS: step_judge(rows, k)
    if "vocab" in STEPS: step_vocab(rows)
    if "report" in STEPS:
        cos = json.load(open(f"{OUT}/cosine.json")) if os.path.exists(f"{OUT}/cosine.json") else {}
        report(rows, cos, load_judge("qwen"), load_judge("mistral"))
