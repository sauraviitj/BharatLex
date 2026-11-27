"""verify_fixed_files.py — checks the cleaned BharatLex files. Prints PASS / WARN / FAIL per check.

  python verify_fixed_files.py --bns bns_aligned_fixed.json --bnss BNSS_sections_fixed.json \
      --iea IEA_sections_fixed.json --qa bharatlex_qa_full_fixed.json \
      [--orig-bns bns_aligned.json --orig-bnss BNSS_sections_1_531.json --orig-iea IEA_aligned_sections_1_167.json] \
      [--labse]      # optional: LaBSE cosine for every Hi-En pair (needs sentence-transformers, GPU helps)

Writes verify_report.json (all numbers + the sections/questions to review)."""
import json, re, sys, argparse, unicodedata, statistics
from collections import Counter, defaultdict

ap = argparse.ArgumentParser()
for k in ("bns", "bnss", "iea", "qa", "orig_bns", "orig_bnss", "orig_iea", "report"):
    ap.add_argument("--" + k.replace("_", "-"))
ap.add_argument("--labse", action="store_true")
A = ap.parse_args()
EXPECT = {"BNS": (358, 759, 748), "BNSS": (531, 1544, 1333), "IEA": (170, 283, 283)}  # sections, subsections, aligned subs
RES, REPORT = [], {}
def check(status, name, detail=""):
    RES.append((status, name, detail)); print(f"[{status:4s}] {name}" + (f"  — {detail}" if detail else ""))

def load_strict(p):
    try:
        return json.load(open(p, encoding="utf-8")), True
    except Exception as e:
        return None, str(e)
def load_tolerant(p):
    raw = open(p, encoding="utf-8").read(); dec = json.JSONDecoder(); d = {}; i = 0
    while i < len(raw):
        ch = raw[i:].lstrip()
        if not ch: break
        off = len(raw[i:]) - len(ch)
        try: o, e = dec.raw_decode(ch)
        except json.JSONDecodeError: break
        d.update(o); i += off + e
    return d
def sections(d): return {int(v["section_number"]): v for v in d.values() if isinstance(v, dict) and "section_number" in v}
DEV = "ऀ-ॿ"; DIG = str.maketrans("०१२३४५६७८९", "0123456789")
ROMAN = re.compile(r"^(?:i{1,3}|iv|v|vi{0,3}|ix|x)$", re.I)
KNOWN_BAD = ["दवारा", "दवितीय", "कसी", "लए", "संहता", "वष", "सपे", "कृत्यो", "परभाषा"]
ws = lambda t: re.sub(r"\s+", " ", t).strip()

DATA = {}
for act, path in (("BNS", A.bns), ("BNSS", A.bnss), ("IEA", A.iea)):
    print(f"\n===== {act}: {path}")
    d, ok = load_strict(path)
    if ok is not True:
        check("FAIL", f"{act}: valid JSON", ok); continue
    check("PASS", f"{act}: valid JSON")
    S = sections(d); DATA[act] = S; R = REPORT[act] = {}
    n_sec = len(S); exp = EXPECT[act]
    check("PASS" if n_sec == exp[0] else "FAIL", f"{act}: section count", f"{n_sec} (expected {exp[0]})")
    check("PASS" if len(S) == len({v['section_number'] for v in S.values()}) else "FAIL", f"{act}: section numbers unique")
    subs = [(n, m, s) for n, v in S.items() for m, s in (v.get("subsections") or {}).items() if isinstance(s, dict)]
    al = sum(bool(s.get("aligned", True)) and bool(s.get("hindi", "").strip()) for _, _, s in subs)
    check("PASS" if (len(subs), al) == exp[1:] else "WARN", f"{act}: subsections / aligned", f"{len(subs)} / {al} (expected {exp[1]} / {exp[2]})")
    check("PASS" if all(v.get("aligned") for v in S.values()) else "FAIL", f"{act}: all sections aligned=True")
    empty = [n for n, v in S.items() if not (v.get("hindi") or "").strip() or not (v.get("english") or "").strip() or v["hindi"].strip() == "NOT FOUND"]
    check("PASS" if not empty else "FAIL", f"{act}: no empty / NOT FOUND text", str(empty[:10]))
    wc = [n for n, v in S.items() if v.get("hindi_words") != len(v["hindi"].split())]
    check("PASS" if not wc else "WARN", f"{act}: hindi_words matches text", f"{len(wc)} mismatches")

    txt = " ".join(v["hindi"] for v in S.values()); words = txt.split(); dev = sum("ऀ" <= c <= "ॿ" for c in txt)
    lead = 100 * sum(unicodedata.category(w[0]) in ("Mn", "Mc") for w in words) / len(words)
    ima, rep = 1000 * txt.count("ि") / dev, 1000 * txt.count("र्") / dev
    R.update({"words": len(words), "leading_matra_pct": round(lead, 3), "i_matra_per_1k": round(ima, 1), "reph_per_1k": round(rep, 1)})
    check("PASS" if "\x00" not in txt else "FAIL", f"{act}: no NUL characters", f"{txt.count(chr(0))}")
    check("PASS" if "�" not in txt else "FAIL", f"{act}: no replacement characters")
    check("PASS" if lead < 0.2 else "FAIL", f"{act}: words starting with a vowel sign", f"{lead:.2f}% (clean text ~0.0%)")
    check("PASS" if 55 <= ima <= 66 else "FAIL", f"{act}: ि (i-matra) per 1k chars", f"{ima:.1f} (clean BNSS/IEA ≈ 60)")
    check("PASS" if 4.5 <= rep <= 7.5 else "WARN", f"{act}: र् (reph) per 1k chars", f"{rep:.1f} (clean ≈ 6)")
    bad = {w.strip(): len(re.findall(r"(?<![" + DEV + r"])" + re.escape(w.strip()) + r"(?![" + DEV + "])", txt)) for w in KNOWN_BAD}
    bad = {w: n for w, n in bad.items() if n}
    check("PASS" if not bad else "FAIL", f"{act}: known-bad spellings", str(bad) if bad else "none")
    lat = [t for t in re.findall(r"(?<![" + DEV + r"\w(])[A-Za-z][A-Za-z'‘’]*(?![" + DEV + r"\w)])", txt) if not ROMAN.match(t)]
    check("PASS" if not lat else "FAIL", f"{act}: stray Latin tokens in Hindi", f"{len(lat)} {Counter(lat).most_common(5)}")
    sp = len(re.findall(r"[क-ह] [ा-ौं]", txt)) + len(re.findall(r"[ा-ौ] [ंँ]", txt))
    check("PASS" if sp == 0 else "WARN", f"{act}: space before a vowel sign / anusvara", f"{sp}")
    # section number at the start of the Hindi text
    mism = []
    for n, v in (S.items() if act != "IEA" else []):     # IEA Hindi sections carry no leading number
        m = re.search(r"\d+", v["hindi"][:25].translate(DIG))
        if not m or int(m.group(0)) != int(v["section_number"]): mism.append(n)
    if act != "IEA": check("PASS" if not mism else "WARN", f"{act}: Hindi text starts with its own section number", f"{len(mism)} mismatches {mism[:10]}")
    # Hindi / English length ratio: very low ratio = text lost, very high = junk
    ratios = {n: len(v["hindi"].split()) / max(len(v["english"].split()), 1) for n, v in S.items()}
    med = statistics.median(ratios.values())
    out = sorted([n for n, r in ratios.items() if r < 0.55 * med or r > 1.8 * med])
    R["hi_en_word_ratio_median"] = round(med, 2); R["length_ratio_outliers"] = out
    check("PASS" if len(out) <= 0.03 * n_sec else "WARN", f"{act}: Hindi/English length ratio outliers", f"{len(out)} sections (median ratio {med:.2f}): {out[:12]}")
    # page headers / chapter titles / footnotes that leaked into section text
    leak = {
        "English page header (e.g. 'NO. 45 OF 2023')": [n for n, v in S.items() if re.search(r"\bNO\.\s*\d+\s+OF\s+20\d\d\b|THE GAZETTE|\bB\s*HARATIYA\b", v["english"])],
        "English footnote marker (e.g. '20 of 1958.')": [n for n, v in S.items() if re.search(r"\b\d+\s+of\s+(?:19|20)\d\d\.\s", v["english"])],
        "English chapter title inside text": [n for n, v in S.items() if re.search(r"\bCHAPTER\s+[IVXL]+\b", v["english"])],
        "Hindi chapter title inside text (अध्याय N)": [n for n, v in S.items() if re.search(r"(?<!\S)अध्याय\s*[\d०-९]+", v["hindi"][10:])],
    }
    R["text_leaks"] = leak
    for k, lst in leak.items():
        check("PASS" if not lst else "WARN", f"{act}: {k}", f"{len(lst)} sections {lst[:10]}")
    # per-section damage: low i-matra density = still-broken extraction
    low = sorted(n for n, v in S.items() if len(v["hindi"]) > 150 and 1000 * v["hindi"].count("ि") / max(sum("ऀ" <= c <= "ॿ" for c in v["hindi"]), 1) < 30)
    R["low_i_matra_sections"] = low
    check("PASS" if not low else "WARN", f"{act}: sections with very few ि (<30 per 1k)", f"{len(low)} {low[:12]}")

# vocabulary check for BNS against the clean acts
if {"BNS", "BNSS", "IEA"} <= DATA.keys():
    print("\n===== BNS vs clean vocabulary")
    V = Counter(w for a in ("BNSS", "IEA") for v in DATA[a].values() for w in re.findall(r"[" + DEV + "]+", v["hindi"]))
    bw = Counter(w for v in DATA["BNS"].values() for w in re.findall(r"[" + DEV + "]+", v["hindi"]))
    unk = {w: n for w, n in bw.items() if w not in V}; pct = 100 * sum(unk.values()) / sum(bw.values())
    frag = {w: n for w, n in unk.items() if len(w) <= 2}
    REPORT["BNS_unknown_token_pct"] = round(pct, 2); REPORT["BNS_fragment_tokens"] = frag
    check("PASS" if pct < 4 else "WARN", "BNS: tokens not seen in clean BNSS/IEA", f"{pct:.1f}% (many are real BNS-only words; baseline before repair ≈ 30%)")
    check("PASS" if sum(frag.values()) < 100 else "WARN", "BNS: 1–2 character fragments (broken words)", f"{sum(frag.values())} tokens, top {Counter(frag).most_common(6)}")

# originals: English untouched, only allowed text changes
for act, path in (("BNS", A.orig_bns), ("BNSS", A.orig_bnss), ("IEA", A.orig_iea)):
    if not path or act not in DATA: continue
    O = sections(load_tolerant(path)); S = DATA[act]
    chg = [n for n in O if n in S and ws(O[n]["english"]) != ws(S[n]["english"])]
    check("PASS" if set(O) == set(S) else "FAIL", f"{act}: same list of sections as original")
    check("PASS" if not chg else "WARN", f"{act}: English text differs from original (headers / chapter titles removed?)", f"{len(chg)} sections")
    if act == "IEA":
        diff = [n for n in O if ws(O[n]["hindi"]) != ws(S[n]["hindi"])]
        check("PASS" if not diff else "FAIL", "IEA: Hindi text unchanged vs original (whitespace ignored)", f"{len(diff)} sections differ")
    if act == "BNSS":
        lost = {n: len(O[n]["hindi"].split()) - len(S[n]["hindi"].split()) for n in O if len(O[n]["hindi"].split()) != len(S[n]["hindi"].split())}
        big = {n: l for n, l in lost.items() if l > 0}
        REPORT["BNSS_sections_with_words_removed"] = big
        check("WARN" if big else "PASS", "BNSS: sections where words were removed (junk) — verify against PDF", f"{len(big)} sections, {sum(big.values())} tokens")

# QA file
if A.qa:
    print(f"\n===== QA: {A.qa}")
    qa, ok = load_strict(A.qa)
    if ok is not True: check("FAIL", "QA: valid JSON", ok)
    else:
        check("PASS", "QA: valid JSON")
        qs = [dict(q, doc_id=s["doc_id"], act=s["act"]) for s in qa for q in s["questions"]]
        check("PASS" if len(qa) == 1059 else "FAIL", "QA: 1,059 sections", str(len(qa)))
        cnt = Counter((q["act"], q["language"]) for q in qs); REPORT["QA_counts"] = {f"{a}/{l}": n for (a, l), n in cnt.items()}
        print("       counts:", dict(cnt))
        miss = [s["doc_id"] for s in qa if int(s["doc_id"].split("_")[-1]) not in DATA.get(s["act"], {})]
        check("PASS" if not miss else "FAIL", "QA: every doc_id exists in the section files", f"{len(miss)} missing {miss[:5]}")
        bad = defaultdict(list)
        for q in qs:
            S = DATA.get(q["act"])
            if not S: continue
            sec = S[int(q["doc_id"].split("_")[-1])]; lang = "hindi" if q["language"] == "hindi" else "english"
            if ws(q["answer_span"]).lower() not in ws(sec[lang]).lower(): bad[q["act"]].append((q["doc_id"], q["language"]))
        tot_bad = sum(map(len, bad.values())); REPORT["QA_spans_not_verbatim"] = {k: v[:30] for k, v in bad.items()}
        check("PASS" if tot_bad == 0 else "WARN", "QA: answer spans appear word-for-word in their section", f"{tot_bad} do not: " + str({k: len(v) for k, v in bad.items()}))
        hq = [q for q in qs if q["language"] == "hindi"]
        lead = sum(any(unicodedata.category(w[0]) in ("Mn", "Mc") for w in q["question"].split()) for q in hq)
        check("PASS" if lead == 0 else "FAIL", "QA: Hindi questions with broken words", str(lead))
        for lang in ("english", "hindi"):
            g = defaultdict(set)
            for q in qs:
                if q["language"] == lang: g[q["question"]].add(q["doc_id"])
            generic = {t: len(s) for t, s in g.items() if len(s) >= 5}
            nq = sum(1 for q in qs if q["language"] == lang and q["question"] in generic); tot = sum(1 for q in qs if q["language"] == lang)
            REPORT[f"QA_generic_{lang}"] = {"questions": nq, "of": tot, "top": sorted(generic.items(), key=lambda x: -x[1])[:10]}
            check("PASS" if nq == 0 else "FAIL", f"QA: generic {lang} questions (same text for ≥5 sections)", f"{nq}/{tot} = {100*nq/tot:.0f}%")

# optional LaBSE cosine for each pair
if A.labse and {"BNS", "BNSS", "IEA"} <= DATA.keys():
    print("\n===== LaBSE cosine per Hi–En pair")
    from sentence_transformers import SentenceTransformer
    import numpy as np
    m = SentenceTransformer("sentence-transformers/LaBSE"); m.max_seq_length = 256
    for act in ("BNS", "BNSS", "IEA"):
        S = DATA[act]; ids = sorted(S)
        h = m.encode([S[i]["hindi"] for i in ids], normalize_embeddings=True, batch_size=32)
        e = m.encode([S[i]["english"] for i in ids], normalize_embeddings=True, batch_size=32)
        cs = (h * e).sum(1); low = [(i, round(float(c), 3)) for i, c in zip(ids, cs) if c < 0.70]
        REPORT[act]["labse_mean"] = round(float(cs.mean()), 3); REPORT[act]["labse_below_0.70"] = low
        check("PASS" if cs.mean() > 0.84 else "WARN", f"{act}: mean LaBSE cosine", f"{cs.mean():.3f} (paper, damaged BNS: 0.845 BNS / 0.865 BSA / 0.892 BNSS); {len(low)} pairs < 0.70")

print("\n" + "=" * 60)
c = Counter(s for s, _, _ in RES); print("SUMMARY:", dict(c))
for s, n, d in RES:
    if s == "FAIL": print("  FAIL:", n, "—", d)
json.dump({"results": RES, "report": REPORT}, open(A.report or "verify_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("report ->", A.report or "verify_report.json")
