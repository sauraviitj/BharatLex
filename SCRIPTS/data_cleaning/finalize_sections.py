"""finalize_sections.py — produce the three clean section files.
  BNS : NUL repair + split-word merge + Latin-noise removal   (repair_bns_hindi.py)
  BNSS: द्व / कृत्यों / सौंपे fixes + Latin-noise removal       (fix_bnss_hindi.py)
  IEA : rewritten as valid JSON (stray trailing '}' dropped); text untouched
hindi_words is recomputed. A report lists every section where noise was removed, so it can be checked
against the Gazette PDF.
Usage: python finalize_sections.py BNS.json BNSS.json IEA.json OUT_DIR --vocab-from-clean"""
import json, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repair_bns_hindi as R
import fix_bnss_hindi as F
from collections import Counter

bns_p, bnss_p, iea_p, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
ROMAN = re.compile(r"^(?:i{1,3}|iv|v|vi{0,3}|ix|x)$", re.I)
LATIN = re.compile(r"(?<![ऀ-ॿ\w(])[A-Za-z][A-Za-z'‘’]*(?![ऀ-ॿ\w)])")
NOISE = Counter(); NOISE_SECS = {}

def strip_noise(t, tag):
    def r(m):
        if ROMAN.match(m.group(0)):
            return m.group(0)
        NOISE[tag] += 1; NOISE_SECS.setdefault(tag, Counter())
        return ""
    new = LATIN.sub(r, t)
    new = re.sub(r"[ \t]{2,}", " ", new)
    return new

def words(d):
    for v in d.values():
        if isinstance(v, dict) and isinstance(v.get("hindi"), str):
            v["hindi_words"] = len(v["hindi"].split())

# 1. BNSS first (it is part of the vocabulary that guides the BNS repair)
bnss = F.load_any(bnss_p); F.walk(bnss)
noisy = {}
for k, v in bnss.items():
    if isinstance(v, dict):
        before = v["hindi"]; v["hindi"] = strip_noise(before, "BNSS")
        if v["hindi"] != before: noisy[f"BNSS_sec_{v['section_number']}"] = len(before.split()) - len(v["hindi"].split())
        for sub in (v.get("subsections") or {}).values():
            if isinstance(sub, dict) and isinstance(sub.get("hindi"), str):
                sub["hindi"] = strip_noise(sub["hindi"], "BNSS")
words(bnss)
json.dump(bnss, open(f"{out}/BNSS_sections_fixed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 2. IEA: valid JSON, text untouched
iea = R.load_any(iea_p)[0]
words(iea)
json.dump(iea, open(f"{out}/IEA_sections_fixed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# 3. BNS with vocabulary from the clean BNSS + IEA
tmp = f"{out}/_vocab_bnss.json"; json.dump(bnss, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
vocab = R.build_vocab([tmp, f"{out}/IEA_sections_fixed.json"]); os.remove(tmp)
bns, _ = R.load_any(bns_p)
R.walk(bns, lambda s: strip_noise(R.repair(s, vocab), "BNS"))
words(bns)
json.dump(bns, open(f"{out}/bns_aligned_fixed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

json.dump({"noise_tokens_removed": dict(NOISE), "bnss_sections_with_noise_removed(words_lost)": noisy,
           "repair_stats": dict(R.STATS)}, open(f"{out}/cleaning_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("noise tokens removed:", dict(NOISE)); print("BNSS sections to check against PDF:", len(noisy)); print(dict(R.STATS))
