"""repair_spans.py — make every answer span a verbatim substring of its (cleaned) section again.
Spans extracted earlier still carried page-number remnants ('an 15 offender', '... offence, 18 NO').
1) drop trailing page-number / partial-header remnants, 2) drop stray 1-3 digit page numbers inside,
3) otherwise take the best-matching window of the section (word-level, >=0.9 similarity).
Usage: python repair_spans.py DIR   (reads DIR/*_fixed.json + QA, rewrites the QA file)"""
import json, re, sys, difflib
from collections import Counter
d = sys.argv[1]
ws = lambda t: re.sub(r"\s+", " ", t).strip()
S = {}
for f, a in (("bns_aligned_fixed.json", "BNS"), ("BNSS_sections_fixed.json", "BNSS"), ("IEA_sections_fixed.json", "IEA")):
    for v in json.load(open(f"{d}/{f}", encoding="utf-8")).values():
        if isinstance(v, dict): S[f"{a}_sec_{v['section_number']}"] = {"english": ws(v["english"]), "hindi": ws(v["hindi"])}
qa = json.load(open(f"{d}/bharatlex_qa_full_fixed.json", encoding="utf-8")); st = Counter()
TAIL = re.compile(r"\s*\d{1,3}\s*(?:NO\.?(?:\s*\d+(?:\s+OF(?:\s+\d{4})?)?)?)?\s*$|\s*NO\.?(?:\s*\d+(?:\s+OF(?:\s+\d{4})?)?)?\s*$")
for s in qa:
    for q in s["questions"]:
        k = "hindi" if q["language"] == "hindi" else "english"; sec = S[s["doc_id"]][k]; sp = ws(q["answer_span"])
        if sp in sec: st["ok"] += 1; continue
        c = TAIL.sub("", sp)
        if c and c in sec: q["answer_span"] = c; st["tail_removed"] += 1; continue
        c2 = ws(re.sub(r"(?<=\S) \d{1,3} (?=\S)", " ", c))
        if c2 and c2 in sec: q["answer_span"] = c2; st["page_number_removed"] += 1; continue
        sw, tw = c2.split(), sec.split()
        if len(sw) < 4: st["unfixable"] += 1; q["_span_check"] = "not_verbatim"; continue
        best, bi, bl = 0, 0, 0
        for L in {len(sw) - 1, len(sw), len(sw) + 1}:
            for i in range(0, max(len(tw) - L + 1, 1)):
                if tw[i] != sw[0] and tw[min(i + L - 1, len(tw) - 1)] != sw[-1] and tw[i:i + 1] != sw[1:2]: continue
                r = difflib.SequenceMatcher(None, sw, tw[i:i + L], autojunk=False).ratio()
                if r > best: best, bi, bl = r, i, L
        if best >= 0.9:
            q["answer_span"] = " ".join(tw[bi:bi + bl]); st["fuzzy_matched"] += 1
        else:
            q["_span_check"] = "not_verbatim"; st["unfixable"] += 1
json.dump(qa, open(f"{d}/bharatlex_qa_full_fixed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(dict(st))
