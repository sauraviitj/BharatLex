"""fix_bnss_hindi.py — safe, word-level fixes for the BNSS Hindi text.
Usage: python fix_bnss_hindi.py BNSS_sections_1_531.json BNSS_sections_fixed.json [QA_in QA_out]
Only whole-word replacements known to be extraction errors (halant lost in द्व, lost nasal marks)."""
import json, re, sys
FIX = {"दवारा": "द्वारा", "दवितीय": "द्वितीय", "दवार": "द्वार", "दविभाषिए": "द्विभाषिए",
       "कृत्यो": "कृत्यों", "सपे": "सौंपे"}
PAT = re.compile(r"(?<![ऀ-ॿ])(" + "|".join(map(re.escape, FIX)) + r")(?![ऀ-ॿ])")
N = {k: 0 for k in FIX}
def fx(s):
    def r(m):
        N[m.group(1)] += 1
        return FIX[m.group(1)]
    return PAT.sub(r, s)
def load_any(p):
    raw = open(p, encoding="utf-8").read(); dec = json.JSONDecoder(); d = {}; i = 0
    while i < len(raw):
        ch = raw[i:].lstrip()
        if not ch: break
        off = len(raw[i:]) - len(ch)
        try: o, e = dec.raw_decode(ch)
        except json.JSONDecodeError: break
        d.update(o); i += off + e
    return d
def walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "hindi" and isinstance(v, str): o[k] = fx(v)
            else: walk(v)
    elif isinstance(o, list):
        for x in o: walk(x)
def main():
    global d
    d = load_any(sys.argv[1]); walk(d)
    json.dump(d, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("replacements:", N)
    if len(sys.argv) == 5:
        qa = json.load(open(sys.argv[3], encoding="utf-8")); c = 0
        for s in qa:
            if s.get("act") == "BNSS":
                for q in s["questions"]:
                    if q["language"] == "hindi":
                        a, b = fx(q["question"]), fx(q["answer_span"]); c += (a != q["question"]) + (b != q["answer_span"])
                        q["question"], q["answer_span"] = a, b
        json.dump(qa, open(sys.argv[4], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("QA strings changed:", c)

if __name__ == '__main__':
    main()
