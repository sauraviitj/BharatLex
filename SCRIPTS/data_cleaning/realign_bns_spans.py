"""realign_bns_spans.py — rebuild BNS Hindi answer spans from the ORIGINAL damaged section text
(which still has the NUL markers), so that each span is repaired in context and stays a verbatim
substring of the repaired section.
Usage: python realign_bns_spans.py bns_aligned.json(original) bns_aligned_fixed.json qa_in qa_out --vocab BNSS.json IEA.json"""
import json, re, sys
import repair_bns_hindi as R
src, fixed, qa_in, qa_out = sys.argv[1:5]
vocab = R.build_vocab(sys.argv[6:]) if len(sys.argv) > 6 and sys.argv[5] == "--vocab" else None
orig, _ = R.load_any(src); fx, _ = R.load_any(fixed)
by = lambda d: {f"BNS_sec_{v['section_number']}": v for v in d.values() if isinstance(v, dict)}
O, F = by(orig), by(fx)
ws = lambda t: re.sub(r"\s+", " ", t).strip()
def collapse(raw):
    chars, idx, prev_space = [], [], False
    for i, c in enumerate(raw):
        if c == "\x00": continue
        if c.isspace():
            if prev_space or not chars: continue
            chars.append(" "); idx.append(i); prev_space = True
        else:
            chars.append(c); idx.append(i); prev_space = False
    return "".join(chars), idx
qa = json.load(open(qa_in, encoding="utf-8")); st = {"ok": 0, "located_but_not_verbatim": 0, "not_located": 0}
for s in qa:
    if s["act"] != "BNS": continue
    raw = O[s["doc_id"]]["hindi"]; text, idx = collapse(raw); fixed_norm = ws(F[s["doc_id"]]["hindi"])
    for q in s["questions"]:
        if q["language"] != "hindi": continue
        sp = ws(q["answer_span"]); p = text.find(sp)
        if p < 0 or not sp:
            st["not_located"] += 1; continue
        a, b = idx[p], idx[p + len(sp) - 1] + 1
        while a > 0 and raw[a - 1] == "\x00": a -= 1
        while b < len(raw) and raw[b] == "\x00": b += 1
        new = ws(R.repair(raw[a:b], vocab))
        if new in fixed_norm: q["answer_span"] = new; st["ok"] += 1
        else:
            st["located_but_not_verbatim"] += 1; q["answer_span"] = new; q["_span_check"] = "not_verbatim"
json.dump(qa, open(qa_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(st)
