"""strip_headers.py — remove PDF page headers, page numbers and chapter titles that leaked into the text.
  English BNS : '<page no>\\nNO. 45 OF 2023 BHARATIYA NYAYA SANHITA, 2023 25th December, 2023'
  Hindi   BNS : '<page no>\\nभारतीय न्याय संहिता, 2023 (2023 का अधिनियम संख्यांक 45) [25 दिसम्बर, 2023]'
  Chapter titles ('CHAPTER II OF PUNISHMENTS', 'अध्याय 2 दण्डों के विषय में') at the end of a section
  (or, for IEA, at the start of the first section of a chapter).
Usage: python strip_headers.py IN_DIR OUT_DIR   (IN_DIR = output of finalize_sections.py + QA file)"""
import json, re, sys, os
from collections import Counter
D = r"[\d०-९]"
EN_HDR = re.compile(r"(?:\n[ \t]*\d{1,3}[ \t]*)?\n?[ \t]*NO\.\s*\d+\s+OF\s+\d{4}\s+BHARATIYA\s+NYAYA\s+SANHITA,\s*\d{4}\s+\d+\s*(?:st|nd|rd|th)?\s*December,\s*\d{4}[ \t]*\n?")
HI_HDR = re.compile(r"(?:\n[ \t]*" + D + r"{1,3}[ \t]*)?\n?[ \t]*भारतीय\s+न्याय\s+संहिता,\s*" + D + r"+\s*\(\s*" + D + r"+\s+का\s+अधिनियम\s+संख्यांक\s*" + D + r"+\s*\)\s*(?:\[[^\]\n]*\])?[ \t]*\n?")
EN_CH_END = re.compile(r"[\s]*\bCHAPTER\s+[IVXL]+\b(?:(?!\.\s).){0,300}$", re.S)
HI_CH_END = re.compile(r"(?:(?<=[।\.\)\"”])|(?<=\n))\s*अध्याय\s*" + D + r"+\b[^।\n]*(?:\n[^।\n]*){0,2}$")
EN_CH_START = re.compile(r"^\s*CHAPTER\s+[IVXL]+\s+(?:(?!\d+\.\s).){3,200}?(?=\b%d\.\s)", re.S)
C = Counter()

def clean(t, lang, secno=None, tag=""):
    if not t: return t
    o = t
    t = (EN_HDR if lang == "en" else HI_HDR).sub("\n", t); C[tag + "headers"] += (t != o)
    o2 = t
    if lang == "en":
        if secno is not None:
            t = re.sub(r"^\s*CHAPTER\s+[IVXL]+\s+(?:(?!\b%d\.\s).){3,200}?(?=\b%d\.\s)" % (secno, secno), "", t, flags=re.S)
        m = EN_CH_END.search(t)
        if m and len(m.group(0).split()) <= 30:
            t = t[:m.start()]
    else:
        m = HI_CH_END.search(t)
        if m and len(m.group(0).split()) <= 25: t = t[:m.start()]
    C[tag + "chapter_titles"] += (t != o2)
    t = re.sub(r"[ \t]{2,}", " ", t); t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

def walk_sec(d, tag):
    for v in d.values():
        if not isinstance(v, dict) or "section_number" not in v: continue
        n = int(v["section_number"])
        v["english"] = clean(v["english"], "en", n, tag); v["hindi"] = clean(v["hindi"], "hi", n, tag)
        v["english_words"] = len(v["english"].split()); v["hindi_words"] = len(v["hindi"].split())
        for s in (v.get("subsections") or {}).values():
            if isinstance(s, dict):
                for k, lg in (("english", "en"), ("hindi", "hi")):
                    if isinstance(s.get(k), str): s[k] = clean(s[k], lg, None, tag)

if __name__ == "__main__":
    src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
    for f, tag in (("bns_aligned_fixed.json", "BNS "), ("BNSS_sections_fixed.json", "BNSS "), ("IEA_sections_fixed.json", "IEA ")):
        d = json.load(open(f"{src}/{f}", encoding="utf-8")); walk_sec(d, tag)
        json.dump(d, open(f"{dst}/{f}", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    qa = json.load(open(f"{src}/bharatlex_qa_full_fixed.json", encoding="utf-8"))
    for s in qa:
        for q in s["questions"]:
            lg = "hi" if q["language"] == "hindi" else "en"
            q["answer_span"] = clean(q["answer_span"], lg, None, "QA "); q["question"] = clean(q["question"], lg, None, "QA ")
    json.dump(qa, open(f"{dst}/bharatlex_qa_full_fixed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(dict(C))
