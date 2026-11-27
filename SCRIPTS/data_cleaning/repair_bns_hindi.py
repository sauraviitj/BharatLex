"""
repair_bns_hindi.py — repair the BNS Hindi text damaged during PDF extraction.

What went wrong: the PDF stores some Devanagari marks in *visual* order. The extractor
replaced them with NUL (\x00):
  * the i-matra ि (drawn BEFORE its consonant)  ->  NUL placed before the consonant cluster
        \x00कसी  -> किसी     व्य\x00क्त -> व्यक्ति     \x00जसकी -> जिसकी
  * the reph र् (drawn ABOVE/AFTER its consonant) -> NUL placed after the consonant cluster
        वष\x00   -> वर्ष      काय \x00  -> कार्य
  * vowel signs got detached by a space:  स े -> से,   अपन ेआचरण -> अपने आचरण,   कर,े -> करे,

The NULs mark every damaged position, so the text can be repaired deterministically.
Ambiguous NULs (could be ि or र्) are resolved with a vocabulary built from clean Hindi
text (BNSS + BSA Hindi) when provided; otherwise a positional rule is used.

Usage:
  python repair_bns_hindi.py bns_aligned.json bns_aligned_fixed.json \
         [--vocab BNSS_sections_1_531.json IEA_aligned_sections_1_167.json] \
         [--qa bharatlex_qa_full.json bharatlex_qa_full_fixed.json]
"""
import json, re, sys, argparse, itertools
from collections import Counter

C   = "[क-हक़-य़]़?"                 # consonant (+nukta)
CL  = f"{C}(?:्{C})*"                                  # consonant cluster
MAT = "[ा-ौॢॣ]"                         # dependent vowel signs
MOD = "[ँ-ः]"                                     # candrabindu, anusvara, visarga
DEV_WORD = re.compile(r"[ऀ-ॿ\x00]+")

# ── loading (handles several concatenated JSON objects, like the notebook) ──
def load_any(path):
    raw = open(path, encoding="utf-8").read()
    dec, out, i = json.JSONDecoder(), [], 0
    while i < len(raw):
        ch = raw[i:].lstrip()
        if not ch:
            break
        off = len(raw[i:]) - len(ch)
        try:
            obj, end = dec.raw_decode(ch)
        except json.JSONDecodeError:
            break                      # tolerate trailing junk (e.g. a stray "}")
        out.append(obj)
        i += off + end
    if len(out) == 1:
        return out[0], False
    merged = {}
    for o in out:
        merged.update(o)
    return merged, True

# ── spacing repairs ──
def fix_spacing(t):
    t = re.sub(f"({CL})([,;।])({MAT}{MOD}?)", r"\1\3\2", t)          # कर,े  -> करे,
    t = re.sub(f"({CL})[ \t]+({MAT}{MOD}?)(?=[ऀ-ॿ])", r"\1\2 ", t)  # अपन ेआचरण -> अपने आचरण
    t = re.sub(f"[ \t]+({MAT}{MOD}?)", r"\1", t)                      # स े -> से,  म ें -> में
    t = re.sub(f"({MAT})[ \t]+({MOD})", r"\1\2", t)                     # मे ं -> में
    return t

def merge_any_split(t, vocab):
    """Join ANY two adjacent Devanagari words whose concatenation is a known word while at least one
    piece is not (सके गी -> सकेगी, कू ट -> कूट)."""
    if not vocab:
        return t
    def j(m):
        a, b = m.group(1), m.group(2)
        if a + b in vocab and (a not in vocab or b not in vocab):
            STATS["any_merged"] += 1
            return a + b
        return m.group(0)
    for _ in range(2):
        t = re.sub(r"(?<![\u0900-\u097F])([\u0900-\u097F]+)[ \t]([\u0900-\u097F]+)(?![\u0900-\u097F])", j, t)
    return t

def merge_split_words(t, vocab):
    """Join words split after a vowel sign (प्रकृ ति, के न्द्रीय, सकें गी) when the joined
    form is a known word and the pieces are not."""
    if not vocab:
        return t
    def j(m):
        a, b = m.group(1), m.group(2)
        if a + b in vocab and (a not in vocab or b not in vocab):
            STATS["words_merged"] += 1
            return a + b
        return m.group(0)
    for _ in range(2):
        t = re.sub(r"([\u0900-\u097F]+[\u093e-\u094c\u0901-\u0903])[ \t]+([\u0900-\u097F]+)", j, t)
    return t

# ── NUL repair ──
def options_for_word(w):
    """All readings of a word containing NULs. Each NUL is either ि on the next cluster
    or र् on the previous cluster."""
    parts = w.split("\x00")
    k = len(parts) - 1
    if k == 0:
        return [w]
    if k > 6:
        return [rule_word(w)]
    outs = []
    for combo in itertools.product((0, 1), repeat=k):     # 0 = ि-next, 1 = reph-prev
        ok, segs = True, list(parts)
        for j, kind in enumerate(combo):
            left, right = segs[j], segs[j + 1]
            if kind == 0:
                m = re.match(CL, right)
                if not m or re.match(MAT, right[m.end():m.end() + 1] or " "):
                    ok = False; break
                segs[j + 1] = m.group(0) + "ि" + right[m.end():]
            else:
                m = re.search(f"({CL})({MAT}?{MOD}?)$", left)
                if not m:
                    ok = False; break
                segs[j] = left[:m.start()] + "र्" + m.group(1) + m.group(2)
        if ok:
            outs.append("".join(segs))
    return outs or [w.replace("\x00", "")]

def rule_word(w):
    """Positional fallback: NUL before a bare cluster -> ि ; otherwise -> reph."""
    while "\x00" in w:
        i = w.index("\x00")
        left, right = w[:i], w[i + 1:]
        m = re.match(CL, right)
        if m and not re.match(MAT, right[m.end():m.end() + 1] or " "):
            w = left + m.group(0) + "ि" + right[m.end():]
        else:
            mm = re.search(f"({CL})({MAT}?{MOD}?)$", left)
            w = (left[:mm.start()] + "र्" + mm.group(1) + mm.group(2) + right) if mm else left + right
    return w

# Leftovers that the NUL rule cannot recover (checked in context against the BNS text).
POST = [(r"र्संहता", "संहिता"), (r"जुमानिे\s*का", "जुर्माने का"), (r"जुमानिे\s*से", "जुर्माने से"),
        (r"जुमानिे", "जुर्माने"), (r"दष्प्रुेरण", "दुष्प्रेरण"), (r"दष्प्रुेरक", "दुष्प्रेरक"),
        (r"वष\s+तिक", "वर्ष तक"), (r"सिेकम", "से कम"), (r"दसू\s*री", "दूसरी"),
        (r"कू\s+ट(?=कर|कृ)", "कूट"), (r"टकृ\s*त", "टकृत"), (r"करसेंी", "करेंसी"),
        (r"करगेा", "करेगा"), (r"निवाचिन", "निर्वाचन"), (r"परतंु", "परंतु"),
        (r"(?<![\u0900-\u097F])वष(?![\u0900-\u097F])", "वर्ष"),
        (r"(?<![\u0900-\u097F])काय(?![\u0900-\u097F])", "कार्य")]
POST = [(re.compile(a), b) for a, b in POST]
def post(t):
    t = re.sub(r"(?<=[\u0900-\u097F]) ([\u0902\u0901\u094d])", r"\1", t)     # "पश्चात ्" "स्वय ं"
    for a, b in POST:
        t = a.sub(b, t)
    return t

STATS = Counter()

def repair(text, vocab=None):
    if not text:
        return text
    # a reph NUL separated from its word by spaces: "वष \x00 से" -> "वष\x00 से"
    t = re.sub(r"([ऀ-ॿ])[ \t]+\x00(?=[\s\-–,;।]|$)", lambda m: m.group(1) + "\x00", text)
    def fix(m):
        w = m.group(0)
        if "\x00" not in w:
            return w
        STATS["words_with_nul"] += 1
        opts = options_for_word(w)
        if vocab:
            known = [(vocab[o], o) for o in opts if o in vocab]
            if known:
                STATS["resolved_by_vocab"] += 1
                return max(known)[1]
        STATS["resolved_by_rule"] += 1
        return rule_word(w)
    t = DEV_WORD.sub(fix, t)
    t = t.replace("\x00", "")
    return post(merge_any_split(merge_split_words(fix_spacing(t), vocab), vocab))

def build_vocab(paths):
    v = Counter()
    for p in paths:
        data, _ = load_any(p)
        for e in data.values():
            if isinstance(e, dict):
                v.update(DEV_WORD.findall((e.get("hindi") or "").replace("\x00", "")))
    return v

def walk(obj, fn):
    """Apply fn to every 'hindi' string in nested dicts."""
    if isinstance(obj, dict):
        for k, val in obj.items():
            if k == "hindi" and isinstance(val, str):
                obj[k] = fn(val)
            else:
                walk(val, fn)
    elif isinstance(obj, list):
        for x in obj:
            walk(x, fn)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--vocab", nargs="*", default=[])
    ap.add_argument("--qa", nargs=2, metavar=("QA_IN", "QA_OUT"))
    a = ap.parse_args()

    vocab = build_vocab(a.vocab) if a.vocab else None
    if vocab:
        print(f"vocabulary: {len(vocab)} word types from {a.vocab}")
    data, _ = load_any(a.src)
    before = json.dumps(data, ensure_ascii=False)

    # map damaged-word-with-NULs-removed -> repaired word, to fix QA text later
    word_map = Counter()
    for e in data.values():
        if isinstance(e, dict) and e.get("hindi"):
            for w in DEV_WORD.findall(e["hindi"]):
                if "\x00" in w:
                    word_map[(w.replace("\x00", ""), repair(w, vocab))] += 1
    clean_words = Counter()
    for e in data.values():
        if isinstance(e, dict) and e.get("hindi"):
            clean_words.update(w for w in DEV_WORD.findall(e["hindi"]) if "\x00" not in w)
    walk(data, lambda s: repair(s, vocab))
    json.dump(data, open(a.dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {a.dst}; NULs before: {before.count(chr(0))}, "
          f"after: {json.dumps(data, ensure_ascii=False).count(chr(0))}")
    print(dict(STATS))

    if a.qa:
        # most frequent repair for each stripped damaged word (skip words that are valid as-is)
        best = {}
        for (stripped, fixed), n in word_map.most_common():
            valid = clean_words[stripped] >= 2 or (vocab and stripped in vocab)
            if stripped != fixed and stripped not in best and not valid:
                best[stripped] = fixed
        qa = json.load(open(a.qa[0], encoding="utf-8"))
        changed = 0
        def fix_qa(s):
            nonlocal changed
            out = DEV_WORD.sub(lambda m: best.get(m.group(0), m.group(0)), s)
            out = post(merge_any_split(merge_split_words(fix_spacing(out), vocab), vocab))
            changed += out != s
            return out
        for sec in qa:
            if sec.get("act") != "BNS":
                continue
            for q in sec.get("questions", []):
                if q.get("language") == "hindi":
                    q["question"] = fix_qa(q["question"])
                    q["answer_span"] = fix_qa(q["answer_span"])
        json.dump(qa, open(a.qa[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"QA: {changed} BNS Hindi question/span strings repaired -> {a.qa[1]}")

if __name__ == "__main__":
    main()
