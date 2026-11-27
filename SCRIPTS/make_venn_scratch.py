"""
Build the vocabulary-overlap Venn figure for BharatLex FROM THE CORPUS (nothing hard-coded).

Usage:
    pip install matplotlib matplotlib-venn
    python make_venn_scratch.py /path/to/folder_with_the_three_json_files
    (in a notebook: set INP below, or os.environ['BHARATLEX_INPUT'] = '...')
Outputs: vocab_overlap.png and vocab_overlap.json in the current folder.

Method: for each act and language, take every unique word type (lower-cased, whitespace-split,
punctuation stripped, at least 3 characters, digits-only tokens dropped). Then count how many types
fall in each region of the 3-set Venn diagram and compute pairwise Jaccard.
"""
import sys, os, json, string, itertools
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib_venn import venn3, venn3_circles

# Folder with the three JSON files. In a notebook, just edit the default below (sys.argv holds "-f ..." there).
_args = [a for a in sys.argv[1:] if not a.startswith("-") and os.path.isdir(a)]
INP = _args[0] if _args else os.environ.get("BHARATLEX_INPUT", "/kaggle/input/datasets/sauraviitjapdcl/bharatlex-corpus")
FILES = {"BNS": "bns_aligned_fixed.json", "BSA": "IEA_sections_fixed.json", "BNSS": "BNSS_sections_fixed.json"}
PUNCT = string.punctuation + "।॥“”‘’—–…"

def vocab(texts):
    v = set()
    for t in texts:
        for w in t.lower().split():
            w = w.strip(PUNCT)
            if len(w) >= 3 and not w.isdigit():
                v.add(w)
    return v

# 1. load the aligned sections (same inclusion rule as the experiments)
rows = []
for act, f in FILES.items():
    for v in json.load(open(os.path.join(INP, f), encoding="utf-8")).values():
        if isinstance(v, dict) and v.get("aligned") and v.get("hindi") and v.get("english"):
            rows.append(dict(act=act, hi=v["hindi"], en=v["english"]))
print(len(rows), "sections")

# 2. vocabularies, Jaccard, region counts
res, V = {}, {}
for lang in ("en", "hi"):
    V[lang] = {a: vocab([r[lang] for r in rows if r["act"] == a]) for a in FILES}
    j = lambda a, b: len(V[lang][a] & V[lang][b]) / len(V[lang][a] | V[lang][b])
    res[lang] = {"sizes": {a: len(s) for a, s in V[lang].items()},
                 "jaccard": {f"{a}-{b}": round(j(a, b), 3) for a, b in itertools.combinations(FILES, 2)}}
json.dump(res, open("vocab_overlap.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# 3. figure
cols = ("#7F9CC9", "#EBA77F", "#6FB28F")
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), dpi=300)
for ax, (lang, title) in zip(axs, [("en", "English"), ("hi", "Hindi")]):
    sets = [V[lang]["BNS"], V[lang]["BSA"], V[lang]["BNSS"]]
    v = venn3(sets, set_labels=("BNS", "BSA", "BNSS"), set_colors=cols, alpha=0.55, ax=ax)
    venn3_circles(sets, ax=ax, linewidth=0.8, color="#444")
    for t in v.set_labels: t.set_fontsize(13); t.set_fontweight("bold")
    for t in v.subset_labels:
        if t: t.set_fontsize(11)
    jc = res[lang]["jaccard"]
    ax.set_title(title, fontsize=13, pad=2)
    ax.text(0.5, -0.16, f"Jaccard: BNS–BSA {jc['BNS-BSA']:.3f} | BNS–BNSS {jc['BNS-BNSS']:.3f} | BSA–BNSS {jc['BSA-BNSS']:.3f}",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.5)
fig.suptitle("Vocabulary overlap across the three Bharatiya Sanhitas (unique word types, ≥3 chars)", fontsize=12, y=0.98)
plt.tight_layout(rect=(0, 0, 1, 0.94))
plt.savefig("vocab_overlap.png", bbox_inches="tight", facecolor="white")
print("saved vocab_overlap.png")
