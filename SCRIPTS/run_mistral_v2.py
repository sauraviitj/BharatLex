"""
Mistral-7B-Instruct-v0.2 judge for BharatLex (standalone, batched). Default: 4-bit (needs bitsandbytes); BHARATLEX_QUANT=fp16 for full precision.
Loads the model in fp16 and lets accelerate spread it over ALL visible GPUs (2 x T4 fits entirely on GPU).
With a single 16 GB GPU, the last ~1.5 GB of layers spill to CPU RAM; that is slow per step, so sections are
processed in BATCHES (BHARATLEX_BATCH, default 8) to amortise the transfer.
Writes judge_mistral.jsonl, resumes if interrupted.

    import os
    os.environ["BHARATLEX_INPUT"] = "/kaggle/input/<your-dataset>"
    os.environ["BHARATLEX_OUT"]   = "/kaggle/working/alignment"
    # os.environ["BHARATLEX_LIMIT"] = "8"      # quick test first
    !python run_mistral_nobnb.py
"""
import os, json
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

INP = os.environ.get("BHARATLEX_INPUT", "/kaggle/input/bharatlex-final")
OUT = os.environ.get("BHARATLEX_OUT", "/kaggle/working/alignment")
LIMIT = int(os.environ.get("BHARATLEX_LIMIT", "0")) or None
BATCH = int(os.environ.get("BHARATLEX_BATCH", "1"))
QUANT = os.environ.get("BHARATLEX_QUANT", "fp16")
MODEL = os.environ.get("BHARATLEX_JUDGE_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
NAME = os.environ.get("BHARATLEX_JUDGE_NAME", "mistral")   # output file: judge_<NAME>.jsonl
os.makedirs(OUT, exist_ok=True)
PATH = f"{OUT}/judge_{NAME}.jsonl"
FILES = {"BNS": "bns_aligned_fixed.json", "BSA": "IEA_sections_fixed.json", "BNSS": "BNSS_sections_fixed.json"}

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
GEN = dict(do_sample=True, temperature=0.1, top_p=0.9, repetition_penalty=1.1, max_new_tokens=120)
cut = lambda t, n=250: " ".join(t.split()[:n])

import re, gc
def extract_json(text):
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
def parse_verdict(text):
    o = extract_json(text)
    if o and "score" in o:
        try:
            s = int(round(float(o["score"])))
            if 1 <= s <= 5:
                return dict(score=s, verdict=str(o.get("verdict", "")).upper(), confidence=str(o.get("confidence", "")).upper(),
                            reasoning=str(o.get("reasoning", ""))[:300])
        except Exception: pass
    m = re.search(r'"?score"?\s*[:=]\s*"?([1-5])\b', text)
    if m:
        v = re.search(r'"?verdict"?\s*[:=]\s*"?(ALIGNED|PARTIAL|MISALIGNED)', text, re.I)
        c = re.search(r'"?confidence"?\s*[:=]\s*"?(HIGH|MEDIUM|LOW)', text, re.I)
        return dict(score=int(m.group(1)), verdict=(v.group(1).upper() if v else ""), confidence=(c.group(1).upper() if c else ""), reasoning="")

rows = []
for act, f in FILES.items():
    for v in json.load(open(os.path.join(INP, f), encoding="utf-8")).values():
        if isinstance(v, dict) and v.get("aligned") and v.get("hindi") and v.get("english"):
            rows.append(dict(id=f"{act}_sec_{v['section_number']}", hi=v["hindi"], en=v["english"]))
done = {json.loads(l)["id"] for l in open(PATH, encoding="utf-8")} if os.path.exists(PATH) else set()
todo = [r for r in (rows[:LIMIT] if LIMIT else rows) if r["id"] not in done]
print(f"{len(rows)} sections, {len(done)} done, {len(todo)} to do", flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token
tok.padding_side = "left"                      # required for batched generation with a decoder-only model
n_gpu = torch.cuda.device_count()
import gc; gc.collect(); torch.cuda.empty_cache()
print("GPU memory already used (MiB):", [torch.cuda.memory_allocated(i)//2**20 for i in range(n_gpu)], flush=True)
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)], flush=True)
max_memory = {i: ("9GiB" if n_gpu > 1 else "13GiB") for i in range(n_gpu)}          # leave headroom for the KV cache and activations
max_memory["cpu"] = "26GiB"                              # used only if the GPUs cannot hold all layers
if QUANT == "4bit":
    # 4-bit weights are ~4.5 GB, so the whole model sits on one T4 with ~9 GB left for the long Hindi prompts.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", torch_dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                               bnb_4bit_quant_type="nf4")).eval()
else:   # fp16: only sensible with 2 GPUs (a single T4 spills to CPU and becomes far too slow)
    if n_gpu > 1:     # explicit half/half split: avoids the big pre-allocation that "auto" does on GPU 0
        from transformers import AutoConfig
        L = AutoConfig.from_pretrained(MODEL).num_hidden_layers
        dmap = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
        for k in range(L): dmap[f"model.layers.{k}"] = 0 if k < L // 2 else 1
    else:
        dmap = "auto"
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map=dmap, max_memory=None if n_gpu > 1 else max_memory,
                                                 torch_dtype=torch.float16, attn_implementation="sdpa").eval()
print("layers on CPU:", sum(1 for v in getattr(model, "hf_device_map", {}).values() if v == "cpu"), flush=True)

MAXTOK = int(os.environ.get("BHARATLEX_MAXTOK", "1800"))   # per-provision token cap (Mistral splits Hindi into very many tokens)
def tcut(t):
    ids = tok(cut(t), add_special_tokens=False)["input_ids"]
    return tok.decode(ids[:MAXTOK]) if len(ids) > MAXTOK else cut(t)

def prompt(r):
    user = f"Hindi provision:\n{tcut(r['hi'])}\n\nEnglish provision:\n{tcut(r['en'])}"
    try:      # models with a system role (Qwen, ...)
        return tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True)
    except Exception:   # Mistral v0.2 has no system role: put the instruction at the start of the user turn
        return tok.apply_chat_template([{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user}],
                                       tokenize=False, add_generation_prompt=True)

def run(chunk):
    enc = tok([prompt(r) for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, pad_token_id=tok.eos_token_id, **GEN)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]

with open(PATH, "a", encoding="utf-8") as f:
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        try:
            replies = run(chunk)
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            replies = []
            for r in chunk:                                  # retry one by one
                try: replies += run([r])
                except torch.cuda.OutOfMemoryError:
                    gc.collect(); torch.cuda.empty_cache(); replies.append("OOM")
        for r, reply in zip(chunk, replies):
            f.write(json.dumps(dict(id=r["id"], raw=reply, parsed=parse_verdict(reply)), ensure_ascii=False) + "\n")
        f.flush(); gc.collect(); torch.cuda.empty_cache()
        print(f"{min(i + BATCH, len(todo))}/{len(todo)}", flush=True)
print("done ->", PATH)
