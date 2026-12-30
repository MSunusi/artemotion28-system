# =====================================================================================
#  Author: Sunusi Ibrahim Muhammad  (https://github.com/MSunusi)
#  License: MIT -- see LICENSE.  Paper: HausaNLP at SemEval-2027 Task 12 (see README / CITATION.cff)
# =====================================================================================
#  ArtEmotion-28 (SemEval-2027 Task 12) -- COMPLETE PIPELINE v4 FOR ST1 + ST2 + ST3
#  v4: (1) JOB_SET splits the ST1 training between machines that run AT THE SAME TIME:
#          "kaggle" = more encoder members (T4), "gcp" = a LoRA-fine-tuned multilingual LLM (L4 / A100),
#          "merge"  = no training: combine the zips of both runs and build the final submission;
#      (2) LLM classifier jobs (LoRA adapters, last-token pooling, gradient checkpointing);
#      (3) RESUME_ZIP accepts several zips.
#  v3: (1) the multimodal weight (beta, gamma) is chosen on the holdout UNDER A SIMULATED DECOY TEST, so the
#          multimodal run passes the organizers' McNemar check (v2 failed it: p = 0.36);
#      (2) the ST1 image expert is a 3-seed average, and its image features (CLIP, SigLIP or both) are
#          chosen jointly with beta/gamma;
#      (3) RESUME_ZIP: re-use the fine-tuned encoders of an earlier run (its ALL_RESULTS.zip) -> no retraining;
#      (4) new encoder jobs: a second mE5 seed, mE5-large-instruct, a second AfroXLMR-76L seed.
#  v2: 6-model encoder ensemble (XLM-R-large, AfroXLMR-large, AfroXLMR-76L, mE5-large, BGE-M3) with
#      layer-wise LR decay; CLIP-L/14 + SigLIP image features; confidence-gated image prior;
#      ST3 within-painting low-rank + nearest-neighbour models; ST2 residual transfer + boosted trees.
#  One cell for Kaggle (GPU T4 x2, Internet ON).  Also runs as a script on GCP:
#      python artemotion_pipeline.py
#
#  WHAT IT DOES (each STEP is marked below with a big banner):
#   STEP 0  Config               -> the only place you need to edit
#   STEP 1  Setup                -> clone the task data repository, check GPUs, check libraries
#   STEP 2  Image features       -> CLIP ViT-L/14 (ours) + CLIP ViT-B/32 (baseline) for the 1,658 paintings
#   STEP 3  ST1 TRAINING         -> full fine-tuning of 2 large multilingual encoders, ONE PER GPU, in parallel
#                                   (runs in the background while STEP 4-5 run on the CPU)
#   STEP 4  ST3                  -> image x language model, chosen by 5-fold painting-grouped CV
#   STEP 5  ST2                  -> source share + image-predicted source/target positivity + language effects
#   STEP 6  ST1 assembly         -> ensemble, class-bias tuning, image "product of experts" for the multimodal run
#   STEP 7  Results + zips       -> /kaggle/working/submissions/*.zip  and  /kaggle/working/ALL_RESULTS.zip
#
#  EVALUATION: everything is tuned on a painting-level HOLDOUT carved out of `train`.
#  The `val` split (= the official dev set) is only used for REPORTING, so dev scores are unbiased.
# =====================================================================================
import os, sys, json, time, math, random, shutil, zipfile, subprocess, threading, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
from pathlib import Path

T_START = time.time()
def log(msg):
    print(f"[{(time.time()-T_START)/60:7.1f} min] {msg}", flush=True)

# =====================================================================================
# STEP 0 -- CONFIG  (edit here)
# =====================================================================================
ON_KAGGLE = Path("/kaggle/working").exists()
CFG = dict(
    REPO_URL="https://github.com/artemotion-28/artemotion-28.git",  # official task data (or your fork of it)
    WORK="/kaggle/working" if ON_KAGGLE else str(Path.cwd() / "arte_work"),   # everything saved here
    REPO_DIR="/tmp/artemotion-28",       # repo clone (kept out of the Kaggle output folder)
    FINAL_MODE=False,     # False = Development phase (train on train, report on val)
                          # True  = Evaluation phase (train on train+val; val score is then NOT meaningful)
    RUN_ST1=True,         # False = skip GPU training (e.g. 10-16 Jan: only ST3 is due)
    # ---- ST1 text encoders: one job per GPU, run in parallel; jobs queue if there are fewer GPUs ----
    # Each job is ~60-70 min on a T4. 6 jobs on 2 GPUs = 3 rounds (~3.5 h).
    JOB_SET="default",    # "default" | "kaggle" | "gcp" | "merge"  (see JOB_SETS below)
    RESUME_ZIP=None,      # ALL_RESULTS.zip of earlier runs (one path or a list): their finished encoders are re-used
                          # (jobs with the same name are not trained again)
    TRAIN_NEW_ENCODERS=True,   # False + RESUME_ZIP = quick fix: no text training at all, only the new assembly
    TEXT_JOBS=[
        # --- the 4 strongest encoders of Exp. 3 (skipped automatically when RESUME_ZIP holds them) ---
        dict(name="afroxlmr_large_s42", model="Davlan/afro-xlmr-large", lr=1.5e-5, seed=42,
             fallback=dict(name="xlmr_large_s1", model="xlm-roberta-large", lr=1.5e-5, seed=1)),
        dict(name="me5_large_s42", model="intfloat/multilingual-e5-large", lr=1.5e-5, seed=42,
             fallback=dict(name="xlmr_large_s2", model="xlm-roberta-large", lr=1.5e-5, seed=2)),
        dict(name="afroxlmr76_s7", model="Davlan/afro-xlmr-large-76L", lr=1.5e-5, seed=7,
             fallback=dict(name="afroxlmr_large_s7", model="Davlan/afro-xlmr-large", lr=1.5e-5, seed=7)),
        dict(name="bge_m3_s42", model="BAAI/bge-m3", lr=1.5e-5, seed=42,
             fallback=dict(name="xlmr_large_s3", model="xlm-roberta-large", lr=1.5e-5, seed=3)),
        # --- new in v3: more members of the two best families (mE5 0.568, AfroXLMR-76L 0.555 dev) ---
        dict(name="me5_large_s1", model="intfloat/multilingual-e5-large", lr=1.5e-5, seed=1),
        dict(name="me5_large_instruct_s42", model="intfloat/multilingual-e5-large-instruct", lr=1.5e-5, seed=42,
             fallback=dict(name="me5_large_s2", model="intfloat/multilingual-e5-large", lr=1.5e-5, seed=2)),
        dict(name="afroxlmr76_s1", model="Davlan/afro-xlmr-large-76L", lr=1.5e-5, seed=1),
    ],
    # ---- ST1 multimodal run: decoy-safe selection (see STEP 6) ----
    DECOY_P_TARGET=1e-3,      # simulated decoy test on the holdout must give p below this (organizers use 0.05)
    DECOY_DRAWS=5,            # independent decoy draws; the WORST p over the draws must pass
    IMG_EXPERT_SEEDS=3,       # the ST1 image expert is averaged over this many seeds
    LLRD=0.9,                 # layer-wise LR decay: top layer gets lr, each layer below x0.9
    EXTRA_ST1_CSV=None,       # optional extra labelled captions (e.g. ArtEmis / original ArtELingo), a CSV with
                              # columns language, caption, emotion[, painting]; val and test paintings are removed
    EXTRA_CAP_PER_LANG=20000, # cap per language so English/Arabic/Chinese do not swamp the others
    EPOCHS=3,                 # 3 epochs of ~143k captions
    BATCH=32,
    MAX_LEN=128,              # dynamic padding, so long limit costs nothing for short captions
    EVALS_PER_EPOCH=2,        # holdout evaluation (checkpoint selection) twice per epoch
    LABEL_SMOOTHING=0.05,
    FREEZE_WORD_EMB=True,     # freezes the 250k-token embedding matrix: -4 GB optimizer memory, faster
    SAVE_MODELS=True,         # save best fine-tuned weights (fp16, ~1.1 GB each) -> needed if organizers ask
    JOB_TIME_BUDGET_MIN=330,  # hard stop per training job (best checkpoint so far is kept)
    MAX_TOTAL_HOURS=11.0,     # Kaggle sessions die at 12 h
    HOLDOUT_FRAC=0.06,        # share of training PAINTINGS held out for tuning
    IMAGE_MODELS=[("clip_l14", "openai/clip-vit-large-patch14"),         # frozen feature extractors;
                  ("siglip_so400m", "google/siglip-so400m-patch14-384")], # features are concatenated
    CLIP_BASELINE="openai/clip-vit-base-patch32",
    MAX_TRAIN_ROWS=None,      # e.g. 3000 for a quick smoke test
    CPU_THREADS=2,            # CPU threads for STEP 4-5 while GPUs train
    COLLAPSE_STEP=1500, COLLAPSE_LOSS=1.80,   # a job whose loss is still >1.80 at step 1500 has collapsed
    COLLAPSE_F1=0.15,         # ... or whose holdout F1 is <0.15 at the first evaluation -> auto-retry
)
if os.environ.get("ARTE_CFG"):            # optional JSON override (used on GCP / for smoke tests)
    CFG.update(json.loads(os.environ["ARTE_CFG"]))

# ---- job sets: run "kaggle" on Kaggle and "gcp" on GCP at the same time, then "merge" with both zips ----
LLM = lambda name, model, seed, **kw: dict(name=name, model=model, seed=seed, lora=dict(r=16, alpha=32, dropout=0.05),
                                           lr=1e-4, batch=16, epochs=1, llrd=1.0, **kw)
JOB_SETS = dict(
    kaggle=[   # T4 x2: three more members of the two families that the ensemble keeps choosing
        dict(name="me5_large_instruct_s7", model="intfloat/multilingual-e5-large-instruct", lr=1.5e-5, seed=7),
        dict(name="me5_large_instruct_s1", model="intfloat/multilingual-e5-large-instruct", lr=1.5e-5, seed=1),
        dict(name="afroxlmr76_s3", model="Davlan/afro-xlmr-large-76L", lr=1.5e-5, seed=3),
    ],
    gcp=[      # L4 24 GB or A100: decoder LLM classifiers with LoRA (one epoch is ~2-3 h on an L4)
        LLM("qwen3_8b_lora", "Qwen/Qwen3-8B", 42,
            fallback=LLM("qwen25_7b_lora", "Qwen/Qwen2.5-7B", 42)),
        LLM("qwen25_7b_lora_s7", "Qwen/Qwen2.5-7B", 7),
    ],
    merge=[],
)
if CFG["FINAL_MODE"]:   # evaluation phase: nothing can be re-used, so Kaggle also retrains the 4 selected Exp. 4 encoders
    JOB_SETS["kaggle"] = [
        dict(name="me5_large_instruct_s42", model="intfloat/multilingual-e5-large-instruct", lr=1.5e-5, seed=42),
        dict(name="me5_large_s42", model="intfloat/multilingual-e5-large", lr=1.5e-5, seed=42),
        dict(name="afroxlmr_large_s42", model="Davlan/afro-xlmr-large", lr=1.5e-5, seed=42),
        dict(name="afroxlmr76_s1", model="Davlan/afro-xlmr-large-76L", lr=1.5e-5, seed=1),
    ] + JOB_SETS["kaggle"]
if CFG.get("JOB_SET") in JOB_SETS:
    CFG["TEXT_JOBS"] = JOB_SETS[CFG["JOB_SET"]]

WORK = Path(CFG["WORK"]); REPO = Path(CFG["REPO_DIR"])
for sub in ["features", "st1_jobs", "submissions", "results", "code", "logs"]:
    (WORK / sub).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_zips = CFG.get("RESUME_ZIP") or []
_zips = [_zips] if isinstance(_zips, str) else list(_zips)
for _zp in _zips:
    with zipfile.ZipFile(_zp) as z:
        members = [m for m in z.namelist() if m.startswith("st1_jobs/")]
        for m in members:
            if not (WORK / m).exists():
                z.extract(m, WORK)
    _resumed = sorted({m.split("/")[1] for m in members if m.endswith("done.json")})
    log(f"RESUME_ZIP {_zp}: re-using finished encoders {_resumed}")

# =====================================================================================
# STEP 1 -- SETUP: clone the repository, check libraries and GPUs
# =====================================================================================
if not (REPO / "annotations" / "artelingo28_train_val.csv").exists():
    log(f"Cloning {CFG['REPO_URL']} -> {REPO}")
    subprocess.run(["git", "clone", "--depth", "1", CFG["REPO_URL"], str(REPO)], check=True)
for mod, pipname in [("transformers", "transformers"), ("sklearn", "scikit-learn"), ("scipy", "scipy"),
                     ("sentencepiece", "sentencepiece"), ("PIL", "pillow"), ("peft", "peft")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pipname], check=False)

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

N_GPU = torch.cuda.device_count()
log(f"torch {torch.__version__} | GPUs: {N_GPU} "
    + ", ".join(torch.cuda.get_device_name(i) for i in range(N_GPU)))
if N_GPU == 0:
    log("WARNING: no GPU. On Kaggle: Settings -> Accelerator -> GPU T4 x2.")

EMOTIONS = ["amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"]
E2I = {e: i for i, e in enumerate(EMOTIONS)}
POS = {"amusement", "awe", "contentment", "excitement"}
POS_IDX = [E2I[e] for e in sorted(POS)]
FIX_LANG = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}

ann = pd.read_csv(REPO / "annotations" / "artelingo28_train_val.csv")
ann["language"] = ann["language"].astype(str).str.strip().replace(FIX_LANG)
ann["emotion"] = ann["emotion"].astype(str).str.strip().str.lower()
ann["image_name"] = ann["image_name"].astype(str).str.strip()
ann["caption"] = ann["caption"].astype(str)
d8 = ann[ann["emotion"].isin(E2I)].copy()
d8["label"] = d8["emotion"].map(E2I)
LANGS = sorted(d8["language"].unique()); L2I = {l: i for i, l in enumerate(LANGS)}
TRAIN_SPLITS = ["train", "val"] if CFG["FINAL_MODE"] else ["train"]

phase_files = {}
for ph in ["dev", "test"]:
    for st in ["st1", "st2", "st3"]:
        f = REPO / "phase_inputs" / ph / f"{st}_test.csv"
        if f.exists():
            phase_files[(ph, st)] = pd.read_csv(f)
PHASES = sorted({ph for ph, _ in phase_files})
log(f"Phase input files found: {sorted(phase_files)}")

# painting -> image path (annotations + every phase file that lists images)
paint2img = ann.groupby("painting")["image_name"].first().to_dict()
for (ph, st), t in phase_files.items():
    if st == "st3":
        paint2img.update(dict(zip(t["painting"], t["image"].astype(str).str.strip())))

# painting-level HOLDOUT (shared by every model; written to disk for the training workers)
pool_paintings = sorted(d8[d8["split"].isin(TRAIN_SPLITS)]["painting"].unique())
rs = np.random.RandomState(2027)
HOLDOUT = sorted(rs.choice(pool_paintings, size=int(round(CFG["HOLDOUT_FRAC"] * len(pool_paintings))),
                           replace=False).tolist())
json.dump(HOLDOUT, open(WORK / "holdout_paintings.json", "w"))
json.dump(CFG, open(WORK / "config_used.json", "w"), indent=1)
log(f"{len(LANGS)} languages | {len(pool_paintings)} training paintings, {len(HOLDOUT)} held out for tuning")

# =====================================================================================
# STEP 2 -- IMAGE FEATURES (frozen CLIP; only 1,658 images, so this is cheap)
# =====================================================================================
from PIL import Image, ImageOps
ALL_IMAGES = sorted(str(p.relative_to(REPO / "images")) for p in (REPO / "images").rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


@torch.no_grad()
def image_embed(name, rel_paths, cache):
    """Frozen image encoder -> one L2-normalised vector per image (+ mirrored copy). CLIP or SigLIP."""
    cache = WORK / "features" / cache
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if set(rel_paths) <= set(z["names"]):
            return dict(zip(z["names"], z["raw"])), dict(zip(z["names"], z["flip"]))
    from transformers import AutoModel, AutoImageProcessor
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(name, torch_dtype=dt).to(dev).eval()
    proc = AutoImageProcessor.from_pretrained(name)
    is_clip = hasattr(model, "visual_projection")
    raw, flip = [], []
    for i in range(0, len(rel_paths), 16):
        ims = [Image.open(REPO / "images" / p).convert("RGB") for p in rel_paths[i:i + 16]]
        for store, batch in ((raw, ims), (flip, [ImageOps.mirror(im) for im in ims])):
            px = proc(images=batch, return_tensors="pt")["pixel_values"].to(dev, dt)
            vo = model.vision_model(pixel_values=px)
            pooled = vo.pooler_output if hasattr(vo, "pooler_output") else vo[1]
            f = (model.visual_projection(pooled) if is_clip else pooled).float()
            store.append(F.normalize(f, dim=-1).cpu().numpy())
    raw, flip = np.concatenate(raw), np.concatenate(flip)
    np.savez(cache, names=np.array(rel_paths), raw=raw, flip=flip)
    del model; torch.cuda.empty_cache()
    return dict(zip(rel_paths, raw)), dict(zip(rel_paths, flip))


clip_embed = image_embed
parts = []; PART_TAGS = []
for tag, name in CFG["IMAGE_MODELS"]:
    log(f"Embedding {len(ALL_IMAGES)} images with {name} (+ horizontal-flip TTA)")
    try:
        r, fl = image_embed(name, ALL_IMAGES, f"img_{tag}.npz")
        parts.append({k: (r[k] + fl[k]) / np.linalg.norm(r[k] + fl[k]) for k in r}); PART_TAGS.append(tag)
    except Exception as e:
        log(f"   image model {name} failed ({type(e).__name__}: {e}) -> skipped")
if not parts:
    raise SystemExit("No image model could be loaded")
IMG_MAIN = {k: np.concatenate([p[k] for p in parts]) / math.sqrt(len(parts)) for k in parts[0]}
log(f"Image feature size: {len(next(iter(IMG_MAIN.values())))} ({len(parts)} encoders)")
log(f"Embedding images with {CFG['CLIP_BASELINE']} (for the reproduced ST3 baseline)")
IMG_BASE, _ = image_embed(CFG["CLIP_BASELINE"], ALL_IMAGES, "clip_baseline.npz")

# =====================================================================================
# STEP 3 -- ST1 TRAINING  (this is where the GPU training happens)
#   The worker below is written to WORK/code/st1_worker.py and launched once per text job,
#   each on its own GPU (CUDA_VISIBLE_DEVICES), so 2 GPUs train 2 models at the same time.
# =====================================================================================
WORKER = r'''
import os, sys, json, time, math, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import AutoTokenizer, AutoModel

EMOTIONS = ["amusement","anger","awe","contentment","disgust","excitement","fear","sadness"]
E2I = {e: i for i, e in enumerate(EMOTIONS)}
FIX_LANG = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}

def lang_macro_f1(y, p, langs):
    """Official ST1 metric: per-language macro-F1 over gold-present classes, averaged over languages."""
    u, li = np.unique(langs, return_inverse=True)
    cm = np.bincount(li * 64 + y * 8 + p, minlength=len(u) * 64).reshape(len(u), 8, 8).astype(float)
    tp = np.diagonal(cm, axis1=1, axis2=2); gold = cm.sum(2); pred = cm.sum(1)
    f1 = np.where(tp > 0, 2 * tp / np.maximum(gold + pred, 1e-9), 0.0)
    present = gold > 0
    return float(((f1 * present).sum(1) / present.sum(1)).mean())

class Clf(nn.Module):
    def __init__(self, name, n=8, drop=0.1, lora=None, half_dtype=None):
        super().__init__()
        self.last_token = lora is not None
        if lora is None:      # encoder: full fine-tuning
            self.enc = AutoModel.from_pretrained(name)
            self.enc.float()  # some checkpoints (AfroXLMR) are stored in fp16: train fp32 weights, fp16 compute
        else:                 # decoder LLM: frozen half-precision base + trainable LoRA adapters
            from peft import LoraConfig, get_peft_model
            base = AutoModel.from_pretrained(name, torch_dtype=half_dtype)
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
            self.enc = get_peft_model(base, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                                       target_modules="all-linear", bias="none"))
            for p_ in self.enc.parameters():
                if p_.requires_grad:
                    p_.data = p_.data.float()                 # adapters in fp32
        self.drop = nn.Dropout(drop); self.head = nn.Linear(self.enc.config.hidden_size, n)
    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.last_token:   # causal model: the last real token has read the whole caption (right padding)
            last = mask.sum(1) - 1
            return self.head(self.drop(h[torch.arange(h.shape[0], device=h.device), last].float()))
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head(self.drop((h * m).sum(1) / m.sum(1).clamp(min=1)))   # mean pooling

def collate(seqs, pad):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long); mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
    return ids, mask

def epoch_batches(lengths, bs, rng):
    """Shuffle, then group similar lengths together (less padding = ~2x faster)."""
    idx = rng.permutation(len(lengths)); out = []
    for i in range(0, len(idx), bs * 50):
        c = idx[i:i + bs * 50]; c = c[np.argsort(lengths[c], kind="stable")]
        out += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [out[k] for k in rng.permutation(len(out))]

def main():
    cfg = json.load(open(sys.argv[1])); job = json.loads(sys.argv[2])
    WORK, REPO = Path(cfg["WORK"]), Path(cfg["REPO_DIR"])
    out = WORK / "st1_jobs" / job["name"]; out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        print("already finished -> skipping", flush=True); return
    seed = job.get("seed", 42); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8   # T4/P100 -> fp16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    df = pd.read_csv(REPO / "annotations" / "artelingo28_train_val.csv")
    df["language"] = df["language"].astype(str).str.strip().replace(FIX_LANG)
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df = df[df["emotion"].isin(E2I)].copy(); df["label"] = df["emotion"].map(E2I)
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["text"] = df["language"] + ": " + df["caption"].astype(str)      # language tag in the input
    hold = set(json.load(open(WORK / "holdout_paintings.json")))
    pool = df[df["split"].isin(["train", "val"] if cfg["FINAL_MODE"] else ["train"])]
    tr = pool[~pool["painting"].isin(hold)]
    ho = pool[pool["painting"].isin(hold)].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    if cfg.get("EXTRA_ST1_CSV") and Path(cfg["EXTRA_ST1_CSV"]).exists():
        ex = pd.read_csv(cfg["EXTRA_ST1_CSV"])
        ex["language"] = ex["language"].astype(str).str.strip().replace(FIX_LANG)
        ex["emotion"] = ex["emotion"].astype(str).str.strip().str.lower()
        ex = ex[ex["emotion"].isin(E2I)].copy(); ex["label"] = ex["emotion"].map(E2I)
        banned = set(df[df["split"] == "val"]["painting"]) if not cfg["FINAL_MODE"] else set()
        tf = REPO / "phase_inputs" / "test" / "st3_test.csv"
        if tf.exists():
            banned |= set(pd.read_csv(tf)["painting"])          # never use annotations of evaluation paintings
        banned |= hold
        if "painting" in ex.columns:
            ex = ex[~ex["painting"].isin(banned)]
        ex = ex.sample(frac=1.0, random_state=seed)
        ex = ex[ex.groupby("language").cumcount() < int(cfg.get("EXTRA_CAP_PER_LANG", 20000))]
        ex["text"] = ex["language"] + ": " + ex["caption"].astype(str)
        print(f"extra labelled captions added: {len(ex)}", flush=True)
        tr = pd.concat([tr, ex[["text", "label"]]], ignore_index=True)
    if cfg.get("MAX_TRAIN_ROWS"):
        tr = tr.sample(n=min(len(tr), int(cfg["MAX_TRAIN_ROWS"])), random_state=seed)
    ho[["painting", "image_name", "language", "label"]].to_csv(out / "holdout_meta.csv", index=False)
    va[["painting", "image_name", "language", "label"]].to_csv(out / "val_meta.csv", index=False)
    sets = {"holdout": ho["text"].tolist(), "val": va["text"].tolist()}
    for ph in ["dev", "test"]:
        f = REPO / "phase_inputs" / ph / "st1_test.csv"
        if f.exists():
            t = pd.read_csv(f)
            sets["phase_" + ph] = (t["language"].astype(str).str.strip().replace(FIX_LANG) + ": "
                                   + t["caption"].astype(str)).tolist()
    # every distinct text is predicted ONCE -> a caption and its decoy always get the same text logits
    uniq = sorted({x for v in sets.values() for x in v}); u2i = {x: i for i, x in enumerate(uniq)}
    idx = {k: np.array([u2i[x] for x in v]) for k, v in sets.items()}

    try:
        tok = AutoTokenizer.from_pretrained(job.get("tokenizer", job["model"]))
        if tok.pad_token_id is None and job.get("lora"):
            tok.pad_token = tok.eos_token          # LLM tokenizers often have no pad token
        assert tok.pad_token_id is not None
        tok.padding_side = "right"
    except Exception as e:
        if job.get("lora"):
            raise
        print("tokenizer fallback to xlm-roberta-large:", e, flush=True)
        tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
    enc = lambda xs: tok(xs, truncation=True, max_length=cfg["MAX_LEN"])["input_ids"]
    tr_ids = enc(tr["text"].tolist()); u_ids = enc(uniq)
    lengths = np.array([len(s) for s in tr_ids]); ytr = tr["label"].to_numpy()
    print(f"job={job['name']} model={job['model']} train={len(tr_ids)} holdout={len(ho)} val={len(va)} "
          f"unique_pred_texts={len(uniq)} device={dev} amp={'bf16' if use_bf16 else 'fp16'}", flush=True)

    model = Clf(job["model"], lora=job.get("lora"), half_dtype=amp_dtype if dev.type == "cuda" else torch.float32).to(dev)
    if job.get("lora"):
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"LoRA: {n_tr/1e6:.1f}M trainable parameters", flush=True)
    elif cfg.get("FREEZE_WORD_EMB", True):
        model.enc.get_input_embeddings().weight.requires_grad = False
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    nd = lambda n: any(k in n for k in ["bias", "LayerNorm", "layer_norm"])
    n_layers = int(getattr(model.enc.config, "num_hidden_layers", 12)); decay = float(job.get("llrd", cfg.get("LLRD", 1.0)))
    def depth(n):                      # 0 = embeddings, 1..L = transformer layers, L+1 = head / pooler
        if "embeddings" in n:
            return 0
        import re
        m = re.search(r"layer\.(\d+)\.", n)
        return int(m.group(1)) + 1 if m else n_layers + 1
    groups = {}
    for n, p in named:
        key = (depth(n), nd(n))
        groups.setdefault(key, []).append(p)
    opt = torch.optim.AdamW([
        {"params": ps, "weight_decay": 0.0 if no_dec else 0.01,
         "lr": job["lr"] * decay ** max(0, n_layers - d)} for (d, no_dec), ps in groups.items()],
        lr=job["lr"], betas=(0.9, 0.98), eps=1e-6)
    bs = int(job.get("batch", cfg["BATCH"]))
    n_ep = int(job.get("epochs", cfg["EPOCHS"]))
    spe = math.ceil(len(ytr) / bs); total = spe * n_ep; warm = int(0.06 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and not use_bf16))
    lossf = nn.CrossEntropyLoss(label_smoothing=cfg.get("LABEL_SMOOTHING", 0.05))
    eval_every = max(1, spe // (cfg["EVALS_PER_EPOCH"] * (2 if job.get("lora") else 1)))
    budget = float(job.get("time_budget_min", cfg["JOB_TIME_BUDGET_MIN"])) * 60

    @torch.no_grad()
    def predict_all():
        model.eval(); order = np.argsort([len(s) for s in u_ids]); res = np.zeros((len(u_ids), 8), np.float32)
        pb = 32 if job.get("lora") else 128
        for i in range(0, len(order), pb):
            b = order[i:i + pb]; ids, mask = collate([u_ids[j] for j in b], tok.pad_token_id)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                res[b] = model(ids.to(dev), mask.to(dev)).float().cpu().numpy()
        model.train(); return res

    rng = np.random.RandomState(seed); step = 0; best = -1.0; hist = []; t0 = time.time(); run_loss = []
    model.train(); stop = False
    for ep in range(n_ep):
        for b in epoch_batches(lengths, bs, rng):
            ids, mask = collate([tr_ids[j] for j in b], tok.pad_token_id)
            y = torch.tensor(ytr[b], device=dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
                logits = model(ids.to(dev), mask.to(dev))
            loss = lossf(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            run_loss.append(loss.item())
            el = time.time() - t0
            if step % 200 == 0:
                print(f"step {step}/{total} ep {step/spe:.2f} loss {np.mean(run_loss[-200:]):.4f} "
                      f"elapsed {el/60:.1f}m eta {el/step*(total-step)/60:.1f}m", flush=True)
            if step == cfg.get("COLLAPSE_STEP", 1500) and np.mean(run_loss[-500:]) > cfg.get("COLLAPSE_LOSS", 1.80):
                print(f"COLLAPSED: loss still {np.mean(run_loss[-500:]):.3f} at step {step} (model predicts one class)", flush=True)
                sys.exit(3)
            timeout = el > budget
            if step % eval_every == 0 or step == total or timeout:
                L = predict_all()
                h = lang_macro_f1(ho["label"].to_numpy(), L[idx["holdout"]].argmax(1), ho["language"].to_numpy())
                v = lang_macro_f1(va["label"].to_numpy(), L[idx["val"]].argmax(1), va["language"].to_numpy())
                hist.append(dict(step=step, epoch=round(step / spe, 2), train_loss=float(np.mean(run_loss[-eval_every:])),
                                 holdout_f1=h, val_f1=v, minutes=round(el / 60, 1)))
                print(f"EVAL step {step} ep {step/spe:.2f} | holdout F1 {h:.4f} | val F1 {v:.4f}", flush=True)
                if h > best:
                    best = h
                    np.savez(out / "logits.npz", **{k: L[i] for k, i in idx.items()})
                    if cfg.get("SAVE_MODELS", True):
                        sd_ = {k: t.half() for k, t in model.state_dict().items()
                               if not job.get("lora") or "lora_" in k or k.startswith("head.")}   # LLM: adapters + head only
                        torch.save(sd_, out / "best_model_fp16.pt")
                    print("  -> new best (holdout); logits saved", flush=True)
                if len(hist) == 1 and h < cfg.get("COLLAPSE_F1", 0.15):
                    print(f"COLLAPSED: holdout F1 {h:.4f} at first evaluation", flush=True)
                    (out / "logits.npz").unlink(missing_ok=True)
                    sys.exit(3)
                pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
            if timeout:
                print("time budget reached -> stopping with best checkpoint", flush=True); stop = True; break
        if stop:
            break
    bh = max(hist, key=lambda r: r["holdout_f1"])
    json.dump(dict(job=job, best_holdout_f1=bh["holdout_f1"], val_f1_at_best=bh["val_f1"],
                   best_step=bh["step"], minutes=round((time.time() - t0) / 60, 1)),
              open(out / "done.json", "w"), indent=1)
    print("DONE", json.dumps(bh), flush=True)

if __name__ == "__main__":
    main()
'''
worker_path = WORK / "code" / "st1_worker.py"
worker_path.write_text(WORKER)
cfg_path = WORK / "code" / "cfg.json"; json.dump(CFG, open(cfg_path, "w"))

JOB_STATUS = {}


def run_text_jobs():
    """Simple GPU scheduler: one job per GPU; failed jobs retry with half batch (OOM) or their fallback."""
    slots = list(range(N_GPU)) if N_GPU > 0 else [None]
    todo = [j for j in CFG["TEXT_JOBS"] if not (WORK / "st1_jobs" / j["name"] / "done.json").exists()]
    if not CFG.get("TRAIN_NEW_ENCODERS", True):
        todo = []
    for j in CFG["TEXT_JOBS"]:
        if j not in todo:
            JOB_STATUS[j["name"]] = "done (re-used)"
    if not todo:
        log("ST1: every encoder job is already finished -> no GPU training"); return
    n_rounds = math.ceil(len(todo) / len(slots))
    per_job = min(CFG["JOB_TIME_BUDGET_MIN"], (CFG["MAX_TOTAL_HOURS"] * 60 - 50 - (time.time() - T_START) / 60) / n_rounds)
    queue = [dict(j, time_budget_min=per_job) for j in todo]
    running = {}; last_status = 0
    while queue or running:
        for s in slots:
            if s not in running and queue:
                job = queue.pop(0); env = dict(os.environ)
                if s is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(s)
                lf = open(WORK / "logs" / f"st1_{job['name']}.log", "a")
                p = subprocess.Popen([sys.executable, str(worker_path), str(cfg_path), json.dumps(job)],
                                     stdout=lf, stderr=subprocess.STDOUT, env=env)
                running[s] = (p, job, lf); JOB_STATUS[job["name"]] = "running"
                log(f"ST1 job '{job['name']}' ({job['model']}) started on GPU {s}, budget {job['time_budget_min']:.0f} min")
        time.sleep(20)
        for s in list(running):
            p, job, lf = running[s]
            if p.poll() is None:
                continue
            lf.close(); del running[s]
            text = (WORK / "logs" / f"st1_{job['name']}.log").read_text(errors="ignore")[-4000:]
            if p.returncode == 0:
                JOB_STATUS[job["name"]] = "done"; log(f"ST1 job '{job['name']}' finished")
            elif p.returncode == 3 and not job.get("retried"):
                JOB_STATUS[job["name"]] = "collapsed"
                nj = dict(job, name=job["name"] + "_retry", lr=job["lr"] / 2, seed=job.get("seed", 42) + 1, retried=True)
                log(f"ST1 job '{job['name']}' COLLAPSED -> retry as '{nj['name']}' with lr={nj['lr']:g}, seed={nj['seed']}")
                queue.insert(0, nj)
            elif "out of memory" in text.lower() and int(job.get("batch", CFG["BATCH"])) > 8:
                nb = int(job.get("batch", CFG["BATCH"])) // 2
                log(f"ST1 job '{job['name']}' ran out of memory -> retry with batch {nb}")
                queue.insert(0, dict(job, batch=nb))
            elif job.get("fallback"):
                log(f"ST1 job '{job['name']}' failed -> fallback {job['fallback']['name']}. Log tail:\n{text[-800:]}")
                queue.insert(0, dict(job["fallback"], time_budget_min=job["time_budget_min"]))
                JOB_STATUS[job["name"]] = "failed"
            else:
                JOB_STATUS[job["name"]] = "failed"; log(f"ST1 job '{job['name']}' FAILED. Log tail:\n{text[-1500:]}")
        if time.time() - last_status > 600 and running:
            last_status = time.time()
            for s, (p, job, lf) in running.items():
                lines = (WORK / "logs" / f"st1_{job['name']}.log").read_text(errors="ignore").strip().splitlines()
                last = [l for l in lines if l.startswith(("step", "EVAL", "  ->"))][-2:]
                log(f"   [{job['name']} on GPU {s}] " + " | ".join(last))


trainer_thread = threading.Thread(target=run_text_jobs, daemon=False)
if CFG["RUN_ST1"]:
    trainer_thread.start()
time.sleep(5)

# While the GPUs train, the CPU does ST3 and ST2 (small models).
torch.set_num_threads(CFG["CPU_THREADS"])

# ---------------- shared helpers for ST2 / ST3 / ST1-image-expert ----------------
def pair_counts(d):
    c = pd.crosstab([d["painting"], d["language"]], d["label"]).reindex(columns=range(8), fill_value=0)
    c.columns = [f"c{i}" for i in range(8)]; c = c.reset_index()
    c["n"] = c[[f"c{i}" for i in range(8)]].sum(axis=1); c["k"] = c[[f"c{i}" for i in POS_IDX]].sum(axis=1)
    return c


C8 = [f"c{i}" for i in range(8)]
train_pairs = pair_counts(d8[d8["split"].isin(TRAIN_SPLITS)])
val_pairs = pair_counts(d8[d8["split"] == "val"])
train_elig = train_pairs[train_pairs["n"] >= 5].reset_index(drop=True)
val_elig = val_pairs[val_pairs["n"] >= 5].reset_index(drop=True)
lang_prior = train_elig.groupby("language")["k"].sum() / train_elig.groupby("language")["n"].sum()
overall_prior = train_elig["k"].sum() / train_elig["n"].sum()

img_names = sorted(IMG_MAIN); img2row = {n: i for i, n in enumerate(img_names)}
VM = np.stack([IMG_MAIN[n] for n in img_names]).astype(np.float32)        # unit-norm CLIP-L
V_MEAN, V_STD = VM.mean(0), VM.std(0) + 1e-6
VMs = (VM - V_MEAN) / V_STD                                                # standardized, for the MLP
VMEAN_ROW = VM.mean(0)


def img_rows(paintings):
    return np.array([img2row.get(paint2img.get(p, ""), -1) for p in paintings])


def feats_main(paintings, std=False):
    r = img_rows(paintings); X = (VMs if std else VM)
    out = np.where((r >= 0)[:, None], X[np.maximum(r, 0)], (0 if std else VMEAN_ROW))
    return torch.tensor(out, dtype=torch.float32)


def lang_idx(langs):
    return torch.tensor([L2I.get(l, 0) for l in langs], dtype=torch.long)


def contrast(d, pcol):
    """Official ST3 metric: mean over paintings (>=3 languages) of Pearson(pred, observed)."""
    rs_ = []
    for _, g in d.groupby("painting"):
        if len(g) < 3:
            continue
        o = (g["k"] / g["n"]).to_numpy(); p = g[pcol].to_numpy()
        if np.unique(o).size < 2:
            continue
        rs_.append(0.0 if np.std(p) == 0 else float(np.corrcoef(p, o)[0, 1]))
    return float(np.mean(rs_))


def ll_bits(k, n, q):
    q = np.clip(q, 0.01, 0.99)
    return -(k * np.log2(q) + (n - k) * np.log2(1 - q)) / n


def st2_score(d, pcol):
    """Official ST2 dev aggregation: mean per (source,target) pair -> mean per target -> mean (reproduces 0.795)."""
    x = d.assign(ll=ll_bits(d["k"], d["n"], d[pcol]))
    return float(x.groupby(["source_language", "target_language"])["ll"].mean().groupby("target_language").mean().mean())


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logit(p, eps=0.04):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))


# ----- model A: per-language linear model (baseline idea, CLIP-L, separate shrinkage) -----
def fit_pll(paintings, langs, k, n, lam_int, lam_shared=1e-5):
    V = feats_main(paintings); Li = lang_idx(langs)
    k = torch.tensor(np.asarray(k), dtype=torch.float32); n = torch.tensor(np.asarray(n), dtype=torch.float32)
    d = V.shape[1]; nl = len(LANGS)
    c = torch.zeros(1, requires_grad=True); b = torch.zeros(nl, requires_grad=True)
    w0 = torch.zeros(d, requires_grad=True); W = torch.zeros(nl, d, requires_grad=True)
    opt = torch.optim.LBFGS([c, b, w0, W], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = c + b[Li] + V @ w0 + (V * W[Li]).sum(1)
        loss = -(k * F.logsigmoid(z) + (n - k) * F.logsigmoid(-z)).sum() / n.sum() \
               + lam_shared * (w0 ** 2).sum() + lam_int * (W ** 2).sum() + 1e-6 * (b ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    c, b, w0, W = [t.detach() for t in (c, b, w0, W)]

    def predict(ps, ls):
        Vq = feats_main(ps); Lq = lang_idx(ls)
        return (c + b[Lq] + Vq @ w0 + (Vq * W[Lq]).sum(1)).numpy()
    return predict


# ----- model B: image x language MLP over the 8 emotions (used by ST3 AND as the ST1 image expert) -----
class ImgLangNet(nn.Module):
    def __init__(self, d, nl, h=256, p=0.25):
        super().__init__()
        self.inp = nn.Linear(d, h); self.film = nn.Embedding(nl, h); self.shift = nn.Embedding(nl, h)
        self.out = nn.Linear(h, 8); self.lb = nn.Embedding(nl, 8); self.drop = nn.Dropout(p)
        for e in (self.film, self.shift, self.lb):
            nn.init.zeros_(e.weight)

    def forward(self, v, l):
        h = F.gelu(self.inp(self.drop(v)) * (1 + self.film(l)) + self.shift(l))   # language-conditioned (FiLM)
        return self.out(self.drop(h)) + self.lb(l)


def fit_mlp(tr_df, va_df=None, steps=1500, seed=0, feat=None, device="cpu"):
    feat = feat or (lambda ps: feats_main(ps, std=True))
    torch.manual_seed(seed); dv = torch.device(device)
    V = feat(tr_df["painting"]).to(dv); Li = lang_idx(tr_df["language"]).to(dv)
    Cn = torch.tensor(tr_df[C8].to_numpy(), dtype=torch.float32, device=dv)
    m = ImgLangNet(V.shape[1], len(LANGS)).to(dv); opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    nll = lambda mod, v, l, cc: -(cc * F.log_softmax(mod(v, l), -1)).sum() / cc.sum()
    if va_df is not None:
        Vv = feat(va_df["painting"]).to(dv); Lv = lang_idx(va_df["language"]).to(dv)
        Cv = torch.tensor(va_df[C8].to_numpy(), dtype=torch.float32, device=dv)
    best = (1e9, steps, None); bad = 0
    for s in range(1, steps + 1):
        m.train(); loss = nll(m, V, Li, Cn); opt.zero_grad(); loss.backward(); opt.step()
        if va_df is not None and s % 50 == 0:
            m.eval()
            with torch.no_grad():
                vl = nll(m, Vv, Lv, Cv).item()
            if vl < best[0] - 1e-5:
                best = (vl, s, {k: t.detach().clone() for k, t in m.state_dict().items()}); bad = 0
            else:
                bad += 1
                if bad >= 6:
                    break
    if va_df is not None and best[2] is not None:
        m.load_state_dict(best[2])
    m = m.cpu().eval()

    def predict_logp(ps, ls):
        with torch.no_grad():
            return F.log_softmax(m(feat(ps), lang_idx(ls)), -1).numpy()
    return predict_logp, best[1]


def ppos_from_logp(lp):
    return np.exp(lp[:, POS_IDX]).sum(1)


# =====================================================================================
# STEP 4 -- ST3: image-only cross-cultural sentiment
#   The metric only rewards how languages are RANKED WITHIN a painting. Besides the two v1
#   models (A: per-language linear, B: image x language MLP) we add two models that learn
#   exactly that within-painting signal:
#     C  low-rank "taste" model: each language has a taste vector, each painting a factor
#        vector predicted from its image; trained only on within-painting deviations.
#     D  nearest-neighbour transfer: how did the languages differ on the most similar
#        training paintings?
#   All candidates get out-of-fold predictions from 5-fold painting-grouped CV, then a greedy
#   ensemble selection (with replacement) picks the mix with the best CV contrast.
# =====================================================================================
log("ST3: image-language MLP on train-minus-holdout (gives the stopping step + the ST1 image expert)")
tp_fit = train_pairs[~train_pairs["painting"].isin(HOLDOUT)]
tp_hold = train_pairs[train_pairs["painting"].isin(HOLDOUT)]
IMG_EXPERT, MLP_STEPS = fit_mlp(tp_fit, tp_hold)
log(f"   MLP best step on holdout: {MLP_STEPS}")


def shrunk_logit(k, n, langs, a=2.0):
    """Observed share shrunk towards the language's prior (only ~5 annotators per pair)."""
    m = pd.Series(np.asarray(langs)).map(lang_prior).fillna(overall_prior).to_numpy()
    return logit((np.asarray(k, float) + a * m) / (np.asarray(n, float) + a), 1e-3)


def fit_lowrank(e, rank, lam):
    P = sorted(e["painting"].unique()); pi = {p: i for i, p in enumerate(P)}
    pidx = torch.tensor([pi[p] for p in e["painting"]]); Li = lang_idx(e["language"])
    V = feats_main(e["painting"])
    y = torch.tensor(shrunk_logit(e["k"], e["n"], e["language"]), dtype=torch.float32)
    w = torch.tensor(np.asarray(e["n"], float), dtype=torch.float32)
    cnt = torch.zeros(len(P)).index_add_(0, pidx, w)
    yc = y - (torch.zeros(len(P)).index_add_(0, pidx, w * y) / cnt)[pidx]
    g = torch.Generator().manual_seed(0)
    U = (0.05 * torch.randn(rank, V.shape[1], generator=g)).requires_grad_()
    Lv = (0.05 * torch.randn(len(LANGS), rank, generator=g)).requires_grad_()
    b = torch.zeros(len(LANGS), requires_grad=True)
    opt = torch.optim.LBFGS([U, Lv, b], lr=1, max_iter=400, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        f = b[Li] + ((V @ U.T) * Lv[Li]).sum(1)
        fbar = torch.zeros(len(P)).index_add_(0, pidx, w * f) / cnt
        loss = (w * (f - fbar[pidx] - yc) ** 2).sum() / w.sum() + lam * ((U ** 2).sum() + (Lv ** 2).sum())
        loss.backward(); return loss
    opt.step(closure)
    U, Lv, b = U.detach(), Lv.detach(), b.detach()
    return lambda ps, ls: (b[lang_idx(ls)] + ((feats_main(ps) @ U.T) * Lv[lang_idx(ls)]).sum(1)).numpy()


def fit_knn(e, K, tau, kappa=0.3):
    P = sorted(e["painting"].unique()); pi = {p: i for i, p in enumerate(P)}
    D = np.full((len(P), len(LANGS)), np.nan)
    D[[pi[p] for p in e["painting"]], [L2I[l] for l in e["language"]]] = shrunk_logit(e["k"], e["n"], e["language"])
    D = D - np.nanmean(D, axis=1, keepdims=True)
    lang_mean = np.nan_to_num(np.nanmean(D, axis=0))
    Vp = feats_main(P).numpy(); obs = ~np.isnan(D); D0 = np.nan_to_num(D)
    K = min(K, len(P))

    def predict(ps, ls):
        ps = np.asarray(ps); up = sorted(set(ps)); ui = {p: i for i, p in enumerate(up)}
        S = feats_main(up).numpy() @ Vp.T
        idx = np.argsort(-S, axis=1)[:, :K]
        Sk = np.take_along_axis(S, idx, 1)
        W = np.exp((Sk - Sk.max(1, keepdims=True)) / tau); W /= W.sum(1, keepdims=True)
        num = np.einsum("uk,ukl->ul", W, D0[idx]); den = np.einsum("uk,ukl->ul", W, obs[idx].astype(float))
        G = (num + kappa * lang_mean) / (den + kappa)
        return G[[ui[p] for p in ps], [L2I[l] for l in ls]]
    return predict


def make_fitter(c):
    kind, *hp = c.split("|")
    if kind == "pll":
        return lambda e, pairs: fit_pll(e["painting"], e["language"], e["k"], e["n"], float(hp[0]))
    if kind == "mlp":
        def f(e, pairs):
            pr, _ = fit_mlp(pairs, steps=MLP_STEPS, seed=int(hp[0]) if hp else 0)
            return lambda ps, ls: logit(ppos_from_logp(pr(ps, ls)), 1e-4)
        return f
    if kind == "lowrank":
        return lambda e, pairs: fit_lowrank(e, int(hp[0]), float(hp[1]))
    if kind == "knn":
        return lambda e, pairs: fit_knn(e, int(hp[0]), float(hp[1]))


CANDS = ["pll|1e-05", "pll|3e-05", "pll|0.0001", "mlp",
         "lowrank|8|0.001", "lowrank|16|0.003", "lowrank|32|0.01",
         "knn|20|0.05", "knn|50|0.05", "knn|50|0.1"]
train_paint = sorted(train_pairs["painting"].unique())
p2gi = {p: i for i, p in enumerate(train_paint)}
fold_of = dict(zip(train_paint, np.random.RandomState(0).permutation(len(train_paint)) % 5))
OOF_Z = {c: np.zeros((len(train_paint), len(LANGS))) for c in CANDS}


def grid(predict, paintings):
    gp = np.repeat(paintings, len(LANGS)); gl = np.tile(LANGS, len(paintings))
    return np.asarray(predict(gp, gl), float).reshape(len(paintings), len(LANGS))


log(f"ST3: 5-fold painting-grouped CV of {len(CANDS)} candidates")
for f in range(5):
    fit_p = [p for p in train_paint if fold_of[p] != f]; out_p = [p for p in train_paint if fold_of[p] == f]
    e = train_elig[train_elig["painting"].isin(fit_p)]; pairs_f = train_pairs[train_pairs["painting"].isin(fit_p)]
    gi = [p2gi[p] for p in out_p]
    for c in CANDS:
        OOF_Z[c][gi] = grid(make_fitter(c)(e, pairs_f), out_p)
    log(f"   fold {f + 1}/5 done")

EV_P = np.array([p2gi[p] for p in train_elig["painting"]]); EV_L = np.array([L2I[l] for l in train_elig["language"]])


def centred(Z):
    return Z - Z.mean(1, keepdims=True)


SCALE = {c: centred(OOF_Z[c])[EV_P, EV_L].std() + 1e-9 for c in CANDS}
score_grid = lambda G: contrast(train_elig.assign(p=G[EV_P, EV_L]), "p")
cv_rows = [dict(candidate=c, cv_contrast=score_grid(OOF_Z[c])) for c in CANDS]
st3_cv = pd.DataFrame(cv_rows).sort_values("cv_contrast", ascending=False)
print(st3_cv.to_string(index=False))

# greedy ensemble selection with replacement (Caruana et al., 2004) on the OOF predictions
STD = {c: centred(OOF_Z[c]) / SCALE[c] for c in CANDS}
ENS_W = {st3_cv.iloc[0]["candidate"]: 1}; best_cv = st3_cv.iloc[0]["cv_contrast"]
ens_of = lambda W: sum(w * STD[c] for c, w in W.items()) / sum(W.values())
for _ in range(15):
    trial = [(score_grid(ens_of({**ENS_W, c: ENS_W.get(c, 0) + 1})), c) for c in CANDS]
    sc, c = max(trial)
    if sc <= best_cv + 1e-4:
        break
    ENS_W[c] = ENS_W.get(c, 0) + 1; best_cv = sc
log(f"ST3 ensemble weights {ENS_W} | CV contrast {best_cv:.4f}")
LEVEL = max([c for c in CANDS if c.startswith("pll")], key=lambda c: score_grid(OOF_Z[c]))
A_SCALE = SCALE[LEVEL]
OOF_ENS = OOF_Z[LEVEL].mean(1, keepdims=True) + A_SCALE * ens_of(ENS_W)        # out-of-fold final logits

# final models on all training paintings
log("ST3: refitting the selected candidates on all training paintings")
FULL = {c: make_fitter(c)(train_elig, train_pairs) for c in set(ENS_W) | {LEVEL}}


def st3_grid(paintings, which=None):
    paintings = list(paintings)
    if which is not None:
        if which not in FULL:
            FULL[which] = make_fitter(which)(train_elig, train_pairs)
        return grid(FULL[which], paintings)
    level = grid(FULL[LEVEL], paintings).mean(1, keepdims=True)
    dev = sum(w * centred(grid(FULL[c], paintings)) / SCALE[c] for c, w in ENS_W.items()) / sum(ENS_W.values())
    return level + A_SCALE * dev


def st3_logit(ps, ls, which=None):
    ps = np.asarray(ps); up = sorted(set(ps)); ui = {p: i for i, p in enumerate(up)}
    G = st3_grid(up, which)
    return G[[ui[p] for p in ps], [L2I[l] for l in ls]]


ST3_CHOICE = "ensemble " + "+".join(f"{c}x{w}" for c, w in ENS_W.items())


# reproduced official ST3 baseline (CLIP-B/32, one-hot, outer product, sklearn LR C=0.3)
def baseline_st3_fit():
    names = sorted(IMG_BASE); E = {n: IMG_BASE[n] for n in names}; d = len(next(iter(E.values())))

    def X(ps, ls):
        img = np.stack([E.get(paint2img.get(p, ""), np.zeros(d)) for p in ps]).astype(np.float32)
        oh = np.zeros((len(img), len(LANGS)), np.float32)
        for i, l in enumerate(ls):
            if l in L2I:
                oh[i, L2I[l]] = 1
        return np.hstack([img, oh, (oh[:, :, None] * img[:, None, :]).reshape(len(img), -1)])
    Xt = X(train_elig["painting"], train_elig["language"])
    m = LogisticRegression(C=0.3, max_iter=3000).fit(
        np.vstack([Xt, Xt]), np.r_[np.ones(len(Xt)), np.zeros(len(Xt))],
        sample_weight=np.r_[train_elig["k"], train_elig["n"] - train_elig["k"]])
    del Xt
    return lambda ps, ls: m.predict_proba(X(ps, ls))[:, 1]


log("ST3: reproducing the official baseline for the comparison table")
st3_base = baseline_st3_fit()

RESULTS = []      # rows of the final comparison table
if not CFG["FINAL_MODE"]:
    v = val_elig.copy()
    v["prior"] = v["language"].map(lang_prior).fillna(overall_prior)
    v["base"] = st3_base(v["painting"], v["language"])
    RESULTS += [dict(subtask="ST3", system="Target-language prior", dev_score=contrast(v, "prior"), metric="contrast (higher=better)"),
                dict(subtask="ST3", system="Official baseline (CLIP-B/32 LR), reproduced", dev_score=contrast(v, "base"), metric="contrast (higher=better)")]
    for c in st3_cv["candidate"].head(6):
        v["c"] = st3_logit(v["painting"], v["language"], c)
        RESULTS.append(dict(subtask="ST3", system=f"  candidate {c} (CV {st3_cv.set_index('candidate').loc[c, 'cv_contrast']:.3f})",
                            dev_score=contrast(v, "c"), metric="contrast (higher=better)"))
    v["ens"] = sigmoid(st3_logit(v["painting"], v["language"]))
    RESULTS.append(dict(subtask="ST3", system=f"SUBMITTED = greedy ensemble (CV {best_cv:.3f})",
                        dev_score=contrast(v, "ens"), metric="contrast (higher=better)"))

for ph in PHASES:
    if (ph, "st3") in phase_files:
        t = phase_files[(ph, "st3")].copy()
        t["language"] = t["language"].astype(str).str.strip().replace(FIX_LANG)
        t["p_positive"] = np.clip(sigmoid(st3_logit(t["painting"], t["language"])), 0.01, 0.99).round(6)
        p = WORK / "results" / f"st3_{ph}_predictions.csv"
        t[["painting", "language", "p_positive"]].to_csv(p, index=False)
        with zipfile.ZipFile(WORK / "submissions" / f"st3_{ph}_submission.zip", "w") as z:
            z.write(p, arcname="predictions.csv")
        log(f"ST3 {ph} submission written ({len(t)} rows)")

# =====================================================================================
# STEP 5 -- ST2: cross-cultural sentiment divergence
#   Idea: the image model gives a prior for every language on this painting. The source
#   language's observed share tells us how far THIS painting deviates from that prior
#   ("surprise"). For each language pair we learn how much of the source's surprise carries
#   over to the target (k_st, a shrunk regression coefficient). Features: source share,
#   image-predicted source and target positivity (out-of-fold for training paintings), the
#   transferred surprise and language effects. Logistic regression, boosted trees and their
#   blend are compared by painting-grouped CV. Only the row's own inputs are used.
# =====================================================================================
from sklearn.ensemble import HistGradientBoostingClassifier
log("ST2: building training triples")
Z_TRAIN = OOF_ENS


def make_triples(e):
    t = e.merge(e, on="painting", suffixes=("_s", "_t"))
    t = t[t["language_s"] != t["language_t"]]
    return pd.DataFrame(dict(painting=t["painting"], source_language=t["language_s"], target_language=t["language_t"],
                             source_p_positive=t["k_s"] / t["n_s"], k=t["k_t"], n=t["n_t"])).reset_index(drop=True)


tri = make_triples(train_elig)


class ZSwitch:
    """Out-of-fold image logits for training paintings, the full-train ST3 model for any other painting."""
    def __call__(self, ps, ls):
        ps = np.asarray(ps); ls = np.asarray(ls); out = np.zeros(len(ps))
        known = np.array([p in p2gi for p in ps])
        if known.any():
            out[known] = Z_TRAIN[[p2gi[p] for p in ps[known]], [L2I[l] for l in ls[known]]]
        if (~known).any():
            out[~known] = st3_logit(ps[~known], ls[~known])
        return out


ZS = ZSwitch()


def pair_gain(d, m=50.0):
    """k_st = shrunk regression of the target's surprise on the source's surprise, per language pair."""
    xs = logit(d["source_p_positive"].to_numpy()); zs = ZS(d["painting"], d["source_language"])
    yt = shrunk_logit(d["k"], d["n"], d["target_language"]); zt = ZS(d["painting"], d["target_language"])
    rs, rt = xs - zs, yt - zt
    g = pd.DataFrame(dict(s=d["source_language"].to_numpy(), t=d["target_language"].to_numpy(), a=rs * rt, b=rs * rs))
    glob = g["a"].sum() / g["b"].sum(); vbar = g["b"].mean()
    agg = g.groupby(["s", "t"])[["a", "b"]].sum()
    kst = ((agg["a"] + m * glob * vbar) / (agg["b"] + m * vbar)).to_dict()
    return kst, glob


def st2_feats(d, kst, glob):
    n = len(d); xs = logit(d["source_p_positive"].to_numpy())
    zs = ZS(d["painting"], d["source_language"]); zt = ZS(d["painting"], d["target_language"])
    k = np.array([kst.get((s_, t_), glob) for s_, t_ in zip(d["source_language"], d["target_language"])])
    cond = zt + k * (xs - zs)
    si = np.array([L2I[l] for l in d["source_language"]]); ti = np.array([L2I[l] for l in d["target_language"]])
    return xs, zs, zt, k, cond, si, ti


def st2_X(d, kst, glob, variant):
    xs, zs, zt, k, cond, si, ti = st2_feats(d, kst, glob); n = len(d)
    T = np.zeros((n, len(LANGS))); S = np.zeros((n, len(LANGS))); T[np.arange(n), ti] = 1; S[np.arange(n), si] = 1
    xs_ = xs[:, None]; cols = [xs_, T, S, T * xs_, S * xs_]
    if variant != "noimg":
        cols += [zt[:, None], zs[:, None], (xs - zs)[:, None], T * zt[:, None], cond[:, None], (k * (xs - zs))[:, None]]
    return np.hstack(cols)


def st2_fit(d, variant, C=0.5):
    kst, glob = pair_gain(d)
    w = np.r_[d["k"] / d["n"], (d["n"] - d["k"]) / d["n"]]; yy = np.r_[np.ones(len(d)), np.zeros(len(d))]
    if variant == "hgb":
        def Xh(q):
            xs, zs, zt, k, cond, si, ti = st2_feats(q, kst, glob)
            return np.column_stack([xs, zs, zt, xs - zs, cond, si, ti])
        X = Xh(d)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                           l2_regularization=1.0, categorical_features=[5, 6], random_state=0)
        m.fit(np.vstack([X, X]), yy, sample_weight=w)
        return lambda q: m.predict_proba(Xh(q))[:, 1]
    X = st2_X(d, kst, glob, variant)
    m = LogisticRegression(C=C, max_iter=4000).fit(np.vstack([X, X]), yy, sample_weight=w)
    return lambda q: m.predict_proba(st2_X(q, kst, glob, variant))[:, 1]


ST2_CANDS = [("noimg", 0.5), ("img", 0.05), ("img", 0.5), ("hgb", None)]
tri_fold = tri["painting"].map(fold_of).to_numpy() % 3
oof = {c: np.zeros(len(tri)) for c in ST2_CANDS}
for f in range(3):
    trn, tst = tri[tri_fold != f], tri[tri_fold == f]
    for c in ST2_CANDS:
        oof[c][tri_fold == f] = st2_fit(trn, c[0], c[1] if c[1] else 0.5)(tst)
    log(f"   ST2 fold {f + 1}/3 done")
best_lr = min([c for c in ST2_CANDS if c[0] == "img"], key=lambda c: st2_score(tri.assign(p=oof[c]), "p"))
oof["blend"] = (oof[best_lr] + oof[("hgb", None)]) / 2
st2_cv = pd.DataFrame([dict(candidate=str(c), cv_logloss=st2_score(tri.assign(p=oof[c]), "p")) for c in oof]).sort_values("cv_logloss")
print(st2_cv.to_string(index=False))
ST2_CHOICE = st2_cv.iloc[0]["candidate"]
log(f"ST2 chosen by CV: {ST2_CHOICE}")
_m_lr = st2_fit(tri, best_lr[0], best_lr[1]); _m_hgb = st2_fit(tri, "hgb")
_m_no = st2_fit(tri, "noimg", 0.5)
st2_model = {"blend": lambda q: (_m_lr(q) + _m_hgb(q)) / 2, str(("hgb", None)): _m_hgb,
             str(("noimg", 0.5)): _m_no}.get(ST2_CHOICE, _m_lr)
ST2_VAR, ST2_C = ST2_CHOICE, best_lr[1]

if not CFG["FINAL_MODE"] and ("dev", "st2") in phase_files:
    g = phase_files[("dev", "st2")].merge(val_elig.rename(columns={"language": "target_language"})[["painting", "target_language", "k", "n"]],
                                          on=["painting", "target_language"])
    g["prior"] = g["target_language"].map(lang_prior).fillna(overall_prior)
    g["blend_base"] = 0.55 * g["source_p_positive"] + 0.45 * g["prior"]
    g["noimg"] = _m_no(g); g["lr"] = _m_lr(g); g["hgb"] = _m_hgb(g); g["ours"] = st2_model(g)
    for name, col in [("Target-language prior", "prior"), ("Official baseline (blend w=0.55), reproduced", "blend_base"),
                      ("  ours without image (language-pair logistic)", "noimg"),
                      ("  ours logistic + image + surprise transfer", "lr"), ("  ours boosted trees", "hgb"),
                      (f"SUBMITTED = {ST2_CHOICE} (chosen by CV)", "ours")]:
        RESULTS.append(dict(subtask="ST2", system=name, dev_score=st2_score(g, col), metric="log loss bits (lower=better)"))
for ph in PHASES:
    if (ph, "st2") in phase_files:
        t = phase_files[(ph, "st2")].copy()
        for c in ["source_language", "target_language"]:
            t[c] = t[c].astype(str).str.strip().replace(FIX_LANG)
        t["p_positive"] = np.clip(st2_model(t), 0.01, 0.99).round(6)
        p = WORK / "results" / f"st2_{ph}_predictions.csv"
        t[["painting", "source_language", "target_language", "p_positive"]].to_csv(p, index=False)
        with zipfile.ZipFile(WORK / "submissions" / f"st2_{ph}_submission.zip", "w") as z:
            z.write(p, arcname="predictions.csv")
        log(f"ST2 {ph} submission written ({len(t)} rows)")

FS = None; BETA = GAMMA = f_ho_text = f_ho_mm = None; B_TEXT = B_MM = np.zeros(8); LOG = {}; ENS_W_ST1 = {}
per_lang = None; decoy_report = {}
if CFG['RUN_ST1']:
    # =====================================================================================
    # STEP 6 -- ST1 ASSEMBLY (after the GPU jobs finish)
    #   text-only  = average of the fine-tuned encoders + class biases tuned on the holdout
    #   multimodal = text  +  beta * [ log p(emotion | painting, language) - log p(emotion | language) ]
    #                (a "product of experts": the image adds evidence the caption does not contain)
    # =====================================================================================
    log("Waiting for the ST1 GPU jobs ...")
    trainer_thread.join()
    log(f"ST1 jobs: {JOB_STATUS}")


    def lang_macro_f1(y, p, langs):
        u, li = np.unique(langs, return_inverse=True)
        cm = np.bincount(li * 64 + y * 8 + p, minlength=len(u) * 64).reshape(len(u), 8, 8).astype(float)
        tp = np.diagonal(cm, axis1=1, axis2=2); gold = cm.sum(2); pred = cm.sum(1)
        f1 = np.where(tp > 0, 2 * tp / np.maximum(gold + pred, 1e-9), 0.0); present = gold > 0
        per = (f1 * present).sum(1) / present.sum(1)
        return float(per.mean()), dict(zip(u, per))


    def tune_bias(S, y, langs, grid=np.linspace(-1.5, 1.5, 31), rounds=3):
        b = np.zeros(8); best = lang_macro_f1(y, S.argmax(1), langs)[0]
        for _ in range(rounds):
            for c in range(8):
                for val in grid:
                    bb = b.copy(); bb[c] = val; s = lang_macro_f1(y, (S + bb).argmax(1), langs)[0]
                    if s > best + 1e-9:
                        best, b = s, bb
        return b, best


    done_jobs = [p.parent for p in sorted((WORK / "st1_jobs").glob("*/done.json"))]
    done_jobs = [j for j in done_jobs if (j / "logits.npz").exists()]
    if not done_jobs:
        raise SystemExit("No ST1 job finished -- see WORK/logs/st1_*.log")
    _best = {j: json.load(open(j / "done.json"))["best_holdout_f1"] for j in done_jobs}
    _top = max(_best.values())
    for j, s_ in _best.items():
        if s_ < _top - 0.05:
            log(f"Excluding ST1 job '{j.name}' from the ensemble (holdout F1 {s_:.4f} vs best {_top:.4f})")
    done_jobs = [j for j in done_jobs if _best[j] >= _top - 0.05]
    if not (done_jobs[0] / "holdout_meta.csv").exists():      # re-used jobs from a zip: rebuild the row order
        _df = pd.read_csv(REPO / "annotations" / "artelingo28_train_val.csv")   # exactly as the worker does
        _df["language"] = _df["language"].astype(str).str.strip().replace(FIX_LANG)
        _df["emotion"] = _df["emotion"].astype(str).str.strip().str.lower()
        _df = _df[_df["emotion"].isin(E2I)].copy(); _df["label"] = _df["emotion"].map(E2I)
        _df["image_name"] = _df["image_name"].astype(str).str.strip()
        _pool = _df[_df["split"].isin(TRAIN_SPLITS)]
        _cols = ["painting", "image_name", "language", "label"]
        _pool[_pool["painting"].isin(set(HOLDOUT))].reset_index(drop=True)[_cols].to_csv(done_jobs[0] / "holdout_meta.csv", index=False)
        _df[_df["split"] == "val"].reset_index(drop=True)[_cols].to_csv(done_jobs[0] / "val_meta.csv", index=False)
    HO = pd.read_csv(done_jobs[0] / "holdout_meta.csv"); VA = pd.read_csv(done_jobs[0] / "val_meta.csv")
    for j in done_jobs:   # every job must have predicted the same rows
        _z = np.load(j / "logits.npz")
        assert len(_z["holdout"]) == len(HO) and len(_z["val"]) == len(VA), f"row mismatch in job {j.name}" 
    LOG = {j.name: np.load(j / "logits.npz") for j in done_jobs}
    lsm = lambda x: x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    LSM = {j: {k: lsm(LOG[j][k]) for k in LOG[j].files} for j in LOG}
    yH, lH = HO["label"].to_numpy(), HO["language"].to_numpy()

    # greedy ensemble selection over the fine-tuned encoders (with replacement), on the holdout
    ho_f1 = lambda W: lang_macro_f1(yH, (sum(w * LSM[j]["holdout"] for j, w in W.items()) / sum(W.values())).argmax(1), lH)[0]
    first = max(LOG, key=lambda j: ho_f1({j: 1})); ENS_W_ST1 = {first: 1}; cur = ho_f1(ENS_W_ST1)
    for _ in range(12):
        sc, j = max((ho_f1({**ENS_W_ST1, j: ENS_W_ST1.get(j, 0) + 1}), j) for j in LOG)
        if sc <= cur + 1e-4:
            break
        ENS_W_ST1[j] = ENS_W_ST1.get(j, 0) + 1; cur = sc
    log(f"ST1 encoder ensemble {ENS_W_ST1} | holdout F1 {cur:.4f}")
    ens = {k: lsm(sum(w * LSM[j][k] for j, w in ENS_W_ST1.items()) / sum(ENS_W_ST1.values())) for k in LOG[first].files}

    # language prior p(emotion | language), from the image expert's own training pairs
    cnt = tp_fit.groupby("language")[C8].sum() + 1
    LOGPRIOR = np.log(cnt.div(cnt.sum(axis=1), axis=0)).reindex(LANGS).to_numpy()
    img2paint = {}
    for p_, im_ in paint2img.items():
        img2paint.setdefault(im_, p_)

    # ---- image expert candidates: each image encoder alone, and all of them together ----
    def make_feat(idxs):
        M = np.stack([np.concatenate([parts[i][n] for i in idxs]) for n in img_names]).astype(np.float32)
        Ms = (M - M.mean(0)) / (M.std(0) + 1e-6)

        def f(ps):
            r = img_rows(ps)
            return torch.tensor(np.where((r >= 0)[:, None], Ms[np.maximum(r, 0)], 0.0), dtype=torch.float32)
        return f

    FEATSETS = {PART_TAGS[i]: [i] for i in range(len(parts))}
    if len(parts) > 1:
        FEATSETS["+".join(PART_TAGS)] = list(range(len(parts)))
    EXPERTS = {}; _dev = "cuda" if torch.cuda.is_available() else "cpu"   # GPUs are free again at this point
    for fs_name, idxs in FEATSETS.items():
        feat = make_feat(idxs); members, steps_ = [], []
        for sd in range(CFG["IMG_EXPERT_SEEDS"]):
            fn, st_ = fit_mlp(tp_fit, tp_hold, seed=sd, feat=feat, device=_dev); members.append(fn); steps_.append(st_)
        # holdout paintings: out-of-sample members.  Val / test paintings: members refit on ALL training
        # paintings (holdout included) with the step count found above.
        full = [fit_mlp(train_pairs, None, steps=st_, seed=sd, feat=feat, device=_dev)[0] for sd, st_ in enumerate(steps_)]
        avg = lambda fns: (lambda ps, ls: np.log(np.mean([np.exp(fn(ps, ls)) for fn in fns], axis=0) + 1e-9))
        EXPERTS[fs_name] = dict(oos=avg(members), full=avg(full), steps=steps_)
        log(f"ST1 image expert '{fs_name}': {CFG['IMG_EXPERT_SEEDS']} seeds, early-stop steps {steps_}")

    def img_evidence(paintings, langs, fs, which="full"):
        return EXPERTS[fs][which](list(paintings), list(langs)) - LOGPRIOR[[L2I[l] for l in langs]]

    def mm_scores(S, E, beta, gamma):
        """Confidence-gated product of experts: the image counts more when the caption model is unsure."""
        gate = (1.0 - np.exp(S).max(1, keepdims=True)) ** gamma
        return S + beta * gate * E

    # ---- simulated decoy test on the holdout (same construction as the organizers': a random other painting) ----
    hp = HO["painting"].to_numpy(); up = np.unique(hp); DECOYS = []
    for d_ in range(CFG["DECOY_DRAWS"]):
        rng_ = np.random.default_rng(1000 + d_); dec = rng_.choice(up, len(hp))
        while (dec == hp).any():
            bad_ = dec == hp; dec[bad_] = rng_.choice(up, bad_.sum())
        DECOYS.append(dec)

    def decoy_p(pr_real, pr_dec, y):
        rw = int(((pr_real == y) & (pr_dec != y)).sum()); ww = int(((pr_real != y) & (pr_dec == y)).sum())
        return (binomtest(rw, rw + ww, 0.5, alternative="greater").pvalue if rw + ww else 1.0), rw, ww

    B_TEXT, f_ho_text = tune_bias(ens["holdout"], yH, lH)
    grid_rows = []
    for fs_name in EXPERTS:
        E_real = img_evidence(HO["painting"], HO["language"], fs_name, "oos")
        E_decs = [img_evidence(dec, HO["language"], fs_name, "oos") for dec in DECOYS]
        for gamma in [0.0, 0.5, 1.0]:
            for beta in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]:
                b, s_ = tune_bias(mm_scores(ens["holdout"], E_real, beta, gamma), yH, lH)
                pr = (mm_scores(ens["holdout"], E_real, beta, gamma) + b).argmax(1)
                ps_ = [decoy_p(pr, (mm_scores(ens["holdout"], Ed, beta, gamma) + b).argmax(1), yH) for Ed in E_decs]
                worst = max(ps_, key=lambda t: t[0])
                grid_rows.append(dict(features=fs_name, beta=beta, gamma=gamma, holdout_f1=s_, decoy_p_worst=worst[0],
                                      real_wins=worst[1], wrong_wins=worst[2], bias=b))
    GRID = pd.DataFrame(grid_rows)
    GRID.drop(columns="bias").to_csv(WORK / "results" / "st1_beta_gamma_grid_holdout.csv", index=False)
    ok = GRID[GRID["decoy_p_worst"] < CFG["DECOY_P_TARGET"]]
    if len(ok):
        pick = ok.loc[ok["holdout_f1"].idxmax()]
    else:
        log("WARNING: no setting passes the simulated decoy test -> taking the one with the smallest p")
        pick = GRID.loc[GRID["decoy_p_worst"].idxmin()]
    BETA, GAMMA, B_MM, f_ho_mm, FS = float(pick["beta"]), float(pick["gamma"]), pick["bias"], float(pick["holdout_f1"]), pick["features"]
    unconstrained = GRID.loc[GRID["holdout_f1"].idxmax()]
    log(f"ST1 multimodal: unconstrained best holdout F1 {unconstrained['holdout_f1']:.4f} (p={unconstrained['decoy_p_worst']:.3g}) | "
        f"decoy-safe pick {f_ho_mm:.4f}: features={FS}, beta={BETA}, gamma={GAMMA}, simulated decoy p={pick['decoy_p_worst']:.2e} "
        f"({int(pick['real_wins'])} vs {int(pick['wrong_wins'])})")
    IMG_EXPERT = lambda ps, ls: EXPERTS[FS]["full"](list(ps), list(ls))
    E_HO = img_evidence(HO["painting"], HO["language"], FS, "oos")
    E_VA = img_evidence(VA["painting"], VA["language"], FS)
    _img_evidence_any = img_evidence
    img_evidence = lambda ps, ls: _img_evidence_any(ps, ls, FS)
    log(f"ST1 holdout: text {f_ho_text:.4f} | multimodal {f_ho_mm:.4f} (beta={BETA}, gamma={GAMMA})")

    np.savez_compressed(WORK / "results" / "st1_assembly_inputs.npz", **{f"ens_{k}": v for k, v in ens.items()},
                        E_holdout=E_HO, E_val=E_VA, y_holdout=yH, lang_holdout=lH.astype(str))
    text_pred = lambda S: (S + B_TEXT).argmax(1)
    mm_pred = lambda S, E: (mm_scores(S, E, BETA, GAMMA) + B_MM).argmax(1)
    per_lang = None
    if not CFG["FINAL_MODE"]:
        yV, lV = VA["label"].to_numpy(), VA["language"].to_numpy()
        RESULTS += [dict(subtask="ST1", system="Published text-only baseline (XLM-R base)", dev_score=0.550, metric="lang-avg macro-F1"),
                    dict(subtask="ST1", system="Published multimodal baseline (XLM-R + ViT)", dev_score=0.535, metric="lang-avg macro-F1")]
        for j in LOG:
            RESULTS.append(dict(subtask="ST1", system=f"Ours single model: {j} (text)", dev_score=lang_macro_f1(yV, LOG[j]["val"].argmax(1), lV)[0], metric="lang-avg macro-F1"))
        RESULTS.append(dict(subtask="ST1", system="Ours ensemble, no bias tuning (text)", dev_score=lang_macro_f1(yV, ens["val"].argmax(1), lV)[0], metric="lang-avg macro-F1"))
        ftxt, pl_txt = lang_macro_f1(yV, text_pred(ens["val"]), lV)
        fmm, pl_mm = lang_macro_f1(yV, mm_pred(ens["val"], E_VA), lV)
        shuf = VA.sample(frac=1, random_state=0)
        fsh = lang_macro_f1(yV, mm_pred(ens["val"], img_evidence(shuf["painting"].to_numpy(), VA["language"])), lV)[0]
        fimg = lang_macro_f1(yV, IMG_EXPERT(VA["painting"], VA["language"]).argmax(1), lV)[0]
        RESULTS += [dict(subtask="ST1", system=f"SUBMITTED text-only: ensemble {ENS_W_ST1} + class bias", dev_score=ftxt, metric="lang-avg macro-F1"),
                    dict(subtask="ST1", system=f"SUBMITTED multimodal: + gated image expert (beta={BETA}, gamma={GAMMA})", dev_score=fmm, metric="lang-avg macro-F1"),
                    dict(subtask="ST1", system="  multimodal with val images shuffled (ablation)", dev_score=fsh, metric="lang-avg macro-F1"),
                    dict(subtask="ST1", system=f"  image expert alone ({FS} x language)", dev_score=fimg, metric="lang-avg macro-F1")]
        per_lang = pd.DataFrame(dict(language=list(pl_txt), f1_text=list(pl_txt.values()),
                                     f1_multimodal=[pl_mm[l] for l in pl_txt]))
        per_lang["delta"] = per_lang["f1_multimodal"] - per_lang["f1_text"]
        per_lang = per_lang.sort_values("f1_text").round(4)
        per_lang.to_csv(WORK / "results" / "st1_per_language_val.csv", index=False)

    decoy_report = {}
    for ph in PHASES:
        key = f"phase_{ph}"
        if (ph, "st1") not in phase_files or key not in ens:
            continue
        t = phase_files[(ph, "st1")].copy()
        t["language"] = t["language"].astype(str).str.strip().replace(FIX_LANG)
        t["image"] = t["image"].astype(str).str.strip()
        t_paint = [img2paint.get(im, "") for im in t["image"]]
        E_T = img_evidence(t_paint, t["language"].tolist())
        t["label_text"] = [EMOTIONS[i] for i in text_pred(ens[key])]
        t["label_mm"] = [EMOTIONS[i] for i in mm_pred(ens[key], E_T)]
        pt, pm = WORK / "results" / f"st1_{ph}_predictions_text.csv", WORK / "results" / f"st1_{ph}_predictions_multimodal.csv"
        t[["id", "label_text"]].rename(columns={"label_text": "label"}).to_csv(pt, index=False)
        t[["id", "label_mm"]].rename(columns={"label_mm": "label"}).to_csv(pm, index=False)
        with zipfile.ZipFile(WORK / "submissions" / f"st1_{ph}_submission.zip", "w") as z:
            z.write(pt, arcname="predictions_text.csv"); z.write(pm, arcname="predictions_multimodal.csv")
        log(f"ST1 {ph} submission written ({len(t)} rows, decoys included)")
        if ph == "dev":   # local copy of the organizers' decoy checks (real rows are the ones matching val)
            gold = d8[d8["split"] == "val"][["language", "caption", "image_name", "emotion"]].drop_duplicates(["language", "caption", "image_name"])
            m = t.merge(gold.rename(columns={"image_name": "image"}), on=["language", "caption", "image"], how="left")
            real = m[m["emotion"].notna()]; dec = m[m["emotion"].isna()]
            pairs = real.merge(dec, on=["language", "caption"], suffixes=("_r", "_d"))
            agree = float((pairs["label_text_r"] == pairs["label_text_d"]).mean())
            rw = int(((pairs["label_mm_r"] == pairs["emotion_r"]) & (pairs["label_mm_d"] != pairs["emotion_r"])).sum())
            ww = int(((pairs["label_mm_r"] != pairs["emotion_r"]) & (pairs["label_mm_d"] == pairs["emotion_r"])).sum())
            pval = binomtest(rw, rw + ww, 0.5, alternative="greater").pvalue if rw + ww > 0 else 1.0
            decoy_report = dict(text_only_agreement=round(agree, 4), text_only_pass=bool(agree >= 0.99), mm_real_image_wins=rw,
                                mm_wrong_image_wins=ww, mm_mcnemar_p=float(pval), mm_pass=bool(pval < 0.05))
            log(f"Decoy checks (dev): {decoy_report}")

# =====================================================================================
# STEP 7 -- RESULTS TABLE + DOWNLOADABLE ZIPS
# =====================================================================================
res = pd.DataFrame(RESULTS)
res.to_csv(WORK / "results" / "results_table.csv", index=False)
summary = dict(final_mode=CFG["FINAL_MODE"], st1_jobs={j: json.load(open(WORK / "st1_jobs" / j / "done.json")) for j in LOG},
               st1_beta=BETA, st1_gamma=GAMMA, st1_image_features=FS, st1_ensemble=ENS_W_ST1, st3_ensemble=ENS_W, st1_bias_text=B_TEXT.round(3).tolist(), st1_bias_mm=B_MM.round(3).tolist(),
               st1_holdout=dict(text=f_ho_text, multimodal=f_ho_mm), decoy_checks=decoy_report,
               st2_choice=ST2_CHOICE, st3_choice=ST3_CHOICE,
               st3_cv=st3_cv.to_dict("records"), st2_cv=st2_cv.to_dict("records"),
               minutes_total=round((time.time() - T_START) / 60, 1))
json.dump(summary, open(WORK / "results" / "summary.json", "w"), indent=1, default=str)

pd.set_option("display.width", 200)
print("\n" + "=" * 100 + "\nFINAL COMPARISON ON THE DEV SET (val split; nothing was tuned on it)\n" + "=" * 100)
if len(res):
    for st, g in res.groupby("subtask"):
        print(f"\n--- {st} ---")
        print(g.drop(columns=["subtask"]).dropna(axis=1, how="all").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
if per_lang is not None:
    print("\n--- ST1 per language (val), sorted by text-only F1 ---")
    print(per_lang.to_string(index=False))
    print(f"multimodal > text-only in {(per_lang['delta'] > 0).sum()} of {len(per_lang)} languages")
if decoy_report:
    print("\nDecoy checks:", json.dumps(decoy_report))

with zipfile.ZipFile(WORK / "ALL_RESULTS.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for folder in ["submissions", "results", "logs"]:
        for p in (WORK / folder).rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p.relative_to(WORK)))
    for p in (WORK / "st1_jobs").rglob("*"):
        if p.is_file() and p.suffix in {".csv", ".json", ".npz"} and not p.name.endswith("_meta.csv"):
            z.write(p, arcname=str(p.relative_to(WORK)))
    z.write(WORK / "config_used.json", arcname="config_used.json")
log(f"Everything saved. Download: {WORK / 'ALL_RESULTS.zip'}  and  {WORK / 'submissions'}")
try:
    from IPython.display import FileLink, display
    display(FileLink(str(Path(WORK / "ALL_RESULTS.zip").relative_to(Path.cwd()))))
    for p in sorted((WORK / "submissions").glob("*.zip")):
        display(FileLink(str(p.relative_to(Path.cwd()))))
except Exception:
    pass
