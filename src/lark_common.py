"""Shared configuration, data preparation, feature extraction and evaluation for LARK-Net."""
import os, json, time, math, random, glob
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Project settings
# ---------------------------------------------------------------------------
# (English name, genus, species epithet); the list order defines the class labels
SPECIES = [
    ("Asian Koel",               "Eudynamys",   "scolopaceus"),
    ("Common Iora",              "Aegithina",   "tiphia"),
    ("White-cheeked Barbet",     "Psilopogon",  "viridis"),
    ("White-throated Kingfisher", "Halcyon",    "smyrnensis"),
    ("Red-whiskered Bulbul",     "Pycnonotus",  "jocosus"),
    ("Common Tailorbird",        "Orthotomus",  "sutorius"),
    ("Purple-rumped Sunbird",    "Leptocoma",   "zeylonica"),
    ("Puff-throated Babbler",    "Pellorneum",  "ruficeps"),
    ("Malabar Whistling Thrush", "Myophonus",   "horsfieldii"),
    ("Greater Coucal",           "Centropus",   "sinensis"),
]
CONFUSABLE_PAIRS = [("Asian Koel", "Greater Coucal")]

PRIMARY_COUNTRY = "India"
EXTRA_COUNTRIES = ["Sri Lanka", "Nepal", "Bangladesh", "Bhutan"]
QUALITIES = ("A", "B")
MIN_LEN_S, MAX_LEN_S = 3, 120     # recording length filter (seconds)
MAX_RECS_PER_SPECIES = 150
MAX_RECS_PER_RECORDIST = 20       # applied within each species

# Audio / features
SR = 32000
CHUNK_S, HOP_S = 3.0, 1.5
MAX_CHUNKS_PER_REC = 4
N_MELS, N_FFT, HOP_LEN, FMIN, FMAX = 128, 1024, 512, 150, 14000

# Experiments
SPLIT_SEED = 0
SPLIT_FRACS = (0.70, 0.15, 0.15)  # train / val / test, by RECORDING
SEEDS = [42, 1, 123]

QUICK = os.environ.get("LARK_QUICK", "0") == "1"   # short schedules, for testing the pipeline


# ---------------------------------------------------------------------------
# 2. Paths
# ---------------------------------------------------------------------------
def get_project_dir():
    d = os.environ.get("LARK_DIR")
    if d is None:
        d = "/content/drive/MyDrive/LARKNet" if os.path.exists("/content/drive") else "./lark_project"
    for sub in ["raw", "metadata", "features", "features/cache", "results", "results/preds",
                "results/figures", "models"]:
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


def species_key(name):
    """Safe file name from a species or model name."""
    import re
    name = re.sub(r"(?<=\S)\+", " plus", name)      # "LARK-Net-E+" -> "...e_plus"; " + " unchanged
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 3. Xeno-canto search and download (API v3)
# ---------------------------------------------------------------------------
XC_API = "https://xeno-canto.org/api/3/recordings"


def parse_length(s):
    try:
        parts = [float(p) for p in str(s).split(":")]
        sec = 0.0
        for p in parts:
            sec = sec * 60 + p
        return sec
    except Exception:
        return float("nan")


def xc_search(query, key, max_pages=20, sleep=1.0):
    import requests
    recs, page, npages = [], 1, 1
    while page <= npages and page <= max_pages:
        for attempt in range(3):
            try:
                r = requests.get(XC_API, params={"query": query, "key": key,
                                                 "page": page, "per_page": 500}, timeout=60)
                r.raise_for_status()
                js = r.json()
                break
            except Exception as e:
                if attempt == 2:
                    raise RuntimeError(f"Xeno-canto query failed: {query!r}: {e}")
                time.sleep(5)
        recs += js.get("recordings", [])
        npages = int(js.get("numPages", 1))
        page += 1
        time.sleep(sleep)
    return recs


def xc_species_records(gen, sp, key, countries):
    """All recordings of one species from the given countries (tries two tag styles)."""
    out = []
    for cnt in countries:
        got = []
        for q in (f'gen:{gen} sp:{sp} cnt:"{cnt}"', f'sp:"{gen} {sp}" cnt:"{cnt}"'):
            try:
                got = xc_search(q, key)
            except RuntimeError as e:
                print("  ", e)
                got = []
            if got:
                break
        out += got
    # keep only exact species matches
    out = [r for r in out if str(r.get("gen", "")).lower() == gen.lower()
           and str(r.get("sp", "")).lower() == sp.lower()]
    seen, uniq = set(), []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"]); uniq.append(r)
    return uniq


def select_recordings(recs, rng):
    """Filter by quality/length, balance recordists, prefer India, cap the count."""
    rows = []
    for r in recs:
        L = parse_length(r.get("length", ""))
        if r.get("q") not in QUALITIES or not (MIN_LEN_S <= L <= MAX_LEN_S):
            continue
        rows.append(dict(xc_id=str(r["id"]), country=r.get("cnt", ""), q=r.get("q"),
                         length_s=L, recordist=r.get("rec", ""), license=r.get("lic", ""),
                         url=r.get("file", ""), type=r.get("type", "")))
    if not rows:
        return pd.DataFrame(rows)
    df = pd.DataFrame(rows)
    df["india"] = (df["country"] == PRIMARY_COUNTRY).astype(int)
    df["qrank"] = (df["q"] == "A").astype(int)
    df["rnd"] = rng.random(len(df))
    df = df.sort_values(["india", "qrank", "rnd"], ascending=[False, False, True])
    df = df.groupby("recordist", group_keys=False).head(MAX_RECS_PER_RECORDIST)
    df = df.sort_values(["india", "qrank", "rnd"], ascending=[False, False, True])
    return df.head(MAX_RECS_PER_SPECIES).drop(columns=["india", "qrank", "rnd"]).reset_index(drop=True)


def is_audio(path):
    """False for the web pages returned for restricted or failed downloads."""
    with open(path, "rb") as f:
        head = f.read(64).lstrip()
    return len(head) > 0 and head[:1] not in (b"<", b"{")


def download_file(url, path, retries=3):
    import requests
    if os.path.exists(path) and os.path.getsize(path) > 1000 and is_audio(path):
        return True
    if not isinstance(url, str) or not url:
        return False
    if url.startswith("//"):
        url = "https:" + url
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            if os.path.getsize(path) > 1000 and is_audio(path):
                return True
            os.remove(path)
            return False
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    return False


# ---------------------------------------------------------------------------
# 4. Recording-level split (chunks of one recording never cross splits)
# ---------------------------------------------------------------------------
def make_split(meta):
    rng = np.random.default_rng(SPLIT_SEED)
    split = {}
    for lab, g in meta.groupby("label"):
        ids = sorted(g["xc_id"].astype(str).unique())
        rng.shuffle(ids)
        n = len(ids)
        n_tr = int(round(SPLIT_FRACS[0] * n)); n_va = int(round(SPLIT_FRACS[1] * n))
        for i, x in enumerate(ids):
            split[x] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return meta["xc_id"].astype(str).map(split)


# ---------------------------------------------------------------------------
# 5. Audio -> chunks -> features
# ---------------------------------------------------------------------------
_HP = None
def _highpass(y):
    global _HP
    from scipy.signal import butter, sosfilt
    if _HP is None:
        _HP = butter(4, 1000, btype="highpass", fs=SR, output="sos")
    return sosfilt(_HP, y)


def load_chunks(path):
    """Load a recording and return up to MAX_CHUNKS_PER_REC 3-s chunks with the
    most bird-band energy (>1 kHz), each peak-normalised. Shape (k, SR*CHUNK_S)."""
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    L, H = int(CHUNK_S * SR), int(HOP_S * SR)
    if len(y) < L:
        y = np.pad(y, (0, L - len(y)))
    starts = list(range(0, len(y) - L + 1, H)) or [0]
    yh = _highpass(y)
    energy = np.array([np.sqrt(np.mean(yh[s:s + L] ** 2)) for s in starts])
    order = np.argsort(-energy)
    keep = [i for i in order if energy[i] >= 0.3 * energy[order[0]]][:MAX_CHUNKS_PER_REC]
    keep = sorted(keep)
    chunks = []
    for i in keep:
        c = y[starts[i]:starts[i] + L].astype(np.float32)
        c = c / (np.max(np.abs(c)) + 1e-8)
        chunks.append(c)
    return np.stack(chunks)


def load_chunks_robust(path):
    """load_chunks, with an ffmpeg conversion for files librosa cannot decode."""
    import subprocess, tempfile
    try:
        return load_chunks(path)
    except Exception:
        tmp = os.path.join(tempfile.gettempdir(), "lark_tmp.wav")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", path, "-ac", "1",
                        "-ar", str(SR), tmp], check=True, capture_output=True)
        return load_chunks(tmp)


def logmel(chunk):
    import librosa
    m = librosa.feature.melspectrogram(y=chunk, sr=SR, n_fft=N_FFT, hop_length=HOP_LEN,
                                       n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0)
    return librosa.power_to_db(m, ref=np.max, top_db=80.0).astype(np.float16)  # [-80, 0]


HAND_FEATURE_NAMES = None
def handcrafted(chunk):
    """170 acoustic features (MFCCs with deltas, spectral shape, chroma, ZCR, RMS),
    each summarised by its mean and standard deviation over time."""
    import librosa
    global HAND_FEATURE_NAMES
    y = chunk
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LEN))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20)
    d1 = librosa.feature.delta(mfcc); d2 = librosa.feature.delta(mfcc, order=2)
    feats = {
        "mfcc": mfcc, "mfcc_d1": d1, "mfcc_d2": d2,
        "centroid": librosa.feature.spectral_centroid(S=S, sr=SR),
        "bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=SR),
        "rolloff": librosa.feature.spectral_rolloff(S=S, sr=SR),
        "flatness": librosa.feature.spectral_flatness(S=S),
        "contrast": librosa.feature.spectral_contrast(S=S, sr=SR, fmin=200.0),
        "chroma": librosa.feature.chroma_stft(S=S ** 2, sr=SR),
        "zcr": librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LEN),
        "rms": librosa.feature.rms(S=S, frame_length=N_FFT),
    }
    vec, names = [], []
    for k, v in feats.items():
        v = np.atleast_2d(v)
        for stat, f in (("mean", np.mean), ("std", np.std)):
            vals = f(v, axis=1)
            vec.append(vals)
            names += [f"{k}_{stat}_{i}" for i in range(len(vals))]
    HAND_FEATURE_NAMES = names
    return np.concatenate(vec).astype(np.float32)


class Embedder:
    """Frozen PANNs CNN14 (AudioSet), one 2048-d embedding per chunk.
    BirdNET and Perch are avoided because they were trained on Xeno-canto and
    may have seen the test recordings."""
    def __init__(self, kind="panns", device=None):
        self.kind = kind
        if kind == "panns":
            import torch
            from panns_inference import AudioTagging
            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = AudioTagging(checkpoint_path=None, device=device)
            self.dim = 2048
            self.n_params = sum(p.numel() for p in self.model.model.parameters())
        elif kind == "random":   # random projection, for testing the pipeline offline
            rng = np.random.default_rng(0)
            self.W = rng.standard_normal((N_MELS, 256)).astype(np.float32) / np.sqrt(N_MELS)
            self.dim, self.n_params = 512, self.W.size
        else:
            raise ValueError(kind)

    def __call__(self, chunks, mels=None):
        if self.kind == "panns":
            out = []
            for i in range(0, len(chunks), 32):
                _, emb = self.model.inference(chunks[i:i + 32].astype(np.float32))
                out.append(emb)
            return np.concatenate(out).astype(np.float32)
        m = mels.astype(np.float32)               # (n, mels, T)
        z = np.einsum("nmt,mk->nkt", m, self.W)
        return np.concatenate([z.mean(2), z.std(2)], 1).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Loading features for the model notebooks
# ---------------------------------------------------------------------------
def load_features(project_dir=None):
    d = project_dir or get_project_dir()
    f = np.load(os.path.join(d, "features", "features.npz"), allow_pickle=True)
    data = {k: f[k] for k in f.files}
    with open(os.path.join(d, "features", "features_meta.json")) as fh:
        data["meta"] = json.load(fh)
    data["classes"] = list(data["meta"]["classes"])
    return data


def split_idx(data, name):
    return np.where(data["split"] == name)[0]


def standardise(train, *others):
    mu = train.mean(0, keepdims=True); sd = train.std(0, keepdims=True) + 1e-6
    return [(x - mu) / sd for x in (train,) + others]


# ---------------------------------------------------------------------------
# 7. Metrics, logging, plots
# ---------------------------------------------------------------------------
def recording_level(probs, rec_ids, y):
    """Average chunk probabilities within each recording."""
    df = pd.DataFrame(probs); df["rec"] = rec_ids; df["y"] = y
    g = df.groupby("rec")
    P = g[[c for c in df.columns if c not in ("rec", "y")]].mean().values
    Y = g["y"].first().values
    return P, Y


def compute_metrics(probs, y, rec_ids):
    from sklearn.metrics import accuracy_score, f1_score
    pred = probs.argmax(1)
    P, Y = recording_level(probs, rec_ids, y)
    return dict(chunk_acc=accuracy_score(y, pred),
                chunk_macro_f1=f1_score(y, pred, average="macro"),
                rec_acc=accuracy_score(Y, P.argmax(1)),
                rec_macro_f1=f1_score(Y, P.argmax(1), average="macro"))


def results_path(project_dir=None):
    return os.path.join(project_dir or get_project_dir(), "results", "results.csv")


def already_done(model_name, seed, project_dir=None):
    p = results_path(project_dir)
    if not os.path.exists(p):
        return False
    df = pd.read_csv(p)
    return ((df["model"] == model_name) & (df["seed"] == seed)).any()


def log_result(model_name, family, seed, probs, data, test_idx, train_time_s,
               trainable_params, inference_params, notes="", extra=None, project_dir=None):
    d = project_dir or get_project_dir()
    y, rec = data["y"][test_idx], data["xc_id"][test_idx]
    m = compute_metrics(probs, y, rec)
    row = dict(model=model_name, family=family, seed=seed, **{k: round(v, 4) for k, v in m.items()},
               train_time_s=round(train_time_s, 1), trainable_params=int(trainable_params),
               inference_params=int(inference_params), notes=notes,
               timestamp=time.strftime("%Y-%m-%d %H:%M"))
    p = results_path(d)
    df = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    df = df[~((df.get("model") == model_name) & (df.get("seed") == seed))] if len(df) else df
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(p, index=False)
    fn = f"{species_key(model_name)}_seed{seed}.npz"
    np.savez_compressed(os.path.join(d, "results", "preds", fn), probs=probs.astype(np.float32),
                        y=y, rec=rec, idx=test_idx, **(extra or {}))
    print(f"[{model_name} | seed {seed}]  chunk F1={m['chunk_macro_f1']:.3f}  "
          f"rec F1={m['rec_macro_f1']:.3f}  rec acc={m['rec_acc']:.3f}  ({train_time_s:.0f}s)")
    return row


def plot_confusion(y_true, y_pred, classes, title, path=None, normalise=True):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    if normalise:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalise else None)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm[i, j]
            if v > 0.005:
                ax.text(j, i, f"{v:.2f}" if normalise else int(v), ha="center", va="center",
                        fontsize=7, color="white" if v > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig
