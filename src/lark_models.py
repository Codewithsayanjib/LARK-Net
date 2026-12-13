"""LARK-Net, the EfficientNet-B0 baseline and the shared training loop (PyTorch)."""
import time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def mel_to_input(m):
    """log-mel in [-80, 0] dB  ->  roughly zero-mean, unit-scale tensor."""
    return (m.float() + 40.0) / 20.0


def spec_augment(x, max_t=24, max_f=16, n_masks=2):
    """x: (B, 1, F, T). Random time/frequency masks + random circular time shift."""
    B, _, Fq, T = x.shape
    x = x.clone()
    for b in range(B):
        x[b] = torch.roll(x[b], shifts=int(np.random.randint(0, T)), dims=-1)
        for _ in range(n_masks):
            t = np.random.randint(0, max_t + 1); t0 = np.random.randint(0, max(1, T - t))
            x[b, :, :, t0:t0 + t] = 0.0
            f = np.random.randint(0, max_f + 1); f0 = np.random.randint(0, max(1, Fq - f))
            x[b, :, f0:f0 + f, :] = 0.0
    return x


class StreamDataset(torch.utils.data.Dataset):
    def __init__(self, idx, y, mel=None, emb=None, hand=None):
        self.idx, self.y = idx, torch.as_tensor(y[idx], dtype=torch.long)
        self.mel = None if mel is None else torch.as_tensor(mel[idx])         # float16
        self.emb = None if emb is None else torch.as_tensor(emb[idx], dtype=torch.float32)
        self.hand = None if hand is None else torch.as_tensor(hand[idx], dtype=torch.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        out = {"y": self.y[i]}
        if self.mel is not None:  out["cnn"] = self.mel[i]
        if self.emb is not None:  out["emb"] = self.emb[i]
        if self.hand is not None: out["hand"] = self.hand[i]
        return out


def prepare_batch(batch, train, augment=True):
    out = {}
    for k, v in batch.items():
        if k == "cnn":
            x = mel_to_input(v).unsqueeze(1)
            if train and augment:
                x = spec_augment(x)
            out[k] = x.to(DEVICE, non_blocking=True)
        elif k in ("emb", "hand"):
            x = v
            if train and augment:
                x = x + 0.05 * torch.randn_like(x)
            out[k] = x.to(DEVICE, non_blocking=True)
        else:
            out[k] = v.to(DEVICE, non_blocking=True)
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """Lightweight spectrogram encoder: 4 convolutional blocks."""
    def __init__(self, chans=(32, 64, 128, 256), drop=0.1):
        super().__init__()
        layers, c_in = [], 1
        for c in chans:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2), nn.Dropout2d(drop)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.out_dim = 2 * c_in

    def forward(self, x):
        h = self.features(x)                     # (B, C, F', T')
        h = h.mean(2)                            # pool over frequency -> (B, C, T')
        return torch.cat([h.mean(-1), h.amax(-1)], 1)


def mlp(d_in, d_hidden, d_out, drop):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.BatchNorm1d(d_hidden), nn.ReLU(inplace=True),
                         nn.Dropout(drop), nn.Linear(d_hidden, d_out))


class LARKNet(nn.Module):
    """
    streams : list from {"cnn", "eff", "emb", "hand"}
              ("eff" = EfficientNet-B0 spectrogram encoder; reads the same mel input as "cnn")
    fusion  : "gate"   -> learned softmax gate over streams, per feature
              "concat" -> concatenate + linear (ablation)
    aux     : weight of auxiliary per-stream classification losses (0 = off)
    """
    def __init__(self, streams, n_classes, emb_dim=None, hand_dim=None, d=128,
                 fusion="gate", aux=0.3, drop=0.3, pretrained=True):
        super().__init__()
        self.streams, self.fusion, self.aux = list(streams), fusion, aux
        self._frozen = []
        enc = {}
        if "eff" in streams:
            import timm
            eff = timm.create_model("efficientnet_b0", pretrained=pretrained, in_chans=1,
                                    num_classes=0, drop_rate=0.3)
            enc["eff"] = nn.Sequential(eff, nn.Linear(eff.num_features, d))
        if "cnn" in streams:
            cnn = SmallCNN()
            enc["cnn"] = nn.Sequential(cnn, nn.Linear(cnn.out_dim, d))
        if "emb" in streams:
            enc["emb"] = mlp(emb_dim, 256, d, drop)
        if "hand" in streams:
            enc["hand"] = mlp(hand_dim, 128, d, drop)
        self.enc = nn.ModuleDict(enc)
        n = len(self.streams)
        if n > 1 and fusion == "gate":
            self.gate = nn.Linear(n * d, n * d)
        elif n > 1 and fusion == "concat":
            self.proj = nn.Linear(n * d, d)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, n_classes))
        self.aux_heads = nn.ModuleDict({s: nn.Linear(d, n_classes) for s in self.streams}) \
            if (aux > 0 and n > 1) else None
        self.d = d

    def forward(self, batch):
        hs = [F.relu(self.enc[s](batch[INPUT_KEY[s]])) for s in self.streams]   # each (B, d)
        gate_w = None
        if len(hs) == 1:
            z = hs[0]
        elif self.fusion == "gate":
            H = torch.stack(hs, 1)                                          # (B, n, d)
            scores = self.gate(H.flatten(1)).view(H.shape)                  # (B, n, d)
            gate_w = torch.softmax(scores, dim=1)                           # sums to 1 over streams
            z = (gate_w * H).sum(1)
        else:
            z = F.relu(self.proj(torch.cat(hs, 1)))
        logits = self.head(z)
        aux_logits = [self.aux_heads[s](h) for s, h in zip(self.streams, hs)] if self.aux_heads else []
        return logits, aux_logits, gate_w

    # staged training
    def freeze(self, names):
        self._frozen = list(names)
        for n in names:
            for p in self.enc[n].parameters():
                p.requires_grad = False

    def unfreeze(self):
        self._frozen = []
        for p in self.parameters():
            p.requires_grad = True

    def frozen_modules(self):
        return [self.enc[n] for n in self._frozen]


INPUT_KEY = {"cnn": "cnn", "eff": "cnn", "emb": "emb", "hand": "hand"}


class EffNetB0(nn.Module):
    """ImageNet-pretrained EfficientNet-B0 on 1-channel log-mel."""
    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        import timm
        self.net = timm.create_model("efficientnet_b0", pretrained=pretrained, in_chans=1,
                                     num_classes=n_classes, drop_rate=0.3)

    def forward(self, batch):
        return self.net(batch["cnn"]), [], None


def count_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


# ---------------------------------------------------------------------------
# Training and prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, return_gates=False):
    model.eval()
    P, G = [], []
    for batch in loader:
        b = prepare_batch(batch, train=False)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            logits, _, gw = model(b)
        P.append(torch.softmax(logits.float(), 1).cpu().numpy())
        if return_gates and gw is not None:
            G.append(gw.float().mean(-1).cpu().numpy())   # mean gate weight per stream
    P = np.concatenate(P)
    if return_gates:
        return P, (np.concatenate(G) if G else None)
    return P


def train_model(model, train_ds, val_ds, epochs=40, lr=1e-3, wd=1e-4, batch_size=64,
                patience=8, label_smoothing=0.05, augment=True, verbose=True):
    model = model.to(DEVICE)
    tl = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                     drop_last=len(train_ds) > 2 * batch_size,
                                     num_workers=2, pin_memory=(DEVICE == "cuda"))
    vl = torch.utils.data.DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    steps = epochs * max(1, len(tl)); warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(           # linear warm-up, then cosine decay
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    aux_w = getattr(model, "aux", 0.0) if getattr(model, "aux_heads", None) is not None else 0.0
    best, best_state, bad, hist = -1.0, None, 0, []
    t0 = time.time()
    yv = val_ds.y.numpy()
    for ep in range(epochs):
        model.train(); tot = 0.0
        for m in (model.frozen_modules() if hasattr(model, "frozen_modules") else []):
            m.eval()                         # frozen encoders keep their BatchNorm statistics
        for batch in tl:
            if len(batch["y"]) < 2:          # BatchNorm needs >1 sample
                continue
            b = prepare_batch(batch, train=True, augment=augment)
            with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                logits, aux_logits, _ = model(b)
                loss = F.cross_entropy(logits.float(), b["y"], label_smoothing=label_smoothing)
                if aux_logits and aux_w > 0:
                    loss = loss + aux_w * torch.stack(
                        [F.cross_entropy(a.float(), b["y"], label_smoothing=label_smoothing)
                         for a in aux_logits]).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        pv = predict(model, vl)
        f1 = f1_score(yv, pv.argmax(1), average="macro")
        hist.append(dict(epoch=ep + 1, loss=tot / max(1, len(tl)), val_macro_f1=f1))
        if verbose:
            print(f"  epoch {ep+1:3d}  loss {tot/max(1,len(tl)):.4f}  val macro-F1 {f1:.4f}")
        if f1 > best + 1e-4:
            best, best_state, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                if verbose: print(f"  early stop (best val macro-F1 {best:.4f})")
                break
    model.load_state_dict(best_state)
    return model, hist, time.time() - t0, best
