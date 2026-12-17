#!/usr/bin/env python3
# =====================================================================
# TINYGEN 0.5.1 - a tiny BPE-level GPT that trains on-device in NumPy
#
# Pure NumPy, hand-written backprop, fp32, AdamW, cosine LR, resumable
# checkpoints, battery/thermal guard (iOS via objc bridge, optional).
# Uses the BPE tokenizer from `bpe_tokenizer.py` (byte-level BPE).
#
#   python tinygen.py --mode bench
#   python tinygen.py --data tinystories --vocab_size 4096
#   python tinygen.py --mode gen --best --prompt "Once upon a time"
#   python tinygen.py --mode gradcheck
# =====================================================================
import os
import sys
import time
import json
import math
import argparse
import hashlib
import numpy as np

try:
    from bpe_tokenizer import BPETokenizer
except ImportError:
    try:
        from bpe import BPETokenizer
    except ImportError:
        from tokenizer.bpe import BPETokenizer

PRESETS = {
    #            layers heads d_model ctx   lr      dropout
    "tiny":  dict(L=3, H=4, d=96,  ctx=64,  lr=3e-3,   drop=0.0),
    "small": dict(L=4, H=4, d=128, ctx=64,  lr=3e-3,   drop=0.0),
    "med":   dict(L=4, H=4, d=192, ctx=128, lr=2e-3,   drop=0.05),
    "big":   dict(L=4, H=4, d=256, ctx=128, lr=1.5e-3, drop=0.05),
    # v0.5: deeper + whole-story context (TinyStories average ~200 tokens)
    "plus":  dict(L=6, H=4, d=192, ctx=256, lr=2e-3,   drop=0.0),
    "large": dict(L=6, H=4, d=256, ctx=256, lr=1.5e-3, drop=0.0),
}
TS_URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
          "TinyStoriesV2-GPT4-valid.txt")
TS_TRAIN_URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
                "TinyStoriesV2-GPT4-train.txt")   # ~2 GB; we only fetch the first --max_mb

# ---------------------------------------------------------------- params
def init_params(cfg, V, seed=0, dtype=np.float32):
    rng = np.random.RandomState(seed)
    d, L, ctx = cfg["d"], cfg["L"], cfg["ctx"]
    assert d % cfg["H"] == 0, f"d_model ({d}) must be divisible by H ({cfg['H']})"
    n = lambda *s, std=0.02: (rng.randn(*s) * std).astype(dtype)
    z = lambda *s: np.zeros(s, dtype)
    o = lambda *s: np.ones(s, dtype)
    P = {"E": n(V, d), "P": n(ctx, d, std=0.01), "lnfg": o(d), "lnfb": z(d)}
    proj = 0.02 / math.sqrt(2 * L)
    for l in range(L):
        p = f"{l}."
        P[p + "ln1g"], P[p + "ln1b"] = o(d), z(d)
        P[p + "Wqkv"], P[p + "bqkv"] = n(d, 3 * d), z(3 * d)
        P[p + "Wo"], P[p + "bo"] = n(d, d, std=proj), z(d)
        P[p + "ln2g"], P[p + "ln2b"] = o(d), z(d)
        P[p + "W1"], P[p + "b1"] = n(d, 4 * d), z(4 * d)
        P[p + "W2"], P[p + "b2"] = n(4 * d, d, std=proj), z(d)
    return P


def count(P):
    return sum(v.size for v in P.values())

# ---------------------------------------------------------------- layers
GC = 0.7978845608028654


def lin_f(x, W, b):
    s = x.shape
    return (x.reshape(-1, s[-1]) @ W + b).reshape(*s[:-1], W.shape[1])


def lin_b(dy, x, W):
    x2 = x.reshape(-1, x.shape[-1])
    d2 = dy.reshape(-1, dy.shape[-1])
    return (d2 @ W.T).reshape(x.shape), x2.T @ d2, d2.sum(0)


def ln_f(x, g, b, eps=1e-5):
    xc = x - x.mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + eps)
    xh = xc * rstd
    return xh * g + b, (xh, rstd, g)


def ln_b(dy, c):
    xh, rstd, g = c
    ax = tuple(range(dy.ndim - 1))
    dxh = dy * g
    dx = rstd * (dxh - dxh.mean(-1, keepdims=True)
                 - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, (dy * xh).sum(ax), dy.sum(ax)


def gelu_f(x):
    t = np.tanh(GC * (x + 0.044715 * x * x * x))
    return 0.5 * x * (1.0 + t), t


def gelu_b(dy, x, t):
    dt = (1.0 - t * t) * GC * (1.0 + 3 * 0.044715 * x * x)
    return dy * (0.5 * (1.0 + t) + 0.5 * x * dt)


def scatter_add_rows(G, idx, dx):
    """G[idx[i]] += dx[i] without a (N x V) one-hot matmul. Sort + reduceat."""
    order = np.argsort(idx, kind="stable")
    si = idx[order]
    starts = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
    G[si[starts]] += np.add.reduceat(dx[order], starts, axis=0)

# ---------------------------------------------------------------- model
def forward(P, cfg, idx, targets=None, drop=0.0, rng=None):
    B, T = idx.shape
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd = d // H
    scale = 1.0 / math.sqrt(hd)
    mask = np.tril(np.ones((T, T), dtype=bool))
    x = P["E"][idx] + P["P"][:T]
    cache = []
    for l in range(L):
        p = f"{l}."
        h, c1 = ln_f(x, P[p + "ln1g"], P[p + "ln1b"])
        qkv = lin_f(h, P[p + "Wqkv"], P[p + "bqkv"])
        q, k, v = (z.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
                   for z in np.split(qkv, 3, axis=-1))
        s = (q @ k.transpose(0, 1, 3, 2)) * scale
        s = np.where(mask, s, -1e9)
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(-1, keepdims=True)
        y = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        ao = lin_f(y, P[p + "Wo"], P[p + "bo"])
        m1 = m2 = None
        if drop:
            m1 = (rng.rand(*ao.shape) >= drop).astype(ao.dtype) * (1.0 / (1.0 - drop))
            ao = ao * m1
        x = x + ao
        h2, c2 = ln_f(x, P[p + "ln2g"], P[p + "ln2b"])
        f1 = lin_f(h2, P[p + "W1"], P[p + "b1"])
        g, t = gelu_f(f1)
        fo = lin_f(g, P[p + "W2"], P[p + "b2"])
        if drop:
            m2 = (rng.rand(*fo.shape) >= drop).astype(fo.dtype) * (1.0 / (1.0 - drop))
            fo = fo * m2
        x = x + fo
        cache.append((c1, h, q, k, v, a, y, c2, h2, f1, t, g, m1, m2))
    if targets is None:
        xf, _ = ln_f(x[:, -1:, :], P["lnfg"], P["lnfb"])
        return (xf @ P["E"].T)[:, 0, :]
    xf, cf = ln_f(x, P["lnfg"], P["lnfb"])
    X2 = xf.reshape(-1, d)
    logits = X2 @ P["E"].T
    logits = logits - logits.max(-1, keepdims=True)
    pr = np.exp(logits)
    pr /= pr.sum(-1, keepdims=True)
    N = B * T
    tg = targets.reshape(-1)
    loss = float(-np.log(pr[np.arange(N), tg] + 1e-12).mean())
    return loss, (cache, cf, xf, pr, tg, idx, mask, scale)


def backward(P, cfg, fc):
    cache, cf, xf, pr, tg, idx, mask, scale = fc
    B, T = idx.shape
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd = d // H
    N = B * T
    G = {k: np.zeros_like(v) for k, v in P.items()}
    dl = pr.copy()
    dl[np.arange(N), tg] -= 1.0
    dl /= N
    G["E"] += dl.T @ xf.reshape(-1, d)
    dx, G["lnfg"], G["lnfb"] = ln_b((dl @ P["E"]).reshape(B, T, d), cf)
    for l in reversed(range(L)):
        p = f"{l}."
        c1, h, q, k, v, a, y, c2, h2, f1, t, g, m1, m2 = cache[l]
        dg, G[p + "W2"], G[p + "b2"] = lin_b(dx if m2 is None else dx * m2, g, P[p + "W2"])
        df1 = gelu_b(dg, f1, t)
        dh2, G[p + "W1"], G[p + "b1"] = lin_b(df1, h2, P[p + "W1"])
        dxl, G[p + "ln2g"], G[p + "ln2b"] = ln_b(dh2, c2)
        dx = dx + dxl
        dy, G[p + "Wo"], G[p + "bo"] = lin_b(dx if m1 is None else dx * m1, y, P[p + "Wo"])
        dyh = dy.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        da = dyh @ v.transpose(0, 1, 3, 2)
        dv = a.transpose(0, 1, 3, 2) @ dyh
        ds = a * (da - (da * a).sum(-1, keepdims=True)) * scale
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        mg = lambda z: z.transpose(0, 2, 1, 3).reshape(B, T, d)
        dqkv = np.concatenate([mg(dq), mg(dk), mg(dv)], axis=-1)
        dh, G[p + "Wqkv"], G[p + "bqkv"] = lin_b(dqkv, h, P[p + "Wqkv"])
        dxl, G[p + "ln1g"], G[p + "ln1b"] = ln_b(dh, c1)
        dx = dx + dxl
    G["P"][:T] += dx.sum(0)
    scatter_add_rows(G["E"], idx.reshape(-1), dx.reshape(-1, d))
    return G

# ---------------------------------------------------------------- optim
class AdamW:
    def __init__(self, P, wd=0.01, b1=0.9, b2=0.95, eps=1e-8):
        self.m = {k: np.zeros_like(v) for k, v in P.items()}
        self.v = {k: np.zeros_like(v) for k, v in P.items()}
        self.t, self.wd, self.b1, self.b2, self.eps = 0, wd, b1, b2, eps

    def step(self, P, G, lr, clip=1.0):
        gn = math.sqrt(sum(float((g * g).sum()) for g in G.values()))
        sc = min(1.0, clip / (gn + 1e-6))
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, p in P.items():
            g = G[k] * sc
            m, v = self.m[k], self.v[k]
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
            if "W" in k.split(".")[-1]:
                p *= 1 - lr * self.wd
        return gn


def lr_at(step, total, peak, warm=100, floor=0.1):
    warm = min(warm, max(1, total // 5))
    if step < warm:
        return peak * (step + 1) / warm
    r = (step - warm) / max(1, total - warm)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, r))))

# ---------------------------------------------------------------- device
class Device:
    def __init__(self):
        self.ok = False
        try:
            try:
                from objc_util import ObjCClass
            except ImportError:
                from rubicon.objc import ObjCClass
            self.ui = ObjCClass("UIDevice").currentDevice()
            self.ui.setBatteryMonitoringEnabled_(True)
            self.pi = ObjCClass("NSProcessInfo").processInfo()
            self.ok = True
        except Exception:
            pass

    def battery(self):
        if not self.ok:
            return None, False
        try:
            lv = float(self.ui.batteryLevel())
            return (lv if lv >= 0 else None), int(self.ui.batteryState()) in (2, 3)
        except Exception:
            return None, False

    def thermal(self):
        try:
            return int(self.pi.thermalState()) if self.ok else 0
        except Exception:
            return 0

# ---------------------------------------------------------------- data/ckpt
_UNI = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
        "\u2014": "-", "\u2013": "-", "\u2026": "...", "\u00a0": " "}


def fetch(url, path, max_mb):
    if os.path.exists(path):
        return path
    import urllib.request
    print(f"[data] downloading up to {max_mb} MB -> {path}")
    req = urllib.request.Request(url, headers={"User-Agent": "tinygen",
                                               "Range": f"bytes=0-{int(max_mb*1e6)}"})
    got, cap = 0, int(max_mb * 1e6)
    with urllib.request.urlopen(req, timeout=60) as r, open(path + ".part", "wb") as f:
        while got < cap:
            blk = r.read(min(1 << 16, cap - got))
            if not blk:
                break
            f.write(blk)
            got += len(blk)
    os.replace(path + ".part", path)
    return path


def load_text(spec, max_mb=12):
    if not spec:
        print("[data] no --data given; using a placeholder text (smoke test only)")
        return ("the quick brown fox jumps over the lazy dog.<|endoftext|>\n" * 2000)
    parts = []
    for p in spec.split(","):
        p = p.strip()
        if p == "tinystories":          # small validation file (~20 MB)
            p = fetch(TS_URL, "tinystories.txt", max_mb)
        elif p == "tinystories-train":  # first max_mb of the big train file
            p = fetch(TS_TRAIN_URL, f"tinystories_train_{int(max_mb)}mb.txt", max_mb)
        with open(p, encoding="utf-8", errors="ignore") as f:
            parts.append(f.read())
    # Preserve <|endoftext|> as an explicit document boundary token
    t = "\n\n".join(parts)
    for k, v in _UNI.items():
        t = t.replace(k, v)
    return t


def encode(text, tok, allow_special=True):
    """text -> np.int32 token ids via BPE tokenizer."""
    return np.asarray(tok.encode(text, allow_special=allow_special), dtype=np.int32)


def _tok_to_dict(tok):
    return {
        "format": "bpe-v1",
        "merges": [[a, b, nid] for (a, b), nid in tok.merges.items()],
        "special_tokens": tok.special_tokens,
    }


def _tok_from_dict(d):
    """Rebuild a tokenizer from the dict embedded in a checkpoint."""
    if hasattr(BPETokenizer, "_from_dict"):
        return BPETokenizer._from_dict(d)
    tok = BPETokenizer()
    tok.merges = {(a, b): nid for a, b, nid in d["merges"]}
    tok.special_tokens = dict(d.get("special_tokens", {}))
    tok._build_vocab_tables()
    return tok


def encode_chunked(text, tok, chunk_chars=1_000_000):
    """Encode big corpora in ~1M-char pieces cut at document/line boundaries,
    so memory stays flat (important on a phone) and progress is visible."""
    eot = "<|endoftext|>"
    out, i, n, c, t0 = [], 0, len(text), 0, time.time()
    while i < n:
        j = min(n, i + chunk_chars)
        if j < n:
            k = text.find(eot, j, j + 200000)
            if k >= 0:
                j = k + len(eot)
            else:
                k = text.find("\n", j, j + 10000)
                j = k + 1 if k >= 0 else j
        out.append(np.asarray(tok.encode(text[i:j], allow_special=True), dtype=np.int32))
        i, c = j, c + 1
        if c % 10 == 0:
            print(f"[data]   {i/n:.0%} encoded ({time.time()-t0:.0f}s)")
    return np.concatenate(out) if out else np.zeros(0, np.int32)


def encode_cached(text, tok, path):
    """Pure-Python BPE over MBs of text is slow; cache the ids on disk."""
    h = hashlib.md5()
    h.update(json.dumps(_tok_to_dict(tok), sort_keys=True).encode())
    h.update(str(len(text)).encode())
    h.update(text[:2000].encode("utf-8", "ignore"))
    h.update(text[-2000:].encode("utf-8", "ignore"))
    key = h.hexdigest()
    if os.path.exists(path):
        try:
            z = np.load(path, allow_pickle=False)
            if str(z["key"]) == key:
                print(f"[data] token cache hit ({len(z['data']):,} tokens)")
                return z["data"]
        except Exception:
            pass
    print("[data] encoding corpus (cached afterwards)...")
    t0 = time.time()
    data = encode_chunked(text, tok)
    tmp = path + ".tmp.npz"
    np.savez(tmp, key=np.array(key), data=data)
    os.replace(tmp, path)
    print(f"[data] {len(data):,} tokens in {time.time()-t0:.0f}s")
    return data


def get_batch(data, B, T, rng):
    ix = rng.randint(0, len(data) - T - 1, size=B)[:, None] + np.arange(T + 1)
    w = data[ix].astype(np.int64)
    return w[:, :-1], w[:, 1:]


def save_ckpt(path, P, opt, cfg, tok, step, best=None):
    tmp = path + ".tmp.npz"
    meta = json.dumps(dict(cfg=cfg, step=step,
                           adam_t=opt.t if opt else 0, best=best,
                           vocab_size=tok.vocab_size))
    arrs = {"p_" + k: v for k, v in P.items()}
    if opt:
        arrs.update({"m_" + k: v for k, v in opt.m.items()})
        arrs.update({"v_" + k: v for k, v in opt.v.items()})
    arrs["tokenizer_json"] = np.array(json.dumps(_tok_to_dict(tok)))
    np.savez(tmp, meta=np.array(meta), **arrs)
    os.replace(tmp, path)


def load_ckpt(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    P = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("p_")}
    opt = AdamW(P)
    if any(k.startswith("m_") for k in z.files):
        for k in P:
            opt.m[k], opt.v[k] = z["m_" + k].copy(), z["v_" + k].copy()
        opt.t = meta.get("adam_t", 0)
    tok = None
    if "tokenizer_json" in z.files:
        tok = _tok_from_dict(json.loads(str(z["tokenizer_json"])))
        if tok.vocab_size != P["E"].shape[0]:
            raise ValueError(
                f"checkpoint vocab mismatch: tokenizer={tok.vocab_size}, E={P['E'].shape[0]}"
            )
    return P, opt, meta, tok

# ---------------------------------------------------------------- fast generation
def new_kv(cfg):
    H, hd = cfg["H"], cfg["d"] // cfg["H"]
    return [(np.zeros((H, cfg["ctx"], hd), np.float32),
             np.zeros((H, cfg["ctx"], hd), np.float32)) for _ in range(cfg["L"])]


def decode_step(P, cfg, tok_id, pos, kv):
    """One-token forward with KV cache."""
    d, H, L = cfg["d"], cfg["H"], cfg["L"]
    hd, scale = d // H, 1.0 / math.sqrt(d // H)
    x = P["E"][tok_id] + P["P"][pos]
    for l in range(L):
        p = f"{l}."
        h, _ = ln_f(x, P[p + "ln1g"], P[p + "ln1b"])
        q, k, v = (z.reshape(H, hd) for z in np.split(h @ P[p + "Wqkv"] + P[p + "bqkv"], 3))
        K, V = kv[l]
        K[:, pos], V[:, pos] = k, v
        s = (K[:, :pos + 1] @ q[:, :, None])[:, :, 0] * scale
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        y = (s[:, None, :] @ V[:, :pos + 1])[:, 0, :].reshape(d)
        x = x + y @ P[p + "Wo"] + P[p + "bo"]
        h2, _ = ln_f(x, P[p + "ln2g"], P[p + "ln2b"])
        g, _ = gelu_f(h2 @ P[p + "W1"] + P[p + "b1"])
        x = x + g @ P[p + "W2"] + P[p + "b2"]
    xf, _ = ln_f(x, P["lnfg"], P["lnfb"])
    return xf @ P["E"].T


class TinyGen:
    """Load once, call .generate() many times. This is what the app will use."""
    def __init__(self, P, cfg, tok):
        self.P, self.cfg, self.tok = P, cfg, tok

    @classmethod
    def from_ckpt(cls, path):
        P, _, meta, tok = load_ckpt(path)
        if tok is None:
            raise ValueError("checkpoint has no embedded tokenizer; retrain with the BPE path")
        return cls(P, meta["cfg"], tok)

    @np.errstate(all="ignore")
    def generate(self, prompt="\n", n=300, temp=0.8, topk=20, seed=None, stop="<|endoftext|>"):
        P, cfg, ctx, tok = self.P, self.cfg, self.cfg["ctx"], self.tok
        rng = np.random.RandomState(seed)
        out = list(tok.encode(prompt, allow_special=False))
        if not out:
            out = list(tok.encode("\n", allow_special=False)) or [10]

        stop_id = tok.special_tokens.get(stop) if stop else None
        keep = max(1, ctx // 2)

        kv, pos, lg = new_kv(cfg), 0, None
        for t in out[-ctx:]:
            lg = decode_step(P, cfg, t, pos, kv)
            pos += 1

        start = len(out)
        for _ in range(n):
            z = lg / max(temp, 1e-3)
            if topk and 0 < topk < len(z):
                z = np.where(z < np.sort(z)[-topk], -1e9, z)
            pr = np.exp(z - z.max())
            pr /= pr.sum()
            nxt = int(rng.choice(len(pr), p=pr))

            if stop_id is not None and nxt == stop_id:
                break
            out.append(nxt)
            if stop and stop_id is None:
                # Only decode trailing tail instead of full sequence O(N^2)
                tail = tok.decode(out[max(start, len(out) - len(stop) - 4):])
                if tail.endswith(stop):
                    break

            if pos >= ctx:
                kv, pos = new_kv(cfg), 0
                for t in out[-keep:]:
                    lg = decode_step(P, cfg, t, pos, kv)
                    pos += 1
            else:
                lg = decode_step(P, cfg, nxt, pos, kv)
                pos += 1

        return tok.decode(out, skip_special=True)

# ---------------------------------------------------------------- modes
def train(a):
    cfg = dict(PRESETS[a.preset])
    dev = Device()
    best_path = a.ckpt.replace(".npz", "_best.npz")
    text = load_text(a.data, a.max_mb)
    resume = os.path.exists(a.ckpt) and not a.fresh
    if resume:
        P, opt, meta, tok = load_ckpt(a.ckpt)
        if tok is None:
            sys.exit("[error] checkpoint has no tokenizer; run with --fresh")
        cfg, step0, best = meta["cfg"], meta["step"], meta.get("best")
        print(f"[resume] step {step0} from {a.ckpt}")
    else:
        tok_path = a.tokenizer or a.ckpt.replace(".npz", "_tokenizer.json")
        if os.path.exists(tok_path) and not a.fresh:
            print(f"[bpe] loading tokenizer from {tok_path}")
            tok = BPETokenizer.load(tok_path)
        else:
            sample = text[:int(a.tok_chars)] if a.tok_chars else text
            print(f"[bpe] training tokenizer (vocab_size={a.vocab_size}) on "
                  f"{len(sample)/1e6:.1f}M chars...")
            tok = BPETokenizer()
            tok.train([sample], vocab_size=a.vocab_size, min_frequency=2)
            tok.save(tok_path)
            print(f"[bpe] saved -> {tok_path}")
        P, step0, best = init_params(cfg, tok.vocab_size), 0, None
        opt = AdamW(P)

    lr_peak = a.lr or cfg.get("lr", 3e-3)
    drop = cfg.get("drop", 0.0) if a.drop is None else a.drop
    data = encode_cached(text, tok, a.ckpt.replace(".npz", "_tokens.npz"))
    del text                            # free the raw corpus text (tens of MB)
    cut = int(len(data) * 0.95)
    tr, va = data[:cut], data[cut:]
    need = cfg["ctx"] + 2
    if len(tr) < need:
        sys.exit(f"[error] only {len(tr)} train tokens; need at least {need}. Use more data.")
    if len(va) < need:
        print("[warn] validation split too small; reusing end of train for val")
        va = tr[-max(need, len(tr) // 5):]

    rng = np.random.RandomState(1234 + step0)
    print(f"[model] {count(P)/1e6:.2f}M params | vocab {tok.vocab_size} | "
          f"{ {k: v for k, v in cfg.items() if k in ('L','H','d','ctx')} } | "
          f"{len(tr):,} train tokens | dropout {drop} | lr {lr_peak}")

    def val_loss(nb=16):
        r = np.random.RandomState(999)
        return float(np.mean([forward(P, cfg, *get_batch(va, 16, cfg["ctx"], r))[0]
                              for _ in range(nb)]))

    t0, tstart = time.time(), time.time()
    for it in range(step0, a.steps):
        if it % 20 == 0 and dev.ok:
            lv, chg = dev.battery()
            if lv is not None and lv < a.min_battery and not chg:
                print(f"[guard] battery {lv:.0%}, saving + stopping")
                save_ckpt(a.ckpt, P, opt, cfg, tok, it, best)
                return
            if dev.thermal() >= 2:
                save_ckpt(a.ckpt, P, opt, cfg, tok, it, best)
                while dev.thermal() >= 2:
                    print("[guard] thermal serious/critical, cooling 30s")
                    time.sleep(30)
                t0 = time.time()
        if a.minutes and (time.time() - tstart) / 60 > a.minutes:
            print("[time] budget hit, saving")
            save_ckpt(a.ckpt, P, opt, cfg, tok, it, best)
            return
        # gradient accumulation: --batch 8 --accum 2 == --batch 16, with half the activation RAM
        G, loss = None, 0.0
        for _ in range(a.accum):
            x, y = get_batch(tr, a.batch, cfg["ctx"], rng)
            l_, fc = forward(P, cfg, x, y, drop, rng)
            g_ = backward(P, cfg, fc)
            del fc                      # free activations BEFORE the next forward (was holding 2x)
            loss += l_ / a.accum
            if G is None:
                G = g_
            else:
                for k in G:
                    G[k] += g_[k]
            del g_
        if a.accum > 1:
            for k in G:
                G[k] /= a.accum
        gn = opt.step(P, G, lr_at(it, a.steps, lr_peak))
        del G
        if a.pause:
            time.sleep(a.pause)
        if (it + 1) % a.log == 0:
            dt = (time.time() - t0) / a.log
            t0 = time.time()
            print(f"step {it+1}/{a.steps} loss {loss:.3f} gn {gn:.2f} "
                  f"{dt:.2f}s/step ETA {dt*(a.steps-it-1)/60:.0f}m")
        if (it + 1) % a.eval == 0:
            vl = val_loss()
            mark = ""
            if best is None or vl < best:
                best, mark = vl, "  * best"
                save_ckpt(best_path, P, None, cfg, tok, it + 1, best)
            print(f"  val {vl:.3f} (ppl {math.exp(vl):.1f}){mark}")
            print("  >", TinyGen(P, cfg, tok).generate("\n", 160, seed=0).replace("\n", " "))
            save_ckpt(a.ckpt, P, opt, cfg, tok, it + 1, best)
            t0 = time.time()
    save_ckpt(a.ckpt, P, opt, cfg, tok, a.steps, best)
    print(f"[done] best val {best}. Use --best with --mode gen for the best checkpoint.")


def bench(a):
    cfg = dict(PRESETS[a.preset])
    P = init_params(cfg, a.vocab_size)
    opt = AdamW(P)
    rng = np.random.RandomState(0)
    data = rng.randint(0, a.vocab_size, 20000).astype(np.int32)
    t = time.time()
    for i in range(6):
        if i == 1:
            t = time.time()
        x, y = get_batch(data, a.batch, cfg["ctx"], rng)
        loss, fc = forward(P, cfg, x, y)
        opt.step(P, backward(P, cfg, fc), 1e-3)
    s = (time.time() - t) / 5
    print(f"{a.preset}: {count(P)/1e6:.2f}M params, V={a.vocab_size}, batch {a.batch}x{cfg['ctx']}: "
          f"{s:.2f}s/step -> {a.steps} steps ~ {s*a.steps/60:.0f} min")
    kv, t = new_kv(cfg), time.time()
    n = min(100, cfg["ctx"])
    for pos in range(n):
        decode_step(P, cfg, int(rng.randint(0, a.vocab_size)), pos, kv)
    print(f"generation: {n/max(1e-6, time.time()-t):.0f} tokens/s (KV cache)")


def gradcheck(a):
    cfg = dict(L=2, H=2, d=16, ctx=8)
    P = init_params(cfg, 11, dtype=np.float64)
    for k in P:
        P[k] += np.random.RandomState(1).randn(*P[k].shape) * 0.05
    rng = np.random.RandomState(0)
    x = rng.randint(0, 11, (3, 8))
    y = rng.randint(0, 11, (3, 8))
    for drop in (0.0, 0.2):
        f = lambda: forward(P, cfg, x, y, drop, np.random.RandomState(5))
        G = backward(P, cfg, f()[1])
        worst = 0.0
        for k in P:
            for _ in range(4):
                i = tuple(rng.randint(0, s_) for s_ in P[k].shape)
                o, e = P[k][i], 1e-5
                P[k][i] = o + e
                lp = f()[0]
                P[k][i] = o - e
                lm = f()[0]
                P[k][i] = o
                num = (lp - lm) / (2 * e)
                rel = abs(num - G[k][i]) / (abs(num) + abs(G[k][i]) + 1e-8)
                worst = max(worst, rel if abs(num) > 1e-7 else 0)
        print(f"backward, dropout {drop}: worst rel err {worst:.2e} ->",
              "PASS" if worst < 1e-4 else "FAIL")
    P32 = init_params(cfg, 11, seed=3)
    ids = rng.randint(0, 11, 8)
    full = forward(P32, cfg, ids[None, :7])[0]
    kv = new_kv(cfg)
    for i in range(7):
        lg = decode_step(P32, cfg, int(ids[i]), i, kv)
    err = float(np.abs(full - lg).max())
    print(f"KV cache vs full forward: max diff {err:.1e} ->", "PASS" if err < 1e-4 else "FAIL")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="train", choices=["train", "gen", "bench", "gradcheck"])
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--data", default=None)
    ap.add_argument("--max_mb", type=float, default=12, help="download cap for tinystories")
    ap.add_argument("--ckpt", default="tinygen.npz")
    ap.add_argument("--tokenizer", default=None, help="path to tokenizer.json")
    ap.add_argument("--vocab_size", type=int, default=4096, help="BPE vocab size")
    ap.add_argument("--tok_chars", type=float, default=3e6,
                    help="train the BPE on only the first N chars (0=all); BPE training is slow")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps (lower RAM at same effective batch)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--drop", type=float, default=None)
    ap.add_argument("--minutes", type=float, default=0, help="wall-clock cap, 0=off")
    ap.add_argument("--pause", type=float, default=0, help="sleep/step to run cooler")
    ap.add_argument("--min_battery", type=float, default=0.20)
    ap.add_argument("--log", type=int, default=20)
    ap.add_argument("--eval", type=int, default=250)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--best", action="store_true", help="gen: use the best-val checkpoint")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    a, _ = ap.parse_known_args(argv if argv is not None else [] if "ipykernel" in sys.modules else None)
    if a.mode in ("train", "bench", "gradcheck"):
        {"train": train, "bench": bench, "gradcheck": gradcheck}[a.mode](a)
    else:
        path = a.ckpt.replace(".npz", "_best.npz") if a.best else a.ckpt
        print(TinyGen.from_ckpt(path).generate(a.prompt, a.n, a.temp, topk=a.topk, seed=a.seed))


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
