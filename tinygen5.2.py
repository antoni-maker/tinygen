#   
  
#!/usr/bin/env python3  
# =====================================================================  
# TINYGEN 0.5.2 - a tiny BPE-level GPT that trains on-device in NumPy  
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
    dt = x.dtype  
    xc = x - x.mean(-1, keepdims=True)  
    rstd = dt.type(1.0) / np.sqrt((xc * xc).mean(-1, keepdims=True) + dt.type(eps))  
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
    dt = x.dtype  
    c0, c1 = dt.type(GC), dt.type(0.044715)  
    half, one = dt.type(0.5), dt.type(1.0)  
    t = np.tanh(c0 * (x + c1 * x * x * x))  
    return half * x * (one + t), t  
  
  
def gelu_b(dy, x, t):  
    dt = x.dtype  
    c0, c3 = dt.type(GC), dt.type(3.0 * 0.044715)  
    half, one = dt.type(0.5), dt.type(1.0)  
    dt_ = (one - t * t) * c0 * (one + c3 * x * x)  
    return dy * (half * (one + t) + half * x * dt_)  
  
  
def scatter_add_rows(G, idx, dx):  
    """G[idx[i]] += dx[i] without a (N x V) one-hot matmul. Sort + reduceat."""  
    if idx.size == 0:  
        return  
    order = np.argsort(idx, kind="stable")  
    si = idx[order]  
    mask = np.empty(si.size, dtype=bool)  
    mask[0] = True  
    np.not_equal(si[1:], si[:-1], out=mask[1:])  
    starts = np.flatnonzero(mask)  
    G[si[starts]] += np.add.reduceat(dx[order], starts, axis=0)  
  
  
def _pack_act(a, fp16):  
    """Cast fp32 activation tensor to fp16 when opt-in fp16_storage is enabled.  
    Auto-bypasses fp64 (gradcheck), bool masks, and None."""  
    return a.astype(np.float16) if (fp16 and a is not None and a.dtype == np.float32) else a  
  
  
def _unpack_act(a, dtype):  
    return a.astype(dtype, copy=False) if a is not None else None  
  
  
def _head_ce_chunked(xf, E, tg, chunk=256, need_grad=False):  
    """1-pass chunked tied-E LM head cross-entropy avoiding (N, V) pr/dl buffers."""  
    B, T, d = xf.shape  
    N = B * T  
    dt = xf.dtype  
    X2 = xf.reshape(N, d)  
    if N == 0:  
        if need_grad:  
            return 0.0, np.zeros_like(E), np.zeros_like(xf)  
        return 0.0  
    step = N if (chunk is None or chunk <= 0) else min(N, int(chunk))  
    eps = dt.type(1e-12)  
    one = dt.type(1.0)  
    inv_N = dt.type(1.0 / N)  
    loss_sum = 0.0  
    if need_grad:  
        gE = np.zeros_like(E)  
        dxf2 = np.empty((N, d), dtype=dt)  
    for s in range(0, N, step):  
        e = min(N, s + step)  
        m = e - s  
        xc = X2[s:e]  
        tgc = tg[s:e]  
        lg = xc @ E.T  
        lg -= lg.max(-1, keepdims=True)  
        np.exp(lg, out=lg)  
        lg /= lg.sum(-1, keepdims=True)  
        ar = np.arange(m)  
        loss_sum += float(-np.log(lg[ar, tgc] + eps).sum())  
        if need_grad:  
            lg[ar, tgc] -= one  
            lg *= inv_N  
            gE += lg.T @ xc  
            dxf2[s:e] = lg @ E  
    loss = loss_sum / N  
    if need_grad:  
        return loss, gE, dxf2.reshape(B, T, d)  
    return loss  
  
# ---------------------------------------------------------------- model  
def _block_forward(x, P, l, B, T, d, H, hd, mask, scale,  
                   drop=0.0, rng=None, save_cache=True, fp16_storage=False):  
    p = f"{l}."  
    dt = x.dtype  
    scale_s = dt.type(scale)  
    inv_keep = dt.type(1.0 / (1.0 - drop)) if drop else None  
    h, c1 = ln_f(x, P[p + "ln1g"], P[p + "ln1b"])  
    qkv = lin_f(h, P[p + "Wqkv"], P[p + "bqkv"])  
    q, k, v = (z.reshape(B, T, H, hd).transpose(0, 2, 1, 3)  
               for z in np.split(qkv, 3, axis=-1))  
    s = (q @ k.transpose(0, 1, 3, 2)) * scale_s  
    s = np.where(mask, s, dt.type(-1e9))  
    s -= s.max(-1, keepdims=True)  
    a = np.exp(s)  
    a /= a.sum(-1, keepdims=True)  
    y = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, d)  
    ao = lin_f(y, P[p + "Wo"], P[p + "bo"])  
    m1 = m2 = None  
    if drop:  
        m1 = rng.rand(*ao.shape) >= drop  
        ao = ao * m1  
        ao *= inv_keep  
    x = x + ao  
    h2, c2 = ln_f(x, P[p + "ln2g"], P[p + "ln2b"])  
    f1 = lin_f(h2, P[p + "W1"], P[p + "b1"])  
    g, t = gelu_f(f1)  
    fo = lin_f(g, P[p + "W2"], P[p + "b2"])  
    if drop:  
        m2 = rng.rand(*fo.shape) >= drop  
        fo = fo * m2  
        fo *= inv_keep  
    x = x + fo  
    if not save_cache:  
        return x, None  
    if fp16_storage and dt == np.float32:  
        c1_s = (c1[0].astype(np.float16), c1[1], c1[2])  
        c2_s = (c2[0].astype(np.float16), c2[1], c2[2])  
        qkv_s = qkv.astype(np.float16)  
        qs, ks, vs = (z.reshape(B, T, H, hd).transpose(0, 2, 1, 3)  
                      for z in np.split(qkv_s, 3, axis=-1))  
        bc = (c1_s, h.astype(np.float16), qs, ks, vs,  
              a.astype(np.float16), y.astype(np.float16),  
              c2_s, h2.astype(np.float16), f1.astype(np.float16),  
              t.astype(np.float16), g.astype(np.float16), m1, m2)  
    else:  
        bc = (c1, h, q, k, v, a, y, c2, h2, f1, t, g, m1, m2)  
    return x, bc  
  
  
def _block_backward(dx, bc, P, G, l, B, T, d, H, hd, scale, drop=0.0):  
    p = f"{l}."  
    dt = dx.dtype  
    scale_s = dt.type(scale)  
    inv_keep = dt.type(1.0 / (1.0 - drop)) if drop else None  
    c1, h, q, k, v, a, y, c2, h2, f1, t, g, m1, m2 = bc  
    if m2 is not None:  
        dfo = dx * m2  
        dfo *= inv_keep  
    else:  
        dfo = dx  
    dg, G[p + "W2"], G[p + "b2"] = lin_b(dfo, _unpack_act(g, dt), P[p + "W2"])  
    del dfo  
    df1 = gelu_b(dg, _unpack_act(f1, dt), _unpack_act(t, dt))  
    del dg  
    dh2, G[p + "W1"], G[p + "b1"] = lin_b(df1, _unpack_act(h2, dt), P[p + "W1"])  
    del df1  
    c2_u = (_unpack_act(c2[0], dt), c2[1], c2[2])  
    dxl, G[p + "ln2g"], G[p + "ln2b"] = ln_b(dh2, c2_u)  
    del dh2, c2_u  
    dx = dx + dxl  
    del dxl  
    if m1 is not None:  
        dao = dx * m1  
        dao *= inv_keep  
    else:  
        dao = dx  
    dy, G[p + "Wo"], G[p + "bo"] = lin_b(dao, _unpack_act(y, dt), P[p + "Wo"])  
    del dao  
    dyh = dy.reshape(B, T, H, hd).transpose(0, 2, 1, 3)  
    a_u = _unpack_act(a, dt)  
    v_u = _unpack_act(v, dt)  
    da = dyh @ v_u.transpose(0, 1, 3, 2)  
    dv = a_u.transpose(0, 1, 3, 2) @ dyh  
    del v_u, dyh, dy  
    ds = a_u * (da - (da * a_u).sum(-1, keepdims=True)) * scale_s  
    del a_u, da  
    q_u = _unpack_act(q, dt)  
    k_u = _unpack_act(k, dt)  
    dq = ds @ k_u  
    dk = ds.transpose(0, 1, 3, 2) @ q_u  
    del q_u, k_u, ds  
    mg = lambda z: z.transpose(0, 2, 1, 3).reshape(B, T, d)  
    dqkv = np.concatenate([mg(dq), mg(dk), mg(dv)], axis=-1)  
    del dq, dk, dv  
    dh, G[p + "Wqkv"], G[p + "bqkv"] = lin_b(dqkv, _unpack_act(h, dt), P[p + "Wqkv"])  
    del dqkv  
    c1_u = (_unpack_act(c1[0], dt), c1[1], c1[2])  
    dxl, G[p + "ln1g"], G[p + "ln1b"] = ln_b(dh, c1_u)  
    del dh, c1_u  
    return dx + dxl  
  
  
def forward(P, cfg, idx, targets=None, drop=0.0, rng=None,  
            checkpoint=False, need_cache=True, head_chunk=256, fp16_storage=False):  
    B, T = idx.shape  
    d, H, L = cfg["d"], cfg["H"], cfg["L"]  
    hd = d // H  
    scale = 1.0 / math.sqrt(hd)  
    mask = np.tril(np.ones((T, T), dtype=bool))  
    x = P["E"][idx] + P["P"][:T]  
    store = (targets is not None) and need_cache  
    cache = [] if store else None  
    for l in range(L):  
        if store:  
            if checkpoint:  
                rng_state = rng.get_state() if drop else None  
                cache.append((_pack_act(x, fp16_storage), rng_state))  
                x, _ = _block_forward(x, P, l, B, T, d, H, hd, mask, scale,  
                                      drop, rng, save_cache=False)  
            else:  
                x, bc = _block_forward(x, P, l, B, T, d, H, hd, mask, scale,  
                                       drop, rng, save_cache=True,  
                                       fp16_storage=fp16_storage)  
                cache.append(bc)  
        else:  
            x, _ = _block_forward(x, P, l, B, T, d, H, hd, mask, scale,  
                                  drop, rng, save_cache=False)  
    if targets is None:  
        xf, _ = ln_f(x[:, -1:, :], P["lnfg"], P["lnfb"])  
        return (xf @ P["E"].T)[:, 0, :]  
    xf, cf = ln_f(x, P["lnfg"], P["lnfb"])  
    del x  
    tg = targets.reshape(-1)  
    if not need_cache:  
        loss = _head_ce_chunked(xf, P["E"], tg, chunk=head_chunk, need_grad=False)  
        return loss, None  
    loss, gE_head, dxf = _head_ce_chunked(xf, P["E"], tg, chunk=head_chunk, need_grad=True)  
    del xf  
    cf_s = (_pack_act(cf[0], fp16_storage), cf[1], cf[2])  
    del cf  
    fc = {  
        "cache": cache,  
        "cf": cf_s,  
        "gE_head": gE_head,  
        "dxf": dxf,  
        "idx": idx,  
        "mask": mask,  
        "scale": scale,  
        "drop": drop,  
        "checkpoint": checkpoint,  
    }  
    return loss, fc  
  
  
def backward(P, cfg, fc):  
    if not fc:  
        raise RuntimeError("forward cache already consumed by backward()")  
    cache = fc.pop("cache")  
    cf = fc.pop("cf")  
    gE_head = fc.pop("gE_head")  
    dxf = fc.pop("dxf")  
    idx = fc.pop("idx")  
    mask = fc.pop("mask")  
    scale = fc.pop("scale")  
    drop = fc.pop("drop")  
    checkpoint = fc.pop("checkpoint")  
    fc.clear()  
    B, T = idx.shape  
    d, H, L = cfg["d"], cfg["H"], cfg["L"]  
    hd = d // H  
    dt = P["E"].dtype  
    G = {"E": gE_head}  
    cf_u = (_unpack_act(cf[0], dt), cf[1], cf[2])  
    dx, G["lnfg"], G["lnfb"] = ln_b(dxf, cf_u)  
    del gE_head, dxf, cf, cf_u  
    for l in reversed(range(L)):  
        entry = cache[l]  
        cache[l] = None  
        if checkpoint:  
            x_l, rng_state = entry  
            del entry  
            re_rng = None  
            if drop:  
                re_rng = np.random.RandomState()  
                re_rng.set_state(rng_state)  
            x_l = _unpack_act(x_l, dt)  
            _, bc = _block_forward(x_l, P, l, B, T, d, H, hd, mask, scale,  
                                   drop, re_rng, save_cache=True, fp16_storage=False)  
            del x_l, rng_state, re_rng  
        else:  
            bc = entry  
            del entry  
        dx = _block_backward(dx, bc, P, G, l, B, T, d, H, hd, scale, drop=drop)  
        del bc  
    dp = dx.sum(0)  
    if T == P["P"].shape[0]:  
        G["P"] = dp  
    else:  
        G["P"] = np.zeros_like(P["P"])  
        G["P"][:T] = dp  
    scatter_add_rows(G["E"], idx.reshape(-1), dx.reshape(-1, d))  
    return G  
  
# ---------------------------------------------------------------- optim  
def _clip_grad_norm(G, clip):  
    s = sum(float(np.vdot(g, g)) for g in G.values())  
    if math.isinf(s):  
        mx = 0.0  
        for g in G.values():  
            if g.size:  
                m = float(np.max(np.abs(g)))  
                if not math.isfinite(m):  
                    mx = m  
                    break  
                if m > mx:  
                    mx = m  
        if math.isfinite(mx) and mx > 0.0:  
            s_scaled = 0.0  
            for g in G.values():  
                if g.size:  
                    gs = g.astype(np.float64, copy=False) / mx  
                    s_scaled += float(np.vdot(gs, gs))  
            gn = mx * math.sqrt(s_scaled)  
        else:  
            gn = mx  
    else:  
        gn = math.sqrt(s)  
    sc = min(1.0, clip / (gn + 1e-6))  
    return gn, sc  
  
  
def _opt_dtype(v):  
    return np.float64 if v.dtype == np.float64 else np.float32  
  
  
def _safe_opt_step(t):  
    if t is None or isinstance(t, bool):  
        return 0  
    try:  
        v = int(t)  
    except (TypeError, ValueError):  
        return 0  
    return v if v >= 0 else 0  
  
  
def _opt_arrays_valid(name, z, expected, prefixes):  
    files = set(z.files)  
    if not any(f.startswith(prefixes) for f in files):  
        return False  
    for key, target in expected:  
        if key not in files:  
            print(f"[ckpt] warning: {name} state missing {key!r}; using fresh state")  
            return False  
        arr = z[key]  
        if arr.shape != target.shape:  
            print(f"[ckpt] warning: {name} state shape mismatch for {key!r} "  
                  f"({arr.shape} != {target.shape}); using fresh state")  
            return False  
        if not np.issubdtype(arr.dtype, np.floating):  
            print(f"[ckpt] warning: {name} state non-float dtype for {key!r} "  
                  f"({arr.dtype}); using fresh state")  
            return False  
    return True  
  
  
class AdamW:  
    name = "adamw"  
  
    def __init__(self, P, wd=0.01, b1=0.9, b2=0.95, eps=1e-8):  
        self.m = {k: np.zeros(v.shape, dtype=_opt_dtype(v)) for k, v in P.items()}  
        self.v = {k: np.zeros(v.shape, dtype=_opt_dtype(v)) for k, v in P.items()}  
        self.t, self.wd, self.b1, self.b2, self.eps = 0, wd, b1, b2, eps  
  
    def state_bytes(self):  
        return (sum(a.nbytes for a in self.m.values())  
                + sum(a.nbytes for a in self.v.values()))  
  
    def state_arrays(self):  
        arrs = {"m_" + k: v for k, v in self.m.items()}  
        arrs.update({"v_" + k: v for k, v in self.v.items()})  
        return arrs  
  
    def load_state_arrays(self, z, t):  
        expected = ([("m_" + k, a) for k, a in self.m.items()]  
                    + [("v_" + k, a) for k, a in self.v.items()])  
        if not _opt_arrays_valid(self.name, z, expected, ("m_", "v_")):  
            for a in self.m.values():  
                a.fill(0)  
            for a in self.v.values():  
                a.fill(0)  
            self.t = 0  
            return  
        for k in self.m:  
            self.m[k] = z["m_" + k].astype(self.m[k].dtype, copy=True)  
            self.v[k] = z["v_" + k].astype(self.v[k].dtype, copy=True)  
        self.t = _safe_opt_step(t)  
  
    def step(self, P, G, lr, clip=1.0):  
        gn, sc = _clip_grad_norm(G, clip)  
        self.t += 1  
        b1, b2 = self.b1, self.b2  
        c1, c2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t  
        sqrt_c2 = math.sqrt(c2)  
        step_sz = lr * sqrt_c2 / c1  
        eps_hat = self.eps * sqrt_c2  
        wd_fac = 1.0 - lr * self.wd  
        one_m_b1 = 1.0 - b1  
        one_m_b2 = 1.0 - b2  
        for k, p in P.items():  
            m, v = self.m[k], self.v[k]  
            dt = m.dtype  
            g = G[k]  
            if g.dtype != dt:  
                g = g.astype(dt, copy=False)  
            tmp = np.empty_like(m)  
            m *= dt.type(b1)  
            if sc == 1.0:  
                np.multiply(g, dt.type(one_m_b1), out=tmp)  
                m += tmp  
                v *= dt.type(b2)  
                np.multiply(g, g, out=tmp)  
                tmp *= dt.type(one_m_b2)  
                v += tmp  
            else:  
                np.multiply(g, dt.type(sc), out=tmp)  
                tmp *= dt.type(one_m_b1)  
                m += tmp  
                v *= dt.type(b2)  
                np.multiply(g, dt.type(sc), out=tmp)  
                np.multiply(tmp, tmp, out=tmp)  
                tmp *= dt.type(one_m_b2)  
                v += tmp  
            np.sqrt(v, out=tmp)  
            tmp += dt.type(eps_hat)  
            np.divide(m, tmp, out=tmp)  
            tmp *= dt.type(step_sz)  
            if p.dtype == dt:  
                p -= tmp  
                if "W" in k.split(".")[-1]:  
                    p *= dt.type(wd_fac)  
            else:  
                pf = p.astype(dt)  
                pf -= tmp  
                if "W" in k.split(".")[-1]:  
                    pf *= dt.type(wd_fac)  
                p[...] = pf.astype(p.dtype)  
        return gn  
  
  
class Adafactor:  
    name = "adafactor"  
  
    def __init__(self, P, wd=0.01, decay_rate=-0.8, eps1=1e-30, eps2=1e-3,  
                 d_clip=1.0, scale_param=False):  
        self.vr = {}  
        self.vc = {}  
        self.v = {}  
        for k, p in P.items():  
            dt = _opt_dtype(p)  
            if p.ndim >= 2:  
                self.vr[k] = np.zeros(p.shape[:-1], dtype=dt)  
                self.vc[k] = np.zeros(p.shape[:-2] + (p.shape[-1],), dtype=dt)  
            else:  
                self.v[k] = np.zeros(p.shape, dtype=dt)  
        self.t = 0  
        self.wd = wd  
        self.decay_rate = decay_rate  
        self.eps1 = eps1  
        self.eps2 = eps2  
        self.d_clip = d_clip  
        self.scale_param = scale_param  
  
    def state_bytes(self):  
        return (sum(a.nbytes for a in self.vr.values())  
                + sum(a.nbytes for a in self.vc.values())  
                + sum(a.nbytes for a in self.v.values()))  
  
    def state_arrays(self):  
        arrs = {"vr_" + k: v for k, v in self.vr.items()}  
        arrs.update({"vc_" + k: v for k, v in self.vc.items()})  
        arrs.update({"v_" + k: v for k, v in self.v.items()})  
        return arrs  
  
    def load_state_arrays(self, z, t):  
        expected = ([("vr_" + k, a) for k, a in self.vr.items()]  
                    + [("vc_" + k, a) for k, a in self.vc.items()]  
                    + [("v_" + k, a) for k, a in self.v.items()])  
        if not _opt_arrays_valid(self.name, z, expected, ("vr_", "vc_", "v_")):  
            for a in self.vr.values():  
                a.fill(0)  
            for a in self.vc.values():  
                a.fill(0)  
            for a in self.v.values():  
                a.fill(0)  
            self.t = 0  
            return  
        for k in self.vr:  
            self.vr[k] = z["vr_" + k].astype(self.vr[k].dtype, copy=True)  
            self.vc[k] = z["vc_" + k].astype(self.vc[k].dtype, copy=True)  
        for k in self.v:  
            self.v[k] = z["v_" + k].astype(self.v[k].dtype, copy=True)  
        self.t = _safe_opt_step(t)  
  
    def step(self, P, G, lr, clip=1.0):  
        gn, sc = _clip_grad_norm(G, clip)  
        self.t += 1  
        b2 = 1.0 - self.t ** self.decay_rate  
        one_m_b2 = 1.0 - b2  
        for k, p in P.items():  
            if p.size == 0:  
                continue  
            dt = self.vr[k].dtype if k in self.vr else self.v[k].dtype  
            g = G[k]  
            if g.dtype != dt:  
                g = g.astype(dt, copy=False)  
            if sc != 1.0:  
                g = g * dt.type(sc)  
            u = np.empty(p.shape, dtype=dt)  
            np.multiply(g, g, out=u)  
            u += dt.type(self.eps1)  
            if k in self.vr:  
                vr, vc = self.vr[k], self.vc[k]  
                vr *= dt.type(b2)  
                vr += dt.type(one_m_b2) * u.mean(axis=-1)  
                vc *= dt.type(b2)  
                vc += dt.type(one_m_b2) * u.mean(axis=-2)  
                vr_mean = np.maximum(vr.mean(axis=-1, keepdims=True), dt.type(self.eps1))  
                r_fac = np.maximum(vr / vr_mean, dt.type(self.eps1))  
                np.sqrt(r_fac, out=r_fac)  
                np.reciprocal(r_fac, out=r_fac)  
                c_fac = np.maximum(vc, dt.type(self.eps1))  
                np.sqrt(c_fac, out=c_fac)  
                np.reciprocal(c_fac, out=c_fac)  
                np.multiply(g, r_fac[..., :, None], out=u)  
                u *= c_fac[..., None, :]  
            else:  
                v = self.v[k]  
                v *= dt.type(b2)  
                v += dt.type(one_m_b2) * u  
                np.maximum(v, dt.type(self.eps1), out=u)  
                np.sqrt(u, out=u)  
                np.divide(g, u, out=u)  
            rms_u = math.sqrt(float(np.vdot(u, u)) / u.size)  
            if rms_u > self.d_clip:  
                u *= dt.type(self.d_clip / rms_u)  
            step_lr = lr  
            if self.scale_param:  
                rms_p = math.sqrt(float(np.vdot(p, p)) / p.size)  
                step_lr = lr * max(self.eps2, rms_p)  
            u *= dt.type(step_lr)  
            if p.dtype == dt:  
                p -= u  
                if "W" in k.split(".")[-1]:  
                    p *= dt.type(1.0 - step_lr * self.wd)  
            else:  
                pf = p.astype(dt)  
                pf -= u  
                if "W" in k.split(".")[-1]:  
                    pf *= dt.type(1.0 - step_lr * self.wd)  
                p[...] = pf.astype(p.dtype)  
        return gn  
  
  
class Lion:  
    name = "lion"  
  
    def __init__(self, P, wd=0.01, b1=0.9, b2=0.99):  
        self.m = {k: np.zeros(v.shape, dtype=_opt_dtype(v)) for k, v in P.items()}  
        self.t, self.wd, self.b1, self.b2 = 0, wd, b1, b2  
  
    def state_bytes(self):  
        return sum(a.nbytes for a in self.m.values())  
  
    def state_arrays(self):  
        return {"m_" + k: v for k, v in self.m.items()}  
  
    def load_state_arrays(self, z, t):  
        expected = [("m_" + k, a) for k, a in self.m.items()]  
        if not _opt_arrays_valid(self.name, z, expected, ("m_",)):  
            for a in self.m.values():  
                a.fill(0)  
            self.t = 0  
            return  
        for k in self.m:  
            self.m[k] = z["m_" + k].astype(self.m[k].dtype, copy=True)  
        self.t = _safe_opt_step(t)  
  
    def step(self, P, G, lr, clip=1.0):  
        gn, sc = _clip_grad_norm(G, clip)  
        self.t += 1  
        b1, b2 = self.b1, self.b2  
        one_m_b1, one_m_b2 = 1.0 - b1, 1.0 - b2  
        wd_fac = 1.0 - lr * self.wd  
        for k, p in P.items():  
            m = self.m[k]  
            dt = m.dtype  
            g = G[k]  
            if g.dtype != dt:  
                g = g.astype(dt, copy=False)  
            tmp = np.empty_like(m)  
            if b1 > 0.0:  
                np.multiply(g, dt.type((one_m_b1 / b1) * sc), out=tmp)  
                tmp += m  
            else:  
                np.multiply(g, dt.type(sc), out=tmp)  
            np.sign(tmp, out=tmp)  
            tmp *= dt.type(lr)  
            if p.dtype == dt:  
                p -= tmp  
                if "W" in k.split(".")[-1]:  
                    p *= dt.type(wd_fac)  
            else:  
                pf = p.astype(dt)  
                pf -= tmp  
                if "W" in k.split(".")[-1]:  
                    pf *= dt.type(wd_fac)  
                p[...] = pf.astype(p.dtype)  
            m *= dt.type(b2)  
            np.multiply(g, dt.type(one_m_b2 * sc), out=tmp)  
            m += tmp  
        return gn  
  
  
OPTIMS = {"adamw": AdamW, "adafactor": Adafactor, "lion": Lion}  
  
  
def make_optim(name, P):  
    key = (name or "adamw").lower()  
    if key not in OPTIMS:  
        raise ValueError(f"unknown optimizer: {name!r} (choose from {list(OPTIMS)})")  
    return OPTIMS[key](P)  
  
  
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
    if hasattr(tok, "_to_dict"):  
        return tok._to_dict()  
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
            with np.load(path, allow_pickle=False) as z:  
                if str(z["key"]) == key:  
                    data = z["data"]  
                    print(f"[data] token cache hit ({len(data):,} tokens)")  
                    return data  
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
  
  
def save_ckpt(path, P, opt, cfg, tok, step, best=None, fp16_weights=False):  
    tmp = path + ".tmp.npz"  
    meta = json.dumps(dict(cfg=cfg, step=step,  
                           optim=opt.name if opt else None,  
                           adam_t=opt.t if opt else 0, best=best,  
                           vocab_size=tok.vocab_size,  
                           fp16_weights=bool(fp16_weights)))  
    arrs = {  
        "p_" + k: (v.astype(np.float16) if (fp16_weights and v.ndim == 2 and v.dtype == np.float32) else v)  
        for k, v in P.items()  
    }  
    if opt is not None:  
        arrs.update(opt.state_arrays())  
    arrs["tokenizer_json"] = np.array(json.dumps(_tok_to_dict(tok)))  
    np.savez(tmp, meta=np.array(meta), **arrs)  
    os.replace(tmp, path)  
  
  
def load_ckpt(path, load_opt=True, optim_name=None):  
    with np.load(path, allow_pickle=False) as z:  
        meta = json.loads(str(z["meta"]))  
        P = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("p_")}  
        opt = None  
        if load_opt:  
            ckpt_optim = (meta.get("optim") or "adamw").lower()  
            opt_req = optim_name.lower() if optim_name else None  
            if opt_req is not None and opt_req != ckpt_optim:  
                print(f"[resume] switching optimizer {ckpt_optim} -> {opt_req} (fresh state)")  
                opt = make_optim(opt_req, P)  
            else:  
                opt = make_optim(ckpt_optim, P)  
                opt.load_state_arrays(z, meta.get("adam_t") or 0)  
        tok = None  
        if "tokenizer_json" in z.files:  
            tok = _tok_from_dict(json.loads(str(z["tokenizer_json"])))  
            if tok.vocab_size != P["E"].shape[0]:  
                raise ValueError(  
                    f"checkpoint vocab mismatch: tokenizer={tok.vocab_size}, E={P['E'].shape[0]}"  
                )  
    return P, opt, meta, tok  
  
# ---------------------------------------------------------------- fast generation  
def new_kv(cfg, dtype=np.float32):  
    H, hd = cfg["H"], cfg["d"] // cfg["H"]  
    return [(np.zeros((H, cfg["ctx"], hd), dtype),  
             np.zeros((H, cfg["ctx"], hd), dtype)) for _ in range(cfg["L"])]  
  
  
def decode_step(P, cfg, tok_id, pos, kv):  
    """One-token forward with KV cache."""  
    d, H, L = cfg["d"], cfg["H"], cfg["L"]  
    hd = d // H  
    dtype = P["E"].dtype  
    scale = dtype.type(1.0 / math.sqrt(hd))  
    x = P["E"][tok_id] + P["P"][pos]  
    for l in range(L):  
        p = f"{l}."  
        h, _ = ln_f(x, P[p + "ln1g"], P[p + "ln1b"])  
        q, k, v = (z.reshape(H, hd) for z in np.split(h @ P[p + "Wqkv"] + P[p + "bqkv"], 3))  
        K, V = kv[l]  
        K[:, pos] = k.astype(K.dtype, copy=False)  
        V[:, pos] = v.astype(V.dtype, copy=False)  
        Ks = K[:, :pos + 1].astype(dtype, copy=False)  
        Vs = V[:, :pos + 1].astype(dtype, copy=False)  
        s = (Ks @ q[:, :, None])[:, :, 0] * scale  
        s = np.exp(s - s.max(-1, keepdims=True))  
        s /= s.sum(-1, keepdims=True)  
        y = (s[:, None, :] @ Vs)[:, 0, :].reshape(d)  
        x = x + y @ P[p + "Wo"] + P[p + "bo"]  
        h2, _ = ln_f(x, P[p + "ln2g"], P[p + "ln2b"])  
        g, _ = gelu_f(h2 @ P[p + "W1"] + P[p + "b1"])  
        x = x + g @ P[p + "W2"] + P[p + "b2"]  
    xf, _ = ln_f(x, P["lnfg"], P["lnfb"])  
    return xf @ P["E"].T  
  
  
class TinyGen:  
    """Load once, call .generate() many times. This is what the app will use."""  
    def __init__(self, P, cfg, tok, fp16_storage=False):  
        self.P, self.cfg, self.tok = P, cfg, tok  
        self.fp16_storage = fp16_storage  
  
    @classmethod  
    def from_ckpt(cls, path, fp16_storage=False):  
        P, _, meta, tok = load_ckpt(path, load_opt=False)  
        if tok is None:  
            raise ValueError("checkpoint has no embedded tokenizer; retrain with the BPE path")  
        return cls(P, meta["cfg"], tok, fp16_storage=fp16_storage)  
  
    @np.errstate(all="ignore")  
    def generate(self, prompt="\n", n=300, temp=0.8, topk=20, seed=None, stop="<|endoftext|>"):  
        P, cfg, ctx, tok = self.P, self.cfg, self.cfg["ctx"], self.tok  
        rng = np.random.RandomState(seed)  
        out = list(tok.encode(prompt, allow_special=False))  
        if not out:  
            out = list(tok.encode("\n", allow_special=False)) or [10]  
  
        stop_id = tok.special_tokens.get(stop) if stop else None  
        keep = max(1, ctx // 2)  
        kv_dtype = np.float16 if self.fp16_storage else np.float32  
  
        kv, pos, lg = new_kv(cfg, dtype=kv_dtype), 0, None  
        for t in out[-ctx:]:  
            lg = decode_step(P, cfg, t, pos, kv)  
            pos += 1  
  
        start = len(out)  
        for _ in range(n):  
            z = lg / lg.dtype.type(max(temp, 1e-3))  
            if topk and 0 < topk < len(z):  
                z = np.where(z < np.sort(z)[-topk], z.dtype.type(-1e9), z)  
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
                kv, pos = new_kv(cfg, dtype=kv_dtype), 0  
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
        P, opt, meta, tok = load_ckpt(a.ckpt, optim_name=a.optim)  
        if tok is None:  
            sys.exit("[error] checkpoint has no tokenizer; run with --fresh")  
        cfg, step0, best = meta["cfg"], meta["step"], meta.get("best")  
        print(f"[resume] step {step0} from {a.ckpt} (optim={opt.name})")  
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
        opt = make_optim(a.optim or "adamw", P)  
  
    if a.lr is not None:  
        lr_peak = a.lr  
    else:  
        lr_peak = cfg.get("lr", 3e-3)  
        if opt.name == "lion":  
            lr_peak *= 0.3  
    drop = cfg.get("drop", 0.0) if a.drop is None else a.drop  
    data = encode_cached(text, tok, a.ckpt.replace(".npz", "_tokens.npz"))  
    if hasattr(tok, "clear_cache"):  
        tok.clear_cache()  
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
          f"{len(tr):,} train tokens | dropout {drop} | lr {lr_peak:g} | "  
          f"optim {opt.name} ({opt.state_bytes()/1e6:.2f}MB) | "  
          f"ckpt {a.checkpoint} | fp16_storage {a.fp16_storage} | head_chunk {a.head_chunk}")  
  
    def val_loss(nb=16):  
        r = np.random.RandomState(999)  
        return float(np.mean([  
            forward(P, cfg, *get_batch(va, 16, cfg["ctx"], r),  
                    need_cache=False, head_chunk=a.head_chunk)[0]  
            for _ in range(nb)  
        ]))  
  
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
            l_, fc = forward(P, cfg, x, y, drop, rng,  
                             checkpoint=a.checkpoint, head_chunk=a.head_chunk,  
                             fp16_storage=a.fp16_storage)  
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
                save_ckpt(best_path, P, None, cfg, tok, it + 1, best,  
                          fp16_weights=a.fp16_storage)  
            print(f"  val {vl:.3f} (ppl {math.exp(vl):.1f}){mark}")  
            print("  >", TinyGen(P, cfg, tok, fp16_storage=a.fp16_storage).generate(  
                "\n", 160, seed=0).replace("\n", " "))  
            save_ckpt(a.ckpt, P, opt, cfg, tok, it + 1, best)  
            t0 = time.time()  
    save_ckpt(a.ckpt, P, opt, cfg, tok, a.steps, best)  
    print(f"[done] best val {best}. Use --best with --mode gen for the best checkpoint.")  
  
  
def bench(a):  
    cfg = dict(PRESETS[a.preset])  
    P = init_params(cfg, a.vocab_size)  
    opt = make_optim(a.optim or "adamw", P)  
    rng = np.random.RandomState(0)  
    data = rng.randint(0, a.vocab_size, 20000).astype(np.int32)  
    t = time.time()  
    for i in range(6):  
        if i == 1:  
            t = time.time()  
        x, y = get_batch(data, a.batch, cfg["ctx"], rng)  
        loss, fc = forward(P, cfg, x, y, checkpoint=a.checkpoint,  
                           head_chunk=a.head_chunk, fp16_storage=a.fp16_storage)  
        opt.step(P, backward(P, cfg, fc), 1e-3)  
    s = (time.time() - t) / 5  
    print(f"{a.preset}: {count(P)/1e6:.2f}M params, V={a.vocab_size}, batch {a.batch}x{cfg['ctx']}, "  
          f"optim={opt.name} ({opt.state_bytes()/1e6:.2f}MB), ckpt={a.checkpoint}, "  
          f"fp16={a.fp16_storage}, head_chunk={a.head_chunk}: "  
          f"{s:.2f}s/step -> {a.steps} steps ~ {s*a.steps/60:.0f} min")  
    kv_dtype = np.float16 if a.fp16_storage else np.float32  
    kv, t = new_kv(cfg, dtype=kv_dtype), time.time()  
    n = min(100, cfg["ctx"])  
    for pos in range(n):  
        decode_step(P, cfg, int(rng.randint(0, a.vocab_size)), pos, kv)  
    print(f"generation: {n/max(1e-6, time.time()-t):.0f} tokens/s (KV cache {kv_dtype.__name__})")  
  
  
def _fd_gradcheck(P, cfg, x, y, drop, rng, checkpoint, head_chunk, fp16_storage):  
    f_cache = lambda r: forward(P, cfg, x, y, drop, r, checkpoint=checkpoint,  
                                need_cache=True, head_chunk=head_chunk,  
                                fp16_storage=fp16_storage)  
    f_loss = lambda: forward(P, cfg, x, y, drop, np.random.RandomState(5),  
                             checkpoint=checkpoint, need_cache=False,  
                             head_chunk=head_chunk, fp16_storage=fp16_storage)[0]  
    r_fwd = np.random.RandomState(5)  
    loss_c, fc = f_cache(r_fwd)  
    rng_after = r_fwd.get_state()  
    G = backward(P, cfg, fc)  
    loss_nc = f_loss()  
    worst = 0.0  
    for k in P:  
        for _ in range(4):  
            i = tuple(rng.randint(0, s_) for s_ in P[k].shape)  
            o, e = P[k][i], 1e-5  
            P[k][i] = o + e  
            lp = f_loss()  
            P[k][i] = o - e  
            lm = f_loss()  
            P[k][i] = o  
            num = (lp - lm) / (2 * e)  
            rel = abs(num - G[k][i]) / (abs(num) + abs(G[k][i]) + 1e-8)  
            worst = max(worst, rel if abs(num) > 1e-7 else 0)  
    return worst, loss_c, abs(loss_c - loss_nc), G, rng_after  
  
  
def gradcheck(a):  
    cfg = dict(L=2, H=2, d=16, ctx=8)  
    P = init_params(cfg, 11, dtype=np.float64)  
    for k in P:  
        P[k] += np.random.RandomState(1).randn(*P[k].shape) * 0.05  
    rng = np.random.RandomState(0)  
    x = rng.randint(0, 11, (3, 8))  
    y = rng.randint(0, 11, (3, 8))  
    ok = True  
    for drop in (0.0, 0.2):  
        results = {}  
        for ckpt in (False, True):  
            worst, loss_c, nc_diff, G, rng_after = _fd_gradcheck(  
                P, cfg, x, y, drop, rng, ckpt, a.head_chunk, a.fp16_storage  
            )  
            passed = (worst < 1e-4) and (nc_diff < 1e-12)  
            ok = ok and passed  
            print(f"backward, ckpt={ckpt}, dropout {drop} (head_chunk={a.head_chunk}, "  
                  f"fp16={a.fp16_storage}): worst rel err {worst:.2e} ->",  
                  "PASS" if passed else "FAIL")  
            results[ckpt] = (loss_c, G, rng_after)  
        loss_f, G_f, r_f = results[False]  
        loss_c, G_c, r_c = results[True]  
        ldiff = abs(loss_c - loss_f)  
        gdiff = max(float(np.abs(G_c[k] - G_f[k]).max()) for k in P)  
        rng_eq = bool(np.array_equal(r_c[1], r_f[1]) and r_c[2] == r_f[2])  
        eq_ok = (ldiff < 1e-12) and (gdiff < 1e-12) and rng_eq  
        ok = ok and eq_ok  
        print(f"ckpt equivalence, dropout {drop}: |dloss|={ldiff:.2e} max|dG|={gdiff:.2e} "  
              f"rng_eq={rng_eq} ->", "PASS" if eq_ok else "FAIL")  
  
    # T < ctx positional embedding check  
    xs = rng.randint(0, 11, (3, 5))  
    ys = rng.randint(0, 11, (3, 5))  
    worst_s, _, nc_s, G_s, _ = _fd_gradcheck(  
        P, cfg, xs, ys, 0.0, rng, a.checkpoint, a.head_chunk, a.fp16_storage  
    )  
    tail_zero = bool(np.all(G_s["P"][5:] == 0.0))  
    short_ok = (worst_s < 1e-4) and (nc_s < 1e-12) and tail_zero  
    ok = ok and short_ok  
    print(f"backward T<ctx (T=5, ctx=8, ckpt={a.checkpoint}): worst rel err {worst_s:.2e}, "  
          f"G['P'][5:]==0 {tail_zero} ->", "PASS" if short_ok else "FAIL")  
  
    # KV cache vs full forward (both fp32 and fp16 KV cache)  
    P32 = init_params(cfg, 11, seed=3)  
    ids = rng.randint(0, 11, 8)  
    full = forward(P32, cfg, ids[None, :7])[0]  
    for kv_dt in (np.float32, np.float16):  
        kv = new_kv(cfg, dtype=kv_dt)  
        for i in range(7):  
            lg = decode_step(P32, cfg, int(ids[i]), i, kv)  
        err = float(np.abs(full - lg).max())  
        kv_ok = err < 1e-4  
        ok = ok and kv_ok  
        print(f"KV cache ({kv_dt.__name__}) vs full forward: max diff {err:.1e} ->",  
              "PASS" if kv_ok else "FAIL")  
  
    if not ok:  
        sys.exit(1)  
  
  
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
    ap.add_argument("--optim", default=None, choices=["adamw", "adafactor", "lion"],  
                    help="optimizer (default: adamw, or saved checkpoint optimizer on resume)")  
    ap.add_argument("--checkpoint", "--act_ckpt", dest="checkpoint", action="store_true",  
                    help="activation checkpointing across blocks (O(1) intra-block RAM with depth)")  
    ap.add_argument("--fp16_storage", action="store_true",  
                    help="store fp32 activation caches, KV cache, and _best.npz 2D weights in fp16")  
    ap.add_argument("--head_chunk", type=int, default=256,  
                    help="token chunk size for tied-E cross-entropy head (0=unchunked)")  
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
        print(TinyGen.from_ckpt(path, fp16_storage=a.fp16_storage).generate(  
            a.prompt, a.n, a.temp, topk=a.topk, seed=a.seed))  
  
  
if __name__ == "__main__" and "ipykernel" not in sys.modules:  
    main()  
