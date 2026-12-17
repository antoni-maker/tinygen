#!/usr/bin/env python3
# Generate text from a trained tinygen checkpoint.
# Needs tinygen.py and bpe_tokenizer.py in the same folder.
#
#   python gen.py --prompt "Once upon a time" --n 200
#   python gen.py                      (interactive: type prompts, blank line quits)
#
# In Carnets:
#   import gen
#   gen.main(["--prompt", "Once upon a time", "--n", "200"])
#   gen.main([])                       # interactive
import os, sys, time, argparse
try:
    import tinygen5 as tinygen   # v0.5 (use this name to dodge stale copies)
except ImportError:
    import tinygen


def pick_ckpt(path, use_best):
    if path:
        return path
    for p in (["tinygen_best.npz", "tinygen.npz"] if use_best else ["tinygen.npz", "tinygen_best.npz"]):
        if os.path.exists(p):
            return p
    sys.exit("[error] no checkpoint found (looked for tinygen_best.npz / tinygen.npz). Use --ckpt.")


def run(model, prompt, n, temp, topk, seed, stop):
    t = time.time()
    text = model.generate(prompt, n, temp, topk, seed=seed, stop=stop)
    dt = max(1e-6, time.time() - t)
    print(text)
    print(f"\n[{n} tokens max, {dt:.1f}s]")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint (default: tinygen_best.npz)")
    ap.add_argument("--last", action="store_true", help="prefer tinygen.npz over the best-val one")
    ap.add_argument("--prompt", default=None, help="one-shot prompt; omit for interactive mode")
    ap.add_argument("--n", type=int, default=200, help="max new tokens")
    ap.add_argument("--temp", type=float, default=0.8, help="lower = safer, higher = wilder")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stop", default="<|endoftext|>", help="stop at this text (default: end-of-story token; use \"\" for none)")
    a, _ = ap.parse_known_args(argv if argv is not None else
                               [] if "ipykernel" in sys.modules else None)

    a.stop = a.stop or None
    path = pick_ckpt(a.ckpt, not a.last)
    print(f"[load] {path}")
    model = tinygen.TinyGen.from_ckpt(path)
    cfg = model.cfg
    print(f"[model] {tinygen.count(model.P)/1e6:.2f}M params, ctx {cfg['ctx']}, vocab {model.tok.vocab_size}")

    if a.prompt is not None:
        run(model, a.prompt, a.n, a.temp, a.topk, a.seed, a.stop)
        return

    temp, n, topk = a.temp, a.n, a.topk
    print("Type a prompt and press return. Blank line quits.")
    print("Commands: /temp 0.6   /n 300   /topk 40")
    while True:
        try:
            line = input("\nprompt> ")
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line.strip():
            break
        if line.startswith("/"):
            try:
                cmd, val = line[1:].split()
                if cmd == "temp": temp = float(val)
                elif cmd == "n": n = int(val)
                elif cmd == "topk": topk = int(val)
                else: print("unknown command")
                print(f"temp={temp} n={n} topk={topk}")
            except ValueError:
                print("usage: /temp 0.6  /n 300  /topk 40")
            continue
        run(model, line, n, temp, topk, a.seed, a.stop)


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    main()
