# tinygen
A small, experimental GPT-style language model that can be trained directly on an iPhone using Python and NumPy.**

TinyGen began as a personal experiment: could a custom language model do more than run inference on an iPhone—could it actually **train on the device**? This repository shares earlier versions of the project so anyone interested can study the implementation, modify it, and take it in a different direction.

This is a hobby/research project, **not a production chatbot or a pretrained general-purpose assistant**. The more advanced private version is not included in this release.

## What's included

| File | Purpose |
| --- | --- |
| `tinygen5.py` | Earlier NumPy-based transformer training and generation implementation. |
| `Tinygen5.2.py` | Newer experimental training implementation with additional memory and optimizer options. |
| `bpe_tokenizer.py` | Custom byte-level BPE tokenizer. |
| `gen(1).py` | Standalone interactive or one-shot text generation script; currently imports `tinygen5.py`. |

The training code includes manually implemented forward/backward passes, GPT-style causal attention, checkpoints, configurable model sizes, and validation. Version 0.5.2 additionally includes Adafactor and Lion optimizers, activation checkpointing, optional FP16 storage, and chunked output-head computation. Training and inference run through NumPy; **this is not a Metal, MLX, or Neural Engine GPU-training implementation**.

## Requirements

- Python 3 with NumPy
- Optional: [`regex`](https://pypi.org/project/regex/) for the tokenizer's richer Unicode pre-tokenization; the tokenizer has a standard-library `re` fallback
- Enough available storage for training data and checkpoints
- Internet access for the optional TinyStories dataset download

On iPhone, use a Python environment that supports NumPy and local file access (for example, a compatible Python app). Performance, battery usage, and memory limits vary by device and environment. The optional iOS battery check uses an Objective-C bridge when one is available.

Install the main dependency in an environment with `pip`:

```bash
python -m pip install numpy regex
```

## Quick start

Keep the Python files in the same directory. The examples below use `Tinygen5.2.py` directly so the advanced public training options are available without renaming anything.

### 1. Run a benchmark or gradient check

```bash
python Tinygen5.2.py --mode bench
python Tinygen5.2.py --mode gradcheck
```

### 2. Train a small model

```bash
python Tinygen5.2.py --mode train --fresh --preset small --data tinystories --max_mb 16 --steps 1000
```

The script downloads a capped portion of the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset, builds/uses a BPE tokenizer, and saves training checkpoints. Dataset access requires an internet connection and is subject to the dataset's own terms.

For a more memory-conscious experiment:

```bash
python Tinygen5.2.py --mode train --fresh --preset small --data tinystories --max_mb 16 --steps 1000 --batch 4 --accum 4 --optim adafactor --checkpoint --fp16_storage
```

These are **example configurations**, not guaranteed to be optimal or stable on every device. Training can consume significant battery power and produce heat.

### 3. Generate text

After training has produced a checkpoint:

```bash
python Tinygen5.2.py --mode gen --best --prompt "Once upon a time" --n 200
```

Alternatively, use the standalone generator with the older `tinygen5.py` implementation:

```bash
python 'gen(1).py' --prompt "Once upon a time" --n 200
```

`gen(1).py` currently imports `tinygen5.py`, **not** `Tinygen5.2.py`. For 0.5.2 checkpoints, use the `--mode gen` command in `Tinygen5.2.py` unless you deliberately adapt the standalone generator and confirm checkpoint compatibility. The standalone generator can also be run without `--prompt` for repeated interactive prompts; it does not maintain a persistent multi-turn chat history.

## Training and model configuration

The code provides several named presets (`tiny`, `small`, `med`, `big`, `plus`, and `large`) that change transformer depth, attention heads, embedding width, and context length. Use `--preset` to select one.

Selected 0.5.2 options:

| Flag | Function |
| --- | --- |
| `--optim adamw`, `adafactor`, or `lion` | Choose an optimizer. |
| `--batch N` | Set microbatch size. |
| `--accum N` | Accumulate gradients across multiple microbatches. |
| `--checkpoint` | Recompute activations to reduce memory usage. |
| `--fp16_storage` | Enable selected FP16 storage optimizations. |
| `--head_chunk N` | Configure chunking for the output/loss head. |
| `--pause N` | Add a delay between steps. |
| `--min_battery N` | Set the optional battery guard threshold. |
| `--ckpt PATH` | Choose checkpoint path. |
| `--fresh` | Start a fresh training run. |

For the complete list, inspect the argument definitions near the end of `Tinygen5.2.py`.

## Limitations

- Models trained only on short stories tend to **continue stories**, not behave like instruction-following chatbots.
- Small models can produce fluent sentences while losing track of characters, events, or context.
- The context window depends on the selected preset; long generations may discard earlier tokens.
- This implementation is experimental and may be slow on mobile CPUs.
- The repository does not include a trained checkpoint, full dataset, iOS application, or the author's latest private model.
- No performance, stability, or device compatibility guarantees are made.

## Ideas for forks

You're welcome to explore larger models, new datasets, conversational fine-tuning, custom optimizers, quantization, alternative attention mechanisms, native iOS interfaces, Metal/MLX acceleration, or entirely different architectures. Those are **possible directions**, not features claimed to be implemented here.

## Project status and contributions

**Released as-is; no active maintenance or support is promised.** Forks and experiments are welcome. Opening an issue or pull request does not guarantee a response or a merge.

## License

TinyGen's original source code is released under the [MIT License](LICENSE). You may use, copy, modify, distribute, sublicense, and sell copies, subject to preserving the copyright and permission notice. The software comes without warranty.

Third-party dependencies and datasets retain their own licenses and terms. This repository's MIT License does not relicense TinyStories or any third-party material.

## Background

    TinyGen started as a challenge to run a custom model on an iPhone. The experiment went a step further: training the model locally rather than only running a pretrained model. This public release is for anyone who wants to learn from the code, improve it, or take the experiment somewhere ne