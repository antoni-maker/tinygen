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

    TinyGen started as a challenge to run a custom model on an iPhone. The experiment went a step further: training the model locally rather than only running a pretrained model. This public release is for anyone who wants to learn from the code, improve it, or take the experiment somewhere new

Getting Started

TinyGen is designed to run directly on an iPhone using a Python environment that supports NumPy, such as Carnets. It can also run on a computer with a compatible Python installation.

1. Installation

Download the repository and place the following files in the same directory:

* tinygen5.py
* Tinygen5.2.py
* bpe_tokenizer.py
* gen(1).py

Install the required dependencies:

python -m pip install numpy regex

2. Starting Training

To start a new training session using TinyGen 0.5.2:

python Tinygen5.2.py --mode train --fresh --preset small --data tinystories-train --max_mb 16 --steps 6000

This command will:

* Initialize a new GPT-style transformer.
* Download up to 16 MB of TinyStories training data from Hugging Face.
* Train or load the BPE tokenizer.
* Begin training for 6,000 optimizer steps.
* Display training loss, gradient norms, step duration, and estimated remaining time.
* Save checkpoints so training can be resumed.

Memory-optimized training example:

python Tinygen5.2.py --mode train --fresh --preset small --data tinystories-train --max_mb 16 --steps 6000 --batch 4 --accum 4 --optim adafactor --checkpoint --fp16_storage

This enables Adafactor, gradient accumulation, activation checkpointing, and optional FP16 storage.

Performance and memory usage depend on your device and configuration.

3. Resuming Training

To continue training from an existing checkpoint, run the training command without --fresh:

python Tinygen5.2.py --mode train --ckpt tinygen.npz --data tinystories-train --max_mb 16 --steps 6000

Keep the original training data and checkpoint available when resuming.

4. Generating Text

After training, you can generate text using your trained model.

python Tinygen5.2.py --mode gen --best --prompt "Once upon a time" --n 200

For the older tinygen5.py implementation, you can use the standalone generator:

python 'gen(1).py' --prompt "Once upon a time" --n 200

The standalone generator currently imports tinygen5.py, so use the matching implementation for your checkpoint.

You can experiment with different prompts, temperatures, token limits, and sampling settings.

TinyGen is not pretrained as a general-purpose assistant. Its output depends heavily on the dataset used during training.

⸻

Real Training Logs

The following is an excerpt from an actual TinyGen training session performed locally on an iPhone.

These logs are from an earlier 3.51-million-parameter experimental model, not the latest private version. They are included to demonstrate the training process and how the model’s validation loss changed over time.

Training configuration

Model:       TinyGen (earlier experimental version)
Parameters:  3.51M
Vocabulary:  4,096
Layers:      6
Heads:       4
Embedding:   192
Context:     256 tokens
Train tokens: 14,006,586
Optimizer LR: 0.002
Training:    On-device iPhone

Actual training output

[resume] step 2550 from plus.npz
[data] token cache hit (14,743,775 tokens)
[model] 3.51M params | vocab 4096
        L=6 H=4 d=192 ctx=256
        14,006,586 train tokens
        dropout 0.0 | lr 0.002
step 2560/6000 loss 2.557 gn 0.68 0.55s/step
step 2600/6000 loss 2.362 gn 0.68 1.14s/step
step 2640/6000 loss 2.254 gn 0.68 1.17s/step
step 2700/6000 loss 2.316 gn 0.63 1.19s/step
  val 2.249 (ppl 9.5) * best
step 2840/6000 loss 2.178 gn 0.71 1.22s/step
  val 2.227 (ppl 9.3) * best
step 3000/6000 loss 2.290 gn 0.69 1.23s/step
  val 2.203 (ppl 9.1) * best
step 3140/6000 loss 2.008 gn 0.62 1.24s/step
  val 2.183 (ppl 8.9) * best
step 3300/6000 loss 2.306 gn 0.69 1.23s/step
  val 2.161 (ppl 8.7) * best
step 3440/6000 loss 2.141 gn 0.68 1.27s/step
  val 2.141 (ppl 8.5) * best
step 3600/6000 loss 2.044 gn 0.66 1.24s/step
  val 2.127 (ppl 8.4) * best
step 3740/6000 loss 2.065 gn 0.68 1.23s/step
  val 2.108 (ppl 8.2) * best

Example Generated Output

The following story was generated during that earlier training session at step 3,300:

Once upon a time, there was a gentle cat named Tom. Tom was a happy cat who liked to help people. One day, Tom saw a big tree with a big hole in it. He wanted to eat the tree, so he ran to the tree. Tom saw a little bird on the tree. The bird was sad because he lost. Tom wanted to help the bird. He asked the bird, “Why are you sad, Tom?” The bird said, “I am a magic friend. I have many friends there.” Tom was so happy and played with the bird. They learned that helping others will make them happy. And they all lived happily ever after.

The generated text demonstrates basic sentence formation and recognizable narrative structure, although character consistency, reasoning, and long-range coherence remain limited.

Training Results

Across the displayed validation checkpoints:

* Validation loss decreased from 2.249 to 2.108.
* Perplexity decreased from approximately 9.5 to 8.2.
* The model demonstrated continued improvement in next-token prediction.
* Training was performed locally on an iPhone without a remote training server.

These are experimental results, not standardized benchmarks. Performance will vary depending on hardware, model configuration, training data, and software environment.

⸻

Contributing and Experimenting

TinyGen is released as an open-source experimental project.

You’re welcome to fork it, modify the architecture, improve performance, experiment with larger models, implement new optimizers, or take the project in an entirely different direction.

The project is provided as-is, without guaranteed maintenance or technical support.

If you can make it faster, smaller, smarter, or train something significantly larger on an iPhone, go for it.

That’s the whole point of making it public.