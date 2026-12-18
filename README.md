# TinyGen

### A GPT-style language model trained on an iPhone. Built from scratch with NumPy.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Powered-013243?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green)
![Platform](https://img.shields.io/badge/Platform-iOS%20%7C%20Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)
![Status](https://img.shields.io/badge/Status-Experimental-orange)

**No PyTorch. No TensorFlow. No dedicated GPU required.**

TinyGen is a lightweight, experimental, decoder-only transformer language model designed to explore how far generative AI can be pushed on resource-constrained hardware, including an iPhone.

The project implements its own transformer architecture, training pipeline, byte-level BPE tokenizer, backpropagation, optimizers, checkpoint system, and autoregressive text generation using Python and NumPy.

It began with a simple question:

> Could I build and train my own generative language model entirely on an iPhone?

The answer was yes.

---

## 📱 Trained on an iPhone

An earlier experimental version of TinyGen was successfully trained locally on an iPhone using a dataset containing approximately 14 million training tokens.

| Training specification | Value |
|---|---:|
| Parameters | 3.51 million |
| Training tokens | 14,006,586 |
| Vocabulary size | 4,096 |
| Transformer layers | 6 |
| Attention heads | 4 |
| Embedding dimensions | 192 |
| Context length | 256 tokens |
| Learning rate | 0.002 |
| Recorded validation loss | 2.108 |
| Recorded perplexity | ~8.2 |
| Training hardware | iPhone |
| Remote training server | None |

These results come from an earlier personal training experiment. They are included to demonstrate the feasibility of on-device transformer training.

They are not standardized benchmarks or guaranteed performance figures for every configuration.

---

## ✨ Features

### Transformer architecture

- Decoder-only GPT-style transformer
- Multi-head causal self-attention
- Learned positional embeddings
- Token embeddings
- Residual connections
- Layer normalization
- GELU activation functions
- Feed-forward neural networks
- Tied input and output embeddings
- Configurable model dimensions

### Training

- Handwritten forward and backward propagation
- AdamW optimizer
- Adafactor optimizer
- Lion optimizer
- Cosine learning rate scheduling
- Learning rate warmup
- Gradient clipping
- Gradient accumulation
- Dropout regularization
- Validation loss and perplexity tracking
- Resumable training checkpoints
- Automatic best-model checkpointing
- Numerical gradient checking

### Memory optimization

- Activation checkpointing
- Optional FP16 activation storage
- Optional FP16 KV cache storage
- Optional FP16 checkpoint weight storage
- Chunked cross-entropy computation
- Memory-efficient optimizer options
- Cached tokenized datasets
- Configurable batch sizes and context lengths

### Text generation

- Autoregressive token generation
- Temperature sampling
- Top-k sampling
- KV caching
- Seed-controlled generation
- Configurable generation length
- End-of-text token detection
- Interactive generation support

### Mobile experimentation

- CPU-based NumPy execution
- Optional iOS battery monitoring
- Optional thermal monitoring
- Configurable training pauses
- Training time limits
- Local checkpoint storage
- Offline training with local datasets

---

## 🧠 Why TinyGen?

Modern language models often depend on large machine learning frameworks, specialized hardware, and significant computational resources.

TinyGen explores what can be achieved with a much smaller setup.

The project's goals include:

- Making transformer internals easier to understand.
- Exploring language model training on mobile devices.
- Experimenting with limited memory and computing power.
- Understanding the mathematics behind generative AI.
- Implementing neural network training without automatic differentiation.
- Giving developers a small, understandable codebase to modify.

Nearly every major component of the training process is directly accessible in the source code.

If you want to understand how attention gradients are calculated, how optimizer states are updated, or how a transformer generates its next token, you can inspect the implementation yourself.

---

## 📂 Repository Structure

| File | Description |
|---|---|
| `tinygen5.2.py` | TinyGen 0.5.2, the latest included experimental training and inference implementation. |
| `tinygen5.py` | Earlier TinyGen implementation. |
| `bpe_tokenizer.py` | Custom byte-level Byte Pair Encoding tokenizer. |
| `gen.py` | Standalone interactive and one-shot generation script using the earlier TinyGen implementation. |
| `README.md` | Documentation and usage instructions. |
| `license` | MIT License. |

For new experiments, I recommend starting with `tinygen5.2.py`.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/antoni-maker/tinygen.git
cd tinygen
```

Alternatively, download the repository as a ZIP file and extract its contents.

### 2. Install dependencies

TinyGen requires Python 3 and NumPy.

```bash
python -m pip install numpy
```

The optional `regex` package provides richer Unicode pre-tokenization support.

```bash
python -m pip install regex
```

The tokenizer includes a standard-library fallback if `regex` is unavailable.

### 3. Verify the implementation

Run the numerical gradient checker.

```bash
python tinygen5.2.py --mode gradcheck
```

This checks the manually implemented backpropagation against numerical gradients and verifies additional implementation details, including KV cache correctness.

### 4. Benchmark your hardware

```bash
python tinygen5.2.py --mode bench --preset tiny --batch 2
```

This is a useful first step when experimenting on hardware with limited memory or processing power.

---

## 🏋️ Training Your First Model

### Quick offline test

You can run a short training experiment without downloading an external dataset.

```bash
python tinygen5.2.py --mode train --fresh --preset tiny --batch 2 --steps 50 --eval 25 --vocab_size 512
```

When no dataset is specified, TinyGen uses a small built-in placeholder text.

This is intended to verify that the training pipeline works. It will not produce a useful general-purpose language model.

### Train using TinyStories

TinyGen includes support for downloading a portion of the TinyStories dataset.

```bash
python tinygen5.2.py --mode train --fresh --preset small --data tinystories-train --max_mb 16 --steps 1000
```

This will:

1. Download a capped portion of the dataset.
2. Build or load the tokenizer.
3. Encode the training text.
4. Initialize the transformer.
5. Begin training.
6. Periodically evaluate validation loss.
7. Save resumable checkpoints.

Dataset downloads require an internet connection.

### Train using your own dataset

Create a plain-text file called `training.txt` and place it in the project directory.

```bash
python tinygen5.2.py --mode train --fresh --preset small --data training.txt --steps 1000
```

Multiple text files can also be supplied.

```bash
python tinygen5.2.py --mode train --data stories.txt,books.txt,science.txt --steps 2000
```

Use datasets that you have permission to train on.

---

## 📱 Training on an iPhone

TinyGen can run inside compatible iOS Python environments that support NumPy and local file access, such as Carnets.

### Getting started on iOS

1. Install a compatible Python environment.
2. Download the repository.
3. Place the Python files in the same working directory.
4. Ensure NumPy is available.
5. Start with a small model configuration.
6. Monitor battery usage, memory consumption, and device temperature.

### Running inside a Jupyter notebook

If your environment supports IPython notebook commands, you can run:

```python
%run tinygen5.2.py
```

Then call the training entry point directly.

```python
main([
    "--mode", "train",
    "--fresh",
    "--preset", "tiny",
    "--data", "training.txt",
    "--batch", "2",
    "--steps", "500",
    "--eval", "100",
    "--checkpoint",
    "--fp16_storage"
])
```

### Suggested low-memory configuration

```bash
python tinygen5.2.py --mode train --fresh --preset small --data training.txt --batch 2 --accum 4 --optim adafactor --checkpoint --fp16_storage --steps 1000
```

This configuration combines:

- A reduced physical batch size
- Gradient accumulation
- Adafactor optimizer
- Activation checkpointing
- Reduced-precision storage

These options can reduce memory consumption, although some introduce additional computational overhead.

### Mobile training recommendations

- Start with the `tiny` preset.
- Increase model size gradually.
- Save checkpoints regularly.
- Avoid excessive device temperatures.
- Keep sufficient free storage available.
- Expect iOS background execution restrictions.
- Use smaller batch sizes if the Python environment becomes unstable.

Actual performance depends on the device, available RAM, Python environment, NumPy build, and operating system.

TinyGen currently uses NumPy for computation. It does not directly implement Apple Metal, MLX, or Apple Neural Engine acceleration.

---

## ⚙️ Available Model Presets

TinyGen 0.5.2 includes six predefined model configurations.

| Preset | Layers | Heads | Embedding size | Context length |
|---|---:|---:|---:|---:|
| `tiny` | 3 | 4 | 96 | 64 |
| `small` | 4 | 4 | 128 | 64 |
| `med` | 4 | 4 | 192 | 128 |
| `big` | 4 | 4 | 256 | 128 |
| `plus` | 6 | 4 | 192 | 256 |
| `large` | 6 | 4 | 256 | 256 |

The total parameter count depends on the selected architecture and tokenizer vocabulary size.

The `plus` preset is particularly useful for experimenting with longer text sequences and short-story generation.

You can also edit the `PRESETS` dictionary in the source code to create custom model configurations.

---

## 💾 Checkpoints and Resuming Training

TinyGen saves model information using NumPy's `.npz` format.

Depending on the training configuration, generated files may include:

| File | Purpose |
|---|---|
| `tinygen.npz` | Latest resumable training checkpoint. |
| `tinygen_best.npz` | Best recorded validation checkpoint. |
| `tinygen_tokenizer.json` | Saved tokenizer configuration. |
| `tinygen_tokens.npz` | Cached encoded training tokens. |

Training checkpoints can contain:

- Transformer parameters
- Model configuration
- Optimizer states
- Training step
- Best validation loss
- Embedded tokenizer information

### Resume training

```bash
python tinygen5.2.py --mode train --ckpt tinygen.npz --data training.txt --steps 3000
```

The `--steps` argument specifies the total target training step.

For example, if your existing checkpoint is at step 1,000 and you specify 3,000 steps, training will continue for approximately 2,000 additional steps.

### Start a completely new training run

Use the `--fresh` argument.

```bash
python tinygen5.2.py --mode train --fresh --data training.txt
```

**Important:** Use a different checkpoint filename or back up your existing files before starting a fresh experiment if you want to preserve your previous model.

---

## 💬 Generating Text

Once you have trained a model, you can generate text from a prompt.

### Generate using the best validation checkpoint

```bash
python tinygen5.2.py --mode gen --best --prompt "Once upon a time" --n 200
```

### Generate using the latest checkpoint

```bash
python tinygen5.2.py --mode gen --prompt "There was a little robot" --n 200
```

### Customize sampling

```bash
python tinygen5.2.py --mode gen --best --prompt "Deep inside the forest" --n 300 --temp 0.8 --topk 20 --seed 42
```

### Sampling parameters

| Argument | Description |
|---|---|
| `--prompt` | Initial text supplied to the model. |
| `--n` | Maximum number of new tokens to generate. |
| `--temp` | Controls sampling randomness. |
| `--topk` | Restricts sampling to the highest-ranked tokens. |
| `--seed` | Sets the random seed for reproducibility. |
| `--best` | Loads the best validation checkpoint. |

Lower temperatures generally produce more predictable output. Higher temperatures introduce greater variety and may reduce coherence.

### Interactive generation

The included standalone generator supports repeated prompts.

```bash
python gen.py
```

Or a single prompt:

```bash
python gen.py --prompt "Once upon a time" --n 200
```

The standalone generator currently imports the earlier `tinygen5.py` implementation. For TinyGen 0.5.2 checkpoints, use the generation mode built into `tinygen5.2.py`.

---

## 🏗️ How TinyGen Works

### Model architecture

```text
              Input Text
                   │
                   ▼
          Byte-Level BPE Tokenizer
                   │
                   ▼
                Token IDs
                   │
                   ▼
         Token + Position Embeddings
                   │
                   ▼
       ┌─────────────────────────┐
       │     Transformer Block   │
       │                         │
       │    Layer Normalization  │
       │            │            │
       │            ▼            │
       │    Causal Attention     │
       │            │            │
       │            ▼            │
       │    Residual Connection  │
       │            │            │
       │            ▼            │
       │    Layer Normalization  │
       │            │            │
       │            ▼            │
       │    Feed-Forward + GELU  │
       │            │            │
       │            ▼            │
       │    Residual Connection  │
       └─────────────────────────┘
                   │
             Repeat L times
                   │
                   ▼
          Final Layer Normalization
                   │
                   ▼
            Tied Output Head
                   │
                   ▼
             Token Logits
                   │
                   ▼
          Next-Token Prediction
```

### Training process

TinyGen learns through next-token prediction.

For example:

```text
Input:   The little cat sat
Target:  little cat sat down
```

The model predicts the next token at each position in the sequence.

The training pipeline then:

1. Calculates the prediction logits.
2. Computes cross-entropy loss.
3. Manually propagates gradients backward.
4. Clips gradients when necessary.
5. Updates model parameters.
6. Repeats across training batches.

All major gradient calculations are implemented directly using NumPy.

---

## 🔬 Memory Optimization Techniques

One of the main goals of TinyGen is reducing the hardware requirements of transformer training.

### Activation checkpointing

```bash
--checkpoint
```

Reduces memory required for stored intermediate activations by recomputing portions of the forward pass during backpropagation.

### FP16 storage

```bash
--fp16_storage
```

Stores selected activation caches, KV caches, and eligible best-checkpoint weights using 16-bit floating-point values.

This does not convert the entire training pipeline to FP16.

### Gradient accumulation

```bash
--batch 2 --accum 8
```

Processes smaller batches across multiple forward and backward passes before applying an optimizer update.

An example effective batch size:

```text
Physical batch size:       2
Accumulation steps:        8
Effective batch size:     16
```

### Adafactor

```bash
--optim adafactor
```

Uses factored second-moment estimates for eligible parameter matrices to reduce optimizer state memory.

### Chunked output computation

```bash
--head_chunk 256
```

Computes cross-entropy in smaller token chunks to reduce peak memory usage associated with the vocabulary output layer.

### KV caching

Previously calculated attention keys and values are reused during autoregressive generation to reduce repeated computation.

---

## 📊 Experimental Training Results

During an earlier on-device training experiment, TinyGen demonstrated improving next-token prediction across recorded validation checkpoints.

| Metric | Earlier validation | Later validation |
|---|---:|---:|
| Validation loss | 2.249 | 2.108 |
| Perplexity | ~9.5 | ~8.2 |

The experiment demonstrated that a custom transformer could be trained locally on an iPhone and learn recognizable natural-language patterns.

### Example generated text

The following is an excerpt from an earlier training session at step 3,300.

> Once upon a time, there was a gentle cat named Tom. Tom was a happy cat who liked to help people. One day, Tom saw a big tree with a big hole in it.

The model demonstrated basic sentence formation, recurring characters, and recognizable short-story structure.

As expected for a model of this size, longer generations can contain repetition, logical inconsistencies, and unusual narrative decisions.

These experimental results are specific to the original training data, tokenizer, model configuration, and validation split.

---

## 🛠️ Command-Line Reference

### General configuration

| Argument | Description |
|---|---|
| `--mode` | Select train, gen, bench, or gradcheck. |
| `--preset` | Select the transformer configuration. |
| `--data` | Specify training data. |
| `--ckpt` | Specify the checkpoint path. |
| `--tokenizer` | Specify the tokenizer file. |
| `--vocab_size` | Set the target vocabulary size. |
| `--max_mb` | Limit dataset download size. |
| `--fresh` | Start a fresh training experiment. |

### Training configuration

| Argument | Description |
|---|---|
| `--steps` | Total target training steps. |
| `--batch` | Physical batch size. |
| `--accum` | Gradient accumulation steps. |
| `--lr` | Override the learning rate. |
| `--drop` | Override the dropout rate. |
| `--optim` | Select AdamW, Adafactor, or Lion. |
| `--eval` | Validation interval. |
| `--log` | Training logging interval. |
| `--checkpoint` | Enable activation checkpointing. |
| `--fp16_storage` | Enable selected FP16 storage optimizations. |
| `--head_chunk` | Configure output computation chunk size. |

### Device management

| Argument | Description |
|---|---|
| `--minutes` | Limit training duration. |
| `--pause` | Pause between training steps. |
| `--min_battery` | Configure the minimum battery threshold when supported. |

For the complete list of options, run:

```bash
python tinygen5.2.py --help
```

---

## ⚠️ Limitations

TinyGen is an experimental language modeling project.

Important limitations include:

- Relatively small model sizes.
- Limited context windows.
- CPU-dependent training performance.
- No native GPU acceleration.
- No automatic differentiation framework.
- Limited reasoning and factual reliability at small parameter counts.
- Potential repetition during text generation.
- Hardware-dependent memory and thermal constraints.
- No pretrained general-purpose assistant included in this release.

The model learns from the data you provide. Its capabilities depend heavily on dataset quality, model size, tokenizer configuration, and training duration.

TinyGen is intended for experimentation, research, education, and personal projects.

---

## 💡 Ideas for Forks and Experiments

There are many potential directions for this project.

### Architecture

- Rotary positional embeddings (RoPE)
- RMSNorm
- SwiGLU feed-forward networks
- Grouped-query attention
- Sliding-window attention
- Mixture-of-experts experiments
- Longer context windows

### Performance

- INT8 and INT4 inference quantization
- Apple MLX integration
- Metal acceleration
- Improved memory management
- Faster tokenization
- Optimized matrix operations
- Alternative optimizer implementations

### Training

- Instruction fine-tuning
- LoRA and parameter-efficient fine-tuning
- Knowledge distillation
- Curriculum learning
- Improved dataset preprocessing
- Multilingual training
- Custom domain-specific models

### Applications

- Offline personal assistants
- Local document question answering
- Educational AI applications
- Mobile writing assistants
- Interactive storytelling
- Embedded language models
- Experimental conversational AI

These are potential development ideas and are not all implemented in the current release.

---

## 🤝 Contributing

Contributions, forks, experiments, and technical discussions are welcome.

Whether you are an experienced machine learning developer or someone learning how transformers work for the first time, feel free to explore the code and make it your own.

If you discover an improvement, consider sharing:

- Your device and hardware specifications.
- Model configuration and parameter count.
- Training speed.
- Peak memory consumption.
- Dataset and tokenizer configuration.
- Validation loss and perplexity.
- Example generated output.
- Any optimizations you implemented.

I would especially love to see what other people can train on mobile hardware.

### How to contribute

1. Fork the repository.
2. Create a new branch.
3. Implement your changes.
4. Test your implementation.
5. Submit a pull request.

This is a personal experimental project released as-is. Active maintenance, technical support, and acceptance of pull requests are not guaranteed.

---

## 📚 References and Further Reading

TinyGen is built around established techniques from transformer and language modeling research.

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [Decoupled Weight Decay Regularization — AdamW](https://arxiv.org/abs/1711.05101)
- [Adafactor — Adaptive Learning Rates with Sublinear Memory Cost](https://arxiv.org/abs/1804.04235)
- [Symbolic Discovery of Optimization Algorithms — Lion](https://arxiv.org/abs/2302.06675)
- [TinyStories Research Paper](https://arxiv.org/abs/2305.07759)
- [TinyStories Dataset](https://huggingface.co/datasets/roneneldan/TinyStories)
- [NumPy Documentation](https://numpy.org/doc/)

---

## 📜 License

TinyGen is released under the [MIT License](license).

You are free to:

- Use the software.
- Modify the source code.
- Distribute modified versions.
- Create your own projects.
- Use the software commercially.

The original copyright and permission notice must be preserved in accordance with the MIT License.

Third-party libraries and training datasets remain subject to their respective licenses.

---

## 👨‍💻 About the Project

TinyGen was created by [antoni-maker](https://github.com/antoni-maker) as a personal experiment in artificial intelligence, transformer architecture, and mobile computing.

What started as a challenge to build a small language model eventually became an exploration of how much of the AI training process could be implemented and executed directly on a phone.

The versions published in this repository represent earlier stages of TinyGen's development. More advanced private experimental versions are not included in this release.

I'm sharing this project because I believe people should be able to explore, understand, and experiment with artificial intelligence even if they don't have access to expensive computing hardware.

If you can make TinyGen faster, smaller, smarter, or train something significantly larger on an iPhone, I would love to see it.

That's the whole point of making it public.

---

⭐ **If you find TinyGen interesting, consider starring the repository.**

🍴 **Fork it. Experiment with it. See how far you can push it.**