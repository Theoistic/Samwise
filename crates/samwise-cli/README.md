# samwise-cli

The **command-line tool** of [Samwise](https://github.com/Theoistic/Samwise), a
[SuperBPE](https://arxiv.org/abs/2503.13423) tokenizer trainer. Installing this
crate gives you the `samwise` binary. If you want to embed tokenization in your
own Rust program instead, depend on the [`samwise`](https://crates.io/crates/samwise)
library crate, which this tool is built on.

## Install

Prebuilt binaries, no Rust toolchain needed:

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/Theoistic/Samwise/main/install.sh | bash
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/Theoistic/Samwise/main/install.ps1 | iex
```

Or build from source:

```bash
cargo install samwise-cli
```

## What it does

Classic byte-level BPE never merges across whitespace, so `"by the way"` is
always at least three tokens. SuperBPE trains in two stages: ordinary subword
merges first, then merges that cross word boundaries, so frequent phrases become
single tokens and the same text needs fewer of them. Models are compact
`.samwise` files and export to Hugging Face `tokenizer.json`.

## Commands

```
samwise train     Train a SuperBPE tokenizer from JSONL / text files (flags and/or a YAML config)
samwise extend    Add tokens from a new corpus to an existing tokenizer; every existing id stays put
samwise prune     Drop tokens never used on a corpus and renumber; train big, ship small
samwise analyze   Analyze a corpus: domain shifts, duplicates, rare-word load — and how to sample it
samwise encode    Encode text to token ids (with offsets, BOS/EOS, BPE-dropout, special-token policy)
samwise decode    Decode token ids to text
samwise chat      Render the embedded chat template for a conversation (and optionally encode it)
samwise info      Show what is inside a .samwise file
samwise eval      Measure compression (bytes per token) on a corpus
samwise export    Export to Hugging Face tokenizer.json + tokenizer_config.json
```

## Quick start

```bash
# See whether the corpus is shuffled and how to sample it.
samwise analyze -c data/*.jsonl

# Train: final vocab 32768 incl. specials, sampled uniformly from 500 MB, plus HF export.
samwise train -c data/*.jsonl -o web-32k.samwise --hf web-32k-hf/ -v 32768 --max-bytes-mb 500 --dedup

# Or from a config file (see configs/train.example.yaml in the repo); flags override it.
samwise train --config train.yaml

# Use it.
echo "by the way, in the middle of the night" | samwise encode -t web-32k.samwise --format tokens
samwise decode -t web-32k.samwise 6021 11 7301 5980
samwise eval -t web-32k.samwise -c heldout.jsonl
samwise info web-32k.samwise --superwords 30

# Grow it for a new domain, or shrink it for shipping.
samwise extend --base web-32k.samwise -c medical.jsonl --add 4096 -o web-med.samwise
samwise prune -t web-med.samwise -c representative.jsonl -o shipped.samwise
```

`encode`, `decode` and `eval` also accept a Hugging Face `tokenizer.json`, so
you can compare against other vocabularies. Literal special tokens in input are
treated as text by default (`--specials match|error` to change that), which
closes the usual prompt-injection hole.

Every command has `--help`. The full guide, measurements, config reference and
file-format description are in the
[repository README](https://github.com/Theoistic/Samwise#readme).

## License

MIT.
