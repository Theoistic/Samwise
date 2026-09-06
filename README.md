# Samwise

A **SuperBPE** tokenizer trainer and runtime, in Rust. Train byte-level BPE
vocabularies whose tokens can span *several words*, so common phrases cost one
token instead of three, then use them from the command line, from your own Rust
code, or from Python via a standard Hugging Face `tokenizer.json` export.

```
$ samwise train -c fineweb.jsonl -o web-8k.samwise -v 8192 --max-bytes-mb 30
$ echo "By the way, in the middle of the night the United States of America is one of the largest countries." \
    | samwise encode -t web-8k.samwise --format tokens
3590    "By"
6611    " the way"
11      ","
6551    " in the"
3573    " mid"
5453    "dle"
6550    " of the"
8018    " night"
271     " the"
6610    " United States"
286     " of"
3554    " America"
351     " is"
6861    " one of the"
5378    " largest"
2561    " countries"
13      "."
```

## Why SuperBPE

Ordinary BPE pre-tokenizes on whitespace, so merges never cross a space: `"of the"`
is always at least two tokens, no matter how often it occurs. [SuperBPE](https://arxiv.org/abs/2503.13423)
trains in two stages over one id space:

1. **Subword stage** — standard byte-level BPE merges *within* words, up to a
   transition point (80% of the vocabulary by default).
2. **Superword stage** — the whitespace boundary is lifted and merging continues
   over chunks of stage-1 tokens, so frequent multi-word sequences
   (`" of the"`, `" as well as"`, `" in order to"`) become single tokens.

The paper reports roughly 27–33% fewer tokens for the same text at equal vocabulary
size (200k vocabularies trained on large corpora), with equal or better downstream
model quality. The gain scales with vocabulary size: a small 8k vocabulary trained
on 30 MB of web text with `samwise` encodes held-out text in about 5% fewer tokens
than the same trainer with superwords disabled, with 7% of emitted tokens being
multi-word. The output is still a plain byte-level BPE model: every byte sequence
round-trips exactly, and any `tokenizers`-compatible runtime can load the export.

Samwise's merge learner is a faithful port of the Hugging Face `tokenizers` BPE
trainer (same tie-breaking, so results are deterministic) generalised to
*continue* from an existing vocabulary, plus a superword length cap so templated
phrases and whole sentences do not collapse into single tokens.

## Install

**CLI** — one line, no Rust toolchain needed:

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/Theoistic/Samwise/main/install.sh | bash
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/Theoistic/Samwise/main/install.ps1 | iex
```

The scripts fetch the right binary from the
[latest release](https://github.com/Theoistic/Samwise/releases/latest) and put
`samwise` on your PATH (`~/.local/bin` or `/usr/local/bin`;
`%LOCALAPPDATA%\Programs\samwise` on Windows). Set `SAMWISE_VERSION` to pin a
version or `SAMWISE_INSTALL_DIR` to choose the directory. Prebuilt targets:
Linux x86-64 and arm64, macOS Apple Silicon and Intel, Windows x86-64.

Or build from source with Cargo:

```bash
cargo install samwise-cli
```

**Library** — add it to your project:

```bash
cargo add samwise
```

Pure Rust, no C toolchain needed (the `tokenizers` dependency is built with its
`fancy-regex` backend). Chat-template rendering is behind the default-on `chat`
feature; `default-features = false` drops the Jinja dependency.

## Command line

```
samwise train     Train a SuperBPE tokenizer from JSONL / text files (flags and/or a YAML config)
samwise extend    Add tokens from a new corpus to an existing tokenizer; every existing id stays put
samwise prune     Drop tokens never used on a corpus and renumber; train big, ship small
samwise analyze   Analyze a corpus: domain shifts, duplicates, rare-word load — and how to sample it
samwise encode    Encode text to token ids
samwise decode    Decode token ids to text
samwise chat      Render the embedded chat template for a conversation (and optionally encode it)
samwise info      Show what is inside a .samwise file
samwise eval      Measure compression (bytes per token) on a corpus
samwise export    Export to Hugging Face tokenizer.json + tokenizer_config.json
```

### Train

```bash
samwise train --corpus data/*.jsonl --out my-32k.samwise --hf my-32k-hf/ --vocab 32768
```

Input files are JSONL or plain text, one document per line. JSON records may be
`{"text": "..."}` (choose another key with `--field`), ShareGPT
`{"conversations": [...]}` or OpenAI `{"messages": [...]}`; conversation turns
are joined by newlines. Lines that are not JSON are used verbatim.

`--out` writes the compact `.samwise` file; `--hf DIR` writes the Hugging Face
`tokenizer.json` + `tokenizer_config.json` straight from training, which is
what `transformers`, PyTorch data pipelines, and Python `tokenizers` load.
Either or both may be given.

The most useful options:

| Option | Default | Meaning |
|---|---|---|
| `-v, --vocab` | 32768 | **Final** vocabulary size, special tokens included: exactly the number of embedding rows a model needs. |
| `-t, --transition` | 0.8 | Where stage 2 begins: a fraction of the BPE vocabulary (`<= 1`) or an absolute token count (`> 1`). `1.0` gives plain BPE. |
| `--max-superword-words` | 3 | Never form a token spanning more words than this (`0` = unlimited). |
| `--max-token-length` | 128 | Never form a token longer than this many bytes. |
| `--min-frequency` | 2 | Stop merging once no pair occurs this often. |
| `--max-bytes-mb` | 0 (all) | Byte budget: how much of the corpus to train on. A few hundred MB is plenty for a good vocabulary. |
| `--sample` | `uniform` | How the budget is filled: `head`, `uniform`, or `coverage` (see [Sampling](#sampling-large-corpora)). |
| `--dedup` | off | Drop exact-duplicate documents. |
| `--special TOKEN` | `<\|UNK\|>` `<\|PAD\|>` `<\|BOS\|>` `<\|EOS\|>` | Special tokens, in id order (repeatable). `--specials-file` reads them from a text file or a `tokenizer_config.json`. |
| `--bos/--eos/--pad/--unk` | the defaults | Which special plays each role (`none` to leave unset). |
| `--pad-to-multiple-of` | 1 | Round the vocabulary up to a multiple of N (GPU-friendly); extra slots become `<\|RESERVED_n\|>`. |
| `--chat-template FILE` | — | Embed a Jinja chat template (exported to `tokenizer_config.json`). |
| `--pretok` | `default` | Pre-tokenizer preset: `default` (GPT-4o-style, digits in groups of 3), `cl100k` (GPT-4-style contractions), `single-digit` (one digit per token, better for arithmetic). |
| `--config FILE` | — | Read all of the above from a YAML/JSON file; flags override it. |
| `--threads N` | all cores | Worker threads. |

Special tokens always occupy the *top* of the id range: BPE tokens are
`0..bpe_size`, then specials in the order given. `train` prints the resolved
`bos/eos/pad/unk` ids at the end so you can paste them into a model config.

Training is fast: an 8k vocabulary over 30 MB of web text takes about four
seconds on a laptop; 32k over 500 MB is a few minutes.

#### Config files

Everything `train` accepts can live in a YAML (or JSON) file — handy for
reproducible runs and for anything awkward on a command line, such as a special
token list or an inline chat template:

```yaml
# train.yaml
corpus: [data/math.jsonl, data/poetry.jsonl]
out: tokenizers/mixed-32k.samwise
hf: tokenizers/mixed-32k-hf
vocab_size: 32768
transition: 0.8
max_bytes_mb: 500
sample: coverage
dedup: true
special_tokens: ["<|unk|>", "<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
bos: "<|bos|>"
eos: "<|eos|>"
pad: "<|pad|>"
unk: "<|unk|>"
chat_template: |
  {{ bos_token }}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] | trim }}<|end|>{% endfor %}
  {%- if add_generation_prompt %}<|assistant|>{% endif %}
```

```bash
samwise train --config train.yaml                 # as written
samwise train --config train.yaml --vocab 65536   # flags win over the file
```

Relative paths in the file resolve from the file's directory. The full key list
with comments is in [configs/train.example.yaml](configs/train.example.yaml);
unknown keys are rejected so typos don't silently fall back to defaults.

### Sampling large corpora

A vocabulary does not need the whole corpus, but *which* part it sees matters.
If a 20 GB corpus is laid out as all the maths followed by all the poetry, the
first 500 MB contain no poetry at all and the tokenizer will never learn a
poetic word. `--max-bytes-mb` sets the budget and `--sample` decides how it is
filled:

| Mode | What it does | Cost |
|---|---|---|
| `head` | The first N MB. | Reads N MB. Only safe for pre-shuffled data. |
| `uniform` (default) | Every document is kept with the same probability, wherever it sits in the files. Deterministic per `--seed`. | One streaming pass over everything. |
| `coverage` | A uniform sample for most of the budget, plus the documents richest in *rare* words — ranked by mean inverse document frequency, the IDF half of TF-IDF — for the rest (`--rare-fraction`, default 0.3). Pulls in edge cases and long-tail vocabulary that a proportional sample under-represents. | Two streaming passes. |

`--dedup` drops exact-duplicate documents in any mode, so a repeated boilerplate
page cannot inflate the merge counts.

A concrete case: a 22 MB file made of web text followed by children's stories,
budget 6 MB, measured on held-out stories only:

| `--sample` | bytes per token on stories |
|---|---|
| `head` | 3.11 (never saw a story) |
| `uniform` | 4.79 |
| `coverage` | 4.51 |

Run `samwise analyze` first to see whether your data has this problem:

```bash
samwise analyze -c data/*.jsonl
```

It streams the corpus once and reports, per position slice, document length,
lexical density (distinct words per KB), **novelty** (the share of a slice's
words never seen earlier: it decays smoothly in shuffled data and spikes where
a new domain starts), the character-class mix, and duplicates. It ends with
plain-language warnings and the `--sample` / `--dedup` setting that addresses
each one, or says that nothing looks wrong. `--json` gives the raw report.

### Extend and prune

```bash
# Add 4096 tokens learned from a medical corpus to an existing tokenizer.
samwise extend --base web-32k.samwise -c medical.jsonl --add 4096 -o web-med-36k.samwise

# Drop every token that never appears when encoding a representative corpus.
samwise prune -t web-med-36k.samwise -c representative.jsonl --min-count 1 -o shipped.samwise
```

`extend` continues the merge learner from the trained vocabulary, so every
existing BPE id and merge is unchanged and the new tokens are appended with the
same subword-then-superword schedule. Special tokens always sit at the top of
the id range, so they move up by the number of tokens added; the command prints
the old and new ids. Neither tiktoken nor the Hugging Face trainer can grow a
vocabulary in place like this. As a data point, extending the 8k web tokenizer
above with 1,000 tokens from 3 MB of children's stories took 0.3 s and raised
bytes per token on held-out stories from 3.17 to 4.46, while every encoding of
web text stayed byte-for-byte identical.

`prune` removes BPE tokens you no longer want (by default, ones with zero uses
on the given corpus) and renumbers the rest densely. Byte tokens and specials
are always kept, and so is any token a surviving merge still needs, so the
token *strings* produced for any text are identical before and after; only the
ids change. Specials move down accordingly.

### Encode / decode

```bash
samwise encode -t my-32k.samwise "some text"          # ids on one line
samwise encode -t my-32k.samwise -f doc.txt --format tokens   # id, byte span, text per line
cat doc.txt | samwise encode -t my-32k.samwise --format json
samwise encode -t my-32k.samwise --add-bos --add-eos "wrapped"
samwise encode -t my-32k.samwise --specials match "<|BOS|>rendered by me<|EOS|>"
samwise encode -t my-32k.samwise --dropout 0.1 "a random alternative segmentation"
samwise decode -t my-32k.samwise 6021 11 7301 5980
samwise decode -t my-32k.samwise --skip-special < ids.txt
```

**Special tokens in input are text by default.** A literal `<|EOS|>` typed by a
user encodes as bytes, never as the EOS id — the same stance as tiktoken's
`disallowed_special` and SentencePiece's control symbols, and it closes the
prompt-injection hole where user text ends a turn. `--specials match`
recognises them all (for text you rendered yourself), `--specials error`
refuses input containing any, and `--allow-special TOKEN` whitelists specific
ones in either mode.

`--dropout p` enables BPE-dropout (SentencePiece-style subword regularisation
for BPE): each merge is skipped with probability `p`, giving a random but valid
alternative segmentation of the same bytes, which makes a model trained on it
more robust to tokenisation noise.

Both commands also accept a Hugging Face `tokenizer.json` as `--tokenizer`, so
you can compare against other vocabularies.

### Chat templates

```bash
samwise chat -t my-32k.samwise -m conversation.json                 # rendered prompt
samwise chat -t my-32k.samwise -m conversation.json --generation-prompt --ids
```

`conversation.json` is a list of `{"role": ..., "content": ...}` objects. The
embedded Jinja template is rendered in Rust with `transformers` conventions
(`messages`, `add_generation_prompt`, `bos_token`/`eos_token`,
`raise_exception`, Python string methods), so a Rust integration needs no
Python to build chat prompts. The same is available as
`Model::apply_chat_template` and `Tokenizer::encode_chat` in the library.

### Inspect and evaluate

```bash
samwise info my-32k.samwise --superwords 30 --specials
samwise eval -t my-32k.samwise -c heldout.jsonl --max-bytes-mb 50
```

`eval` reports bytes per token, tokens per 1k bytes, the share of emitted tokens
that are superwords, vocabulary coverage, and confirms every document round-trips.
Run it with a `tokenizer.json` from another tokenizer to compare like for like.

### Export to Hugging Face

```bash
samwise export -t my-32k.samwise -o hf-tokenizer/
```

Writes `tokenizer.json` (loadable by `tokenizers.Tokenizer.from_file`) and
`tokenizer_config.json` (special-token roles, added-tokens table, chat
template), so `transformers.AutoTokenizer.from_pretrained("hf-tokenizer/")`
works. The exported pipeline encodes identically to the native one.

## Library

```rust
use samwise::{corpus, train, Silent, Tokenizer, TrainConfig};

fn main() -> samwise::Result<()> {
    // Load a corpus (or build any Vec<String> yourself).
    let texts = corpus::load_file("corpus.jsonl", "text", 0, &mut Silent)?;

    let cfg = TrainConfig { vocab_size: 32_768, transition: 0.8, ..TrainConfig::default() };
    let model = train(&cfg, texts, &mut Silent)?;
    model.save("my-32k.samwise")?;

    // Runtime: encode / decode, thread-safe.
    let tok = Tokenizer::from_model(model)?;
    let ids = tok.encode("by the way, this is one token now")?;
    assert_eq!(tok.decode(&ids, false)?, "by the way, this is one token now");

    for t in tok.tokenize("in the middle of the night")? {
        println!("{:>6}  {:?}", t.id, t.text);
    }
    Ok(())
}
```

Key types:

- **`Model`** — the packed tokenizer: `vocab`, `merges` (id pairs),
  `special_tokens`, `pretok_regex`, named `specials`, optional `chat_template`,
  free-form `metadata`. `save` / `load` / `to_bytes` / `from_bytes`,
  `export_hf(dir)`, `superwords()`, `validate()`.
- **`Tokenizer`** — `encode`, `encode_with(&EncodeOptions)` (special-token
  handling, BOS/EOS, BPE-dropout; returns ids *and byte offsets*),
  `encode_batch` (parallel), `tokenize` (id, text, span per token), `decode`,
  `decode_bytes` (exact bytes, never lossy), `encode_chat`, `token_text`,
  `bos_id()`… Wraps a `tokenizers::Tokenizer`, reachable via `inner()` for
  anything not exposed.
- **`extend(&Model, &ExtendConfig, Vec<String>, ..)`** — grow a trained
  vocabulary in place; **`Model::prune(keep)`** — shrink it, with an id remap.
- **`Preset`** — named pre-tokenizer regex pairs (`TrainConfig::with_pretok`).
- **`StreamDecoder`** — incremental decoding for generation loops; never emits a
  half-finished UTF-8 sequence.
- **`train(&TrainConfig, Vec<String>, &mut dyn Reporter) -> Model`** — the
  trainer. Progress arrives as `Event`s; pass `Silent` or any closure.
- **`corpus`** — JSONL / text loading with the same rules as the CLI;
  `load_with(&paths, &LoadOptions, ..)` gives the `head` / `uniform` /
  `coverage` sampling and dedup.
- **`analyze(&paths, field, slices, ..) -> CorpusReport`** — the corpus
  analysis behind `samwise analyze`, as data.
- **`TrainSpec`** — the YAML/JSON config schema (serde); `overlay` merges two,
  `resolve` turns one into a `TrainConfig` + `LoadOptions`.

Run `cargo run -p samwise --example basic` for a self-contained demo.

## The `.samwise` file

A small, self-describing binary: an 8-byte magic (`SAMWISE\0`), a `u32` format
version, then a gzip-compressed bincode payload holding the dense vocabulary,
merges as `(u32, u32)` id pairs, special tokens, the pre-tokenizer regex, the
named specials, the optional chat template and metadata. A 32k vocabulary is
about 300 KB. The pipeline shape (byte-level BPE → regex split + ByteLevel →
ByteLevel decoder → added specials) is fixed, so a file is rebuilt into a
`tokenizers` pipeline deterministically at load and validated on the way in.

## Layout

```
crates/samwise       the library
crates/samwise-cli   the `samwise` binary
```

## License

MIT.
