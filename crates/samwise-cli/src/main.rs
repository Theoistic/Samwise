//! `samwise` — the SuperBPE tokenizer command line.

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use samwise::{
    bytelevel, corpus, ChatMessage, EncodeOptions, Event, ExtendConfig, LoadOptions, Model, Preset, Reporter,
    Sampling, SpecialHandling, Tokenizer, TrainSpec,
};

#[derive(Parser)]
#[command(
    name = "samwise",
    version,
    about = "SuperBPE tokenizer: train, encode, decode, inspect, analyze, evaluate, export",
    long_about = "Samwise trains byte-level BPE vocabularies in two stages: ordinary subword merges, \
then merges that cross word boundaries, so frequent phrases become single tokens. \
Models are stored as compact .samwise files and can be exported to Hugging Face tokenizer.json."
)]
struct Cli {
    /// Number of worker threads (default: all cores).
    #[arg(long, global = true, value_name = "N")]
    threads: Option<usize>,
    /// Suppress progress output on stderr.
    #[arg(short, long, global = true)]
    quiet: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Cmd {
    /// Train a SuperBPE tokenizer from JSONL / text files (flags and/or a YAML config).
    Train(TrainArgs),
    /// Add tokens learned from a new corpus to an existing tokenizer (existing ids stay put).
    Extend(ExtendArgs),
    /// Drop tokens never used on a corpus and renumber (train big, ship small).
    Prune(PruneArgs),
    /// Analyze a corpus: domain shifts, duplicates, rare-word load — and how to sample it.
    Analyze(AnalyzeArgs),
    /// Encode text to token ids.
    Encode(EncodeArgs),
    /// Decode token ids to text.
    Decode(DecodeArgs),
    /// Render the embedded chat template for a conversation (optionally encode it).
    Chat(ChatArgs),
    /// Show what is inside a .samwise file.
    Info(InfoArgs),
    /// Measure compression (bytes per token) on a corpus.
    Eval(EvalArgs),
    /// Export to Hugging Face tokenizer.json + tokenizer_config.json.
    Export(ExportArgs),
}

/// Corpus sampling flags shared by `train`, `eval` and `analyze`.
#[derive(Args, Clone)]
struct CorpusArgs {
    /// Corpus file(s): JSONL ({"text": ...}, ShareGPT `conversations`, OpenAI
    /// `messages`) or plain text, one document per line.
    #[arg(short, long, num_args = 1.., value_name = "FILE")]
    corpus: Vec<PathBuf>,
    /// JSON field holding the text of plain records [default: text].
    #[arg(long)]
    field: Option<String>,
    /// Byte budget in MB; 0 = the whole corpus [default: 0].
    #[arg(long, value_name = "MB")]
    max_bytes_mb: Option<u64>,
    /// How the budget is filled: head (first N MB), uniform (every document
    /// equally likely, wherever it sits), coverage (uniform + the documents
    /// richest in rare words) [default: uniform].
    #[arg(long, value_enum)]
    sample: Option<SampleArg>,
    /// Seed for sampling decisions [default: 42].
    #[arg(long)]
    seed: Option<u64>,
    /// coverage only: share of the budget reserved for rare-word documents [default: 0.3].
    #[arg(long, value_name = "0..1")]
    rare_fraction: Option<f64>,
    /// Drop exact-duplicate documents.
    #[arg(long)]
    dedup: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum SampleArg {
    Head,
    Uniform,
    Coverage,
}

impl From<SampleArg> for Sampling {
    fn from(s: SampleArg) -> Self {
        match s {
            SampleArg::Head => Sampling::Head,
            SampleArg::Uniform => Sampling::Uniform,
            SampleArg::Coverage => Sampling::Coverage,
        }
    }
}

impl CorpusArgs {
    fn load_options(&self) -> LoadOptions {
        let mut o = LoadOptions::default();
        if let Some(f) = &self.field {
            o.field = f.clone();
        }
        o.max_bytes = self.max_bytes_mb.unwrap_or(0).saturating_mul(1_000_000);
        if let Some(s) = self.sample {
            o.sampling = s.into();
        }
        if let Some(s) = self.seed {
            o.seed = s;
        }
        if let Some(r) = self.rare_fraction {
            o.rare_fraction = r;
        }
        o.dedup = self.dedup;
        o
    }
}

#[derive(Args)]
struct TrainArgs {
    /// YAML or JSON config file (see configs/train.example.yaml). Flags given
    /// on the command line override values from the file.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    #[command(flatten)]
    corpus: CorpusArgs,
    /// Output .samwise path.
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Also export Hugging Face files (tokenizer.json + tokenizer_config.json)
    /// into this directory — the format transformers / PyTorch pipelines load.
    #[arg(long, value_name = "DIR")]
    hf: Option<PathBuf>,
    /// Final vocabulary size, special tokens included [default: 32768].
    #[arg(short, long)]
    vocab: Option<usize>,
    /// Where superword (stage 2) merges begin: a fraction of the BPE vocab
    /// (<=1) or an absolute token count (>1). 1.0 means plain BPE [default: 0.8].
    #[arg(short, long)]
    transition: Option<f64>,
    /// Stop merging once no pair occurs at least this often [default: 2].
    #[arg(long)]
    min_frequency: Option<u64>,
    /// Never form a token longer than this many bytes; 0 = unlimited [default: 128].
    #[arg(long)]
    max_token_length: Option<usize>,
    /// Stage 2 (superwords) learns from at most this many MB of the sampled corpus;
    /// 0 = all of it [default: 0]. The superword merge loop is serial and scales with
    /// the number of unique multi-word chunks, so a few GB is plenty.
    #[arg(long, value_name = "MB")]
    superword_bytes_mb: Option<u64>,
    /// Never form a token spanning more than this many words; 0 = unlimited [default: 3].
    #[arg(long)]
    max_superword_words: Option<usize>,
    /// Special tokens, in id order (repeatable). Replaces the defaults
    /// <|UNK|> <|PAD|> <|BOS|> <|EOS|>.
    #[arg(long = "special", value_name = "TOKEN")]
    specials: Vec<String>,
    /// Load special tokens from a file: one per line, or a Hugging Face
    /// tokenizer_config.json (its added_tokens_decoder, in id order).
    #[arg(long, value_name = "FILE", conflicts_with = "specials")]
    specials_file: Option<PathBuf>,
    /// Which special plays the BOS role ("none" to leave unset) [default: <|BOS|> if present].
    #[arg(long)]
    bos: Option<String>,
    /// Which special plays the EOS role ("none" to leave unset) [default: <|EOS|> if present].
    #[arg(long)]
    eos: Option<String>,
    /// Which special plays the PAD role ("none" to leave unset) [default: <|PAD|> if present].
    #[arg(long)]
    pad: Option<String>,
    /// Which special plays the UNK role ("none" to leave unset) [default: <|UNK|> if present].
    #[arg(long)]
    unk: Option<String>,
    /// Round the final vocabulary up to a multiple of N (extra slots become
    /// <|RESERVED_n|> specials). GPU-friendly values: 64, 128, 256 [default: 1].
    #[arg(long, value_name = "N")]
    pad_to_multiple_of: Option<usize>,
    /// Jinja chat template file to embed (exported to tokenizer_config.json).
    #[arg(long, value_name = "FILE")]
    chat_template: Option<PathBuf>,
    /// Pre-tokenizer preset: default (GPT-4o-style split, digits in groups of
    /// 3), cl100k (GPT-4-style contractions), single-digit (one digit per token).
    #[arg(long, value_name = "PRESET")]
    pretok: Option<Preset>,
    /// Override the stage-1 (subword) pre-tokenizer regex.
    #[arg(long, value_name = "REGEX")]
    subword_regex: Option<String>,
    /// Override the stage-2 (superword) pre-tokenizer regex (stored in the model).
    #[arg(long, value_name = "REGEX")]
    superword_regex: Option<String>,
}

impl TrainArgs {
    /// The flags as a spec layer (only explicitly given flags are set).
    fn spec(&self) -> TrainSpec {
        TrainSpec {
            corpus: self.corpus.corpus.clone(),
            out: self.out.clone(),
            hf: self.hf.clone(),
            field: self.corpus.field.clone(),
            max_bytes_mb: self.corpus.max_bytes_mb,
            sample: self.corpus.sample.map(Into::into),
            seed: self.corpus.seed,
            rare_fraction: self.corpus.rare_fraction,
            dedup: self.corpus.dedup.then_some(true),
            vocab_size: self.vocab,
            transition: self.transition,
            min_frequency: self.min_frequency,
            max_token_length: self.max_token_length,
            max_superword_words: self.max_superword_words,
            pad_to_multiple_of: self.pad_to_multiple_of,
            superword_bytes_mb: self.superword_bytes_mb,
            special_tokens: (!self.specials.is_empty()).then(|| self.specials.clone()),
            specials_file: self.specials_file.clone(),
            bos: self.bos.clone(),
            eos: self.eos.clone(),
            pad: self.pad.clone(),
            unk: self.unk.clone(),
            chat_template: None,
            chat_template_file: self.chat_template.clone(),
            pretok: self.pretok,
            subword_regex: self.subword_regex.clone(),
            superword_regex: self.superword_regex.clone(),
            threads: None,
        }
    }
}

#[derive(Args)]
struct ExtendArgs {
    /// The tokenizer to extend.
    #[arg(short, long, value_name = "FILE")]
    base: PathBuf,
    #[command(flatten)]
    corpus: CorpusArgs,
    /// Output .samwise path.
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Also export Hugging Face files into this directory.
    #[arg(long, value_name = "DIR")]
    hf: Option<PathBuf>,
    /// Number of BPE tokens to add.
    #[arg(long, default_value_t = 4096)]
    add: usize,
    /// Share of the added tokens learned as subwords before superwords begin
    /// (<=1 fraction, >1 absolute, 1.0 = subwords only).
    #[arg(short, long, default_value_t = 0.8)]
    transition: f64,
    #[arg(long, default_value_t = 2)]
    min_frequency: u64,
    #[arg(long, default_value_t = 128)]
    max_token_length: usize,
    #[arg(long, default_value_t = 3)]
    max_superword_words: usize,
}

#[derive(Args)]
struct PruneArgs {
    /// The tokenizer to prune.
    #[arg(short, long, value_name = "FILE")]
    tokenizer: PathBuf,
    #[command(flatten)]
    corpus: CorpusArgs,
    /// Output .samwise path.
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Also export Hugging Face files into this directory.
    #[arg(long, value_name = "DIR")]
    hf: Option<PathBuf>,
    /// Drop BPE tokens emitted fewer than this many times on the corpus.
    #[arg(long, default_value_t = 1)]
    min_count: u64,
}

#[derive(Args)]
struct ChatArgs {
    /// The .samwise file (must carry a chat template unless --template is given).
    #[arg(short, long, value_name = "FILE")]
    tokenizer: PathBuf,
    /// JSON file: a list of {"role": ..., "content": ...} objects. Reads stdin when omitted.
    #[arg(short, long, value_name = "FILE")]
    messages: Option<PathBuf>,
    /// Use this Jinja template file instead of the embedded one.
    #[arg(long, value_name = "FILE")]
    template: Option<PathBuf>,
    /// Append the assistant-turn prefix (add_generation_prompt = true).
    #[arg(long)]
    generation_prompt: bool,
    /// Print token ids instead of the rendered text.
    #[arg(long)]
    ids: bool,
}

#[derive(Args)]
struct AnalyzeArgs {
    #[command(flatten)]
    corpus: CorpusArgs,
    /// Number of position slices to report [default: 10].
    #[arg(long, default_value_t = 10)]
    slices: usize,
    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct EncodeArgs {
    /// Tokenizer: a .samwise file, or a Hugging Face tokenizer.json.
    #[arg(short, long, value_name = "FILE")]
    tokenizer: PathBuf,
    /// Text to encode (joined by spaces). Reads stdin when omitted.
    text: Vec<String>,
    /// Read the text from a file instead.
    #[arg(short, long, value_name = "FILE", conflicts_with = "text")]
    file: Option<PathBuf>,
    /// Output format.
    #[arg(long, value_enum, default_value_t = EncodeFormat::Ids)]
    format: EncodeFormat,
    /// Literal special-token strings in the input: text (encode as bytes),
    /// match (emit their ids), or error (refuse the input). .samwise only.
    #[arg(long, value_enum, default_value_t = SpecialsArg::Text)]
    specials: SpecialsArg,
    /// Special token to recognise even in text/error mode (repeatable).
    #[arg(long = "allow-special", value_name = "TOKEN")]
    allow_specials: Vec<String>,
    /// Prepend the BOS id.
    #[arg(long)]
    add_bos: bool,
    /// Append the EOS id.
    #[arg(long)]
    add_eos: bool,
    /// BPE-dropout probability (0, 1]: skip each merge with this probability
    /// for a random alternative segmentation.
    #[arg(long, value_name = "P")]
    dropout: Option<f32>,
}

#[derive(Clone, Copy, ValueEnum)]
enum EncodeFormat {
    /// Space-separated ids on one line.
    Ids,
    /// One token per line: id, byte span, token text.
    Tokens,
    /// A JSON object with "ids", "offsets" and "tokens" arrays.
    Json,
}

#[derive(Clone, Copy, ValueEnum)]
enum SpecialsArg {
    Text,
    Match,
    Error,
}

impl EncodeArgs {
    fn options(&self) -> EncodeOptions {
        EncodeOptions {
            specials: match self.specials {
                SpecialsArg::Text => SpecialHandling::Text,
                SpecialsArg::Match => SpecialHandling::Match,
                SpecialsArg::Error => SpecialHandling::Error,
            },
            allowed_specials: self.allow_specials.clone(),
            add_bos: self.add_bos,
            add_eos: self.add_eos,
            dropout: self.dropout,
        }
    }
}

#[derive(Args)]
struct DecodeArgs {
    /// Tokenizer: a .samwise file, or a Hugging Face tokenizer.json.
    #[arg(short, long, value_name = "FILE")]
    tokenizer: PathBuf,
    /// Token ids (space- or comma-separated). Reads stdin when omitted.
    ids: Vec<String>,
    /// Drop special tokens from the output.
    #[arg(long)]
    skip_special: bool,
}

#[derive(Args)]
struct InfoArgs {
    /// The .samwise file.
    tokenizer: PathBuf,
    /// List every special token with its id.
    #[arg(long)]
    specials: bool,
    /// Print this many sample superword tokens (longest first).
    #[arg(long, default_value_t = 20, value_name = "N")]
    superwords: usize,
    /// Print the embedded chat template.
    #[arg(long)]
    chat_template: bool,
    /// Print the model summary as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct EvalArgs {
    /// Tokenizer: a .samwise file, or a Hugging Face tokenizer.json.
    #[arg(short, long, value_name = "FILE")]
    tokenizer: PathBuf,
    #[command(flatten)]
    corpus: CorpusArgs,
    /// Print the results as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct ExportArgs {
    /// The .samwise file.
    #[arg(short, long, value_name = "FILE")]
    tokenizer: PathBuf,
    /// Output directory (tokenizer.json + tokenizer_config.json are written here).
    #[arg(short, long, value_name = "DIR")]
    out: PathBuf,
    /// Compact JSON instead of pretty-printed.
    #[arg(long)]
    compact: bool,
}

fn main() {
    let cli = Cli::parse();
    // --quiet silences everything. Otherwise: bars on a terminal (or when SAMWISE_PROGRESS is set), plain
    // timestamped lines when stderr is redirected to a file - a log must show the phases and merge counts.
    let quiet = cli.quiet;
    PLAIN_PROGRESS.store(
        !std::io::stderr().is_terminal() && std::env::var_os("SAMWISE_PROGRESS").is_none(),
        std::sync::atomic::Ordering::Relaxed,
    );
    let r = match cli.cmd {
        Cmd::Train(a) => cmd_train(a, cli.threads, quiet),
        Cmd::Extend(a) => set_threads(cli.threads).and_then(|_| cmd_extend(a, quiet)),
        Cmd::Prune(a) => set_threads(cli.threads).and_then(|_| cmd_prune(a, quiet)),
        Cmd::Analyze(a) => set_threads(cli.threads).and_then(|_| cmd_analyze(a, quiet)),
        Cmd::Encode(a) => set_threads(cli.threads).and_then(|_| cmd_encode(a)),
        Cmd::Decode(a) => set_threads(cli.threads).and_then(|_| cmd_decode(a)),
        Cmd::Chat(a) => cmd_chat(a),
        Cmd::Info(a) => cmd_info(a),
        Cmd::Eval(a) => set_threads(cli.threads).and_then(|_| cmd_eval(a, quiet)),
        Cmd::Export(a) => cmd_export(a),
    };
    if let Err(e) = r {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn set_threads(n: Option<usize>) -> Result<()> {
    if let Some(n) = n {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(1))
            .build_global()
            .context("configuring threads")?;
    }
    Ok(())
}

// ── progress ──────────────────────────────────────────────────────────────────

/// Set at startup: stderr is not a terminal, so emit plain lines instead of bars.
static PLAIN_PROGRESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn plain() -> bool {
    PLAIN_PROGRESS.load(std::sync::atomic::Ordering::Relaxed)
}

fn stamp() -> String {
    let secs =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (h, m, s) = ((secs / 3600) % 24, (secs / 60) % 60, secs % 60);
    format!("{h:02}:{m:02}:{s:02}Z")
}

/// Turns library events into stderr progress bars (terminal) or plain log lines (redirected stderr).
struct Progress {
    quiet: bool,
    bar: Option<ProgressBar>,
    /// Plain mode: when the current merge loop started and when we last printed a count.
    loop_start: Option<Instant>,
    last_report: Option<Instant>,
}

impl Progress {
    fn new(quiet: bool) -> Self {
        Self { quiet, bar: None, loop_start: None, last_report: None }
    }
    fn spinner(&mut self, msg: String) {
        self.finish();
        if self.quiet {
            return;
        }
        if plain() {
            if !msg.is_empty() {
                eprintln!("[{}] {msg}", stamp());
            }
            return;
        }
        let pb = ProgressBar::new_spinner();
        pb.set_style(ProgressStyle::with_template("  {spinner} {msg}").unwrap());
        pb.enable_steady_tick(std::time::Duration::from_millis(120));
        pb.set_message(msg);
        self.bar = Some(pb);
    }
    fn finish(&mut self) {
        if let Some(pb) = self.bar.take() {
            pb.finish_and_clear();
        }
    }
    fn line(&self, s: String) {
        if !self.quiet {
            if plain() {
                eprintln!("[{}] {s}", stamp());
            } else {
                eprintln!("  {s}");
            }
        }
    }
}

impl Reporter for Progress {
    fn report(&mut self, ev: Event) {
        match ev {
            Event::Info(s) => {
                self.finish();
                self.line(s);
            }
            Event::CorpusProgress { bytes, docs } => {
                if plain() {
                    // one line per ~2 GB read, so a multi-hour load shows it is moving
                    let due = self.last_report.is_none_or(|t| t.elapsed().as_secs() >= 60);
                    if due && !self.quiet {
                        self.last_report = Some(Instant::now());
                        eprintln!("[{}] reading corpus: {} MB, {docs} docs", stamp(), bytes / 1_000_000);
                    }
                    return;
                }
                if self.bar.is_none() {
                    self.spinner(String::new());
                }
                if let Some(pb) = &self.bar {
                    pb.set_message(format!("reading corpus: {} MB, {docs} docs", bytes / 1_000_000));
                }
            }
            Event::CorpusLoaded { bytes, docs, secs } => {
                self.finish();
                self.line(format!("read {docs} docs ({} MB) in {secs:.1}s", bytes / 1_000_000));
            }
            Event::CountStart(stage) => self.spinner(format!("{}: counting", stage.label())),
            Event::CountDone { stage, unique, secs } => {
                self.finish();
                self.line(format!("{}: {unique} unique pieces in {secs:.1}s", stage.label()));
            }
            Event::MergesStart { stage, total } => {
                self.finish();
                if self.quiet {
                    return;
                }
                if plain() {
                    self.loop_start = Some(Instant::now());
                    self.last_report = Some(Instant::now());
                    eprintln!("[{}] {}: learning {total} merges", stamp(), stage.label());
                    return;
                }
                let pb = ProgressBar::new(total as u64);
                pb.set_style(
                    ProgressStyle::with_template("  {msg} [{bar:40}] {pos}/{len} merges ({elapsed})")
                        .unwrap()
                        .progress_chars("=> "),
                );
                pb.set_message(stage.label());
                self.bar = Some(pb);
            }
            Event::MergeProgress { stage, done, total } => {
                if plain() {
                    // a line every 30 s (or at the end): merges done, rate, ETA
                    let due = self.last_report.is_none_or(|t| t.elapsed().as_secs() >= 30) || done == total;
                    if due && !self.quiet {
                        self.last_report = Some(Instant::now());
                        let secs = self.loop_start.map_or(0.0, |t| t.elapsed().as_secs_f64());
                        let rate = if secs > 0.0 { done as f64 / secs } else { 0.0 };
                        let eta =
                            if rate > 0.0 { (total.saturating_sub(done)) as f64 / rate } else { f64::NAN };
                        eprintln!(
                            "[{}] {}: {done}/{total} merges, {rate:.1}/s, {secs:.0}s elapsed, ~{:.0}s left",
                            stamp(),
                            stage.label(),
                            eta
                        );
                    }
                    return;
                }
                if let Some(pb) = &self.bar {
                    pb.set_position(done as u64);
                }
            }
            Event::MergesDone { stage, learned, setup_secs, loop_secs } => {
                self.finish();
                self.line(format!(
                    "{}: {learned} merges learned (setup {setup_secs:.1}s, loop {loop_secs:.1}s)",
                    stage.label()
                ));
            }
        }
    }
}

// ── commands ──────────────────────────────────────────────────────────────────

fn load_spec_file(path: &Path) -> Result<TrainSpec> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading config {}", path.display()))?;
    let is_json = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json {
        Ok(TrainSpec::from_json_str(&text)?)
    } else {
        serde_yaml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
    }
}

fn cmd_train(a: TrainArgs, threads: Option<usize>, quiet: bool) -> Result<()> {
    let t0 = Instant::now();
    // Config file first (its paths relative to the file), CLI flags on top
    // (their paths relative to the working directory).
    let resolved = match &a.config {
        Some(cfg_path) => {
            let base = cfg_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
            let file = load_spec_file(cfg_path)?;
            let join = |p: &PathBuf| if p.is_absolute() { p.clone() } else { base.join(p) };
            let absolute = TrainSpec {
                corpus: file.corpus.iter().map(join).collect(),
                out: file.out.as_ref().map(join),
                hf: file.hf.as_ref().map(join),
                specials_file: file.specials_file.as_ref().map(join),
                chat_template_file: file.chat_template_file.as_ref().map(join),
                ..file
            };
            absolute.overlay(a.spec()).resolve(Path::new("."))?
        }
        None => a.spec().resolve(Path::new("."))?,
    };
    if resolved.out.is_none() && resolved.hf.is_none() {
        bail!("nothing to write: give --out <file.samwise> and/or --hf <dir>");
    }
    for p in &resolved.corpus {
        if !p.exists() {
            bail!("corpus file not found: {}", p.display());
        }
    }
    set_threads(threads.or(resolved.threads))?;

    let mut progress = Progress::new(quiet);
    let texts = corpus::load_with(&resolved.corpus, &resolved.load, &mut progress)?;
    let model = samwise::train(&resolved.config, texts, &mut progress)?;
    progress.finish();

    write_outputs(&model, resolved.out.as_deref(), resolved.hf.as_deref())?;

    let tok = Tokenizer::from_model(model)?;
    let m = tok.model();
    println!("trained in {:.1}s", t0.elapsed().as_secs_f64());
    println!(
        "  vocab:      {} total = {} BPE + {} specials",
        m.vocab_size(),
        m.bpe_size(),
        m.special_tokens.len()
    );
    println!("  superwords: {}", m.superwords().count());
    print_named_specials(m);
    let sample = "The quick brown fox jumps over the lazy dog. SuperBPE merges across spaces.";
    let toks = tok.tokenize(sample)?;
    let ids: Vec<u32> = toks.iter().map(|t| t.id).collect();
    println!(
        "  self-test:  {} bytes -> {} tokens ({:.2} bytes/token), roundtrip {}",
        sample.len(),
        toks.len(),
        sample.len() as f64 / toks.len() as f64,
        if tok.decode(&ids, false)? == sample { "ok" } else { "FAILED" }
    );
    println!("    {}", toks.iter().map(|t| format!("{:?}", t.text)).collect::<Vec<_>>().join(" "));
    Ok(())
}

/// Write a model to `out` and/or export it to `hf`, printing what was written.
fn write_outputs(model: &Model, out: Option<&Path>, hf: Option<&Path>) -> Result<()> {
    if out.is_none() && hf.is_none() {
        bail!("nothing to write: give --out <file.samwise> and/or --hf <dir>");
    }
    if let Some(out) = out {
        if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        model.save(out)?;
        let size = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
        println!("wrote {} ({:.1} KB)", out.display(), size as f64 / 1024.0);
    }
    if let Some(dir) = hf {
        let [t, c] = model.export_hf(dir, true)?;
        println!("wrote {}", t.display());
        println!("wrote {}", c.display());
    }
    Ok(())
}

fn cmd_extend(a: ExtendArgs, quiet: bool) -> Result<()> {
    if a.corpus.corpus.is_empty() {
        bail!("give at least one corpus file with --corpus");
    }
    let t0 = Instant::now();
    let base = Model::load(&a.base)?;
    let cfg = ExtendConfig {
        add: a.add,
        transition: a.transition,
        min_frequency: a.min_frequency,
        max_token_length: a.max_token_length,
        max_superword_words: a.max_superword_words,
    };
    let mut progress = Progress::new(quiet);
    let texts = corpus::load_with(&a.corpus.corpus, &a.corpus.load_options(), &mut progress)?;
    let model = samwise::extend(&base, &cfg, texts, &mut progress)?;
    progress.finish();
    write_outputs(&model, a.out.as_deref(), a.hf.as_deref())?;
    println!("extended in {:.1}s", t0.elapsed().as_secs_f64());
    println!(
        "  vocab:      {} total = {} BPE (+{}) + {} specials",
        model.vocab_size(),
        model.bpe_size(),
        model.bpe_size() - base.bpe_size(),
        model.special_tokens.len()
    );
    println!(
        "  superwords: {} (+{})",
        model.superwords().count(),
        model.superwords().count() - base.superwords().count()
    );
    println!("  special ids moved up by {} — update model configs:", model.bpe_size() - base.bpe_size());
    print_named_specials(&model);
    let sample: Vec<String> =
        model.vocab[base.bpe_size()..].iter().take(12).map(|s| bytelevel::token_to_text(s)).collect();
    println!("  first new tokens: {}", sample.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>().join(" "));
    Ok(())
}

fn cmd_prune(a: PruneArgs, quiet: bool) -> Result<()> {
    if a.corpus.corpus.is_empty() {
        bail!("give at least one corpus file with --corpus");
    }
    let t0 = Instant::now();
    let tok = Tokenizer::load(&a.tokenizer)?;
    let mut progress = Progress::new(quiet);
    let texts = corpus::load_with(&a.corpus.corpus, &a.corpus.load_options(), &mut progress)?;
    progress.finish();
    let counts = texts
        .par_iter()
        .map(|t| {
            let mut c = vec![0u64; tok.vocab_size()];
            for id in tok.encode(t).unwrap_or_default() {
                c[id as usize] += 1;
            }
            c
        })
        .reduce(
            || vec![0u64; tok.vocab_size()],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    let (pruned, report) = tok.model().prune(|id| counts[id as usize] >= a.min_count)?;
    write_outputs(&pruned, a.out.as_deref(), a.hf.as_deref())?;
    println!("pruned in {:.1}s", t0.elapsed().as_secs_f64());
    println!(
        "  vocab:      {} -> {} ({} BPE tokens dropped, {} unused but kept as merge inputs)",
        tok.vocab_size(),
        pruned.vocab_size(),
        report.dropped,
        report.kept_as_dependency
    );
    println!("  ids changed — every consumer must switch to the new file; new special ids:");
    print_named_specials(&pruned);
    Ok(())
}

fn cmd_chat(a: ChatArgs) -> Result<()> {
    let tok = Tokenizer::load(&a.tokenizer)?;
    let raw = match &a.messages {
        Some(p) => std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?,
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s).context("reading stdin")?;
            s
        }
    };
    let messages: Vec<ChatMessage> =
        serde_json::from_str(&raw).context("messages must be a JSON list of {role, content}")?;
    let text = match &a.template {
        Some(p) => {
            let t = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
            samwise::render_chat_template(&t, &messages, a.generation_prompt, &tok.model().specials)?
        }
        None => tok.model().apply_chat_template(&messages, a.generation_prompt)?,
    };
    let mut out = std::io::stdout().lock();
    if a.ids {
        let ids = tok.encode_with(&text, &EncodeOptions::matching_specials())?.ids;
        let s: Vec<String> = ids.iter().map(u32::to_string).collect();
        writeln!(out, "{}", s.join(" "))?;
        eprintln!("{} bytes -> {} tokens", text.len(), ids.len());
    } else {
        out.write_all(text.as_bytes())?;
        writeln!(out)?;
    }
    Ok(())
}

fn print_named_specials(m: &Model) {
    for (role, name, id) in [
        ("bos", &m.specials.bos, m.bos_id()),
        ("eos", &m.specials.eos, m.eos_id()),
        ("pad", &m.specials.pad, m.pad_id()),
        ("unk", &m.specials.unk, m.unk_id()),
    ] {
        match (name, id) {
            (Some(n), Some(id)) => println!("  {role}_token_id = {id:<6} {n}"),
            _ => println!("  {role}_token_id = (unset)"),
        }
    }
}

fn cmd_analyze(a: AnalyzeArgs, quiet: bool) -> Result<()> {
    if a.corpus.corpus.is_empty() {
        bail!("give at least one corpus file with --corpus");
    }
    let field = a.corpus.field.clone().unwrap_or_else(|| "text".into());
    let mut progress = Progress::new(quiet);
    let r = samwise::analyze(&a.corpus.corpus, &field, a.slices, &mut progress)?;
    progress.finish();
    if a.json {
        println!("{}", serde_json::to_string_pretty(&r)?);
        return Ok(());
    }
    let pct = |x: f64| format!("{:.1}%", x * 100.0);
    println!(
        "corpus: {} docs, {} MB read, {} MB of text, {:.0} bytes/doc, analyzed in {:.1}s",
        r.docs,
        r.bytes / 1_000_000,
        r.text_bytes / 1_000_000,
        r.avg_doc_bytes,
        r.seconds
    );
    println!(
        "  words:      {} distinct, {} hapax ({} occur in a single document)",
        r.unique_words,
        r.hapax_words,
        pct(r.hapax_share)
    );
    println!("  duplicates: {} exact-duplicate docs ({})", r.duplicate_docs, pct(r.duplicate_share));
    println!(
        "  chars:      letters {}  digits {}  space {}  punct {}  non-ascii {}",
        pct(r.chars.letters),
        pct(r.chars.digits),
        pct(r.chars.whitespace),
        pct(r.chars.punctuation),
        pct(r.chars.non_ascii)
    );
    if r.files.len() > 1 {
        println!("  files:");
        for f in &r.files {
            println!("    {:>9} docs {:>8} MB  {}", f.docs, f.bytes / 1_000_000, f.path);
        }
    }
    println!(
        "\n  by position (novelty = share of a slice's words unseen earlier; words/KB = distinct words per KB):"
    );
    println!("    slice      docs      MB  bytes/doc  novelty  words/KB  digits  non-ascii  dupes");
    let n = r.slices.len().max(1);
    for s in &r.slices {
        println!(
            "    {:>3}-{:<3}% {:>8} {:>7} {:>9.0}  {:>7} {:>9.0} {:>7} {:>10} {:>6}",
            s.index * 100 / n,
            (s.index + 1) * 100 / n,
            s.docs,
            s.bytes / 1_000_000,
            s.avg_doc_bytes,
            pct(s.novelty),
            s.words_per_kb,
            pct(s.chars.digits),
            pct(s.chars.non_ascii),
            s.duplicate_docs
        );
    }
    println!();
    if r.warnings.is_empty() {
        println!(
            "  no ordering, duplication or long-tail issues detected; any --sample mode should be fine."
        );
    } else {
        for w in &r.warnings {
            println!("  ! {w}");
        }
    }
    Ok(())
}

/// Ids plus the byte span each one covers.
type IdsAndOffsets = (Vec<u32>, Vec<(usize, usize)>);

/// Either a native Samwise tokenizer or a raw Hugging Face `tokenizer.json`.
#[allow(clippy::large_enum_variant)]
enum AnyTokenizer {
    Samwise(Tokenizer),
    Hf(tokenizers::Tokenizer),
}

impl AnyTokenizer {
    fn open(path: &Path) -> Result<Self> {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
            let t = tokenizers::Tokenizer::from_file(path)
                .map_err(|e| anyhow::anyhow!("loading {}: {e}", path.display()))?;
            Ok(AnyTokenizer::Hf(t))
        } else {
            Ok(AnyTokenizer::Samwise(Tokenizer::load(path)?))
        }
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(match self {
            AnyTokenizer::Samwise(t) => t.encode(text)?,
            AnyTokenizer::Hf(t) => {
                t.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec()
            }
        })
    }
    /// Encode with options; returns ids and byte offsets. HF pipelines only
    /// honour the default options (they always match specials).
    fn encode_with(&self, text: &str, opts: &EncodeOptions) -> Result<IdsAndOffsets> {
        match self {
            AnyTokenizer::Samwise(t) => {
                let e = t.encode_with(text, opts)?;
                Ok((e.ids, e.offsets))
            }
            AnyTokenizer::Hf(t) => {
                if opts.add_bos
                    || opts.add_eos
                    || opts.dropout.is_some()
                    || opts.specials != SpecialHandling::Text
                {
                    bail!("--specials/--add-bos/--add-eos/--dropout need a .samwise tokenizer");
                }
                let e = t.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok((e.get_ids().to_vec(), e.get_offsets().to_vec()))
            }
        }
    }
    fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        Ok(match self {
            AnyTokenizer::Samwise(t) => t.decode(ids, skip_special)?,
            AnyTokenizer::Hf(t) => t.decode(ids, skip_special).map_err(|e| anyhow::anyhow!("{e}"))?,
        })
    }
    fn token_text(&self, id: u32) -> String {
        match self {
            AnyTokenizer::Samwise(t) => t.token_text(id).unwrap_or_else(|_| format!("<id {id}>")),
            AnyTokenizer::Hf(t) => t
                .id_to_token(id)
                .map(|s| bytelevel::token_to_text(&s))
                .unwrap_or_else(|| format!("<id {id}>")),
        }
    }
    fn vocab_size(&self) -> usize {
        match self {
            AnyTokenizer::Samwise(t) => t.vocab_size(),
            AnyTokenizer::Hf(t) => t.get_vocab_size(true),
        }
    }
    fn is_superword(&self, id: u32) -> bool {
        match self {
            AnyTokenizer::Samwise(t) => t.model().id_to_token(id).is_some_and(bytelevel::is_superword),
            AnyTokenizer::Hf(t) => t.id_to_token(id).is_some_and(|s| bytelevel::is_superword(&s)),
        }
    }
}

fn read_input(text: Vec<String>, file: Option<PathBuf>) -> Result<String> {
    if let Some(p) = file {
        return std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()));
    }
    if !text.is_empty() {
        return Ok(text.join(" "));
    }
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).context("reading stdin")?;
    // A trailing newline from an interactive shell / echo is almost never
    // meant to be part of the text.
    if s.ends_with('\n') {
        s.pop();
        if s.ends_with('\r') {
            s.pop();
        }
    }
    Ok(s)
}

fn cmd_encode(a: EncodeArgs) -> Result<()> {
    let tok = AnyTokenizer::open(&a.tokenizer)?;
    let opts = a.options();
    let text = read_input(a.text, a.file)?;
    let (ids, offsets) = tok.encode_with(&text, &opts)?;
    let mut out = std::io::stdout().lock();
    match a.format {
        EncodeFormat::Ids => {
            let s: Vec<String> = ids.iter().map(u32::to_string).collect();
            writeln!(out, "{}", s.join(" "))?;
        }
        EncodeFormat::Tokens => {
            for (id, (s, e)) in ids.iter().zip(&offsets) {
                writeln!(out, "{id}\t{s}..{e}\t{:?}", tok.token_text(*id))?;
            }
        }
        EncodeFormat::Json => {
            let tokens: Vec<String> = ids.iter().map(|&id| tok.token_text(id)).collect();
            writeln!(out, "{}", serde_json::json!({ "ids": ids, "offsets": offsets, "tokens": tokens }))?;
        }
    }
    eprintln!(
        "{} bytes -> {} tokens ({:.2} bytes/token)",
        text.len(),
        ids.len(),
        text.len() as f64 / ids.len().max(1) as f64
    );
    Ok(())
}

fn cmd_decode(a: DecodeArgs) -> Result<()> {
    let tok = AnyTokenizer::open(&a.tokenizer)?;
    let raw = if a.ids.is_empty() {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).context("reading stdin")?;
        s
    } else {
        a.ids.join(" ")
    };
    let ids: Vec<u32> = raw
        .split(|c: char| c.is_whitespace() || c == ',' || c == '[' || c == ']')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().with_context(|| format!("not a token id: {s:?}")))
        .collect::<Result<_>>()?;
    let text = tok.decode(&ids, a.skip_special)?;
    let mut out = std::io::stdout().lock();
    out.write_all(text.as_bytes())?;
    writeln!(out)?;
    Ok(())
}

fn cmd_info(a: InfoArgs) -> Result<()> {
    let m = Model::load(&a.tokenizer)?;
    let size = std::fs::metadata(&a.tokenizer).map(|x| x.len()).unwrap_or(0);
    let supers: Vec<(u32, &str)> = m.superwords().collect();
    let longest = m.vocab.iter().map(|s| bytelevel::token_to_bytes(s).len()).max().unwrap_or(0);
    let max_words = m.vocab.iter().map(|s| bytelevel::word_count(s)).max().unwrap_or(0);

    if a.json {
        let specials: Vec<serde_json::Value> = m
            .special_tokens
            .iter()
            .enumerate()
            .map(|(i, s)| serde_json::json!({ "id": m.bpe_size() + i, "token": s }))
            .collect();
        let v = serde_json::json!({
            "file": a.tokenizer.display().to_string(),
            "bytes": size,
            "format_version": samwise::FORMAT_VERSION,
            "vocab_size": m.vocab_size(),
            "bpe_size": m.bpe_size(),
            "special_count": m.special_tokens.len(),
            "merges": m.merges.len(),
            "superwords": supers.len(),
            "longest_token_bytes": longest,
            "max_words_per_token": max_words,
            "bos": m.specials.bos, "bos_id": m.bos_id(),
            "eos": m.specials.eos, "eos_id": m.eos_id(),
            "pad": m.specials.pad, "pad_id": m.pad_id(),
            "unk": m.specials.unk, "unk_id": m.unk_id(),
            "pretok_regex": m.pretok_regex,
            "has_chat_template": m.chat_template.is_some(),
            "metadata": m.metadata,
            "special_tokens": specials,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }

    println!(
        "{} ({:.1} KB, format v{})",
        a.tokenizer.display(),
        size as f64 / 1024.0,
        samwise::FORMAT_VERSION
    );
    println!(
        "  vocab:      {} total = {} BPE + {} specials",
        m.vocab_size(),
        m.bpe_size(),
        m.special_tokens.len()
    );
    println!("  merges:     {}", m.merges.len());
    println!(
        "  superwords: {} ({:.1}% of BPE vocab), up to {max_words} words / {longest} bytes per token",
        supers.len(),
        100.0 * supers.len() as f64 / m.bpe_size().max(1) as f64
    );
    print_named_specials(&m);
    println!("  regex:      {}", m.pretok_regex);
    println!("  chat template: {}", if m.chat_template.is_some() { "embedded" } else { "none" });
    if !m.metadata.is_empty() {
        println!("  metadata:");
        for (k, v) in &m.metadata {
            if k == "subword_regex" {
                continue;
            }
            println!("    {k} = {v}");
        }
    }
    if a.specials {
        println!("  special tokens:");
        for (i, s) in m.special_tokens.iter().enumerate() {
            println!("    {:>6}  {s}", m.bpe_size() + i);
        }
    }
    if a.superwords > 0 && !supers.is_empty() {
        let mut sorted = supers.clone();
        sorted.sort_by_key(|(_, s)| std::cmp::Reverse(bytelevel::token_to_bytes(s).len()));
        println!("  sample superwords (longest first):");
        for (id, s) in sorted.iter().take(a.superwords) {
            println!("    {id:>6}  {:?}", bytelevel::token_to_text(s));
        }
    }
    if a.chat_template {
        match &m.chat_template {
            Some(t) => println!("\n{t}"),
            None => println!("  (no chat template)"),
        }
    }
    Ok(())
}

fn cmd_eval(a: EvalArgs, quiet: bool) -> Result<()> {
    if a.corpus.corpus.is_empty() {
        bail!("give at least one corpus file with --corpus");
    }
    let tok = AnyTokenizer::open(&a.tokenizer)?;
    let mut progress = Progress::new(quiet);
    let texts = corpus::load_with(&a.corpus.corpus, &a.corpus.load_options(), &mut progress)?;
    progress.finish();
    if texts.is_empty() {
        bail!("no usable text in the corpus");
    }
    let t0 = Instant::now();
    let vocab_size = tok.vocab_size();
    // Per-document: (bytes, chars, tokens, superword tokens, roundtrip failures, used-id bitmap).
    let (bytes, chars, tokens, supers, bad, used) = texts
        .par_iter()
        .map(|text| {
            let ids = tok.encode(text).unwrap_or_default();
            let mut used = vec![false; vocab_size];
            let mut sw = 0usize;
            for &id in &ids {
                if let Some(u) = used.get_mut(id as usize) {
                    *u = true;
                }
                if tok.is_superword(id) {
                    sw += 1;
                }
            }
            let ok = tok.decode(&ids, false).map(|d| d == *text).unwrap_or(false);
            (
                text.len() as u64,
                text.chars().count() as u64,
                ids.len() as u64,
                sw as u64,
                u64::from(!ok),
                used,
            )
        })
        .reduce(
            || (0, 0, 0, 0, 0, vec![false; vocab_size]),
            |mut a, b| {
                a.0 += b.0;
                a.1 += b.1;
                a.2 += b.2;
                a.3 += b.3;
                a.4 += b.4;
                for (x, y) in a.5.iter_mut().zip(b.5) {
                    *x |= y;
                }
                a
            },
        );
    let used_count = used.iter().filter(|&&u| u).count();
    let secs = t0.elapsed().as_secs_f64();
    let tokens_f = tokens.max(1) as f64;
    if a.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "tokenizer": a.tokenizer.display().to_string(),
                "docs": texts.len(),
                "bytes": bytes,
                "chars": chars,
                "tokens": tokens,
                "bytes_per_token": bytes as f64 / tokens_f,
                "chars_per_token": chars as f64 / tokens_f,
                "tokens_per_1k_bytes": 1000.0 * tokens as f64 / bytes.max(1) as f64,
                "superword_token_share": supers as f64 / tokens_f,
                "vocab_size": vocab_size,
                "vocab_used": used_count,
                "roundtrip_failures": bad,
                "encode_seconds": secs,
            }))?
        );
        return Ok(());
    }
    println!("{}", a.tokenizer.display());
    println!("  docs:            {}", texts.len());
    println!("  bytes:           {bytes}");
    println!("  tokens:          {tokens}");
    println!("  bytes/token:     {:.3}", bytes as f64 / tokens_f);
    println!("  chars/token:     {:.3}", chars as f64 / tokens_f);
    println!("  tokens/1k bytes: {:.1}", 1000.0 * tokens as f64 / bytes.max(1) as f64);
    println!("  superword share: {:.1}% of emitted tokens", 100.0 * supers as f64 / tokens_f);
    println!(
        "  vocab used:      {used_count} / {vocab_size} ({:.1}%)",
        100.0 * used_count as f64 / vocab_size.max(1) as f64
    );
    println!(
        "  roundtrip:       {}",
        if bad == 0 { "all docs ok".to_string() } else { format!("{bad} docs FAILED") }
    );
    println!("  throughput:      {:.1} MB/s", bytes as f64 / 1e6 / secs.max(1e-9));
    Ok(())
}

fn cmd_export(a: ExportArgs) -> Result<()> {
    let m = Model::load(&a.tokenizer)?;
    let [tok_path, cfg_path] = m.export_hf(&a.out, !a.compact)?;
    println!("wrote {}", tok_path.display());
    println!("wrote {}", cfg_path.display());
    Ok(())
}
