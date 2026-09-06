//! Progress reporting for long-running operations (corpus loading, training).
//!
//! The library never prints. Pass a [`Reporter`] — a closure works — to receive
//! [`Event`]s, or [`Silent`] to ignore them. The CLI turns these into progress
//! bars.

/// The two SuperBPE training stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Stage 1: merges within whitespace-delimited words.
    Subword,
    /// Stage 2: merges across whitespace, forming multi-word tokens.
    Superword,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Stage::Subword => "stage 1 (subwords)",
            Stage::Superword => "stage 2 (superwords)",
        }
    }
}

/// Something that happened during loading or training.
#[derive(Debug, Clone)]
pub enum Event {
    /// A free-form informational line (configuration summary, warnings).
    Info(String),
    /// Corpus loading progress (cumulative bytes read, documents extracted).
    CorpusProgress { bytes: u64, docs: usize },
    /// Corpus loading finished.
    CorpusLoaded { bytes: u64, docs: usize, secs: f64 },
    /// The pre-tokenize-and-count pass for a stage started.
    CountStart(Stage),
    /// The count pass finished with `unique` distinct words/chunks.
    CountDone { stage: Stage, unique: usize, secs: f64 },
    /// The merge loop for a stage started; it will learn up to `total` merges.
    MergesStart { stage: Stage, total: usize },
    /// One more merge learned (`done` of `total`). Fired once per merge, so
    /// keep handlers cheap.
    MergeProgress { stage: Stage, done: usize, total: usize },
    /// The merge loop finished.
    MergesDone { stage: Stage, learned: usize, setup_secs: f64, loop_secs: f64 },
}

/// Receives [`Event`]s. Any `FnMut(Event)` closure is a `Reporter`.
pub trait Reporter {
    fn report(&mut self, event: Event);
}

impl<F: FnMut(Event)> Reporter for F {
    fn report(&mut self, event: Event) {
        self(event)
    }
}

/// A reporter that drops every event.
#[derive(Debug, Default, Clone, Copy)]
pub struct Silent;

impl Reporter for Silent {
    fn report(&mut self, _event: Event) {}
}
