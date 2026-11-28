//! Evaluation history tracking with optional SQLite index.
//!
//! This module provides:
//! - JSONL storage (primary, git-friendly, human-readable)
//! - Optional SQLite index for queries (time-series, comparisons, aggregations)
//!
//! # Design Philosophy
//!
//! - **JSONL is source of truth**: Always append to JSONL first
//! - **SQLite is queryable index**: Automatically maintained for fast queries
//! - **Both by default**: SQLite enabled with `eval` feature (no separate flag needed)
//!
//! # Usage
//!
//! ```rust,ignore
//! use anno_eval::eval::history::EvalHistory;
//!
//! let history = EvalHistory::new("reports/eval-results.jsonl")?;
//!
//! // Append result (writes to JSONL, optionally updates SQLite)
//! history.append_result(&result)?;
//!
//! // Query (uses SQLite if available, falls back to JSONL scan)
//! let recent = history.query_recent("gliner", 10)?;
//! let trends = history.query_trends("gliner", 30)?;
//! ```

use crate::eval::{history_clock, task_evaluator::TaskEvalResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

// Only four-digit local years are representable in an RFC 3339 timestamp.
fn rfc3339_day(unix_seconds: i64) -> String {
    match time::OffsetDateTime::from_unix_timestamp(unix_seconds) {
        Ok(date) if (0..=9999).contains(&date.year()) => date.date().to_string(),
        _ if unix_seconds < 0 => "0000-01-01".to_owned(),
        _ => "9999-12-31".to_owned(),
    }
}

/// Cached git commit hash (avoids spawning `git` on every SQLite insert).
fn cached_git_commit() -> Option<String> {
    static COMMIT: OnceLock<Option<String>> = OnceLock::new();
    COMMIT
        .get_or_init(|| {
            std::env::var("ANNO_GIT_COMMIT").ok().or_else(|| {
                std::process::Command::new("git")
                    .args(["rev-parse", "--short", "HEAD"])
                    .output()
                    .ok()
                    .and_then(|o| {
                        if o.status.success() {
                            String::from_utf8(o.stdout)
                                .ok()
                                .map(|s| s.trim().to_string())
                        } else {
                            None
                        }
                    })
            })
        })
        .clone()
}

/// Evaluation result entry for history tracking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalHistoryEntry {
    /// ISO 8601 timestamp
    pub timestamp: String,
    /// Backend name
    pub backend: String,
    /// Dataset identifier
    pub dataset: String,
    /// Task type (NER, Coref, etc.)
    pub task: String,
    /// Random seed used
    pub seed: u64,
    /// Finite primary F1 of a successful evaluation (0.0-1.0)
    pub f1: Option<f64>,
    /// Precision (0.0-1.0)
    pub precision: Option<f64>,
    /// Recall (0.0-1.0)
    pub recall: Option<f64>,
    /// Number of examples evaluated
    pub n: usize,
    /// Duration in milliseconds
    pub duration_ms: Option<f64>,
    /// Error message if failed
    pub error: Option<String>,
    /// Additional metadata (JSON string for flexibility)
    pub metadata: Option<String>,
    /// Opaque muxer/evaluation join key, when this observation came from a muxer run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_id: Option<String>,
    /// Enclosing muxer run ID, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muxer_run_id: Option<String>,
    /// Pre-selection muxer cohort; this is not an artifact-controlled quality comparison.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_cohort_key: Option<String>,
}

/// Recover language evidence recorded in a full run or its bounded checkpoint projection.
pub(crate) fn observed_language_in_metadata(metadata: &serde_json::Value) -> Option<&str> {
    if metadata
        .get("checkpoint_retry_version")
        .and_then(|v| v.as_u64())
        == Some(1)
    {
        metadata.get("checkpoint_observed_language")?.as_str()
    } else {
        metadata
            .pointer("/provenance/dataset/observed_language")?
            .as_str()
    }
}

impl EvalHistoryEntry {
    fn counts_toward_coverage(&self) -> bool {
        self.n > 0 && self.error.is_none()
    }
}

/// On-disk JSONL representation of an evaluation entry.
///
/// Git provenance belongs to the observation, rather than the SQLite index: the index can be
/// rebuilt at a later checkout, but that must not change which source revision produced a result.
/// `git_commit` is optional so JSONL files written before provenance was added remain readable.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredEvalHistoryEntry {
    #[serde(flatten)]
    entry: EvalHistoryEntry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    git_commit: Option<String>,
}

impl StoredEvalHistoryEntry {
    // Older history writers copied only the literal "f1" key, but retained
    // the evaluator result with the task-specific score in metadata.
    fn recover_primary_f1(mut self) -> Self {
        if self.entry.f1.is_none() && self.entry.error.is_none() {
            self.entry.f1 = self
                .entry
                .metadata
                .as_deref()
                .and_then(|raw| serde_json::from_str::<TaskEvalResult>(raw).ok())
                .and_then(|result| result.measured_primary_f1());
        }
        self
    }
}

impl From<&TaskEvalResult> for EvalHistoryEntry {
    fn from(result: &TaskEvalResult) -> Self {
        let f1 = result.measured_primary_f1();
        let precision = result.metrics.get("precision").copied();
        let recall = result.metrics.get("recall").copied();

        Self {
            timestamp: super::timestamp::now(),
            backend: result.backend.clone(),
            dataset: result.dataset.name().to_string(),
            task: format!("{:?}", result.task),
            seed: result.seed,
            f1,
            precision,
            recall,
            n: result.num_examples,
            duration_ms: result.duration_ms,
            error: result.error.clone(),
            metadata: serde_json::to_string(result).ok(),
            observation_id: result.provenance.observation_id.clone(),
            muxer_run_id: result.provenance.muxer_run_id.clone(),
            policy_cohort_key: result.provenance.policy_cohort_key.clone(),
        }
    }
}

/// Evaluation history manager.
///
/// Handles both JSONL storage (primary) and optional SQLite indexing.
pub struct EvalHistory {
    jsonl_path: PathBuf,
    sqlite_path: Option<PathBuf>,
}

// Old journals may lack a policy cohort. Keep their observations separate from versioned scorers.
type HistoryCohort = (String, String, Option<String>);

impl EvalHistory {
    /// Create a new evaluation history manager.
    ///
    /// # Arguments
    ///
    /// * `jsonl_path` - Path to JSONL file (source of truth)
    pub fn new(jsonl_path: impl AsRef<Path>) -> std::io::Result<Self> {
        let jsonl_path = jsonl_path.as_ref().to_path_buf();

        // Ensure parent directory exists
        if let Some(parent) = jsonl_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        // SQLite index in same directory as JSONL
        let sqlite_path = jsonl_path
            .parent()
            .map(|p| p.join("eval-history.db"))
            .or_else(|| Some(PathBuf::from("eval-history.db")));

        // Initialize SQLite schema under the database-owned lock. A corrupt index is tolerated
        // here so callers can construct history and invoke the explicit rebuild recovery.
        if let Some(ref db_path) = sqlite_path {
            let _lock = Self::lock_sqlite(db_path)?;
            // Do not let SQLite open a database while an external WAL or journal exists: opening
            // a corrupt database can clean up sidecars that this process does not own.
            Self::reject_sqlite_sidecars(db_path)?;
            match Self::init_sqlite(db_path) {
                Ok(()) => {}
                Err(error) if Self::is_corrupt_sqlite_error(&error) => {}
                Err(error) => return Err(std::io::Error::other(format!("SQLite error: {error}"))),
            }
        }

        Ok(Self {
            jsonl_path,
            sqlite_path,
        })
    }

    /// Append a result to history.
    ///
    /// Writes to JSONL (primary) and optionally updates SQLite index.
    pub fn append_result(&self, result: &TaskEvalResult) -> std::io::Result<()> {
        let entry = EvalHistoryEntry::from(result);
        self.append_entry(&entry)
    }

    /// Append an entry to history.
    ///
    /// Lower-level method that accepts a pre-constructed entry.
    /// Useful when you need to customize the entry (e.g., set seed from config).
    pub fn append_entry(&self, entry: &EvalHistoryEntry) -> std::io::Result<()> {
        let _lock = self.lock_history()?;
        let git_commit = cached_git_commit();

        // Always write to JSONL first (source of truth)
        self.append_jsonl(entry, git_commit.as_deref())?;

        // Update SQLite index for fast queries
        if let Some(ref db_path) = self.sqlite_path {
            if let Err(error) = self.insert_sqlite(entry, git_commit.as_deref(), db_path) {
                return Err(std::io::Error::new(
                    error.kind(),
                    format!(
                        "evaluation entry was persisted to JSONL, but the SQLite index update failed: {error}; \
                         run `anno history --history-file {} rebuild` to recover the index",
                        self.jsonl_path.display()
                    ),
                ));
            }
        }

        Ok(())
    }

    /// Serialize JSONL and SQLite updates across processes using a persistent database sidecar.
    /// The lock is advisory, so external SQLite clients must not mutate this index directly.
    fn lock_history(&self) -> std::io::Result<File> {
        let db_path = self.sqlite_path.as_ref().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Unsupported, "SQLite index is disabled")
        })?;
        Self::lock_sqlite(db_path)
    }

    fn lock_sqlite(db_path: &Path) -> std::io::Result<File> {
        let lock_path = Self::sqlite_lock_path(db_path);
        let lock = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)?;
        lock.lock()?;
        Ok(lock)
    }

    fn sqlite_lock_path(db_path: &Path) -> PathBuf {
        db_path.with_extension("db.lock")
    }

    /// Append entry to JSONL file.
    fn append_jsonl(
        &self,
        entry: &EvalHistoryEntry,
        git_commit: Option<&str>,
    ) -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .truncate(false)
            .open(&self.jsonl_path)?;

        let record = StoredEvalHistoryEntry {
            entry: entry.clone(),
            git_commit: git_commit.map(str::to_owned),
        };
        let line = serde_json::to_string(&record)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        writeln!(file, "{}", line)?;
        file.sync_data()?;
        Ok(())
    }

    /// Load all entries from JSONL file.
    pub fn load_all(&self) -> std::io::Result<Vec<EvalHistoryEntry>> {
        if !self.jsonl_path.exists() {
            return Ok(Vec::new());
        }

        let file = File::open(&self.jsonl_path)?;
        let reader = BufReader::new(file);
        Self::read_jsonl_records(reader)
            .map(|records| records.into_iter().map(|record| record.entry).collect())
    }

    fn load_stored_entries_strict(&self) -> std::io::Result<Vec<StoredEvalHistoryEntry>> {
        if !self.jsonl_path.exists() {
            return Ok(Vec::new());
        }

        let reader = BufReader::new(File::open(&self.jsonl_path)?);
        let mut records = Vec::new();
        for (line_number, line) in reader.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let record =
                serde_json::from_str::<StoredEvalHistoryEntry>(&line).map_err(|error| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "invalid history JSONL entry on line {}: {error}",
                            line_number + 1
                        ),
                    )
                })?;
            records.push(record.recover_primary_f1());
        }
        Ok(records)
    }

    fn read_jsonl_records(reader: impl BufRead) -> std::io::Result<Vec<StoredEvalHistoryEntry>> {
        let mut records = Vec::new();
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(record) = serde_json::from_str::<StoredEvalHistoryEntry>(&line) {
                records.push(record.recover_primary_f1());
            }
        }
        Ok(records)
    }

    /// Get all unique backends in history.
    pub fn backends(&self) -> std::io::Result<Vec<String>> {
        let entries = self.load_all()?;
        let backends: std::collections::HashSet<String> =
            entries.iter().map(|e| e.backend.clone()).collect();
        let mut result: Vec<String> = backends.into_iter().collect();
        result.sort();
        Ok(result)
    }

    /// Get all unique datasets in history.
    pub fn datasets(&self) -> std::io::Result<Vec<String>> {
        let entries = self.load_all()?;
        let datasets: std::collections::HashSet<String> =
            entries.iter().map(|e| e.dataset.clone()).collect();
        let mut result: Vec<String> = datasets.into_iter().collect();
        result.sort();
        Ok(result)
    }

    /// Get statistics about the history.
    pub fn stats(&self) -> std::io::Result<HistoryStats> {
        let entries = self.load_all()?;

        let mut by_backend: HashMap<String, usize> = HashMap::new();
        let mut by_dataset: HashMap<String, usize> = HashMap::new();
        let mut total_f1: f64 = 0.0;
        let mut f1_count: usize = 0;

        for entry in &entries {
            *by_backend.entry(entry.backend.clone()).or_insert(0) += 1;
            *by_dataset.entry(entry.dataset.clone()).or_insert(0) += 1;
            if let Some(f1) = entry.f1 {
                total_f1 += f1;
                f1_count += 1;
            }
        }

        Ok(HistoryStats {
            total_entries: entries.len(),
            by_backend,
            by_dataset,
            avg_f1: if f1_count > 0 {
                Some(total_f1 / f1_count as f64)
            } else {
                None
            },
        })
    }

    fn init_sqlite(db_path: &Path) -> rusqlite::Result<()> {
        use rusqlite::Connection;

        let conn = Connection::open(db_path)?;

        conn.execute(
            "CREATE TABLE IF NOT EXISTS eval_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                backend TEXT NOT NULL,
                dataset TEXT NOT NULL,
                task TEXT NOT NULL,
                seed INTEGER NOT NULL,
                f1 REAL,
                precision REAL,
                recall REAL,
                n INTEGER NOT NULL,
                duration_ms REAL,
                error TEXT,
                metadata TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )",
            [],
        )?;

        // Create indexes for common queries
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_backend_dataset ON eval_results(backend, dataset)",
            [],
        )?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_timestamp ON eval_results(timestamp)",
            [],
        )?;
        conn.execute("CREATE INDEX IF NOT EXISTS idx_f1 ON eval_results(f1)", [])?;
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_backend_timestamp ON eval_results(backend, timestamp)",
            [],
        )?;

        // Schema evolution: add git_commit column if not present.
        // This enables change-point detection tied to specific code versions.
        let _ = conn.execute("ALTER TABLE eval_results ADD COLUMN git_commit TEXT", []);
        // Ignore the duplicate-column result for indexes created by earlier versions.
        // These optional cohort and join columns retain the JSONL receipt's muxer
        // linkage in the query index. Existing indexes remain readable.
        let _ = conn.execute(
            "ALTER TABLE eval_results ADD COLUMN observation_id TEXT",
            [],
        );
        let _ = conn.execute("ALTER TABLE eval_results ADD COLUMN muxer_run_id TEXT", []);
        let _ = conn.execute(
            "ALTER TABLE eval_results ADD COLUMN policy_cohort_key TEXT",
            [],
        );
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_policy_cohort_cell ON eval_results(policy_cohort_key, backend, dataset)",
            [],
        )?;

        Ok(())
    }

    fn insert_sqlite(
        &self,
        entry: &EvalHistoryEntry,
        git_commit: Option<&str>,
        db_path: &Path,
    ) -> std::io::Result<()> {
        let conn = rusqlite::Connection::open(db_path)
            .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

        Self::insert_sqlite_into(&conn, entry, git_commit)
    }

    fn insert_sqlite_into(
        conn: &rusqlite::Connection,
        entry: &EvalHistoryEntry,
        git_commit: Option<&str>,
    ) -> std::io::Result<()> {
        use rusqlite::params;

        conn.execute(
            "INSERT INTO eval_results (
                timestamp, backend, dataset, task, seed,
                f1, precision, recall, n, duration_ms, error, metadata, git_commit,
                observation_id, muxer_run_id, policy_cohort_key
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                entry.timestamp,
                entry.backend,
                entry.dataset,
                entry.task,
                entry.seed,
                entry.f1,
                entry.precision,
                entry.recall,
                entry.n,
                entry.duration_ms,
                entry.error,
                entry.metadata,
                git_commit,
                entry.observation_id,
                entry.muxer_run_id,
                entry.policy_cohort_key,
            ],
        )
        .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

        Ok(())
    }

    /// Query recent results for a backend.
    ///
    /// Returns the N newest instants, preserving insertion order on ties.
    /// Unparseable legacy timestamps follow valid instants in descending text order.
    pub fn query_recent(
        &self,
        backend: &str,
        limit: usize,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        if let Some(ref db_path) = self.sqlite_path {
            return Self::query_recent_sqlite(db_path, backend, limit);
        }

        // Fallback to JSONL scan
        let mut entries = self.load_all()?;
        entries.retain(|e| e.backend == backend);
        newest_first(&mut entries);
        entries.truncate(limit);
        Ok(entries)
    }

    fn query_recent_sqlite(
        db_path: &Path,
        backend: &str,
        limit: usize,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut conn = rusqlite::Connection::open(db_path).map_err(std::io::Error::other)?;
        let tx = conn.transaction().map_err(std::io::Error::other)?;
        // Read only IDs and timestamps from the backend/timestamp index. Fetch
        // the winning rows (including potentially large metadata) in the same snapshot.
        let mut candidates = tx
            .prepare("SELECT id, timestamp FROM eval_results WHERE backend = ?1")
            .map_err(std::io::Error::other)?;
        let mut rows = candidates.query([backend]).map_err(std::io::Error::other)?;
        let mut newest = std::collections::BTreeSet::new();
        while let Some(row) = rows.next().map_err(std::io::Error::other)? {
            let id: i64 = row.get(0).map_err(std::io::Error::other)?;
            let timestamp: String = row.get(1).map_err(std::io::Error::other)?;
            let key = (std::cmp::Reverse(history_time(&timestamp)), id);
            if newest.len() == limit {
                if newest.last().is_some_and(|last| key >= *last) {
                    continue;
                }
                newest.pop_last();
            }
            newest.insert(key);
        }
        let mut stmt = tx.prepare(
            "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
             FROM eval_results WHERE id = ?1",
        ).map_err(std::io::Error::other)?;
        newest
            .into_iter()
            .map(|(_, id)| {
                stmt.query_row([id], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(std::io::Error::other)
            })
            .collect()
    }

    /// Query best results for a backend-dataset combination.
    ///
    /// Returns results ordered by F1 score descending.
    pub fn query_best(
        &self,
        backend: &str,
        dataset: Option<&str>,
        limit: usize,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        if let Some(ref db_path) = self.sqlite_path {
            return Self::query_best_sqlite(db_path, backend, dataset, limit);
        }

        // Fallback to JSONL scan
        let mut entries = self.load_all()?;
        entries.retain(|e| {
            e.backend == backend
                && match dataset {
                    None => true,
                    Some(d) => e.dataset == d,
                }
        });
        entries.sort_by(|a, b| {
            let a_f1 = a.f1.unwrap_or(0.0);
            let b_f1 = b.f1.unwrap_or(0.0);
            b_f1.total_cmp(&a_f1)
        });
        entries.truncate(limit);
        Ok(entries)
    }

    fn query_best_sqlite(
        db_path: &Path,
        backend: &str,
        dataset: Option<&str>,
        limit: usize,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        use rusqlite::params;

        let conn = rusqlite::Connection::open(db_path)
            .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

        let mut entries = Vec::new();

        if let Some(ds) = dataset {
            let mut stmt = conn
                .prepare(
                    "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
                     FROM eval_results
                     WHERE backend = ?1 AND dataset = ?2 AND f1 IS NOT NULL
                     ORDER BY f1 DESC
                     LIMIT ?3",
                )
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;
            let rows = stmt
                .query_map(params![backend, ds, limit as i64], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

            for row in rows {
                entries
                    .push(row.map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?);
            }
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
                     FROM eval_results
                     WHERE backend = ?1 AND f1 IS NOT NULL
                     ORDER BY f1 DESC
                     LIMIT ?2",
                )
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;
            let rows = stmt
                .query_map(params![backend, limit as i64], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

            for row in rows {
                entries
                    .push(row.map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?);
            }
        }

        Ok(entries)
    }

    /// Query results between two inclusive bounds, newest first.
    ///
    /// RFC 3339 bounds compare instants to nanosecond precision. Entries without
    /// a parseable timestamp are skipped. Equal instants retain insertion order.
    /// If either bound is not RFC 3339 (e.g. a date prefix), both bounds and
    /// the results use the original lexical ordering.
    pub fn query_by_date_range(
        &self,
        start_date: &str,
        end_date: &str,
        backend: Option<&str>,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        let bounds = history_clock::parse(start_date).zip(history_clock::parse(end_date));
        let window = bounds.map(|(start, end)| {
            // A stored local date can be one day either side of its UTC date.
            // Keep the timestamp index usable, then compare exact instants below.
            let first = rfc3339_day(start.0 - 86_400);
            let last = rfc3339_day(end.0 + 86_400);
            (first, format!("{last}~")) // sorts after every time on the last day
        });
        let (lo, hi) = window.as_ref().map_or((start_date, end_date), |(lo, hi)| {
            (lo.as_str(), hi.as_str())
        });
        let mut entries = if let Some(path) = &self.sqlite_path {
            Self::query_by_date_range_sqlite(path, lo, hi, backend)?
        } else {
            let mut entries = self.load_all()?;
            entries.retain(|e| {
                (lo..=hi).contains(&e.timestamp.as_str()) && backend.is_none_or(|b| e.backend == b)
            });
            entries
        };

        if let Some((start, end)) = bounds {
            let mut matches: Vec<_> = entries
                .into_iter()
                .filter_map(|entry| {
                    let time = history_clock::parse(&entry.timestamp)?;
                    (start <= time && time <= end).then_some((time, entry))
                })
                .collect();
            matches.sort_by_key(|(time, _)| std::cmp::Reverse(*time));
            return Ok(matches.into_iter().map(|(_, entry)| entry).collect());
        }
        entries.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
        Ok(entries)
    }

    fn query_by_date_range_sqlite(
        db_path: &Path,
        start_date: &str,
        end_date: &str,
        backend: Option<&str>,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        use rusqlite::params;

        let conn = rusqlite::Connection::open(db_path)
            .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

        let mut entries = Vec::new();

        if let Some(b) = backend {
            let mut stmt = conn
                .prepare(
                    "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
                     FROM eval_results
                     WHERE timestamp >= ?1 AND timestamp <= ?2 AND backend = ?3
                     ORDER BY id",
                )
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;
            let rows = stmt
                .query_map(params![start_date, end_date, b], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

            for row in rows {
                entries
                    .push(row.map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?);
            }
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
                     FROM eval_results
                     WHERE timestamp >= ?1 AND timestamp <= ?2
                     ORDER BY id",
                )
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;
            let rows = stmt
                .query_map(params![start_date, end_date], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

            for row in rows {
                entries
                    .push(row.map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?);
            }
        }

        Ok(entries)
    }

    /// Compare two backends on the same dataset.
    ///
    /// Returns entries for both backends, ordered by timestamp.
    pub fn compare_backends(
        &self,
        backend1: &str,
        backend2: &str,
        dataset: Option<&str>,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        if let Some(ref db_path) = self.sqlite_path {
            let mut entries = Self::compare_backends_sqlite(db_path, backend1, backend2, dataset)?;
            newest_first(&mut entries);
            return Ok(entries);
        }

        // Fallback to JSONL scan
        let mut entries = self.load_all()?;
        entries.retain(|e| {
            (e.backend == backend1 || e.backend == backend2)
                && match dataset {
                    None => true,
                    Some(d) => e.dataset == d,
                }
        });
        newest_first(&mut entries);
        Ok(entries)
    }

    fn compare_backends_sqlite(
        db_path: &Path,
        backend1: &str,
        backend2: &str,
        dataset: Option<&str>,
    ) -> std::io::Result<Vec<EvalHistoryEntry>> {
        use rusqlite::params;

        let conn = rusqlite::Connection::open(db_path)
            .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

        let mut entries = Vec::new();

        if let Some(ds) = dataset {
            let mut stmt = conn
                .prepare(
                    "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
                     FROM eval_results
                     WHERE (backend = ?1 OR backend = ?2) AND dataset = ?3
                     ORDER BY id",
                )
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;
            let rows = stmt
                .query_map(params![backend1, backend2, ds], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

            for row in rows {
                entries
                    .push(row.map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?);
            }
        } else {
            let mut stmt = conn
                .prepare(
                    "SELECT timestamp, backend, dataset, task, seed, f1, precision, recall, n, duration_ms, error, metadata,
                     observation_id, muxer_run_id, policy_cohort_key
                     FROM eval_results
                     WHERE backend = ?1 OR backend = ?2
                     ORDER BY id",
                )
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;
            let rows = stmt
                .query_map(params![backend1, backend2], |row| {
                    Ok(EvalHistoryEntry {
                        timestamp: row.get(0)?,
                        backend: row.get(1)?,
                        dataset: row.get(2)?,
                        task: row.get(3)?,
                        seed: row.get(4)?,
                        f1: row.get(5)?,
                        precision: row.get(6)?,
                        recall: row.get(7)?,
                        n: row.get(8)?,
                        duration_ms: row.get(9)?,
                        error: row.get(10)?,
                        metadata: row.get(11)?,
                        observation_id: row.get(12)?,
                        muxer_run_id: row.get(13)?,
                        policy_cohort_key: row.get(14)?,
                    })
                })
                .map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?;

            for row in rows {
                entries
                    .push(row.map_err(|e| std::io::Error::other(format!("SQLite error: {}", e)))?);
            }
        }

        Ok(entries)
    }

    /// Return observation counts per (backend, dataset) cell from the SQLite index.
    ///
    /// This is the quality matrix coverage map: each entry tells you how many times
    /// a (backend, dataset) pair has been evaluated.  Used by the Estimate strategy
    /// to prioritize cells with fewest observations.
    ///
    /// Falls back to JSONL scan if SQLite is unavailable.
    pub fn cell_observation_counts(&self) -> std::io::Result<HashMap<(String, String), u64>> {
        if let Some(ref db_path) = self.sqlite_path {
            if let Ok(conn) = rusqlite::Connection::open(db_path) {
                let mut stmt = conn
                    .prepare(
                        "SELECT backend, dataset, COUNT(*) FROM eval_results WHERE error IS NULL AND n > 0 GROUP BY backend, dataset",
                    )
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                let mut counts = HashMap::new();
                let rows = stmt
                    .query_map([], |row| {
                        let backend: String = row.get(0)?;
                        let dataset: String = row.get(1)?;
                        let count: u64 = row.get(2)?;
                        Ok((backend, dataset, count))
                    })
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                for (b, d, c) in rows.flatten() {
                    counts.insert((b, d), c);
                }
                return Ok(counts);
            }
        }
        // Fallback: scan JSONL
        let entries = self.load_all()?;
        let mut counts = HashMap::new();
        for e in entries
            .into_iter()
            .filter(EvalHistoryEntry::counts_toward_coverage)
        {
            *counts
                .entry((e.backend.clone(), e.dataset.clone()))
                .or_insert(0u64) += 1;
        }
        Ok(counts)
    }

    /// Count completed evaluations with at least one example in one policy cohort.
    /// A task-specific score can contribute coverage even without a primary F1.
    ///
    /// Legacy receipts and records without a matching cohort are intentionally
    /// excluded. The cohort holds task/dataset/sampling/scoring controls fixed,
    /// but is not an artifact- or provider-controlled quality comparison.
    pub fn cell_observation_counts_for_policy_cohort(
        &self,
        policy_cohort_key: &str,
    ) -> std::io::Result<HashMap<(String, String), u64>> {
        self.cell_observation_counts_for_language(
            policy_cohort_key,
            &super::dataset_language::CoverageLanguage::Any,
        )
    }

    pub(crate) fn cell_observation_counts_for_language(
        &self,
        policy_cohort_key: &str,
        scope: &super::dataset_language::CoverageLanguage,
    ) -> std::io::Result<HashMap<(String, String), u64>> {
        use super::dataset_language::CoverageLanguage;
        let mut counts = HashMap::new();
        if let Some(ref db_path) = self.sqlite_path {
            if let Ok(conn) = rusqlite::Connection::open(db_path) {
                // Unpinned, stable-language panels keep their pooled history without parsing
                // stored receipts. Only the verified artifact field may count toward a pin.
                let mut stmt = conn
                    .prepare(
                        "SELECT backend, dataset, CASE
                        WHEN ?2 = 0 OR NOT json_valid(metadata) THEN NULL
                        WHEN json_extract(metadata, '$.checkpoint_retry_version') = 1
                            THEN json_extract(metadata, '$.checkpoint_observed_language')
                        ELSE json_extract(metadata, '$.provenance.dataset.observed_language')
                     END AS measured_language, COUNT(*)
                     FROM eval_results WHERE policy_cohort_key = ?1 AND error IS NULL AND n > 0
                     GROUP BY backend, dataset, measured_language",
                    )
                    .map_err(std::io::Error::other)?;
                let rows = stmt
                    .query_map(
                        rusqlite::params![policy_cohort_key, *scope != CoverageLanguage::Any],
                        |row| {
                            let language = row.get_ref(2)?.as_str().ok().map(str::to_owned);
                            Ok((
                                row.get::<_, String>(0)?,
                                row.get::<_, String>(1)?,
                                language,
                                row.get::<_, u64>(3)?,
                            ))
                        },
                    )
                    .map_err(std::io::Error::other)?;
                for row in rows {
                    let (backend, dataset, language, count) = row.map_err(std::io::Error::other)?;
                    if scope.includes(language.as_deref()) {
                        *counts.entry((backend, dataset)).or_insert(0) += count;
                    }
                }
                return Ok(counts);
            }
        }
        for entry in self.load_all()? {
            if !entry.counts_toward_coverage()
                || entry.policy_cohort_key.as_deref() != Some(policy_cohort_key)
            {
                continue;
            }
            let metadata = (*scope != CoverageLanguage::Any)
                .then(|| serde_json::from_str::<serde_json::Value>(entry.metadata.as_deref()?).ok())
                .flatten();
            if scope.includes(metadata.as_ref().and_then(observed_language_in_metadata)) {
                *counts.entry((entry.backend, entry.dataset)).or_insert(0) += 1;
            }
        }
        Ok(counts)
    }

    /// Return total observation counts per dataset across all backends.
    ///
    /// Used by the Estimate strategy to find least-observed datasets.
    pub fn dataset_observation_counts(&self) -> std::io::Result<HashMap<String, u64>> {
        if let Some(ref db_path) = self.sqlite_path {
            if let Ok(conn) = rusqlite::Connection::open(db_path) {
                let mut stmt = conn
                    .prepare("SELECT dataset, COUNT(*) FROM eval_results WHERE error IS NULL AND n > 0 GROUP BY dataset")
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                let mut counts = HashMap::new();
                let rows = stmt
                    .query_map([], |row| {
                        let dataset: String = row.get(0)?;
                        let count: u64 = row.get(1)?;
                        Ok((dataset, count))
                    })
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                for (d, c) in rows.flatten() {
                    counts.insert(d, c);
                }
                return Ok(counts);
            }
        }
        let entries = self.load_all()?;
        let mut counts = HashMap::new();
        for e in entries
            .into_iter()
            .filter(EvalHistoryEntry::counts_toward_coverage)
        {
            *counts.entry(e.dataset.clone()).or_insert(0u64) += 1;
        }
        Ok(counts)
    }

    /// Return dataset coverage counts for one pre-selection policy cohort.
    pub fn dataset_observation_counts_for_policy_cohort(
        &self,
        policy_cohort_key: &str,
    ) -> std::io::Result<HashMap<String, u64>> {
        if let Some(ref db_path) = self.sqlite_path {
            if let Ok(conn) = rusqlite::Connection::open(db_path) {
                let mut stmt = conn
                    .prepare(
                        "SELECT dataset, COUNT(*) FROM eval_results \
                         WHERE policy_cohort_key = ?1 AND error IS NULL AND n > 0 GROUP BY dataset",
                    )
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                let mut counts = HashMap::new();
                let rows = stmt
                    .query_map([policy_cohort_key], |row| {
                        Ok((row.get::<_, String>(0)?, row.get::<_, u64>(1)?))
                    })
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                for (dataset, count) in rows.flatten() {
                    counts.insert(dataset, count);
                }
                return Ok(counts);
            }
        }
        let mut counts = HashMap::new();
        for entry in self.load_all()? {
            if entry.counts_toward_coverage()
                && entry.policy_cohort_key.as_deref() == Some(policy_cohort_key)
            {
                *counts.entry(entry.dataset).or_insert(0) += 1;
            }
        }
        Ok(counts)
    }

    /// Return total observation counts per backend across all datasets.
    pub fn backend_observation_counts(&self) -> std::io::Result<HashMap<String, u64>> {
        if let Some(ref db_path) = self.sqlite_path {
            if let Ok(conn) = rusqlite::Connection::open(db_path) {
                let mut stmt = conn
                    .prepare("SELECT backend, COUNT(*) FROM eval_results WHERE error IS NULL AND n > 0 GROUP BY backend")
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                let mut counts = HashMap::new();
                let rows = stmt
                    .query_map([], |row| {
                        let backend: String = row.get(0)?;
                        let count: u64 = row.get(1)?;
                        Ok((backend, count))
                    })
                    .map_err(|e| std::io::Error::other(e.to_string()))?;
                for (b, c) in rows.flatten() {
                    counts.insert(b, c);
                }
                return Ok(counts);
            }
        }
        let entries = self.load_all()?;
        let mut counts = HashMap::new();
        for e in entries
            .into_iter()
            .filter(EvalHistoryEntry::counts_toward_coverage)
        {
            *counts.entry(e.backend.clone()).or_insert(0u64) += 1;
        }
        Ok(counts)
    }

    /// Detect regressions: cells where recent F1 is significantly lower than historical.
    ///
    /// For each (backend, dataset) cell with enough observations, splits the data at
    /// a time threshold (default: median timestamp), computes the mean F1 for "before"
    /// and "after", and flags cells where the drop exceeds `min_drop`.
    ///
    /// This is the **change point detection** mechanism for the quality matrix:
    /// code changes that break a backend on a dataset will show up as a drop in
    /// recent F1 relative to historical F1.
    ///
    /// Returns a list of `(backend, dataset, old_mean, new_mean, drop, n_old, n_new)`.
    pub fn detect_regressions(
        &self,
        min_observations: u64,
        min_drop: f64,
    ) -> std::io::Result<Vec<RegressionAlert>> {
        let Some(ref db_path) = self.sqlite_path else {
            return Ok(Vec::new());
        };
        let conn = rusqlite::Connection::open(db_path).map_err(std::io::Error::other)?;

        // For each cell, split observations by the median timestamp and compare means.
        let mut stmt = conn
            .prepare(
                "SELECT backend, dataset, timestamp, f1, policy_cohort_key FROM eval_results \
                 WHERE f1 IS NOT NULL AND error IS NULL \
                 ORDER BY id",
            )
            .map_err(std::io::Error::other)?;

        let mut cells: HashMap<HistoryCohort, Vec<(String, f64)>> = HashMap::new();
        let rows = stmt
            .query_map([], |row| {
                let b: String = row.get(0)?;
                let d: String = row.get(1)?;
                let ts: String = row.get(2)?;
                let f1: f64 = row.get(3)?;
                let cohort: Option<String> = row.get(4)?;
                Ok(((b, d, cohort), (ts, f1)))
            })
            .map_err(std::io::Error::other)?;
        for row in rows.flatten() {
            let (cell, observation) = row;
            cells.entry(cell).or_default().push(observation);
        }

        let mut alerts = Vec::new();
        for ((backend, dataset, _), obs) in &mut cells {
            obs.sort_by_cached_key(|row| history_time(&row.0));
            let n = obs.len() as u64;
            if n < min_observations {
                continue;
            }
            // Split at the median index (first half = historical, second half = recent).
            let mid = obs.len() / 2;
            let old_vals: Vec<f64> = obs[..mid].iter().map(|(_, f)| *f).collect();
            let new_vals: Vec<f64> = obs[mid..].iter().map(|(_, f)| *f).collect();

            if old_vals.is_empty() || new_vals.is_empty() {
                continue;
            }

            let old_mean = old_vals.iter().sum::<f64>() / old_vals.len() as f64;
            let new_mean = new_vals.iter().sum::<f64>() / new_vals.len() as f64;
            let drop = old_mean - new_mean;

            if drop >= min_drop {
                alerts.push(RegressionAlert {
                    backend: backend.clone(),
                    dataset: dataset.clone(),
                    old_mean,
                    new_mean,
                    drop,
                    n_old: old_vals.len() as u64,
                    n_new: new_vals.len() as u64,
                    split_timestamp: obs[mid].0.clone(),
                });
            }
        }

        alerts.sort_by(|a, b| b.drop.total_cmp(&a.drop));
        Ok(alerts)
    }

    /// Detect regressions using a recent-window comparison with sample-size normalization.
    ///
    /// For each (backend, dataset) cell, compares the last `recent_n` observations to all
    /// earlier observations.  Only compares observations with similar evaluation size (n)
    /// to avoid false alarms from the n-dependent F1 variance (small n = high F1 variance).
    ///
    /// Uses Cohen's d effect size: d = (old_mean - new_mean) / pooled_sd.
    /// Flags cells where d > `min_effect_size` (default 0.8 = "large" effect).
    pub fn detect_regressions_recent(
        &self,
        recent_n: usize,
        min_effect_size: f64,
        min_total: u64,
    ) -> std::io::Result<Vec<RegressionAlert>> {
        let Some(ref db_path) = self.sqlite_path else {
            return Ok(Vec::new());
        };
        let conn = rusqlite::Connection::open(db_path).map_err(std::io::Error::other)?;

        // Include evaluation size (n) so we can match comparable observations.
        let mut stmt = conn
            .prepare(
                "SELECT backend, dataset, timestamp, f1, n, policy_cohort_key FROM eval_results \
                 WHERE f1 IS NOT NULL AND error IS NULL \
                 ORDER BY id",
            )
            .map_err(std::io::Error::other)?;

        type CellRow = (String, f64, i64);
        let mut cells: HashMap<HistoryCohort, Vec<CellRow>> = HashMap::new();
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    (
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(5)?,
                    ),
                    (
                        row.get::<_, String>(2)?,
                        row.get::<_, f64>(3)?,
                        row.get::<_, i64>(4)?,
                    ),
                ))
            })
            .map_err(std::io::Error::other)?;
        for row in rows.flatten() {
            let (cell, observation) = row;
            cells.entry(cell).or_default().push(observation);
        }

        let mut alerts = Vec::new();
        for ((backend, dataset, _), obs) in &mut cells {
            obs.sort_by_cached_key(|row| history_time(&row.0));
            if (obs.len() as u64) < min_total || obs.len() <= recent_n {
                continue;
            }
            let split = obs.len() - recent_n;

            // Determine the typical evaluation size in the recent window.
            let recent_n_vals: Vec<i64> = obs[split..].iter().map(|(_, _, n)| *n).collect();
            let median_recent_n = {
                let mut sorted = recent_n_vals.clone();
                sorted.sort();
                sorted[sorted.len() / 2]
            };

            // Only compare against historical observations with similar evaluation size
            // (within 2x) to avoid the n-dependent variance confound.
            let old: Vec<f64> = obs[..split]
                .iter()
                .filter(|(_, _, n)| *n >= median_recent_n / 2 && *n <= median_recent_n * 2)
                .map(|(_, f, _)| *f)
                .collect();
            let new: Vec<f64> = obs[split..].iter().map(|(_, f, _)| *f).collect();

            if old.len() < 3 || new.is_empty() {
                continue; // not enough comparable historical observations
            }

            let old_mean = old.iter().sum::<f64>() / old.len() as f64;
            let new_mean = new.iter().sum::<f64>() / new.len() as f64;
            let drop = old_mean - new_mean;
            if drop <= 0.0 {
                continue;
            }

            let old_var = old.iter().map(|x| (x - old_mean).powi(2)).sum::<f64>()
                / (old.len() as f64 - 1.0).max(1.0);
            let new_var = new.iter().map(|x| (x - new_mean).powi(2)).sum::<f64>()
                / (new.len() as f64 - 1.0).max(1.0);
            let pooled_sd = ((old_var + new_var) / 2.0).sqrt();
            if pooled_sd < 1e-12 {
                continue;
            }
            let d = drop / pooled_sd;

            if d >= min_effect_size {
                alerts.push(RegressionAlert {
                    backend: backend.clone(),
                    dataset: dataset.clone(),
                    old_mean,
                    new_mean,
                    drop,
                    n_old: old.len() as u64,
                    n_new: new.len() as u64,
                    split_timestamp: obs[split].0.clone(),
                });
            }
        }

        alerts.sort_by(|a, b| b.drop.total_cmp(&a.drop));
        Ok(alerts)
    }

    /// Detect regressions between two git commits.
    ///
    /// This directly compares F1 scores from evaluations tagged with `old_commit`
    /// to those tagged with `new_commit`, but only inside the same recorded
    /// pre-selection policy cohort. The source revision is intentionally not part
    /// of that cohort. Receipts without a cohort fail closed rather than being
    /// treated as comparable.
    pub fn detect_regressions_by_commit(
        &self,
        old_commit: &str,
        new_commit: &str,
        min_drop: f64,
    ) -> std::io::Result<Vec<RegressionAlert>> {
        let Some(ref db_path) = self.sqlite_path else {
            return Ok(Vec::new());
        };
        let conn = rusqlite::Connection::open(db_path).map_err(std::io::Error::other)?;

        // Check if the git_commit column exists.
        let has_column = conn
            .prepare("SELECT git_commit FROM eval_results LIMIT 0")
            .is_ok();
        if !has_column {
            return Ok(Vec::new());
        }

        let mut stmt = conn
            .prepare(
                "SELECT backend, dataset, git_commit, f1, policy_cohort_key FROM eval_results \
                 WHERE f1 IS NOT NULL AND error IS NULL \
                 AND git_commit IN (?1, ?2) AND policy_cohort_key IS NOT NULL \
                 ORDER BY backend, dataset, policy_cohort_key",
            )
            .map_err(std::io::Error::other)?;

        let mut old_cells: HashMap<(String, String, String), Vec<f64>> = HashMap::new();
        let mut new_cells: HashMap<(String, String, String), Vec<f64>> = HashMap::new();
        let rows = stmt
            .query_map(rusqlite::params![old_commit, new_commit], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, f64>(3)?,
                    row.get::<_, String>(4)?,
                ))
            })
            .map_err(std::io::Error::other)?;
        for row in rows.flatten() {
            let (b, d, commit, f1, cohort) = row;
            if commit == old_commit {
                old_cells.entry((b, d, cohort)).or_default().push(f1);
            } else {
                new_cells.entry((b, d, cohort)).or_default().push(f1);
            }
        }

        let mut alerts = Vec::new();
        for ((backend, dataset, cohort), old_vals) in &old_cells {
            let Some(new_vals) = new_cells.get(&(backend.clone(), dataset.clone(), cohort.clone()))
            else {
                continue;
            };
            if old_vals.is_empty() || new_vals.is_empty() {
                continue;
            }
            let old_mean = old_vals.iter().sum::<f64>() / old_vals.len() as f64;
            let new_mean = new_vals.iter().sum::<f64>() / new_vals.len() as f64;
            let drop = old_mean - new_mean;
            if drop >= min_drop {
                alerts.push(RegressionAlert {
                    backend: backend.clone(),
                    dataset: dataset.clone(),
                    old_mean,
                    new_mean,
                    drop,
                    n_old: old_vals.len() as u64,
                    n_new: new_vals.len() as u64,
                    split_timestamp: format!("{} -> {}", old_commit, new_commit),
                });
            }
        }

        alerts.sort_by(|a, b| b.drop.total_cmp(&a.drop));
        Ok(alerts)
    }

    fn rebuild_initialized_index_transactionally(
        db_path: &Path,
        entries: &[StoredEvalHistoryEntry],
    ) -> std::io::Result<()> {
        let mut conn = rusqlite::Connection::open(db_path)
            .map_err(|e| std::io::Error::other(format!("SQLite error: {e}")))?;
        let transaction = conn.transaction().map_err(std::io::Error::other)?;
        transaction
            .execute("DELETE FROM eval_results", [])
            .map_err(std::io::Error::other)?;

        // Insert recorded provenance, never resolving the current checkout. Historic JSONL
        // lines without provenance intentionally remain NULL.
        for record in entries {
            Self::insert_sqlite_into(&transaction, &record.entry, record.git_commit.as_deref())?;
        }
        transaction.commit().map_err(std::io::Error::other)
    }

    fn is_corrupt_sqlite_error(error: &rusqlite::Error) -> bool {
        matches!(
            error.sqlite_error_code(),
            Some(rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase)
        )
    }

    fn sqlite_sidecar_paths(db_path: &Path) -> Vec<PathBuf> {
        ["-wal", "-shm", "-journal"]
            .into_iter()
            .map(|suffix| {
                let mut path = db_path.as_os_str().to_os_string();
                path.push(suffix);
                PathBuf::from(path)
            })
            .collect()
    }

    fn reject_sqlite_sidecars(db_path: &Path) -> std::io::Result<()> {
        let sidecars: Vec<_> = Self::sqlite_sidecar_paths(db_path)
            .into_iter()
            .filter(|path| path.exists())
            .collect();
        if sidecars.is_empty() {
            return Ok(());
        }
        Err(std::io::Error::other(format!(
            "refusing SQLite index rebuild while sidecars exist: {}",
            sidecars
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )))
    }

    fn reserve_rebuild_path(db_path: &Path, kind: &str) -> std::io::Result<PathBuf> {
        let parent = db_path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = db_path.file_name().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "SQLite index has no file name",
            )
        })?;
        for attempt in 0..100 {
            let candidate = parent.join(format!(
                ".{}.{kind}.{}.{}",
                file_name.to_string_lossy(),
                std::process::id(),
                attempt
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(_) => return Ok(candidate),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not reserve a SQLite recovery path",
        ))
    }

    fn rebuild_corrupt_index(
        db_path: &Path,
        entries: &[StoredEvalHistoryEntry],
    ) -> std::io::Result<()> {
        Self::reject_sqlite_sidecars(db_path)?;

        let replacement = Self::reserve_rebuild_path(db_path, "rebuild")?;
        let rebuild_result = Self::init_sqlite(&replacement)
            .map_err(std::io::Error::other)
            .and_then(|_| Self::rebuild_initialized_index_transactionally(&replacement, entries));
        if let Err(error) = rebuild_result {
            let _ = std::fs::remove_file(&replacement);
            return Err(error);
        }

        // Recheck immediately before replacement: our sidecar lock serializes anno writers, and
        // this guard declines recovery if an external SQLite client created WAL state meanwhile.
        if let Err(error) = Self::reject_sqlite_sidecars(db_path) {
            let _ = std::fs::remove_file(&replacement);
            return Err(error);
        }

        if let Err(error) = std::fs::rename(&replacement, db_path) {
            let _ = std::fs::remove_file(&replacement);
            return Err(error);
        }

        Ok(())
    }

    /// Rebuild SQLite index from JSONL file.
    ///
    /// A sidecar lock serializes anno appenders and rebuilders. Healthy indexes are refreshed in
    /// place in one transaction. A corrupt index is replaced only after a fresh index is built
    /// from fully validated JSONL, and recovery rejects active SQLite sidecars.
    pub fn rebuild_index(&self) -> std::io::Result<()> {
        let _lock = self.lock_history()?;
        if let Some(ref db_path) = self.sqlite_path {
            // Validate the complete source before touching the current index. `load_all` remains
            // permissive for historic inspection, but rebuild must never silently drop a line.
            let entries = self.load_stored_entries_strict()?;

            // Check before opening SQLite: opening a corrupt database can clean up unowned WAL
            // state, so an external sidecar must stop recovery before SQLite sees the database.
            Self::reject_sqlite_sidecars(db_path)?;

            match Self::init_sqlite(db_path) {
                Ok(()) => Self::rebuild_initialized_index_transactionally(db_path, &entries)?,
                Err(error) if Self::is_corrupt_sqlite_error(&error) => {
                    Self::rebuild_corrupt_index(db_path, &entries)?;
                }
                Err(error) => return Err(std::io::Error::other(format!("SQLite error: {error}"))),
            }

            eprintln!(
                "[history] Rebuilt SQLite index with {} entries",
                entries.len()
            );
        }
        Ok(())
    }
}

// An unparseable legacy timestamp has no chronological position. Keep those
// rows, ordered lexically before valid instants in ascending order.
#[derive(PartialOrd, Ord, PartialEq, Eq)]
enum HistoryTime {
    Legacy(String),
    Instant(history_clock::Key),
}

fn history_time(timestamp: &str) -> HistoryTime {
    match history_clock::parse(timestamp) {
        Some(time) => HistoryTime::Instant(time),
        None => HistoryTime::Legacy(timestamp.to_owned()),
    }
}

fn newest_first(entries: &mut [EvalHistoryEntry]) {
    entries.sort_by_cached_key(|entry| std::cmp::Reverse(history_time(&entry.timestamp)));
}

/// A detected regression in a (backend, dataset) cell.
#[derive(Debug, Clone)]
pub struct RegressionAlert {
    /// Backend name.
    pub backend: String,
    /// Dataset name.
    pub dataset: String,
    /// Mean F1 in the historical (older) half.
    pub old_mean: f64,
    /// Mean F1 in the recent (newer) half.
    pub new_mean: f64,
    /// Size of the drop (old_mean - new_mean, positive = regression).
    pub drop: f64,
    /// Number of observations in the historical half.
    pub n_old: u64,
    /// Number of observations in the recent half.
    pub n_new: u64,
    /// Timestamp where the split occurs.
    pub split_timestamp: String,
}

/// Statistics about evaluation history.
#[derive(Debug, Clone)]
pub struct HistoryStats {
    /// Total number of entries
    pub total_entries: usize,
    /// Count per backend
    pub by_backend: HashMap<String, usize>,
    /// Count per dataset
    pub by_dataset: HashMap<String, usize>,
    /// Average F1 score across all entries
    pub avg_f1: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn test_entry(seed: u64, n: usize) -> EvalHistoryEntry {
        EvalHistoryEntry {
            timestamp: "2026-08-13T20:00:00Z".to_string(),
            backend: "test-backend".to_string(),
            dataset: "test-dataset".to_string(),
            task: "NER".to_string(),
            seed,
            f1: Some(0.85),
            precision: Some(0.9),
            recall: Some(0.8),
            n,
            duration_ms: Some(10.0),
            error: None,
            metadata: Some("{}".to_string()),
            observation_id: None,
            muxer_run_id: None,
            policy_cohort_key: None,
        }
    }

    #[test]
    fn persisted_legacy_timestamp_survives_append_and_reopen() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("history.jsonl");
        // Written independently of today's serializer, without newer optional fields.
        let legacy = r#"{"timestamp":"2025-01-02T02:30:00.123456789+02:30","backend":"test-backend","dataset":"test-dataset","task":"NER","seed":1,"f1":0.5,"n":1}"#;
        std::fs::write(&path, format!("{legacy}\n")).unwrap();
        let history = EvalHistory::new(&path).unwrap();
        assert_eq!(history.load_all().unwrap()[0].seed, 1);
        history.rebuild_index().unwrap();
        let mut new = test_entry(2, 1);
        new.timestamp = "2025-01-02T00:00:00.123456790Z".into();
        history.append_entry(&new).unwrap();
        drop(history);

        let history = EvalHistory::new(&path).unwrap();
        assert_eq!(history.load_all().unwrap().len(), 2);
        let seeds =
            |rows: Vec<EvalHistoryEntry>| rows.into_iter().map(|r| r.seed).collect::<Vec<_>>();
        assert_eq!(
            seeds(history.query_recent("test-backend", 2).unwrap()),
            [2, 1]
        );
        for (instant, seed) in [
            ("2025-01-02T00:00:00.123456789Z", 1),
            (new.timestamp.as_str(), 2),
        ] {
            assert_eq!(
                seeds(history.query_by_date_range(instant, instant, None).unwrap()),
                [seed]
            );
        }
    }

    #[test]
    fn history_range_compares_instants_in_both_stores() {
        let temp = TempDir::new().unwrap();
        let file = temp.path().join("history.jsonl");
        let sqlite = EvalHistory::new(&file).unwrap();
        let jsonl = EvalHistory {
            jsonl_path: file,
            sqlite_path: None,
        };
        for (seed, timestamp, backend) in [
            (1, "2026-11-20T00:00:00.000000002+00:00", "a"),
            (2, "2026-11-19T19:00:00.000000001-05:00", "a"),
            (3, "2026-11-20T00:00:00+00:00", "a"),
            (4, "2026-11-20T23:59:00.000000003+23:59", "a"),
            (5, "2026-11-20T00:00:00.000000001Z", "b"),
            (6, "2026-11-19T23:59:59.999999999Z", "a"),
            (7, "2026-11-20T00:00:00.000000004Z", "a"),
            (8, "2026-11-20Tbad", "a"),
        ] {
            let mut entry = test_entry(seed, 1);
            entry.timestamp = timestamp.to_owned();
            entry.backend = backend.to_owned();
            sqlite.append_entry(&entry).unwrap();
        }
        for history in [&sqlite, &jsonl] {
            let seeds = |from, through, backend| {
                history
                    .query_by_date_range(from, through, backend)
                    .unwrap()
                    .into_iter()
                    .map(|entry| entry.seed)
                    .collect::<Vec<_>>()
            };
            let start = "2026-11-20T00:00:00Z";
            let end = "2026-11-19T19:00:00.000000003-05:00";
            assert_eq!(seeds(start, end, None), [4, 1, 2, 5, 3]);
            assert_eq!(seeds(start, end, Some("a")), [4, 1, 2, 3]);
            assert_eq!(seeds(start, start, None), [3]);
            assert!(seeds(end, start, None).is_empty());
            // Date-only bounds retain their old lexical meaning.
            assert_eq!(
                seeds("2026-11-20", "2026-11-21", Some("a")),
                [8, 4, 7, 1, 3]
            );
        }
    }

    #[test]
    fn history_range_keeps_extreme_local_dates_in_the_index_window() {
        let temp = TempDir::new().unwrap();
        let sqlite = EvalHistory::new(temp.path().join("history.jsonl")).unwrap();
        for (seed, stamp) in [
            (1, "0000-01-01T00:00:00+23:59"),
            (2, "9999-12-31T23:59:59-23:59"),
            (3, "2026-11-21T22:00:00+23:00"),
        ] {
            let mut entry = test_entry(seed, 1);
            entry.timestamp = stamp.to_owned();
            sqlite.append_entry(&entry).unwrap();
        }
        for (bound, seed) in [
            ("0000-01-01T00:00:00+23:59", 1),
            ("9999-12-31T23:59:59-23:59", 2),
            ("2026-11-20T00:00:00-23:00", 3),
        ] {
            let entries = sqlite.query_by_date_range(bound, bound, None).unwrap();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].seed, seed);
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sqlite_round_trips_largest_signed_integer_as_unsigned_fields() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        let boundary = i64::MAX as u64;
        let entry = test_entry(boundary, boundary as usize);

        history.append_entry(&entry).expect("append failed");

        let stored = history
            .query_recent("test-backend", 1)
            .expect("query failed")
            .pop()
            .expect("missing stored entry");
        assert_eq!(stored.seed, boundary);
        assert_eq!(stored.n, boundary as usize);
    }

    #[test]
    fn sqlite_rejects_seed_above_signed_integer_range() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        let entry = test_entry(i64::MAX as u64 + 1, 1);

        let error = history
            .append_entry(&entry)
            .expect_err("oversized seed must not be truncated");

        assert_eq!(error.kind(), std::io::ErrorKind::Other);
        let persisted = history.load_all().expect("load durable source");
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].seed, entry.seed);
        assert!(history
            .query_recent("test-backend", 1)
            .expect("query failed")
            .is_empty());
    }

    #[test]
    fn observed_language_estimate_counts_separate_verified_and_legacy_rows() {
        use super::super::dataset_language::CoverageLanguage;
        use serde_json::json;
        let temp = TempDir::new().unwrap();
        let history = EvalHistory::new(temp.path().join("history.jsonl")).unwrap();
        let mut row = test_entry(0, 1);
        row.policy_cohort_key = Some("one".into());
        for evidence in [
            json!({"provenance":{"dataset":{"observed_language":"de"}}}),
            json!({"provenance":{"dataset":{"observed_language":"en"}}}),
            json!({"checkpoint_retry_version":1, "checkpoint_observed_language":"en"}),
            json!({"provenance":{"dataset":{"language":"de"}}, "requested_languages":["de"]}),
            json!({"checkpoint_retry_version":1}),
        ] {
            row.metadata = Some(evidence.to_string());
            history.append_entry(&row).unwrap();
        }
        let jsonl = EvalHistory {
            jsonl_path: history.jsonl_path.clone(),
            sqlite_path: None,
        };
        for store in [&history, &jsonl] {
            for (scope, count) in [
                (CoverageLanguage::Any, 5),
                (CoverageLanguage::Unknown, 2),
                (CoverageLanguage::Verified(["de".to_owned()].into()), 1),
                (CoverageLanguage::Verified(["en".to_owned()].into()), 2),
                (
                    CoverageLanguage::Verified(["de".to_owned(), "en".to_owned()].into()),
                    3,
                ),
            ] {
                let counts = store
                    .cell_observation_counts_for_language("one", &scope)
                    .unwrap();
                assert_eq!(counts.values().sum::<u64>(), count, "{scope:?}");
            }
        }
    }

    #[test]
    fn policy_cohort_counts_exclude_legacy_and_nonmatching_receipts() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");

        let mut matching = test_entry(1, 10);
        matching.policy_cohort_key = Some("cohort-a".to_string());
        matching.observation_id = Some("run-a|one".to_string());
        let mut other = test_entry(2, 10);
        other.policy_cohort_key = Some("cohort-b".to_string());
        let legacy = test_entry(3, 10);

        history.append_entry(&matching).expect("append matching");
        history.append_entry(&other).expect("append other");
        history.append_entry(&legacy).expect("append legacy");

        let mut task_specific = matching.clone();
        task_specific.f1 = None;
        let mut empty = matching.clone();
        empty.n = 0;
        let mut failed = matching.clone();
        failed.error = Some("backend failed after selecting examples".into());
        for entry in [&task_specific, &empty, &failed] {
            history.append_entry(entry).unwrap();
        }

        let jsonl = EvalHistory {
            jsonl_path: history.jsonl_path.clone(),
            sqlite_path: None,
        };
        let cell = (matching.backend.clone(), matching.dataset.clone());
        for store in [&history, &jsonl] {
            let by_cell = store
                .cell_observation_counts_for_policy_cohort("cohort-a")
                .unwrap();
            let by_dataset = store
                .dataset_observation_counts_for_policy_cohort("cohort-a")
                .unwrap();
            assert_eq!(by_cell.get(&cell), Some(&2));
            assert_eq!(by_dataset.get(&matching.dataset), Some(&2));
            assert_eq!(
                store.cell_observation_counts().unwrap().get(&cell),
                Some(&4)
            );
            assert_eq!(
                store
                    .dataset_observation_counts()
                    .unwrap()
                    .get(&matching.dataset),
                Some(&4)
            );
            assert_eq!(
                store
                    .backend_observation_counts()
                    .unwrap()
                    .get(&matching.backend),
                Some(&4)
            );
        }

        let loaded = history.load_all().expect("load JSONL");
        assert_eq!(loaded[0].observation_id.as_deref(), Some("run-a|one"));
        assert_eq!(loaded[0].policy_cohort_key.as_deref(), Some("cohort-a"));
        let indexed = history
            .query_recent("test-backend", 3)
            .expect("query indexed history");
        assert!(indexed.iter().any(|entry| {
            entry.observation_id.as_deref() == Some("run-a|one")
                && entry.policy_cohort_key.as_deref() == Some("cohort-a")
        }));
    }

    #[test]
    fn commit_regression_compares_matching_cohort_across_revisions() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        let db_path = history.sqlite_path.as_ref().expect("SQLite index");
        let conn = rusqlite::Connection::open(db_path).expect("open index");

        for (commit, f1, cohort) in [
            ("old", 0.9, "stable-cohort"),
            ("new", 0.5, "stable-cohort"),
            // This newer observation differs in its cohort and must not hide
            // the like-for-like regression above.
            ("new", 0.95, "different-sample"),
        ] {
            conn.execute(
                "INSERT INTO eval_results (timestamp, backend, dataset, task, seed, f1, n, git_commit, policy_cohort_key)
                 VALUES ('2026-08-13T20:00:00Z', 'test-backend', 'test-dataset', 'NER', 1, ?1, 10, ?2, ?3)",
                rusqlite::params![f1, commit, cohort],
            )
            .expect("insert fixture");
        }

        let alerts = history
            .detect_regressions_by_commit("old", "new", 0.2)
            .expect("compare commits");
        assert_eq!(alerts.len(), 1);
        assert!((alerts[0].drop - 0.4).abs() < 1e-12);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn sqlite_rejects_count_above_signed_integer_range() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        let entry = test_entry(1, i64::MAX as usize + 1);

        let error = history
            .append_entry(&entry)
            .expect_err("oversized count must not be truncated");

        assert_eq!(error.kind(), std::io::ErrorKind::Other);
        let persisted = history.load_all().expect("load durable source");
        assert_eq!(persisted.len(), 1);
        assert_eq!(persisted[0].n, entry.n);
        assert!(history
            .query_recent("test-backend", 1)
            .expect("query failed")
            .is_empty());
    }

    #[test]
    fn missing_sqlite_table_leaves_jsonl_recoverable_by_rebuild() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        let db_path = history
            .sqlite_path
            .as_ref()
            .expect("SQLite index is enabled");
        let conn = rusqlite::Connection::open(db_path).expect("failed to open SQLite index");
        conn.execute("DROP TABLE eval_results", [])
            .expect("failed to remove SQLite table");

        let error = history
            .append_entry(&test_entry(42, 100))
            .expect_err("missing SQLite table must make index insertion fail");
        assert!(error.to_string().contains("persisted to JSONL"));
        assert_eq!(history.load_all().expect("failed to load JSONL").len(), 1);

        drop(conn);
        history.rebuild_index().expect("rebuild failed");
        assert_eq!(
            history
                .query_recent("test-backend", 10)
                .expect("query failed")
                .len(),
            1
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn failed_rebuild_preserves_existing_index() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        history
            .append_entry(&test_entry(1, 100))
            .expect("failed to append valid entry");

        let oversized = test_entry(2, i64::MAX as usize + 1);
        history
            .append_entry(&oversized)
            .expect_err("oversized entry must fail SQLite insertion");

        let error = history
            .rebuild_index()
            .expect_err("rebuild must reject an unindexable JSONL entry");
        assert_eq!(error.kind(), std::io::ErrorKind::Other);
        let indexed = history
            .query_recent("test-backend", 10)
            .expect("failed to query preserved index");
        assert_eq!(indexed.len(), 1);
        assert_eq!(indexed[0].seed, 1);
        assert_eq!(indexed[0].n, 100);
        let persisted = history
            .load_all()
            .expect("load durable source after failed rebuild");
        assert_eq!(persisted.len(), 2);
        assert_eq!(persisted[1].n, oversized.n);
    }

    #[test]
    fn malformed_jsonl_prevents_rebuild_without_discarding_index() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");
        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");
        history
            .append_entry(&test_entry(1, 100))
            .expect("failed to append valid entry");

        let valid_jsonl = std::fs::read_to_string(&jsonl_path).expect("failed to read JSONL");
        std::fs::write(&jsonl_path, format!("{valid_jsonl}not JSON\n"))
            .expect("failed to add malformed JSONL line");

        let error = history
            .rebuild_index()
            .expect_err("malformed JSONL must prevent rebuild");
        assert!(error
            .to_string()
            .contains("invalid history JSONL entry on line 2"));
        assert_eq!(
            history
                .query_recent("test-backend", 10)
                .expect("failed to query preserved index")
                .len(),
            1
        );
    }

    #[test]
    fn rebuild_replaces_corrupt_sqlite_index_from_valid_jsonl() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");
        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");
        history
            .append_entry(&test_entry(7, 100))
            .expect("failed to append valid entry");
        let db_path = history
            .sqlite_path
            .as_ref()
            .expect("SQLite index is enabled")
            .clone();
        drop(history);
        std::fs::write(&db_path, b"this is not a SQLite database")
            .expect("failed to corrupt SQLite index fixture");

        let history = EvalHistory::new(&jsonl_path)
            .expect("corrupt SQLite index must not prevent recovery construction");

        history
            .rebuild_index()
            .expect("failed to rebuild corrupt SQLite index");
        let indexed = history
            .query_recent("test-backend", 10)
            .expect("failed to query recovered index");
        assert_eq!(indexed.len(), 1);
        assert_eq!(indexed[0].seed, 7);
    }

    #[test]
    fn corrupt_rebuild_rejects_active_sqlite_sidecars() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let history =
            EvalHistory::new(temp.path().join("history.jsonl")).expect("failed to create history");
        history
            .append_entry(&test_entry(7, 100))
            .expect("failed to append valid entry");
        let db_path = history
            .sqlite_path
            .as_ref()
            .expect("SQLite index is enabled");
        std::fs::write(db_path, b"this is not a SQLite database")
            .expect("failed to corrupt SQLite index fixture");
        let mut wal_path = db_path.as_os_str().to_os_string();
        wal_path.push("-wal");
        let wal_path = PathBuf::from(wal_path);
        std::fs::write(&wal_path, b"external WAL state")
            .expect("failed to create SQLite sidecar fixture");

        let error = history
            .rebuild_index()
            .expect_err("active sidecars must prevent replacement");
        assert!(error.to_string().contains("sidecars exist"));
        assert_eq!(
            std::fs::read(db_path).expect("failed to inspect preserved corrupt index"),
            b"this is not a SQLite database"
        );
        assert_eq!(
            std::fs::read(wal_path).expect("failed to inspect preserved SQLite sidecar"),
            b"external WAL state"
        );
    }

    #[test]
    fn database_owned_lock_excludes_second_handle_until_drop() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let db_path = temp.path().join("eval-history.db");
        let lock = EvalHistory::lock_sqlite(&db_path).expect("failed to acquire first lock");
        let lock_path = EvalHistory::sqlite_lock_path(&db_path);

        let blocked = std::thread::spawn(move || {
            let second = OpenOptions::new()
                .read(true)
                .write(true)
                .open(lock_path)
                .expect("failed to open second lock handle");
            second.try_lock().is_err()
        })
        .join()
        .expect("second lock thread panicked");
        assert!(blocked, "second handle must not acquire the database lock");

        drop(lock);
        let second = EvalHistory::lock_sqlite(&db_path)
            .expect("second handle must acquire lock after first drops");
        drop(second);
    }

    #[test]
    fn rebuild_preserves_recorded_commit_and_leaves_legacy_records_unattributed() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");
        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");
        let recorded = test_entry(1, 100);
        let legacy = test_entry(2, 100);

        std::fs::write(
            &jsonl_path,
            format!(
                "{}\n{}\n",
                serde_json::to_string(&StoredEvalHistoryEntry {
                    entry: recorded,
                    git_commit: Some("historic-commit".to_string()),
                })
                .expect("failed to serialize recorded entry"),
                serde_json::to_string(&legacy).expect("failed to serialize legacy entry"),
            ),
        )
        .expect("failed to write fixture JSONL");

        history.rebuild_index().expect("rebuild failed");
        let conn = rusqlite::Connection::open(
            history
                .sqlite_path
                .as_ref()
                .expect("SQLite index is enabled"),
        )
        .expect("failed to open SQLite index");
        let commits: Vec<Option<String>> = conn
            .prepare("SELECT git_commit FROM eval_results ORDER BY seed")
            .expect("failed to prepare commit query")
            .query_map([], |row| row.get(0))
            .expect("failed to query commits")
            .collect::<rusqlite::Result<Vec<_>>>()
            .expect("failed to read commits");

        assert_eq!(commits, vec![Some("historic-commit".to_string()), None]);
    }

    #[test]
    fn test_append_and_load() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");

        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");

        // Create a test result
        let result = TaskEvalResult {
            task: crate::eval::task_mapping::Task::NER,
            dataset: crate::eval::loader::DatasetId::WikiGold,
            backend: "test-backend".to_string(),
            backend_display: None,
            seed: 42,
            success: true,
            error: None,
            metrics: {
                let mut m = HashMap::new();
                m.insert("f1".to_string(), 0.85);
                m.insert("precision".to_string(), 0.90);
                m.insert("recall".to_string(), 0.80);
                m
            },
            num_examples: 100,
            duration_ms: Some(5000.0),
            label_shift: None,
            robustness: None,
            stratified: None,
            confidence_intervals: None,
            kb_version: None,
            provenance: crate::eval::task_evaluator::EvalRunProvenance::default(),
        };

        // Append result
        history.append_result(&result).expect("append failed");

        // Load and verify
        let entries = history.load_all().expect("load failed");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].backend, "test-backend");
        assert_eq!(entries[0].f1, Some(0.85));
    }

    #[test]
    fn test_stats() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");

        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");

        // Add multiple results
        for i in 0..5 {
            let result = TaskEvalResult {
                task: crate::eval::task_mapping::Task::NER,
                dataset: crate::eval::loader::DatasetId::WikiGold,
                backend: format!("backend-{}", i % 2),
                backend_display: None,
                seed: 42,
                success: true,
                error: None,
                metrics: {
                    let mut m = HashMap::new();
                    m.insert("f1".to_string(), 0.8 + (i as f64 * 0.01));
                    m
                },
                num_examples: 100,
                duration_ms: Some(5000.0),
                label_shift: None,
                robustness: None,
                stratified: None,
                confidence_intervals: None,
                kb_version: None,
                provenance: crate::eval::task_evaluator::EvalRunProvenance::default(),
            };
            history.append_result(&result).expect("append failed");
        }

        let stats = history.stats().expect("stats failed");
        assert_eq!(stats.total_entries, 5);
        assert_eq!(stats.by_backend.len(), 2);
        assert!(stats.avg_f1.is_some());
    }

    #[test]
    fn leap_second_survives_recent_and_range_reads() {
        let temp = TempDir::new().unwrap();
        let mut history = EvalHistory::new(temp.path().join("history.jsonl")).unwrap();
        let times = [
            "2016-12-31T23:59:59Z",
            "2016-12-31T23:59:60Z",
            "2017-01-01T00:00:00Z",
            "2016-12-31T23:59:60.0000000009Z",
            "2016-12-31T23:59Z",
            "9999-12-31T23:59:59-23:59",
        ];
        for (i, text) in times.iter().enumerate() {
            let mut entry = test_entry(i as u64, 1);
            entry.timestamp = text.to_string();
            history.append_entry(&entry).unwrap();
        }
        history.rebuild_index().unwrap();
        for _ in 0..2 {
            let seeds =
                |rows: Vec<EvalHistoryEntry>| rows.into_iter().map(|e| e.seed).collect::<Vec<_>>();
            assert_eq!(
                seeds(history.query_recent("test-backend", 6).unwrap()),
                [5, 2, 1, 3, 0, 4]
            );
            assert_eq!(
                seeds(
                    history
                        .query_by_date_range(times[1], times[1], None)
                        .unwrap()
                ),
                [1, 3]
            );
            assert_eq!(
                seeds(
                    history
                        .query_by_date_range(times[5], times[5], None)
                        .unwrap()
                ),
                [5]
            );
            history.sqlite_path = None;
        }
    }

    #[test]
    fn chronological_recent_and_compare() {
        let temp = TempDir::new().unwrap();
        let mut history = EvalHistory::new(temp.path().join("history.jsonl")).unwrap();
        let times = [
            "2026-11-20T00:00:00.000000001+00:00",
            "2026-11-19T19:00:00.000000002-05:00",
            "2026-11-20T00:00:00+00:00",
            "2026-11-20T00:00:00.000000004Z",
            "2026-11-20T01:00:00.000000002+01:00",
            "legacy",
        ];
        for (i, time) in times.iter().enumerate() {
            let mut entry = test_entry(i as u64, 1);
            entry.timestamp = time.to_string();
            history.append_entry(&entry).unwrap();
        }
        let mut other = test_entry(20, 1);
        other.backend = "other".into();
        other.timestamp = "2027-01-01T00:00:00Z".into();
        history.append_entry(&other).unwrap();
        history.rebuild_index().unwrap();

        fn seeds(rows: Vec<EvalHistoryEntry>) -> Vec<u64> {
            rows.into_iter().map(|entry| entry.seed).collect()
        }
        for _ in 0..2 {
            assert!(history.query_recent("test-backend", 0).unwrap().is_empty());
            assert_eq!(
                seeds(history.query_recent("test-backend", 2).unwrap()),
                [3, 1]
            );
            assert_eq!(
                seeds(history.query_recent("test-backend", usize::MAX).unwrap()),
                [3, 1, 4, 0, 2, 5]
            );
            for dataset in [None, Some("test-dataset")] {
                assert_eq!(
                    seeds(
                        history
                            .compare_backends("test-backend", "other", dataset)
                            .unwrap()
                    ),
                    [20, 3, 1, 4, 0, 2, 5]
                );
            }
            history.sqlite_path = None;
        }
    }

    #[test]
    fn regression_windows_do_not_compare_old_and_new_relation_scorers() {
        let dir = TempDir::new().unwrap();
        let history = EvalHistory::new(dir.path().join("history.jsonl")).unwrap();
        let current = super::super::provenance::policy_cohort_key(
            super::super::task_mapping::Task::RelationExtraction,
            super::super::loader::DatasetId::CrossREAI,
            42,
            Some(10),
            true,
            false,
            Default::default(),
        )
        .unwrap();
        assert!(current.contains("anno-relation-document-micro-v1"));
        let old = current.replace(
            "anno-relation-document-micro-v1",
            "anno-eval-primary-score-v1",
        );
        for (i, score) in [0.91, 0.90, 0.89, 0.31, 0.30, 0.29].into_iter().enumerate() {
            let mut entry = test_entry(i as u64, 10);
            entry.task = "RelationExtraction".into();
            entry.timestamp = format!("2026-11-20T00:00:0{i}Z");
            entry.f1 = Some(score);
            entry.policy_cohort_key = Some(if i < 3 { old.clone() } else { current.clone() });
            history.append_entry(&entry).unwrap();
        }
        assert!(history.detect_regressions(6, 0.5).unwrap().is_empty());
        assert!(history
            .detect_regressions_recent(3, 0.8, 6)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn chronological_regression_windows() {
        let temp = TempDir::new().unwrap();
        let history = EvalHistory::new(temp.path().join("history.jsonl")).unwrap();
        for (i, score) in [0.91, 0.90, 0.89, 0.31, 0.30, 0.29].into_iter().enumerate() {
            let mut entry = test_entry(i as u64, 10);
            entry.timestamp = if i < 3 {
                format!("2026-11-20T01:00:00.{i:09}+01:00")
            } else {
                format!("2026-11-19T19:00:00.{i:09}-05:00")
            };
            entry.f1 = Some(score);
            history.append_entry(&entry).unwrap();
        }
        for alerts in [
            history.detect_regressions(6, 0.5).unwrap(),
            history.detect_regressions_recent(3, 0.8, 6).unwrap(),
        ] {
            assert_eq!(alerts.len(), 1);
            assert!((alerts[0].drop - 0.6).abs() < 1e-10);
            assert_eq!(
                alerts[0].split_timestamp,
                "2026-11-19T19:00:00.000000003-05:00"
            );
        }
    }

    #[test]
    fn test_query_recent() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");

        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");

        // Add results with different backends
        for i in 0..10 {
            let result = TaskEvalResult {
                task: crate::eval::task_mapping::Task::NER,
                dataset: crate::eval::loader::DatasetId::WikiGold,
                backend: if i % 2 == 0 {
                    "backend-a".to_string()
                } else {
                    "backend-b".to_string()
                },
                backend_display: None,
                seed: 42,
                success: true,
                error: None,
                metrics: {
                    let mut m = HashMap::new();
                    m.insert("f1".to_string(), 0.8);
                    m
                },
                num_examples: 100,
                duration_ms: Some(1000.0),
                label_shift: None,
                robustness: None,
                stratified: None,
                confidence_intervals: None,
                kb_version: None,
                provenance: crate::eval::task_evaluator::EvalRunProvenance::default(),
            };
            history.append_result(&result).expect("append failed");
        }

        let recent = history.query_recent("backend-a", 3).expect("query failed");
        assert_eq!(recent.len(), 3);
        assert!(recent.iter().all(|e| e.backend == "backend-a"));
    }

    #[test]
    fn test_query_best() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");

        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");

        // Add results with different F1 scores
        for i in 0..5 {
            let result = TaskEvalResult {
                task: crate::eval::task_mapping::Task::NER,
                dataset: crate::eval::loader::DatasetId::WikiGold,
                backend: "test-backend".to_string(),
                backend_display: None,
                seed: 42,
                success: true,
                error: None,
                metrics: {
                    let mut m = HashMap::new();
                    m.insert("f1".to_string(), 0.5 + (i as f64 * 0.1));
                    m
                },
                num_examples: 100,
                duration_ms: Some(1000.0),
                label_shift: None,
                robustness: None,
                stratified: None,
                confidence_intervals: None,
                kb_version: None,
                provenance: crate::eval::task_evaluator::EvalRunProvenance::default(),
            };
            history.append_result(&result).expect("append failed");
        }

        let best = history
            .query_best("test-backend", None, 3)
            .expect("query failed");
        assert_eq!(best.len(), 3);
        // Should be sorted by F1 descending
        assert!(best[0].f1.unwrap() > best[1].f1.unwrap());
        assert!(best[1].f1.unwrap() > best[2].f1.unwrap());
    }

    #[test]
    fn test_backends_and_datasets() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");

        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");

        // Add results with different backends and datasets
        let backends = ["backend-a", "backend-b", "backend-c"];

        for backend in backends.iter() {
            let result = TaskEvalResult {
                task: crate::eval::task_mapping::Task::NER,
                dataset: crate::eval::loader::DatasetId::WikiGold,
                backend: backend.to_string(),
                backend_display: None,
                seed: 42,
                success: true,
                error: None,
                metrics: {
                    let mut m = HashMap::new();
                    m.insert("f1".to_string(), 0.8);
                    m
                },
                num_examples: 100,
                duration_ms: Some(1000.0),
                label_shift: None,
                robustness: None,
                stratified: None,
                confidence_intervals: None,
                kb_version: None,
                provenance: crate::eval::task_evaluator::EvalRunProvenance::default(),
            };
            history.append_result(&result).expect("append failed");
        }

        let backends_list = history.backends().expect("backends failed");
        assert_eq!(backends_list.len(), 3);
        assert!(backends_list.contains(&"backend-a".to_string()));

        let datasets_list = history.datasets().expect("datasets failed");
        assert!(!datasets_list.is_empty());
    }

    #[test]
    fn test_rebuild_index() {
        let temp = TempDir::new().expect("failed to create temp dir");
        let jsonl_path = temp.path().join("history.jsonl");

        let history = EvalHistory::new(&jsonl_path).expect("failed to create history");

        // Add a result
        let result = TaskEvalResult {
            task: crate::eval::task_mapping::Task::NER,
            dataset: crate::eval::loader::DatasetId::WikiGold,
            backend: "test-backend".to_string(),
            backend_display: None,
            seed: 42,
            success: true,
            error: None,
            metrics: {
                let mut m = HashMap::new();
                m.insert("f1".to_string(), 0.85);
                m
            },
            num_examples: 100,
            duration_ms: Some(1000.0),
            label_shift: None,
            robustness: None,
            stratified: None,
            confidence_intervals: None,
            kb_version: None,
            provenance: crate::eval::task_evaluator::EvalRunProvenance::default(),
        };
        history.append_result(&result).expect("append failed");

        // Rebuild index
        history.rebuild_index().expect("rebuild failed");

        // Verify data is still accessible
        let stats = history.stats().expect("stats failed");
        assert_eq!(stats.total_entries, 1);
    }
}
