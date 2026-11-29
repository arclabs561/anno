//! Optional summary of selected exact-match cohorts in a portable paired figure.

use super::{Paired, PairedRow};
use crate::viz::{check_label, escape, integer, lines, wrap};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::io::Read;

/// Portable paired counts with an optional leading comparison table. Plain
/// [`Paired`] inputs retain their original JSON, SVG and HTML formats.
#[derive(Debug, Serialize, Deserialize)]
pub struct PairedFigure {
    /// The same cohort counts used by the detailed chart.
    #[serde(flatten)]
    pub comparison: Paired,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    overview: Option<Overview>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Overview {
    title: String,
    columns: Vec<String>,
    rows: Vec<OverviewRow>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OverviewRow {
    label: String,
    cells: Vec<OverviewCell>,
}

#[derive(Debug, Serialize, Deserialize)]
struct OverviewCell {
    // The publisher must select disjoint reference sets within one cell.
    // A cohort may appear in multiple columns, e.g. all places and unfamiliar places.
    cohorts: Vec<String>,
    reference: u64,
}

pub(super) struct Table<'a> {
    title: &'a str,
    columns: &'a [String],
    rows: Vec<(&'a str, Vec<String>)>,
}

impl From<Paired> for PairedFigure {
    fn from(comparison: Paired) -> Self {
        Self {
            comparison,
            overview: None,
        }
    }
}

impl PairedFigure {
    /// Read the count report and verify every overview cell against its source cohorts.
    pub fn from_json(reader: impl Read) -> Result<Self, String> {
        let figure: Self = serde_json::from_reader(reader)
            .map_err(|e| format!("invalid paired comparison JSON: {e}"))?;
        figure.comparison.validate()?;
        figure.table()?;
        Ok(figure)
    }

    fn table(&self) -> Result<Option<Table<'_>>, String> {
        self.overview
            .as_ref()
            .map(|o| o.table(&self.comparison.rows))
            .transpose()
    }

    /// Serialize the portable figure, including optional overview references.
    pub fn to_json(&self) -> Result<String, String> {
        self.comparison.validate()?;
        self.table()?;
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }

    /// Render the overview and the paired counts as a vector chart.
    pub fn render_svg(&self) -> Result<String, String> {
        self.comparison.svg_with_overview(self.table()?.as_ref())
    }

    /// Render the overview and the detailed accessible tables in an offline page.
    pub fn render_html(&self) -> Result<String, String> {
        self.comparison.html_with_overview(self.table()?.as_ref())
    }
}

impl Overview {
    fn table<'a>(&'a self, cohorts: &[PairedRow]) -> Result<Table<'a>, String> {
        check_label(&self.title, "overview title")?;
        if self.rows.is_empty() || self.columns.is_empty() {
            return Err("overview requires at least one row and column".into());
        }
        for column in &self.columns {
            check_label(column, "overview column")?;
        }
        let mut by_label = BTreeMap::new();
        for row in cohorts {
            by_label
                .entry(row.label.as_str())
                .and_modify(|value| *value = None)
                .or_insert(Some(row));
        }
        let mut rows = Vec::new();
        for row in &self.rows {
            check_label(&row.label, "overview row label")?;
            if row.cells.len() != self.columns.len() {
                return Err(format!(
                    "overview row {} needs one cell per column",
                    row.label
                ));
            }
            let values = row
                .cells
                .iter()
                .map(|c| c.value(&by_label))
                .collect::<Result<_, _>>()?;
            rows.push((row.label.as_str(), values));
        }
        Ok(Table {
            title: &self.title,
            columns: &self.columns,
            rows,
        })
    }
}

impl OverviewCell {
    fn value(&self, by_label: &BTreeMap<&str, Option<&PairedRow>>) -> Result<String, String> {
        let mut used = BTreeSet::new();
        let (mut baseline, mut candidate, mut union) = (0_u128, 0_u128, 0_u128);
        if self.cohorts.is_empty() {
            return Err("overview cell needs at least one source cohort".into());
        }
        for label in &self.cohorts {
            if !used.insert(label) {
                return Err(format!("repeated overview cohort: {label}"));
            }
            let row = by_label
                .get(label.as_str())
                .copied()
                .flatten()
                .ok_or_else(|| format!("unknown or ambiguous overview cohort: {label}"))?;
            baseline += u128::from(row.baseline.correct);
            candidate += u128::from(row.candidate.correct);
            union += u128::from(row.baseline.correct) + u128::from(row.gained);
        }
        if union > u128::from(self.reference) {
            return Err(
                "overview reference count is smaller than the union of exact matches".into(),
            );
        }
        Ok(format!(
            "{} → {} of {}",
            integer(baseline),
            integer(candidate),
            integer(self.reference)
        ))
    }
}

impl Table<'_> {
    pub(super) fn svg(&self, body: &mut String, description: &mut String, y: &mut i32) {
        let title = wrap(self.title, 45);
        lines(body, &title, 18, *y, 24, "cohort");
        *y += title.len() as i32 * 24 + 3;
        write!(description, " {}.", self.title).unwrap();
        // A wide overview continues in blocks on the narrow SVG. Each block
        // repeats its cohort labels and column headings.
        for (block, columns) in self.columns.chunks(2).enumerate() {
            let start = block * 2;
            let mut draw_row = |label: &str, values: &[String], header: bool| {
                // Leave space for wide bold glyphs and grouped u64 counts.
                let cohort = wrap(label, 11);
                let class = if header { "scope" } else { "measure" };
                lines(body, &cohort, 18, *y, 20, class);
                let mut height = cohort.len();
                for (index, value) in values.iter().enumerate() {
                    let width = 376 / columns.len();
                    let parts = wrap(value, width / 10);
                    let x = 126 + (index * width) as i32;
                    lines(
                        body,
                        &parts,
                        x,
                        *y,
                        20,
                        if header { "scope" } else { "score" },
                    );
                    height = height.max(parts.len());
                }
                *y += height as i32 * 20 + 6;
            };
            draw_row("Cohort", columns, true);
            for (label, values) in &self.rows {
                let cells = &values[start..start + columns.len()];
                draw_row(label, cells, false);
                write!(description, " {label}.").unwrap();
                for (column, value) in columns.iter().zip(cells) {
                    write!(description, " {column} {value}.").unwrap();
                }
            }
        }
    }

    pub(super) fn html(&self, page: &mut String) {
        for (block, columns) in self.columns.chunks(2).enumerate() {
            write!(
                page,
                r#"<table><caption>{}</caption><thead><tr><th scope="col">Cohort</th>"#,
                escape(self.title)
            )
            .unwrap();
            for column in columns {
                write!(page, r#"<th scope="col">{}</th>"#, escape(column)).unwrap();
            }
            page.push_str("</tr></thead><tbody>");
            let start = block * 2;
            for (label, values) in &self.rows {
                write!(page, r#"<tr><th scope="row">{}</th>"#, escape(label)).unwrap();
                for value in &values[start..start + columns.len()] {
                    write!(page, "<td>{}</td>", escape(value)).unwrap();
                }
                page.push_str("</tr>");
            }
            page.push_str("</tbody></table>");
        }
    }
}
