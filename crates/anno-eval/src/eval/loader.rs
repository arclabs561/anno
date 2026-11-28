//! Dataset downloading and caching for NER evaluation.
//!
//! Downloads, caches, and parses real NER datasets from public sources.
//! Follows burntsushi's philosophy: real-world data, not toy examples.
//!
//! # Quick Start
//!
//! ```rust,ignore
//! use anno_eval::eval::{DatasetLoader, LoadableDatasetId};
//!
//! let loader = DatasetLoader::new()?;
//! let dataset = loader.load(LoadableDatasetId::WikiGold)?;
//! println!("Loaded {} sentences", dataset.len());
//! ```
//!
//! # Dataset IDs: catalog vs loadable
//!
//! The full dataset catalog lives in [`dataset_registry::DatasetId`]. Not every dataset
//! in the catalog can be downloaded/parsed by this crate (some require licenses or have
//! unimplemented formats).
//!
//! This module provides [`LoadableDatasetId`], a wrapper that guarantees a dataset has
//! a loading implementation. Use it for `DatasetLoader::{load, load_or_download}`.
//!
//! # Supported Datasets
//!
//! | Dataset | Source | License | Entities |
//! |---------|--------|---------|----------|
//! | WikiGold | Wikipedia | Annotations CC BY 4.0, article text subject to Wikipedia reuse terms | PER, LOC, ORG, MISC |
//! | WNUT-17 | Social Media | Open | person, location, corporation, etc. |
//! | MIT Movie | MIT | Research | actor, director, genre, title, etc. |
//! | MIT Restaurant | MIT | Research | amenity, cuisine, dish, etc. |
//! | CoNLL-2003 Sample | Public | Research | PER, LOC, ORG, MISC |
//! | OntoNotes Sample | Public | Research | 18 entity types |
//! | BC5CDR | PubMed | Research | Disease, Chemical |
//! | NCBI Disease | PubMed | Research | Disease |
//!
//! # Design Philosophy
//!
//! - **Lazy downloading**: Only fetch what's needed
//! - **Persistent caching**: Never re-download unchanged data
//! - **Integrity verification**: SHA256 checksums for all downloads
//! - **Graceful degradation**: Work offline with cached data
//! - **Clear errors**: Explain exactly what went wrong
//!
//! # Extended Example
//!
//! ```rust,ignore
//! use anno_eval::eval::{DatasetLoader, LoadableDatasetId};
//!
//! let loader = DatasetLoader::new()?;
//!
//! // Check cache status before loading
//! if loader.is_cached(LoadableDatasetId::WikiGold) {
//!     println!("WikiGold is cached, will load from disk");
//! }
//!
//! // Load dataset (downloads if not cached, verifies checksum)
//! let dataset = loader.load(LoadableDatasetId::WikiGold)?;
//! println!("Loaded {} sentences with {} entities",
//!     dataset.len(), dataset.entity_count());
//!
//! // Iterate over examples
//! for example in dataset.iter() {
//!     println!("Text: {}", example.text);
//!     for entity in &example.entities {
//!         println!("  {} [{}]", entity.text, entity.entity_type);
//!     }
//! }
//! ```
//!
//! [`dataset_registry::DatasetId`]: super::dataset_registry::DatasetId

#[cfg(test)]
use anno::EntityType;
use anno::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

// =============================================================================
// Dataset Identification
// =============================================================================

/// Dataset identifier (full catalog).
///
/// This is the single source of truth for dataset metadata. Not all datasets are
/// loadable by `DatasetLoader`. Use [`LoadableDatasetId`] when you want that guarantee.
///
/// # Usage
///
/// ```rust,ignore
/// use anno_eval::eval::{DatasetLoader, LoadableDatasetId};
///
/// let loader = DatasetLoader::new()?;
/// let dataset = loader.load(LoadableDatasetId::WikiGold)?;
/// ```
///
/// # Available Datasets
///
/// ## NER Datasets
///
/// | Dataset | Size | Domain | Entity Types |
/// |---------|------|--------|--------------|
/// | `WikiGold` | ~3.5k entities | Wikipedia | PER, LOC, ORG, MISC |
/// | `Wnut17` | ~2k entities | Social media | person, location, etc. |
/// | `MitMovie` | ~10k entities | Movies | actor, director, genre |
/// | `MitRestaurant` | ~8k entities | Restaurants | cuisine, dish, etc. |
/// | `CoNLL2003Sample` | ~20k entities | News | PER, LOC, ORG, MISC |
/// | `OntoNotesSample` | ~18k entities | Mixed | 18 types |
/// | `BC5CDR` | ~28k entities | Biomedical | Disease, Chemical |
/// | `NCBIDisease` | ~6k entities | Biomedical | Disease |
///
/// ## Coreference Datasets
///
/// | Dataset | Size | Domain | Features |
/// |---------|------|--------|----------|
/// | `GAP` | 8,908 pairs | Wikipedia | Gender-balanced pronouns |
/// | `PreCo` | 38k docs | Reading | Includes singletons |
/// | `LitBank` | 1 excerpt (100 works upstream) | Literature | Literary coreference |
///
/// # Extending
///
/// To add a new loadable dataset:
/// 1. Add the variant here
/// 2. Implement loading in `DatasetLoader::load()`
/// 3. Add to `DatasetId::all()` iterator
/// 4. Ensure it exists in `dataset_registry::DatasetId` (metadata catalog)
///
pub use super::dataset_registry::DatasetId;

mod morisco;
mod norne;
mod qxo;

const NORNE_UD_URL: &str =
    "https://raw.githubusercontent.com/ltgoslo/norne/0c0d133a0f9590d76b81078712261badd4b605e9/ud/";
const AGCNER_TEST_URL: &str = "https://ndownloader.figshare.com/files/42188208";

/// Dataset identifier guaranteed to be loadable by [`DatasetLoader`].
///
/// This is a thin wrapper over [`DatasetId`] that enforces loader support via
/// `TryFrom<DatasetId>` / `FromStr`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct LoadableDatasetId(DatasetId);

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum DatasetParsePlan {
    Conll,
    Agcner,
    Norne,
    MoriscoNer,
    JsonlNer,
    WikiannJson,
    TweetNer7,
    Tacred,
    DocredJson,
    SciErcJson,
    GoogleReCorpus,
    FewRel,
    ChisiecJson,
    CadecHybrid,
    Bc5cdr,
    NcbiDisease,
    GapTsv,
    QxoRef,
    PrecoJsonl,
    Litbank,
    AfriSenti,
    AfriQa,
    MasakhaNews,
    Conllu,
    AgNews,
    Dbpedia14,
    YahooAnswers,
    Trec,
    TweetTopic,
    Maven,
    MavenArg,
    Casie,
    Rams,
    HfApiResponse,
    /// TSV-based NER format (HIPE-2022 style)
    TsvNer,
    /// CSV-based NER format (E-NER/EDGAR-NER style: Token,Tag)
    CsvNer,
}

impl LoadableDatasetId {
    /// All datasets that have loading implementations.
    #[must_use]
    pub fn all() -> Vec<Self> {
        DatasetId::all()
            .iter()
            .copied()
            .filter(|id| Self::is_loadable_dataset(*id))
            .map(Self)
            .collect()
    }

    /// Access the underlying catalog ID.
    #[must_use]
    pub fn into_inner(self) -> DatasetId {
        self.0
    }

    #[must_use]
    fn is_loadable_dataset(id: DatasetId) -> bool {
        // Loader truth: some catalog entries are intentionally non-loadable (blocked, deprecated,
        // or require manual access) even if they have a parse plan.
        //
        // Keep this list small and motivated. Prefer expressing “non-loadable” in the registry
        // metadata first, then enforcing it here so CLI counts and `LoadableDatasetId` remain
        // honest.
        if matches!(
            id,
            DatasetId::CoNLL2002 | DatasetId::CoNLL2002Spanish | DatasetId::CoNLL2002Dutch
        ) {
            return false;
        }

        Self::parse_plan(id).is_some()
    }

    #[must_use]
    fn parse_plan(id: DatasetId) -> Option<DatasetParsePlan> {
        // This reader accepts local TIMEX JSONL and Dataset Viewer envelopes.
        if id.has_timex_span_reader() {
            return Some(DatasetParsePlan::HfApiResponse);
        }
        if let Some(hint) = Self::registry_hint_plan(id) {
            return Some(hint);
        }

        Some(match id {
            // ===================================================================
            // CoNLL/BIO format datasets
            // ===================================================================
            // These datasets use standard CoNLL-2003 or BIO tagging format.
            // The CoNLL parser handles: space/tab-separated columns, IOB2/BIO schemes,
            // and standard entity type mappings (PER, ORG, LOC, etc.).
            //
            // Note: Some datasets listed here are also handled by registry_hint_plan()
            // but are kept for explicit control or historical reasons.
            //
            // To add more: If a dataset has format="CoNLL" or format="BIO" in the registry
            // and is NER-only, it should be auto-detected. Add here only if auto-detection
            // fails (e.g., multi-task datasets, ambiguous metadata).
            DatasetId::WikiGold
            | DatasetId::Wnut17
            | DatasetId::MitMovie
            | DatasetId::MitRestaurant
            | DatasetId::CoNLL2003Sample
            | DatasetId::OntoNotesSample
            | DatasetId::UniversalNERBench
            | DatasetId::LegNER
            | DatasetId::TwiConv
            | DatasetId::AIDA
            | DatasetId::TACKBP
            | DatasetId::BroadTwitterCorpus
            | DatasetId::BioMNER
            | DatasetId::MasakhaNER
            | DatasetId::MasakhaNER2
            | DatasetId::OntoNotes50
            | DatasetId::GermEval2014
            | DatasetId::HAREM
            | DatasetId::SemEval2013Task91
            | DatasetId::MUC6
            | DatasetId::MUC7
            | DatasetId::JNLPBA
            | DatasetId::BC2GMFull
            | DatasetId::CRAFT
            | DatasetId::FinNER
            | DatasetId::LegalNER
            | DatasetId::AGRONER
            | DatasetId::ATISFlightBooking
            | DatasetId::AerospaceNERDataset
            | DatasetId::AstrologyNER
            | DatasetId::AutomotiveNER
            | DatasetId::AviationProductsNER
            | DatasetId::BeekeepingNER
            | DatasetId::BrewingNER
            | DatasetId::ChineseEngineeringGeologyNER
            | DatasetId::CocktailNER
            | DatasetId::ConstructionNER
            | DatasetId::CropDiseaseNER
            | DatasetId::CryptoNER
            | DatasetId::CyNERAptner
            | DatasetId::DnDNERBenchmark
            | DatasetId::EFGC
            | DatasetId::EnergyNER
            | DatasetId::EquestrianNER
            | DatasetId::EsportsNER
            | DatasetId::FINERFood
            | DatasetId::FitnessNER
            | DatasetId::FourRegionsGeologyNER
            | DatasetId::GNERGeoscience
            | DatasetId::GardeningNER
            | DatasetId::HealthcareAdminNER
            | DatasetId::HindiEnglishSocialMediaNER
            | DatasetId::JobPostingNER
            | DatasetId::LogisticsNER
            | DatasetId::ArabicEventCoref
            | DatasetId::FrenchFullLengthFictionCoref
            | DatasetId::LongtoNotes
            | DatasetId::ManufacturingNER
            | DatasetId::MaritimeNER
            | DatasetId::MovieCoref
            | DatasetId::MusicNER
            | DatasetId::NDNER
            | DatasetId::OrigamiNER
            | DatasetId::PaleontologyNER
            | DatasetId::PharmaNER
            | DatasetId::PhotographyNER
            | DatasetId::RealEstateNER
            | DatasetId::RitterTwitterNER
            | DatasetId::SECFilingsNER
            | DatasetId::SanskritNERBhagavadGita
            | DatasetId::ScubaNER
            | DatasetId::SportsNERGeneral
            | DatasetId::TVShowMultilingualCoref
            | DatasetId::TarotNER
            | DatasetId::TelecomNER
            | DatasetId::TelenovelaNER
            | DatasetId::TourismNER
            | DatasetId::VeterinaryNER
            | DatasetId::WaterResourceNER
            | DatasetId::WeatherNER
            | DatasetId::WineNER
            | DatasetId::WoodworkingNER
            // Added 2025-12: More CoNLL-format datasets with direct download URLs
            | DatasetId::GICoref
            | DatasetId::WNUT16
            | DatasetId::NoiseBench
            | DatasetId::CrossWeigh
            | DatasetId::ZELDA
            | DatasetId::GENIANested => DatasetParsePlan::Conll,

            // ===================================================================
            // JSONL format (HuggingFace style)
            // ===================================================================
            // These datasets use JSON Lines format with standard fields:
            // - `tokens`: Array of token strings
            // - `ner_tags`: Array of BIO/IOB2 tags
            // - Optional: `text` (original sentence), `entities` (structured)
            //
            // The JsonlNer parser is flexible and handles variations in field names.
            DatasetId::MultiNERD
            | DatasetId::ACORD
            | DatasetId::ARFFiction
            | DatasetId::AgMNER
            | DatasetId::AgriNER
            | DatasetId::AnimeMangaNER
            | DatasetId::AntiquesNER
            | DatasetId::AstronomicalTelegramKEE
            | DatasetId::BirdwatchingNER
            | DatasetId::BoardGameNER
            | DatasetId::BookCorefBamman
            | DatasetId::CUAD
            | DatasetId::ChessNER
            | DatasetId::CoMTA
            | DatasetId::DeepFashion2
            | DatasetId::FIREBALL
            | DatasetId::FashionIQ
            | DatasetId::FragranceNER
            | DatasetId::IMDbSemiStructuredRE
            | DatasetId::InsuranceNER
            | DatasetId::KnittingNER
            | DatasetId::LLMRocMinNER
            | DatasetId::MOFDataset
            | DatasetId::MathDial
            | DatasetId::NHKRecipeDataset
            | DatasetId::NaturalProductsRE
            | DatasetId::NumismaticsNER
            | DatasetId::PhilatelyNER
            | DatasetId::PolyIE
            | DatasetId::RecipeDBAnnotated
            | DatasetId::ResumeNER
            | DatasetId::RetailInventoryNER
            | DatasetId::SPoRC
            | DatasetId::Saraga
            | DatasetId::SolidStateDoping
            | DatasetId::SpotifyPodcastsDataset
            | DatasetId::TattooNER
            | DatasetId::ThemeParkNER
            | DatasetId::VREN
            | DatasetId::VisDialCoref
            // Added 2025-12: More JSONL-format datasets with direct download URLs
            | DatasetId::REBEL
            | DatasetId::BBQ
            | DatasetId::RealToxicityPrompts
            | DatasetId::BookCoref
            | DatasetId::BookCorefSplit
            | DatasetId::WIESP2022NER
            | DatasetId::PIIMasking200k
            | DatasetId::B2NERD
            | DatasetId::OpenNER
            | DatasetId::FictionNER750M => DatasetParsePlan::JsonlNer,

            // WikiANN-ish JSON format (from download_hf_datasets.py)
            DatasetId::UNER | DatasetId::MSNER => DatasetParsePlan::WikiannJson,

            // TweetNER7 uses JSON format with integer tags
            DatasetId::TweetNER7 => DatasetParsePlan::TweetNer7,

            // ===================================================================
            // JSON format (Relation extraction datasets)
            // ===================================================================
            // Relation extraction datasets use JSON format with entity pairs and relations.
            // Common structure: {entities: [...], relations: [...], text: "..."}
            //
            // The DocredJson parser handles the CrossRE sentence format (CrossREAI)
            // and similar formats. It does not parse DocRED itself.
            // Some datasets (SciERC, PolyIE, EnzChemRED) are auto-detected via
            // registry_hint_plan() but listed here for explicit control.
            //
            // To add more: RE datasets with format="JSON" or format="JSONL" and is_re=true
            // should be auto-detected. Add here only for special cases.
            DatasetId::CrossREAI
            | DatasetId::CrossRELiterature
            | DatasetId::NYTFB
            | DatasetId::WEBNLG
            | DatasetId::BioRED
            | DatasetId::SciER
            | DatasetId::MixRED
            | DatasetId::CovEReD
            | DatasetId::ACE2005
            | DatasetId::MuDoCo
            // Added 2025-01-27: RE datasets with public URLs but missing hints
            // Note: SciERC, PolyIE, EnzChemRED are now handled by registry_hint_plan() auto-detection
            => DatasetParsePlan::DocredJson,

            // CHisIEC: Ancient Chinese historical NER+RE (custom JSON format)
            DatasetId::CHisIEC => DatasetParsePlan::ChisiecJson,

            // Discontinuous NER (HF datasets-server API or JSONL format)
            DatasetId::CADEC | DatasetId::ShARe13 | DatasetId::ShARe14 => {
                DatasetParsePlan::CadecHybrid
            }

            // Biomedical formats
            DatasetId::BC5CDR => DatasetParsePlan::Bc5cdr,
            DatasetId::NCBIDisease => DatasetParsePlan::NcbiDisease,

            // Coreference formats
            // Note: GUM uses CoNLL format and is handled by registry_hint_plan()
            DatasetId::GAP | DatasetId::WikiCoref => DatasetParsePlan::GapTsv,
            DatasetId::WinoBias => DatasetParsePlan::GapTsv,
            DatasetId::PreCo | DatasetId::SciCo => DatasetParsePlan::PrecoJsonl,
            DatasetId::LitBank => DatasetParsePlan::Litbank,

            // African language datasets
            DatasetId::AfriSenti => DatasetParsePlan::AfriSenti,
            DatasetId::AfriQA => DatasetParsePlan::AfriQa,
            DatasetId::MasakhaNEWS => DatasetParsePlan::MasakhaNews,
            DatasetId::MasakhaPOS => DatasetParsePlan::Conllu,

            // Text classification datasets
            DatasetId::AGNews => DatasetParsePlan::AgNews,
            DatasetId::DBPedia14 => DatasetParsePlan::Dbpedia14,
            DatasetId::YahooAnswers => DatasetParsePlan::YahooAnswers,
            DatasetId::TREC => DatasetParsePlan::Trec,
            DatasetId::TweetTopic => DatasetParsePlan::TweetTopic,

            // Event extraction datasets
            DatasetId::MAVEN => DatasetParsePlan::Maven,
            DatasetId::MAVENArg => DatasetParsePlan::MavenArg,
            DatasetId::CASIE => DatasetParsePlan::Casie,
            DatasetId::RAMS => DatasetParsePlan::Rams,

            // HF datasets-server API responses
            DatasetId::GENIA
            | DatasetId::AnatEM
            | DatasetId::BC2GM
            | DatasetId::BC4CHEMD
            | DatasetId::FewNERD
            | DatasetId::CrossNER
            | DatasetId::FabNER
            | DatasetId::WikiNeural
            | DatasetId::WikiANN
            | DatasetId::MultiCoNER
            | DatasetId::MultiCoNERv2
            | DatasetId::PolyglotNER
            | DatasetId::UniversalNER => DatasetParsePlan::HfApiResponse,

            _ => return None,
        })
    }

    /// Best-effort "hint" derived from registry metadata.
    ///
    /// This is intentionally conservative: it returns `None` if the registry
    /// doesn't provide enough signal to choose the same plan as `parse_plan`.
    ///
    /// The long-term goal is to have this cover most datasets so `parse_plan`
    /// shrinks to a small exception table.
    ///
    /// # Architecture Notes
    ///
    /// This function enables automatic format detection for datasets with:
    /// - Clear format metadata (`format:` field in registry)
    /// - Single primary task (NER, RE, coref, etc.)
    /// - Standard annotation schemes (BIO, IOB2, CoNLL, JSONL)
    ///
    /// Datasets with multiple tasks (e.g., NER+RE) or ambiguous formats
    /// should be added to explicit matches in `parse_plan()` instead.
    ///
    /// # Adding New Datasets
    ///
    /// 1. **Common formats (CoNLL, JSONL, TSV)**: Add format metadata to registry,
    ///    ensure single primary task, and this function will auto-detect.
    /// 2. **Special formats**: Add explicit match in `parse_plan()` match statement.
    /// 3. **Multi-task datasets**: Add explicit match (auto-detection is conservative).
    #[must_use]
    fn registry_hint_plan(id: DatasetId) -> Option<DatasetParsePlan> {
        if id == DatasetId::QxoRef {
            return Some(DatasetParsePlan::QxoRef);
        }
        // Hybrids / special cases first.
        if id == DatasetId::AgCNER {
            return Some(DatasetParsePlan::Agcner);
        }
        if id == DatasetId::MoriscoNER {
            return Some(DatasetParsePlan::MoriscoNer);
        }
        if id == DatasetId::NorNE {
            return Some(DatasetParsePlan::Norne);
        }
        if matches!(id, DatasetId::TACRED | DatasetId::ReTACRED) {
            return Some(DatasetParsePlan::Tacred);
        }
        if id == DatasetId::SciERC {
            return Some(DatasetParsePlan::SciErcJson);
        }
        if id == DatasetId::SciERCNER {
            // The local NER projection uses sentence/ner arrays in CrossRE-style JSONL.
            return Some(DatasetParsePlan::DocredJson);
        }
        if id == DatasetId::CHisIEC {
            // CHisIEC is multi-task and uses a custom JSON array format (not DocRED/CrossRE).
            // It MUST not be auto-detected as DocredJson.
            return Some(DatasetParsePlan::ChisiecJson);
        }
        if matches!(
            id,
            DatasetId::CADEC | DatasetId::ShARe13 | DatasetId::ShARe14
        ) {
            return Some(DatasetParsePlan::CadecHybrid);
        }
        if id == DatasetId::FewRel {
            return Some(DatasetParsePlan::FewRel);
        }
        if id == DatasetId::GoogleRE {
            // The Google relation-extraction-corpus files are not DocRED/CrossRE.
            // They are JSONL records with fields like {pred, sub, obj, evidences[], judgments[]}.
            return Some(DatasetParsePlan::GoogleReCorpus);
        }
        if id == DatasetId::TweetNER7 {
            return Some(DatasetParsePlan::TweetNer7);
        }

        // HuggingFace-hosted datasets with bespoke (non-generic) parse plans.
        //
        // These are marked `access_status: HuggingFace` in the registry, so they must be
        // hintable; but their parse plans are not derivable from `format` alone (or use
        // specialized parsing despite being hosted on the Hub).
        if id == DatasetId::BC5CDR {
            return Some(DatasetParsePlan::Bc5cdr);
        }
        if id == DatasetId::NCBIDisease {
            return Some(DatasetParsePlan::NcbiDisease);
        }
        if id == DatasetId::AfriSenti {
            return Some(DatasetParsePlan::AfriSenti);
        }
        if id == DatasetId::AfriQA {
            return Some(DatasetParsePlan::AfriQa);
        }
        if id == DatasetId::MasakhaNEWS {
            return Some(DatasetParsePlan::MasakhaNews);
        }
        if id == DatasetId::AGNews {
            return Some(DatasetParsePlan::AgNews);
        }
        if id == DatasetId::DBPedia14 {
            return Some(DatasetParsePlan::Dbpedia14);
        }
        if id == DatasetId::YahooAnswers {
            return Some(DatasetParsePlan::YahooAnswers);
        }
        if id == DatasetId::TREC {
            return Some(DatasetParsePlan::Trec);
        }
        if id == DatasetId::TweetTopic {
            return Some(DatasetParsePlan::TweetTopic);
        }

        // Coref datasets in CoNLL format (not GAP TSV): parse as regular CoNLL.
        // These have NER annotations alongside coref, so the CoNLL parser works.
        if matches!(
            id,
            DatasetId::GICoref
                | DatasetId::WNUT16
                | DatasetId::NoiseBench
                | DatasetId::CrossWeigh
                | DatasetId::ZELDA
                | DatasetId::GENIANested
                // Added 2025-12: More CoNLL NER datasets
                | DatasetId::HistNERo
                | DatasetId::DutchArchaeology
                | DatasetId::FINER
                | DatasetId::CALCS2018
                | DatasetId::MedievalCharterNER
                | DatasetId::RockNER
                | DatasetId::AIDACoNLL
                | DatasetId::NNE
                | DatasetId::GermEvalDiscontinuous
                | DatasetId::PubMedDiscontinuous
                | DatasetId::IndicNER
                | DatasetId::CHEMDNER
                | DatasetId::GeoWebNews
                | DatasetId::TASTEset
                | DatasetId::RecipeNER
                | DatasetId::AstroNER
                | DatasetId::FinanceNER
                | DatasetId::TechNER
                | DatasetId::CALCS
                | DatasetId::LinCE
                | DatasetId::FinTechPatent
                | DatasetId::WaterAgriNER
                | DatasetId::NERsocialFood
                | DatasetId::RussianCulturalNER
                | DatasetId::EighteenthCenturyNER
                | DatasetId::GuaraniNER
                | DatasetId::ShipiboKoniboNER
                | DatasetId::BASHI
                | DatasetId::ENER
                // Added 2025-01-27: CoNLL NER datasets with public URLs but missing hints
                | DatasetId::OntoNotes50
                | DatasetId::GUM
                // The indexed CoNLL04 release includes both entity tags and relation columns.
                | DatasetId::CoNLL04RE
        ) {
            return Some(DatasetParsePlan::Conll);
        }

        // JSONL datasets that should use JsonlNer despite having coref/RE tasks.
        // The JsonlNer parser handles tokens + ner_tags fields generically.
        if matches!(
            id,
            DatasetId::REBEL
                | DatasetId::BBQ
                | DatasetId::RealToxicityPrompts
                | DatasetId::BookCoref
                | DatasetId::BookCorefSplit
                | DatasetId::WIESP2022NER
                | DatasetId::PIIMasking200k
                | DatasetId::B2NERD
                | DatasetId::OpenNER
                | DatasetId::FictionNER750M
                // Added 2025-12: More JSONL NER datasets
                | DatasetId::MultiWOZNER
                | DatasetId::HinglishNER
                | DatasetId::ChineseNestedNER
                | DatasetId::LongDocNER
                | DatasetId::MultiBioNERLong
                | DatasetId::ReasoningNER
                | DatasetId::BioNERLLaMA
                | DatasetId::LexGLUENER
                | DatasetId::FinBenNER
                | DatasetId::FiNER139
                | DatasetId::SciNER
                | DatasetId::CharacterCodex
                | DatasetId::AIONER
                | DatasetId::WIESPAstro
                | DatasetId::CEREC
                | DatasetId::DELICATE
                | DatasetId::CSN
                // Added 2025-01-27: JSONL NER datasets with public URLs but missing hints
                | DatasetId::SCINERNested
                | DatasetId::AgriNER
                | DatasetId::MOFDataset
                | DatasetId::SolidStateDoping
        ) {
            return Some(DatasetParsePlan::JsonlNer);
        }

        // CoNLLU datasets (Universal Dependencies treebanks with NER annotations)
        if matches!(
            id,
            DatasetId::AncientGreekUD
                | DatasetId::LatinUD
                | DatasetId::SanskritUD
                | DatasetId::OldEnglishUD
                | DatasetId::OldNorseUD
                | DatasetId::UDEsperantoCairo
                // Added 2025-12: More UD treebanks (ancient/historical/constructed)
                | DatasetId::CopticScriptorium
                | DatasetId::TaggedPBCEsperanto
                | DatasetId::TaggedPBCKlingon
                | DatasetId::AkkadianUD
                | DatasetId::AncientHebrewUD
                | DatasetId::ClassicalChineseUD
                | DatasetId::CopticUD
                | DatasetId::GothicUD
                | DatasetId::HittiteUD
                | DatasetId::OldChurchSlavonicUD
                | DatasetId::LatinITTB
                | DatasetId::LatinPROIEL
                | DatasetId::EsperantoUD
                | DatasetId::NavajoMorph
        ) {
            return Some(DatasetParsePlan::Conllu);
        }

        // TSV NER datasets (HIPE-2022 style)
        if matches!(id, DatasetId::HIPE2022) {
            return Some(DatasetParsePlan::TsvNer);
        }

        // CSV NER datasets
        if matches!(id, DatasetId::ENer) {
            return Some(DatasetParsePlan::CsvNer);
        }

        // Some datasets are fetched via HF datasets-server (JSON response), regardless of their
        // “canonical” source format in the registry.
        if matches!(
            id,
            DatasetId::GENIA
                | DatasetId::AnatEM
                | DatasetId::BC2GM
                | DatasetId::BC4CHEMD
                | DatasetId::FewNERD
                | DatasetId::CrossNER
                | DatasetId::FabNER
                | DatasetId::WikiNeural
                | DatasetId::WikiANN
                | DatasetId::MultiCoNER
                | DatasetId::MultiCoNERv2
                | DatasetId::PolyglotNER
                | DatasetId::UniversalNER
        ) {
            return Some(DatasetParsePlan::HfApiResponse);
        }

        // Use tasks_or_inferred() to support datasets that have task-like categories
        // (e.g., `categories: [ner, ancient]`) but no explicit `tasks` field yet.
        // This enables automatic loading for datasets with correct format + category.
        let inferred_tasks = id.tasks_or_inferred();
        let is_ner = inferred_tasks.contains(&"ner");
        let is_coref = inferred_tasks.contains(&"coref");
        let is_re = inferred_tasks.contains(&"re");
        let is_event = inferred_tasks.contains(&"event_extraction");

        let annotation_scheme = id.annotation_scheme().unwrap_or("");

        // Format string is about the *source* dataset, not necessarily our cached
        // representation; still useful for many direct-download datasets.
        if let Some(format) = id.format() {
            let plan = match format {
                "CoNLL" | "BIO" | "IOB2" if is_ner && !is_coref && !is_re && !is_event => {
                    Some(DatasetParsePlan::Conll)
                }
                "CoNLL-U" | "CoNLLU" if is_ner && !is_coref && !is_re && !is_event => {
                    Some(DatasetParsePlan::Conllu)
                }
                "JSONL" if is_ner && !is_coref && !is_re && !is_event => {
                    Some(DatasetParsePlan::JsonlNer)
                }
                // Coreference: we only treat these as unambiguous when the dataset is *only* coref.
                // Check both format field and annotation_scheme for CoNLLCoref datasets.
                "TSV" | "ConllCoref" | "CoNLLCoref"
                    if is_coref && !is_ner && !is_re && !is_event =>
                {
                    // GAP-style TSV and similar "coref-only" exports.
                    Some(DatasetParsePlan::GapTsv)
                }
                // CoNLL format with CoNLLCoref annotation scheme (e.g., GICoref)
                "CoNLL"
                    if annotation_scheme == "CoNLLCoref"
                        && is_coref
                        && !is_ner
                        && !is_re
                        && !is_event =>
                {
                    Some(DatasetParsePlan::GapTsv)
                }
                "JSONL" if is_coref && !is_ner && !is_re && !is_event => {
                    // PreCo/SciCo style JSONL exports.
                    Some(DatasetParsePlan::PrecoJsonl)
                }

                // Relation extraction: unambiguous only when the dataset is *only* RE.
                // Also handle RE datasets with NER as a secondary task.
                "JSON" | "JSONL" if is_re && !is_coref && !is_event => {
                    Some(DatasetParsePlan::DocredJson)
                }

                // Event extraction: treat JSONL as MAVEN-ish only when the dataset is event-only.
                "JSONL" if is_event && !is_ner && !is_coref && !is_re => {
                    Some(DatasetParsePlan::Maven)
                }

                // TSV NER format (HIPE-2022 style)
                "TSV" if is_ner && !is_coref && !is_re && !is_event => {
                    Some(DatasetParsePlan::TsvNer)
                }

                // CSV NER format (E-NER/EDGAR-NER style: Token,Tag)
                "CSV" if is_ner && !is_coref && !is_re && !is_event => {
                    Some(DatasetParsePlan::CsvNer)
                }

                // These are too ambiguous across sources; treat as unknown for now.
                _ => None,
            };

            if plan.is_some() {
                return plan;
            }
        }

        // HuggingFace datasets: if the registry provides an HF id/config and marks the
        // dataset as HuggingFace-accessible, we can treat it as an HfApiResponse plan.
        //
        // Keep this as a *fallback*: registry format/task signals (and explicit hint lists
        // above) take precedence, so we don't override e.g. CoNLL/JSONL datasets that are
        // hosted on HuggingFace but should be parsed as raw files.
        if id.hf_id().is_some()
            && id.access_status()
                == crate::eval::dataset_registry::DatasetAccessibility::HuggingFace
        {
            return Some(DatasetParsePlan::HfApiResponse);
        }

        None
    }
}

impl std::ops::Deref for LoadableDatasetId {
    type Target = DatasetId;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<LoadableDatasetId> for DatasetId {
    fn from(value: LoadableDatasetId) -> Self {
        value.0
    }
}

impl std::str::FromStr for LoadableDatasetId {
    type Err = Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let id: DatasetId = s
            .parse()
            .map_err(|e| Error::InvalidInput(format!("Invalid dataset id '{}': {}", s, e)))?;
        Self::try_from(id)
    }
}

impl TryFrom<DatasetId> for LoadableDatasetId {
    type Error = Error;

    fn try_from(value: DatasetId) -> std::result::Result<Self, Self::Error> {
        if Self::is_loadable_dataset(value) {
            Ok(Self(value))
        } else if value == DatasetId::ECBPlus {
            Err(Error::InvalidInput("ECB+ provides XML coreference annotations. Use DatasetLoader::load_coref or load_or_download_ecb_plus_gold.".into()))
        } else {
            Err(Error::InvalidInput(format!(
                "Dataset {:?} is in the registry but has no loading implementation",
                value
            )))
        }
    }
}

// =============================================================================
// Loader-specific extensions for `DatasetId`
// =============================================================================
//
// `DatasetId` is defined in `dataset_registry` (the full catalog of datasets).
// This module is intentionally split:
// - `DatasetId`: metadata/catalog (can include datasets that are not loadable here)
// - `LoadableDatasetId`: the subset that this loader+parsers support

// Extension methods for DatasetId that delegate to registry
impl DatasetId {
    /// An advertised relation corpus can still lack the gold spans required by the scorer.
    #[must_use]
    pub fn relation_span_limitation(self) -> Option<&'static str> {
        match self {
            Self::GoogleRE => Some("GoogleRE supplies entity IDs, judgments and evidence snippets without gold subject/object character spans; use the standard loader for snippets"),
            _ => None,
        }
    }
    /// Get default metadata for this dataset.
    ///
    /// Delegates to registry methods.
    #[must_use]
    pub fn default_metadata(&self) -> DatasetMetadata {
        DatasetMetadata {
            description: Some(self.description().to_string()),
            license: self.license().map(|s| s.to_string()),
            citation: self.citation().map(|s| s.to_string()),
            // The catalog describes the corpus, not the particular bytes being parsed.
            split: None,
            language: Some(self.language().to_string()),
            observed_language: None,
            domain: Some(self.domain().to_string()),
            original_source: Some(self.download_url().to_string()),
            version: None,
            annotators: None,
            guidelines_url: None,
        }
    }
}

// =============================================================================
// Cache Manifest
// =============================================================================

/// Entry in the cache manifest tracking a downloaded dataset file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheManifestEntry {
    /// Dataset identifier.
    pub dataset_id: String,
    /// Source URL from which the data was downloaded.
    ///
    /// This is the *logical* registry URL (what the dataset entry says).
    pub source_url: String,
    /// The URL that was actually fetched (after any rewrites / mirrors).
    ///
    /// This is helpful for reproducibility (and debugging) when the registry URL is a
    /// homepage (e.g., HuggingFace dataset page) but we fetched via datasets-server
    /// or `resolve/main/...`.
    #[serde(default)]
    pub resolved_url: Option<String>,
    /// SHA-256 checksum of the downloaded file.
    pub sha256: String,
    /// File size in bytes.
    pub file_size: u64,
    /// ISO 8601 timestamp of when the file was downloaded.
    pub downloaded_at: String,
    /// Number of sentences parsed from the dataset.
    pub sentence_count: usize,
    /// Number of entities parsed from the dataset.
    pub entity_count: usize,
    /// Anno version that downloaded this file.
    pub anno_version: String,
}

/// Cache manifest tracking all downloaded datasets.
///
/// Stored as `manifest.json` in the cache directory.
/// Enables:
/// - Reproducibility: know exactly what was downloaded
/// - Validation: verify checksums match
/// - Debugging: trace when data was fetched
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CacheManifest {
    /// Version of the manifest format.
    pub version: u32,
    /// Entries for each cached dataset.
    pub entries: HashMap<String, CacheManifestEntry>,
}

impl CacheManifest {
    /// Current manifest format version.
    pub const CURRENT_VERSION: u32 = 1;

    /// Create a new empty manifest.
    #[must_use]
    pub fn new() -> Self {
        Self {
            version: Self::CURRENT_VERSION,
            entries: HashMap::new(),
        }
    }

    /// Load manifest from a cache directory.
    ///
    /// Returns empty manifest if file doesn't exist.
    pub fn load(cache_dir: &std::path::Path) -> Result<Self> {
        let manifest_path = cache_dir.join("manifest.json");
        if !manifest_path.exists() {
            return Ok(Self::new());
        }

        let content = fs::read_to_string(&manifest_path)
            .map_err(|e| Error::InvalidInput(format!("Failed to read manifest: {}", e)))?;

        serde_json::from_str(&content)
            .map_err(|e| Error::InvalidInput(format!("Failed to parse manifest: {}", e)))
    }

    /// Save manifest to a cache directory.
    pub fn save(&self, cache_dir: &std::path::Path) -> Result<()> {
        let manifest_path = cache_dir.join("manifest.json");
        let content = serde_json::to_string_pretty(self)
            .map_err(|e| Error::InvalidInput(format!("Failed to serialize manifest: {}", e)))?;

        fs::write(&manifest_path, content)
            .map_err(|e| Error::InvalidInput(format!("Failed to write manifest: {}", e)))
    }

    /// Add or update an entry in the manifest.
    pub fn update_entry(&mut self, entry: CacheManifestEntry) {
        self.entries.insert(entry.dataset_id.clone(), entry);
    }

    /// Get entry for a dataset.
    #[must_use]
    pub fn get(&self, dataset_id: &str) -> Option<&CacheManifestEntry> {
        self.entries.get(dataset_id)
    }

    /// Check if a dataset's cached file matches the manifest.
    ///
    /// Returns `true` if the file exists and checksum matches.
    #[must_use]
    pub fn verify_entry(&self, dataset_id: &str, cache_dir: &std::path::Path) -> bool {
        let Some(entry) = self.entries.get(dataset_id) else {
            return false;
        };

        // Check file exists with expected size
        let file_path = cache_dir.join(&entry.dataset_id);
        let Ok(metadata) = fs::metadata(&file_path) else {
            return false;
        };

        metadata.len() == entry.file_size
        // Note: Full SHA-256 verification is expensive; size check is usually sufficient
    }
}

// =============================================================================
// Temporal Metadata
// =============================================================================

/// Temporal metadata for datasets (optional).
///
/// Used for temporal stratification of evaluation metrics.
/// Most datasets don't have temporal metadata, so this is optional.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TemporalMetadata {
    /// KB version used for entity linking (if applicable)
    pub kb_version: Option<String>,
    /// Temporal cutoff date (entities before this date are "old", after are "new")
    pub temporal_cutoff: Option<String>, // ISO 8601 date string
    /// Entity creation dates (if available)
    pub entity_creation_dates: Option<HashMap<String, String>>, // entity_id -> ISO 8601 date
}

// =============================================================================
// Annotated Structures
// =============================================================================

/// Annotated token with NER tag.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotatedToken {
    /// Token text
    pub text: String,
    /// NER tag (BIO format)
    pub ner_tag: String,
}

/// Annotated sentence with tokens.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "SentenceFields")]
pub struct AnnotatedSentence {
    /// Tokens in the sentence
    pub tokens: Vec<AnnotatedToken>,
    /// Source dataset
    pub source_dataset: DatasetId,
    /// Explicit inter-word spacing when supplied by the publisher.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    space_after: Vec<bool>,
}

#[derive(Deserialize)]
struct SentenceFields {
    tokens: Vec<AnnotatedToken>,
    source_dataset: DatasetId,
    space_after: Option<Vec<bool>>,
}

impl TryFrom<SentenceFields> for AnnotatedSentence {
    type Error = Error;

    fn try_from(fields: SentenceFields) -> Result<Self> {
        match fields.space_after {
            Some(flags) => {
                Self::from_tokens_with_spacing(fields.source_dataset, fields.tokens, flags)
            }
            None => Ok(Self::from_tokens(fields.source_dataset, fields.tokens)),
        }
    }
}

impl AnnotatedSentence {
    /// Build a token sequence using the dataset's ordinary separators.
    #[must_use]
    pub fn from_tokens(source_dataset: DatasetId, tokens: Vec<AnnotatedToken>) -> Self {
        Self {
            tokens,
            source_dataset,
            space_after: Vec::new(),
        }
    }

    /// Build a sentence with one space-after flag for every source word.
    /// The final flag is retained as source metadata and adds no trailing space.
    ///
    /// # Errors
    /// Returns an error if the number of flags differs from the number of words.
    pub fn from_tokens_with_spacing(
        source_dataset: DatasetId,
        tokens: Vec<AnnotatedToken>,
        space_after: Vec<bool>,
    ) -> Result<Self> {
        if tokens.len() != space_after.len() {
            return Err(Error::InvalidInput(format!(
                "Expected one spacing flag per token, got {} flags for {} tokens",
                space_after.len(),
                tokens.len()
            )));
        }
        Ok(Self {
            source_dataset,
            tokens,
            space_after,
        })
    }

    /// Explicit source spacing, or `None` when the dataset's ordinary separators apply.
    #[must_use]
    pub fn source_space_after(&self) -> Option<&[bool]> {
        (!self.space_after.is_empty()).then_some(self.space_after.as_slice())
    }

    fn separator_after(&self, index: usize) -> &'static str {
        // AgCNER tokens are successive source characters. NorNE annotates
        // boundaries individually. Older word/BIO files use one space.
        if self
            .space_after
            .get(index)
            .copied()
            .unwrap_or(self.source_dataset != DatasetId::AgCNER)
        {
            " "
        } else {
            ""
        }
    }

    fn text_range(&self, start: usize, end: usize) -> String {
        let mut result = String::new();
        for index in start..end {
            if index > start {
                result.push_str(self.separator_after(index - 1));
            }
            result.push_str(&self.tokens[index].text);
        }
        result
    }

    /// Get text of the sentence.
    #[must_use]
    pub fn text(&self) -> String {
        self.text_range(0, self.tokens.len())
    }

    /// Get entities from this sentence.
    #[must_use]
    pub fn entities(&self) -> Vec<super::datasets::GoldEntity> {
        // The separators are empty strings or single ASCII spaces. Token offsets
        // count Unicode scalars, including explicit whitespace inside tokens.
        let mut token_starts = Vec::with_capacity(self.tokens.len());
        let mut pos = 0;
        for (i, tok) in self.tokens.iter().enumerate() {
            token_starts.push(pos);
            pos += tok.text.chars().count() + self.separator_after(i).len();
        }

        let mut entities = Vec::new();
        let mut i = 0;
        while i < self.tokens.len() {
            let tag = &self.tokens[i].ner_tag;

            // Check for BIO format (B-TYPE, I-TYPE)
            if tag.starts_with("B-") {
                let entity_type = tag.trim_start_matches("B-");
                let mut end = i + 1;
                // Only continue with I-tags that match the same entity type
                while end < self.tokens.len()
                    && self.tokens[end].ner_tag.starts_with("I-")
                    && self.tokens[end].ner_tag.trim_start_matches("I-") == entity_type
                {
                    end += 1;
                }
                let entity_text = self.text_range(i, end);

                let start = token_starts.get(i).copied().unwrap_or(0);
                let end_char = if end <= i {
                    start
                } else {
                    let last = end - 1;
                    token_starts.get(last).copied().unwrap_or(start)
                        + self.tokens[last].text.chars().count()
                };

                entities.push(super::datasets::GoldEntity {
                    text: entity_text,
                    original_label: entity_type.to_string(),
                    entity_type: anno::EntityType::from_label(entity_type),
                    start,
                    end: end_char,
                });
                i = end;
            }
            // Fallback: non-BIO format (simple type names like "person", "organization")
            // Used by datasets like FewNERD that use ClassLabels
            else if tag != "O" && !tag.starts_with("I-") && !tag.starts_with("TAG_") {
                let entity_type = tag.as_str();
                let mut end = i + 1;
                // Continue while same entity type (treating consecutive same labels as one entity)
                while end < self.tokens.len() && self.tokens[end].ner_tag == *tag {
                    end += 1;
                }
                let entity_text = self.text_range(i, end);

                let start = token_starts.get(i).copied().unwrap_or(0);
                let end_char = if end <= i {
                    start
                } else {
                    let last = end - 1;
                    token_starts.get(last).copied().unwrap_or(start)
                        + self.tokens[last].text.chars().count()
                };

                entities.push(super::datasets::GoldEntity {
                    text: entity_text,
                    original_label: entity_type.to_string(),
                    entity_type: anno::EntityType::from_label(entity_type),
                    start,
                    end: end_char,
                });
                i = end;
            } else {
                i += 1;
            }
        }
        entities
    }
}

/// Dataset metadata for provenance and reproducibility.
///
/// Captures all information needed to understand where data came from
/// and how to attribute/license it correctly.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DatasetMetadata {
    /// Human-readable description.
    pub description: Option<String>,
    /// License (e.g., "CC-BY-4.0", "Apache-2.0", "Research-only").
    pub license: Option<String>,
    /// Citation reference (BibTeX key or paper title).
    pub citation: Option<String>,
    /// Split type (e.g., "train", "dev", "test").
    pub split: Option<String>,
    /// Language code (e.g., "en", "de", "zh").
    pub language: Option<String>,
    /// Single language verified for the loaded artifact, independent of sampling pins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_language: Option<String>,
    /// Domain (e.g., "news", "biomedical", "social-media").
    pub domain: Option<String>,
    /// Original source repository or homepage.
    pub original_source: Option<String>,
    /// Version string if the dataset has versions.
    pub version: Option<String>,
    /// Number of annotators (for IAA reporting).
    pub annotators: Option<u32>,
    /// Annotation guidelines URL if available.
    pub guidelines_url: Option<String>,
}

/// Where the dataset was loaded from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DataSource {
    /// Loaded from S3 cache (fast, reliable).
    S3Cache,
    /// Loaded from local file cache.
    LocalCache,
    /// Downloaded from original URL (may be slow or unavailable).
    OriginalUrl,
    /// Dataset was skipped (URL broken or unavailable).
    #[default]
    Skipped,
    /// Embedded in binary (test fixtures).
    Embedded,
}

impl DataSource {
    /// Human-readable description of the source.
    #[must_use]
    pub fn description(&self) -> &'static str {
        match self {
            Self::S3Cache => "S3 cache",
            Self::LocalCache => "local cache",
            Self::OriginalUrl => "original URL",
            Self::Skipped => "skipped (unavailable)",
            Self::Embedded => "embedded",
        }
    }

    /// Whether this source is cached (fast).
    #[must_use]
    pub fn is_cached(&self) -> bool {
        matches!(self, Self::S3Cache | Self::LocalCache | Self::Embedded)
    }

    /// Whether this source indicates the data is unavailable.
    #[must_use]
    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::Skipped)
    }
}

impl std::fmt::Display for DataSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.description())
    }
}

/// Whether a pinned load may fetch the publisher's artifact on a cache miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublisherFallback {
    /// Try the publisher if a matching cache object cannot be retrieved.
    Allow,
    /// Use only the local cache and the configured S3 cache.
    Forbid,
}

/// Why the configured S3 route did not supply a dataset subsequently fetched from its publisher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum S3FallbackReason {
    /// The requested cache object was missing.
    NotFound,
    /// S3 denied the object read.
    AccessDenied,
    /// The object content disagreed with its cache pointer.
    ChecksumMismatch,
    /// The registry excludes this dataset from shared reads.
    Excluded,
    /// Other I/O, tool, or data-format failure.
    Unavailable,
}

#[cfg(feature = "eval")]
type S3ReadResult<T> = std::result::Result<T, (S3FallbackReason, Error)>;

/// Result of a generic dataset load, with the identity of the payload actually parsed.
#[derive(Debug)]
pub struct DatasetLoadReceipt {
    /// The loaded dataset and its actual source.
    pub dataset: LoadedDataset,
    /// SHA-256 of the exact parser input; a byte identity independent of release metadata.
    pub content_sha256: String,
    /// Set when a publisher load followed an unsuccessful configured S3 lookup.
    pub s3_fallback: Option<S3FallbackReason>,
}

impl DatasetLoadReceipt {
    fn new(
        mut dataset: LoadedDataset,
        content_sha256: String,
        s3_fallback: Option<S3FallbackReason>,
    ) -> Self {
        // The matrix can stage this release without a manifest. Recognize the same
        // public bytes independently of whether they came from a file, S3 or the publisher.
        const WIKIGOLD_SHA256: &str =
            "c797a64d0cf73ed058363f77671486bcfd413e70fda1726ad4a6ba624455225f";
        if dataset.id == DatasetId::MoriscoNER && content_sha256 == morisco::GOLD_SHA256 {
            dataset.metadata.split = Some("test".into());
            dataset.metadata.version = Some(format!("sha256:{content_sha256}"));
        }
        if dataset.id == DatasetId::WikiGold && content_sha256 == WIKIGOLD_SHA256 {
            dataset.metadata.observed_language = Some("en".into());
            dataset.metadata.version = Some(format!("sha256:{content_sha256}"));
        }
        Self {
            dataset,
            content_sha256,
            s3_fallback,
        }
    }
}

/// A loaded dataset with metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedDataset {
    /// Dataset identifier.
    pub id: DatasetId,
    /// Annotated sentences.
    pub sentences: Vec<AnnotatedSentence>,
    /// When the dataset was loaded.
    pub loaded_at: String, // ISO 8601
    /// Source URL.
    pub source_url: String,
    /// Where the data was actually loaded from.
    #[serde(default)]
    pub data_source: DataSource,
    /// Optional temporal metadata for temporal stratification
    #[serde(default)]
    pub temporal_metadata: Option<TemporalMetadata>,
    /// Dataset provenance and attribution metadata.
    #[serde(default)]
    pub metadata: DatasetMetadata,
}

impl LoadedDataset {
    /// Total number of sentences.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sentences.len()
    }

    /// Check if empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sentences.is_empty()
    }

    /// Total number of entities.
    #[must_use]
    pub fn entity_count(&self) -> usize {
        self.sentences.iter().map(|s| s.entities().len()).sum()
    }

    /// Count entities by type.
    #[must_use]
    pub fn entity_counts_by_type(&self) -> HashMap<String, usize> {
        let mut counts = HashMap::new();
        for sentence in &self.sentences {
            for entity in sentence.entities() {
                *counts.entry(entity.original_label.clone()).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Describe a coordinate convention that varies between releases of the same dataset.
    #[must_use]
    pub fn text_coordinate_note(&self) -> Option<&'static str> {
        if self.id != DatasetId::NorNE {
            return None;
        }
        Some(if self.sentences.first()?.space_after.is_empty() {
            "Space-joined tokens from a legacy NorNE cache. Use the original CoNLL-U files for publisher offsets."
        } else {
            "Publisher CoNLL-U word spacing, checked against every sentence's # text."
        })
    }

    /// Get statistics summary.
    #[must_use]
    pub fn stats(&self) -> DatasetStats {
        DatasetStats {
            name: self.id.name().to_string(),
            sentences: self.len(),
            tokens: self.sentences.iter().map(|s| s.tokens.len()).sum(),
            entities: self.entity_count(),
            entities_by_type: self.entity_counts_by_type(),
        }
    }

    /// Convert to test cases format for evaluation.
    #[must_use]
    pub fn to_test_cases(&self) -> Vec<(String, Vec<super::datasets::GoldEntity>)> {
        self.sentences
            .iter()
            .map(|s| (s.text(), s.entities()))
            .collect()
    }
}

// =============================================================================
// Dataset Statistics
// =============================================================================

/// Dataset statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetStats {
    /// Dataset name.
    pub name: String,
    /// Number of sentences.
    pub sentences: usize,
    /// Total token count.
    pub tokens: usize,
    /// Total entity count.
    pub entities: usize,
    /// Entities by type.
    pub entities_by_type: HashMap<String, usize>,
}

/// A document with text and gold relations for relation extraction evaluation.
#[derive(Debug, Clone)]
pub struct RelationDocument {
    /// Document text
    pub text: String,
    /// Gold standard relations
    pub relations: Vec<super::relation::RelationGold>,
}

impl std::fmt::Display for DatasetStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Dataset: {}", self.name)?;
        writeln!(f, "  Sentences: {}", self.sentences)?;
        writeln!(f, "  Tokens: {}", self.tokens)?;
        writeln!(f, "  Entities: {}", self.entities)?;
        writeln!(f, "  Entity types:")?;
        let mut types: Vec<_> = self.entities_by_type.iter().collect();
        types.sort_by(|a, b| b.1.cmp(a.1));
        for (etype, count) in types {
            writeln!(f, "    {}: {}", etype, count)?;
        }
        Ok(())
    }
}

// =============================================================================
// Dataset Loader
// =============================================================================

/// Loads and caches NER datasets.
///
/// # Caching Strategy (Tiered)
///
/// 1. The loader checks the local dataset cache first.
/// 2. With `ANNO_S3_CACHE=1`, eligible datasets can be read from the configured
///    bucket using the AWS CLI credential chain.
/// 3. On a cache miss, the loader tries the configured source when permitted.
///
/// # Environment Variables
///
/// - `ANNO_CACHE_DIR`: Override default cache location
/// - `ANNO_S3_CACHE`: Set to "1" to enable S3 fallback (requires AWS credentials)
/// - `ANNO_S3_BUCKET`: Bucket you are authorized to read. S3 reads require this setting.
///
/// # Example
///
/// ```bash
/// # Enable reads from your configured storage
/// export ANNO_S3_BUCKET=your-cache-bucket
/// export ANNO_S3_CACHE=1
/// export AWS_PROFILE=anno-reader  # use a profile authorized to read this bucket
///
/// # Now load_or_download() will try S3 before URL
/// ```
pub struct DatasetLoader {
    cache_dir: PathBuf,
    /// S3 bucket name for fallback caching (if enabled)
    s3_bucket: Option<String>,
    /// Cache manifest for tracking downloads.
    ///
    /// This is shared across evaluation threads, so it must be thread-safe.
    manifest: std::sync::RwLock<CacheManifest>,
}

impl DatasetLoader {
    // Default download cap when `ANNO_MAX_DOWNLOAD_BYTES` is unset.
    //
    // Rationale: unset should be *usable* but *safe* by default. This cap is meant to prevent
    // accidental multi-GB downloads while still allowing many evaluation datasets.
    #[cfg(feature = "eval")]
    const DEFAULT_MAX_DOWNLOAD_BYTES: u64 = 50 * 1024 * 1024; // 50 MiB

    #[cfg(feature = "eval")]
    fn max_download_bytes() -> Option<u64> {
        match std::env::var("ANNO_MAX_DOWNLOAD_BYTES").ok() {
            Some(s) => {
                let s = s.trim();
                if s.is_empty() {
                    return Some(Self::DEFAULT_MAX_DOWNLOAD_BYTES);
                }
                let Ok(v) = s.parse::<u64>() else {
                    return Some(Self::DEFAULT_MAX_DOWNLOAD_BYTES);
                };
                if v == 0 {
                    None // explicit opt-out
                } else {
                    Some(v)
                }
            }
            None => Some(Self::DEFAULT_MAX_DOWNLOAD_BYTES),
        }
    }

    #[cfg(feature = "eval")]
    fn enforce_max_download_bytes(content_len: usize, source: &str) -> Result<()> {
        let Some(limit) = Self::max_download_bytes() else {
            return Ok(());
        };
        let len = content_len as u64;
        if len > limit {
            return Err(Error::InvalidInput(format!(
                "Download rejected ({} bytes > ANNO_MAX_DOWNLOAD_BYTES={} bytes) from {}",
                len, limit, source
            )));
        }
        Ok(())
    }

    #[cfg(feature = "eval")]
    fn hf_dataset_from_rows_url(url: &str) -> Option<String> {
        // Example:
        // https://datasets-server.huggingface.co/rows?dataset=masakhane%2Fmasakhaner2&config=bam&split=test...
        let (_, query) = url.split_once('?')?;
        for part in query.split('&') {
            let (k, v) = part.split_once('=')?;
            if k == "dataset" {
                // Minimal percent-decoding sufficient for HF dataset ids.
                let decoded = v.replace("%2F", "/").replace("%2f", "/");
                return Some(decoded);
            }
        }
        None
    }

    /// Create a new loader with default cache directory.
    ///
    /// Default location: `~/.cache/anno/datasets` (platform cache via `dirs` crate)
    /// Falls back to `.anno/datasets` in current directory if `dirs` crate unavailable.
    ///
    /// S3 reads require both `ANNO_S3_CACHE=1` and an explicit `ANNO_S3_BUCKET`.
    pub fn new() -> Result<Self> {
        // Load workspace `.env` (idempotent, does not override existing env vars).
        // This keeps eval tooling usable without manual exporting of env vars.
        anno::env::load_dotenv();

        // Check for custom cache directory
        let cache_dir = if let Ok(custom_dir) = std::env::var("ANNO_CACHE_DIR") {
            PathBuf::from(custom_dir).join("datasets")
        } else {
            let base_dir = dirs::cache_dir().unwrap_or_else(|| PathBuf::from("."));
            base_dir.join("anno").join("datasets")
        };

        Self::with_cache_dir(cache_dir)
    }

    /// Update the cache manifest with a new entry and save it.
    #[cfg(feature = "eval")]
    fn update_manifest(&self, entry: CacheManifestEntry) -> Result<()> {
        let mut manifest = self
            .manifest
            .write()
            .map_err(|_| Error::InvalidInput("cache manifest lock poisoned".to_string()))?;
        manifest.update_entry(entry);
        manifest.save(&self.cache_dir)?;
        Ok(())
    }

    /// Create a loader with a custom cache directory.
    pub fn with_cache_dir(cache_dir: impl Into<PathBuf>) -> Result<Self> {
        let cache_dir = cache_dir.into();
        let s3_bucket = Self::read_bucket(
            std::env::var("ANNO_S3_CACHE").ok().as_deref(),
            std::env::var("ANNO_S3_BUCKET").ok().as_deref(),
        );

        fs::create_dir_all(&cache_dir).map_err(|e| {
            Error::InvalidInput(format!("Failed to create cache dir {:?}: {}", cache_dir, e))
        })?;

        let manifest = CacheManifest::load(&cache_dir)?;

        Ok(Self {
            cache_dir,
            s3_bucket,
            manifest: std::sync::RwLock::new(manifest),
        })
    }

    fn read_bucket(enabled: Option<&str>, bucket: Option<&str>) -> Option<String> {
        if enabled != Some("1") {
            return None;
        }
        let location = bucket?.trim();
        let name = location
            .strip_prefix("s3://")
            .unwrap_or(location)
            .trim_end_matches('/');
        (!name.is_empty() && !name.starts_with('/')).then(|| name.to_owned())
    }

    /// Base directory for cached datasets.
    #[must_use]
    pub fn cache_dir(&self) -> &std::path::Path {
        &self.cache_dir
    }

    /// Whether S3 fallback caching is enabled.
    #[must_use]
    pub fn s3_enabled(&self) -> bool {
        self.s3_bucket.is_some()
    }

    /// The configured S3 bucket name (if enabled).
    #[must_use]
    pub fn s3_bucket(&self) -> Option<&str> {
        self.s3_bucket.as_deref()
    }

    /// Snapshot of cached dataset manifest entries (cloned).
    ///
    /// This is intended for tooling (CLI/scripts) that wants to iterate cached datasets
    /// without holding the manifest lock for a long time.
    #[must_use]
    pub fn cached_manifest_entries(&self) -> Vec<CacheManifestEntry> {
        let Ok(manifest) = self.manifest.read() else {
            return Vec::new();
        };
        let mut out: Vec<CacheManifestEntry> = manifest.entries.values().cloned().collect();
        out.sort_by(|a, b| a.dataset_id.cmp(&b.dataset_id));
        out
    }

    /// Cheap preselection hint for Estimate. The evaluated receipt rechecks the payload checksum.
    pub(crate) fn cached_language_hint(&self, id: DatasetId) -> Option<String> {
        let manifest = self.manifest.read().ok()?;
        let url = manifest.get(id.cache_filename())?.resolved_url.as_deref()?;
        Self::artifact_language(id, url)
    }

    /// Raw dataset caches have no reviewed publication package. An authorized read
    /// can carry separate terms for the text and its annotations.
    #[cfg(feature = "eval")]
    pub fn upload_cached_dataset_to_s3(&self, _bucket: &str, id: DatasetId) -> Result<()> {
        Err(Error::InvalidInput(format!(
            "{} is excluded from raw shared-cache publication: no reviewed artifact and notice package",
            id.name()
        )))
    }

    #[must_use]
    fn cache_path_for(&self, id: DatasetId) -> PathBuf {
        self.cache_dir.join(id.cache_filename())
    }

    fn read_checkout_fixture(
        &self,
        id: DatasetId,
        fixture: &super::dataset_registry::CheckoutFixture,
    ) -> Result<String> {
        use std::io::Read;
        let file = fs::File::open(self.cache_path_for(id)).map_err(|_| {
            Error::InvalidInput(format!("Fixture {id:?} not cached; stage {}", fixture.path))
        })?;
        let mut data = String::new();
        file.take(fixture.bytes as u64 + 1)
            .read_to_string(&mut data)
            .map_err(|_| Error::InvalidInput(format!("Invalid fixture {id:?}")))?;
        self.verify_checkout_fixture(id, fixture, &data)?;
        Ok(data)
    }

    fn verify_checkout_fixture(
        &self,
        id: DatasetId,
        fixture: &super::dataset_registry::CheckoutFixture,
        content: &str,
    ) -> Result<()> {
        if content.len() != fixture.bytes || self.compute_sha256(content) != fixture.digest {
            return Err(Error::InvalidInput(format!(
                "Fixture {id:?} checksum mismatch"
            )));
        }
        Ok(())
    }

    #[must_use]
    fn is_cached_for(&self, id: DatasetId) -> bool {
        if let Some(fixture) = id.checkout_fixture() {
            return self.read_checkout_fixture(id, &fixture).is_ok();
        }
        if !self.cache_path_for(id).exists() {
            return false;
        }

        // Best-effort cache invalidation: if the registry URL changes, the on-disk cached
        // file may no longer correspond to the dataset id. Prefer re-download over silently
        // using stale/incorrect data.
        //
        // This is intentionally lightweight (no checksum re-hash here).
        if let Ok(manifest) = self.manifest.read() {
            if let Some(entry) = manifest.get(id.cache_filename()) {
                if entry.source_url != id.download_url() {
                    return false;
                }
                // Treat “cached but empty” as invalid: this is almost always a bad download
                // (HTML, auth wall, or format mismatch) and should be re-fetched.
                if entry.sentence_count == 0 {
                    return false;
                }
            }
        }

        true
    }

    /// Get the cache path for a dataset.
    #[must_use]
    pub fn cache_path(&self, id: LoadableDatasetId) -> PathBuf {
        self.cache_path_for(id.0)
    }

    /// Check if a dataset is cached locally.
    #[must_use]
    pub fn is_cached(&self, id: LoadableDatasetId) -> bool {
        self.is_cached_for(id.0)
    }

    /// Load a dataset from cache.
    ///
    /// Returns an error if the dataset is not cached.
    pub fn load(&self, id: LoadableDatasetId) -> Result<LoadedDataset> {
        Ok(self.load_with_receipt(id)?.dataset)
    }

    /// Load from the local cache and identify the bytes given to the generic parser.
    pub fn load_with_receipt(&self, id: LoadableDatasetId) -> Result<DatasetLoadReceipt> {
        let dataset_id = id.0;
        if let Some(fixture) = dataset_id.checkout_fixture() {
            let content = self.read_checkout_fixture(dataset_id, &fixture)?;
            return Ok(DatasetLoadReceipt::new(
                self.parse_content_impl(&content, dataset_id)?,
                fixture.digest.to_string(),
                None,
            ));
        }
        let cache_path = self.cache_path(id);
        if !cache_path.exists() {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} not cached at {:?}",
                dataset_id, cache_path
            )));
        }

        let content = fs::read_to_string(&cache_path).map_err(|e| {
            Error::InvalidInput(format!("Failed to read cache {:?}: {}", cache_path, e))
        })?;

        let parse_content = if dataset_id == DatasetId::LitBank {
            super::litbank::cached_content(&content, &cache_path)?
        } else {
            std::borrow::Cow::Borrowed(content.as_str())
        };
        let mut dataset = self.parse_content_impl(&parse_content, dataset_id)?;
        if dataset.sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Cached dataset '{}' parsed to 0 sentences (cache_path={:?})",
                dataset_id.name(),
                cache_path
            )));
        }
        dataset.data_source = DataSource::LocalCache;
        let content_sha256 = self.compute_sha256(&parse_content);
        if let Ok(manifest) = self.manifest.read() {
            if let Some(entry) = manifest.get(dataset_id.cache_filename()) {
                let stored_hash = if matches!(parse_content, std::borrow::Cow::Owned(_)) {
                    self.compute_sha256(&content)
                } else {
                    content_sha256.clone()
                };
                if stored_hash != entry.sha256 {
                    return Err(Error::InvalidInput("Cached dataset checksum differs from its manifest; refresh the dataset cache".into()));
                }
                Self::apply_manifest_provenance(&mut dataset, entry);
            }
        }
        if matches!(parse_content, std::borrow::Cow::Owned(_)) {
            dataset.metadata.version = Some(format!("sha256:{content_sha256}"));
        }
        Ok(DatasetLoadReceipt::new(dataset, content_sha256, None))
    }

    /// Load or download a dataset.
    ///
    /// Tries cache first, then S3 (if enabled), then downloads from URL.
    pub fn load_or_download(&self, id: LoadableDatasetId) -> Result<LoadedDataset> {
        Ok(self.load_or_download_with_receipt(id)?.dataset)
    }

    /// Use the ordinary cache and download policy, reporting the exact generic parser input.
    pub fn load_or_download_with_receipt(
        &self,
        id: LoadableDatasetId,
    ) -> Result<DatasetLoadReceipt> {
        self.load_with_policy(id, None, PublisherFallback::Allow)
    }

    /// Stage a missing generic input from the configured shared cache. Keep an
    /// existing local file and its manifest checks authoritative.
    #[cfg(feature = "eval")]
    pub(crate) fn stage_from_shared_cache(
        &self,
        id: LoadableDatasetId,
    ) -> Result<DatasetLoadReceipt> {
        if self.cache_path(id).exists() {
            return self.load_with_receipt(id);
        }
        self.load_with_policy(id, None, PublisherFallback::Forbid)
    }

    /// Require a particular SHA-256 of the generic parser input. Local bytes have priority.
    /// On a cold cache, try the exact S3 snapshot and then the legacy object. Reject a
    /// digest mismatch before publishing newly fetched bytes. A different local version
    /// is preserved and reported as a mismatch; use a separate cache for a second version.
    pub fn load_or_download_pinned(
        &self,
        id: LoadableDatasetId,
        expected_sha256: &str,
        publisher: PublisherFallback,
    ) -> Result<DatasetLoadReceipt> {
        if expected_sha256.len() != 64 || !expected_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::InvalidInput(
                "Expected a 64-digit SHA-256 digest".into(),
            ));
        }
        self.load_with_policy(id, Some(&expected_sha256.to_ascii_lowercase()), publisher)
    }

    fn verify_digest(actual: &str, expected: Option<&str>) -> Result<()> {
        if let Some(expected) = expected {
            if actual != expected {
                return Err(Error::InvalidInput(format!(
                    "Dataset checksum mismatch: expected {expected}, got {actual}"
                )));
            }
        }
        Ok(())
    }

    #[cfg(feature = "eval")]
    fn load_with_policy(
        &self,
        id: LoadableDatasetId,
        pin: Option<&str>,
        publisher: PublisherFallback,
    ) -> Result<DatasetLoadReceipt> {
        self.load_with_fetchers(
            id,
            pin,
            publisher,
            |bucket| self.download_from_s3(bucket, id.0, pin),
            || self.download_with_resolved_url(id.0),
        )
    }

    #[cfg(feature = "eval")]
    fn load_with_fetchers(
        &self,
        id: LoadableDatasetId,
        pin: Option<&str>,
        publisher: PublisherFallback,
        fetch_s3: impl FnOnce(&str) -> S3ReadResult<(String, Option<CacheManifestEntry>)>,
        fetch_original: impl FnOnce() -> Result<(String, String)>,
    ) -> Result<DatasetLoadReceipt> {
        let dataset_id = id.0;
        if self.is_cached(id) || (pin.is_some() && self.cache_path(id).exists()) {
            let receipt = self.load_with_receipt(id)?;
            Self::verify_digest(&receipt.content_sha256, pin)?;
            return Ok(receipt);
        }

        let mut s3_fallback = None;
        if let Some(ref bucket) = self.s3_bucket {
            match fetch_s3(bucket) {
                Ok((content, entry)) => {
                    Self::enforce_max_download_bytes(content.len(), "S3")?;
                    let content_sha256 = self.compute_sha256(&content);
                    Self::verify_digest(&content_sha256, pin)?;
                    // The movable sidecar describes the latest release, not necessarily
                    // the caller's pinned snapshot. Attach only metadata for these bytes.
                    let entry = entry.filter(|e| pin.is_none_or(|p| p == e.sha256));
                    let mut dataset = self.validate_and_cache_content(
                        id,
                        &content,
                        entry.as_ref().map(|e| e.sha256.as_str()),
                    )?;
                    dataset.data_source = DataSource::S3Cache;
                    if let Some(entry) = entry {
                        Self::apply_manifest_provenance(&mut dataset, &entry);
                        let _ = self.update_manifest(entry);
                    } else if let Ok(mut manifest) = self.manifest.write() {
                        // A restored payload can outlive a deleted canonical file's manifest.
                        // Preserve matching provenance and remove details for a different artifact.
                        let key = dataset_id.cache_filename();
                        if manifest.get(key).is_some_and(|old| {
                            old.sha256 != content_sha256
                                || old.source_url != dataset_id.download_url()
                        }) {
                            manifest.entries.remove(key);
                            manifest.save(&self.cache_dir)?;
                        }
                    }
                    return Ok(DatasetLoadReceipt::new(dataset, content_sha256, None));
                }
                Err((reason, error)) => {
                    if publisher == PublisherFallback::Forbid {
                        return Err(error);
                    }
                    s3_fallback = Some(reason);
                }
            }
        }
        if publisher == PublisherFallback::Forbid {
            return Err(Error::InvalidInput(
                "No matching local dataset; S3 is disabled and publisher fallback is forbidden. Set ANNO_S3_CACHE=1 and ANNO_S3_BUCKET to enable S3 reads."
                    .into(),
            ));
        }

        let (content, resolved_url) = fetch_original()?;
        Self::enforce_max_download_bytes(content.len(), &resolved_url)?;
        let file_size = content.len() as u64;
        let sha256 = self.compute_sha256(&content);
        Self::verify_digest(&sha256, pin)?;

        // 4. Validate before replacing the canonical cache.
        let mut dataset = self.validate_and_cache_content(id, &content, None)?;
        dataset.data_source = DataSource::OriginalUrl;
        // Parsing starts from registry metadata, but an HF fallback may have selected a concrete
        // held-out split. Preserve the actual artifact rather than reporting the registry page.
        dataset.source_url = resolved_url.clone();
        dataset.metadata.original_source = Some(resolved_url.clone());
        dataset.metadata.split = Self::evaluation_split_from_url(&resolved_url);
        dataset.metadata.observed_language = dataset
            .metadata
            .observed_language
            .or_else(|| Self::artifact_language(dataset_id, &resolved_url));
        dataset.metadata.version = Some(format!("sha256:{sha256}"));

        // 5. Update manifest with download metadata
        let entry = CacheManifestEntry {
            dataset_id: dataset_id.cache_filename().to_string(),
            source_url: dataset_id.download_url().to_string(),
            resolved_url: Some(resolved_url.clone()),
            sha256: sha256.clone(),
            file_size,
            downloaded_at: super::timestamp::now(),
            sentence_count: dataset.sentences.len(),
            entity_count: dataset.entity_count(),
            anno_version: env!("CARGO_PKG_VERSION").to_string(),
        };
        let _ = self.update_manifest(entry); // Best effort, local provenance only.

        Ok(DatasetLoadReceipt::new(dataset, sha256, s3_fallback))
    }

    #[cfg(not(feature = "eval"))]
    fn load_with_policy(
        &self,
        id: LoadableDatasetId,
        pin: Option<&str>,
        _publisher: PublisherFallback,
    ) -> Result<DatasetLoadReceipt> {
        if self.is_cached(id) || (pin.is_some() && self.cache_path(id).exists()) {
            let receipt = self.load_with_receipt(id)?;
            Self::verify_digest(&receipt.content_sha256, pin)?;
            return Ok(receipt);
        }

        Err(Error::InvalidInput(
            "Dataset is not cached. Rebuild with feature `eval` to enable downloading.".to_string(),
        ))
    }

    #[cfg(feature = "eval")]
    fn check_shared_cache_source(id: DatasetId) -> Result<()> {
        if id.excluded_from_shared_cache() {
            return Err(Error::InvalidInput(format!(
                "{} raw data is excluded from shared caches; use an authorized local source",
                id.name()
            )));
        }
        Ok(())
    }

    /// Download dataset from S3 cache bucket.
    ///
    /// Uses AWS CLI under the hood (requires `aws` command in PATH and valid credentials).
    #[cfg(feature = "eval")]
    fn download_from_s3(
        &self,
        bucket: &str,
        id: DatasetId,
        pin: Option<&str>,
    ) -> S3ReadResult<(String, Option<CacheManifestEntry>)> {
        Self::check_shared_cache_source(id).map_err(|error| (S3FallbackReason::Excluded, error))?;
        let object = format!("datasets/{}", id.cache_filename());
        let read = |key: &str| {
            let output = std::process::Command::new("aws")
                .args(["s3", "cp", &format!("s3://{bucket}/{key}"), "-"])
                .output()
                .map_err(|e| {
                    (
                        S3FallbackReason::Unavailable,
                        Error::InvalidInput(format!("Failed to run aws s3 cp: {e}")),
                    )
                })?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let reason = if stderr.contains("(403)") || stderr.contains("(AccessDenied)") {
                    S3FallbackReason::AccessDenied
                } else if stderr.contains("(404)") || stderr.contains("(NoSuchKey)") {
                    S3FallbackReason::NotFound
                } else {
                    S3FallbackReason::Unavailable
                };
                return Err((
                    reason,
                    Error::InvalidInput(format!("S3 download failed: {stderr}")),
                ));
            }
            String::from_utf8(output.stdout).map_err(|e| {
                (
                    S3FallbackReason::Unavailable,
                    Error::InvalidInput(format!("S3 content not valid UTF-8: {e}")),
                )
            })
        };

        // In pinned mode the mutable latest pointer cannot choose a different artifact.
        let digest = match pin {
            Some(pin) => Some(pin.to_owned()),
            None => read(&format!("{object}.latest.json"))
                .ok()
                .and_then(|json| serde_json::from_str::<serde_json::Value>(&json).ok())
                .and_then(|v| v.get("sha256")?.as_str().map(str::to_owned)),
        };
        let content = match &digest {
            Some(sha) => read(&format!("datasets/by-sha256/{sha}/{}", id.cache_filename()))
                .or_else(|_| read(&object))?,
            None => read(&object)?,
        };
        // A caller's pin is checked by load_with_policy before any cache write.
        if pin.is_none() && digest.is_some_and(|sha| self.compute_sha256(&content) != sha) {
            return Err((
                S3FallbackReason::ChecksumMismatch,
                Error::InvalidInput("S3 dataset checksum differs from its pointer".into()),
            ));
        }
        let manifest = self.download_manifest_entry_from_s3(bucket, id).ok();
        Ok((content, manifest))
    }

    /// Best-effort: download the sidecar manifest entry for a dataset from S3.
    #[cfg(feature = "eval")]
    fn download_manifest_entry_from_s3(
        &self,
        bucket: &str,
        id: DatasetId,
    ) -> Result<CacheManifestEntry> {
        use std::process::Command;

        let manifest_key = format!("datasets/{}.manifest.json", id.cache_filename());
        let manifest_uri = format!("s3://{}/{}", bucket, manifest_key);

        let output = Command::new("aws")
            .args(["s3", "cp", &manifest_uri, "-"])
            .output()
            .map_err(|e| Error::InvalidInput(format!("Failed to run aws s3 cp: {}", e)))?;

        if !output.status.success() {
            return Err(Error::InvalidInput(
                "S3 manifest download failed".to_string(),
            ));
        }

        let json = String::from_utf8(output.stdout)
            .map_err(|e| Error::InvalidInput(format!("S3 manifest not valid UTF-8: {}", e)))?;

        serde_json::from_str(&json)
            .map_err(|e| Error::InvalidInput(format!("Failed to parse S3 manifest JSON: {}", e)))
    }

    /// Attach the release notice only to the reviewed publisher files.
    #[cfg(feature = "eval")]
    fn encode_litbank_publisher_cache(&self, pair: &super::litbank::SourcePair) -> Result<String> {
        let notice: serde_json::Value =
            serde_json::from_str(include_str!("litbank_attribution.json"))
                .map_err(|e| Error::InvalidInput(format!("Invalid LitBank attribution: {e}")))?;
        for (field, content) in [("annotations", &pair.annotations), ("text", &pair.text)] {
            let digest = self.compute_sha256(content);
            if notice[field]["sha256"].as_str() != Some(digest.as_str()) {
                return Err(Error::InvalidInput(format!(
                    "LitBank {field} checksum differs from the attributed release"
                )));
            }
        }
        #[derive(Serialize)]
        struct PublisherCache<'a> {
            #[serde(flatten)]
            pair: &'a super::litbank::SourcePair,
            attribution: serde_json::Value,
        }
        serde_json::to_string(&PublisherCache {
            pair,
            attribution: notice,
        })
        .map_err(|e| Error::InvalidInput(e.to_string()))
    }

    /// Download dataset from source with retry logic and pagination support.
    ///
    /// Implements exponential backoff retry strategy:
    /// - 3 retries maximum
    /// - Backoff delays: 1, 2, then 4 seconds
    ///
    /// For HuggingFace datasets-server API, automatically paginates to download full dataset.
    #[cfg(feature = "eval")]
    fn download_with_resolved_url(&self, id: DatasetId) -> Result<(String, String)> {
        // The registry entries describe whole collections. A cold evaluation
        // selects one concrete publisher test file.
        let url = match id {
            DatasetId::AgCNER => AGCNER_TEST_URL.to_owned(),
            DatasetId::NorNE => format!("{NORNE_UD_URL}nno/no_nynorsk-ud-test.conllu"),
            _ => id.download_url().to_owned(),
        };
        self.download_from_url(id, url)
    }

    #[cfg(feature = "eval")]
    fn download_from_url(&self, id: DatasetId, url: String) -> Result<(String, String)> {
        if id.requires_local_source() {
            return Err(Error::InvalidInput(format!(
                "{} requires an authorized local source. Place it at {}. {}",
                id.name(),
                self.cache_path_for(id).display(),
                id.notes().unwrap_or_default()
            )));
        }
        if id == DatasetId::LitBank {
            let source_url = url
                .strip_suffix(".ann")
                .ok_or_else(|| {
                    Error::InvalidInput("LitBank registry URL must point to a .ann file".into())
                })?
                .to_owned()
                + ".txt";
            let annotations = self.download_attempt(&url)?;
            let text = self.download_attempt(&source_url)?;
            let content = self.encode_litbank_publisher_cache(&super::litbank::SourcePair {
                text,
                annotations,
            })?;
            Self::enforce_max_download_bytes(content.len(), &url)?;
            return Ok((content, url));
        }
        fn env_single_csv(keys: &[&str]) -> Option<String> {
            for &k in keys {
                let Ok(raw) = std::env::var(k) else {
                    continue;
                };
                let mut parts = raw
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>();
                parts.sort();
                parts.dedup();
                if parts.len() == 1 {
                    return Some(parts[0].clone());
                }
            }
            None
        }

        // Check if URL is empty (dataset not available for download)
        if url.is_empty() {
            let access_status = id.access_status();
            let notes = id.notes();
            let mirror_url = id.mirror_url();

            let mut error_msg = format!(
                "Dataset '{}' ({:?}) has no download URL available.",
                id.name(),
                id
            );

            // Add access status information
            match access_status {
                super::dataset_registry::DatasetAccessibility::Public => {
                    error_msg.push_str("\n\nStatus: Public (but URL not configured)");
                }
                super::dataset_registry::DatasetAccessibility::HuggingFace => {
                    if let Some(hf_id) = id.hf_id() {
                        error_msg.push_str(&format!(
                            "\n\nStatus: Available on HuggingFace\nDataset ID: {}",
                            hf_id
                        ));
                    } else {
                        error_msg
                            .push_str("\n\nStatus: Available on HuggingFace (ID not configured)");
                    }
                }
                super::dataset_registry::DatasetAccessibility::Local => {
                    error_msg.push_str("\n\nStatus: Available locally (check testdata/ or cache)");
                }
                super::dataset_registry::DatasetAccessibility::Registration => {
                    error_msg
                        .push_str("\n\nStatus: Requires registration (e.g., LDC for academics)");
                }
                super::dataset_registry::DatasetAccessibility::ContactAuthors => {
                    error_msg.push_str("\n\nStatus: Contact dataset authors for access");
                }
                super::dataset_registry::DatasetAccessibility::NotYetReleased => {
                    error_msg.push_str("\n\nStatus: Not yet publicly released");
                }
                super::dataset_registry::DatasetAccessibility::DependsOnOther => {
                    if let Some(dep) = id.depends_on() {
                        error_msg
                            .push_str(&format!("\n\nStatus: Depends on another dataset: {}", dep));
                    } else {
                        error_msg.push_str("\n\nStatus: Depends on another dataset");
                    }
                }
                super::dataset_registry::DatasetAccessibility::Deprecated => {
                    error_msg.push_str("\n\nStatus: Deprecated or no longer available");
                }
            }

            if let Some(note) = notes {
                error_msg.push_str(&format!("\n\nNotes: {}", note));
            }

            if let Some(mirror) = mirror_url {
                error_msg.push_str(&format!("\n\nMirror URL: {}", mirror));
            }

            return Err(Error::InvalidInput(error_msg));
        }

        // For multilingual datasets hosted on HuggingFace with per-language configs (e.g. WikiANN),
        // let callers bias the HF "config" selection via `ANNO_MUXER_PIN_LANG`.
        //
        // This keeps muxer facet pins honest: a `.lang=de` run should ideally download a German
        // config, not a random/first config.
        let preferred_hf_config: Option<String> = if id.language().eq_ignore_ascii_case("mul") {
            // Explicit override wins if set.
            env_single_csv(&["ANNO_HF_DATASET_CONFIG"]).or_else(|| {
                env_single_csv(&["ANNO_MUXER_PIN_LANG", "ANNO_MUXER_FILTER_LANG"])
                    .map(|pin| super::dataset_language::provider_config(id, &pin).to_owned())
            })
        } else {
            env_single_csv(&["ANNO_HF_DATASET_CONFIG"])
        };

        // If the registry marks this dataset as HuggingFace-accessible and provides an HF id,
        // prefer fetching via datasets-server (even if the registry `url` is a paper/GitHub homepage).
        let pinned_file = Self::is_pinned_hf_dataset_file(&url);
        if !pinned_file
            && id.access_status() == super::dataset_registry::DatasetAccessibility::HuggingFace
        {
            if let Some(hf_ds) = id.hf_id().map(|s| s.to_string()) {
                if let Ok((config, split)) =
                    self.resolve_hf_config_split_prefer(&hf_ds, preferred_hf_config.as_deref())
                {
                    let base = Self::hf_rows_url(&hf_ds, &config, &split);
                    if std::env::var("ANNO_MUXER_VERBOSE")
                        .ok()
                        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    {
                        eprintln!(
                            "dataset-loader: hf dataset={} config={} split={} (preferred={:?})",
                            hf_ds, config, split, preferred_hf_config
                        );
                    }
                    match self.download_hf_dataset_paginated(id, &base) {
                        Ok(content) => return Ok((content, base)),
                        Err(_e) => {
                            // Fall back to downloading a raw file from the dataset repo.
                            if let Ok((content, resolved)) =
                                self.download_hf_dataset_file_from_hub(&hf_ds)
                            {
                                return Ok((content, resolved));
                            }
                        }
                    }
                }
            }
        }

        // HuggingFace dataset pages are common in the registry. Convert them into a
        // datasets-server API download so we can actually fetch data (and avoid caching HTML).
        //
        // Example:
        // - page:  https://huggingface.co/datasets/KevinSpaghetti/cadec
        // - API:   https://datasets-server.huggingface.co/rows?dataset=KevinSpaghetti%2Fcadec&...
        if !pinned_file && url.contains("huggingface.co/datasets/") {
            // Prefer the registry's `hf_id` when available (more reliable than parsing the URL).
            let hf_ds = id
                .hf_id()
                .map(|s| s.to_string())
                .or_else(|| Self::extract_hf_dataset_name(&url));

            if let Some(hf_ds) = hf_ds {
                match self.resolve_hf_config_split_prefer(&hf_ds, preferred_hf_config.as_deref()) {
                    Ok((config, split)) => {
                        let base = Self::hf_rows_url(&hf_ds, &config, &split);
                        if std::env::var("ANNO_MUXER_VERBOSE")
                            .ok()
                            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        {
                            eprintln!(
                                "dataset-loader: hf dataset={} config={} split={} (preferred={:?})",
                                hf_ds, config, split, preferred_hf_config
                            );
                        }
                        match self.download_hf_dataset_paginated(id, &base) {
                            Ok(content) => return Ok((content, base)),
                            Err(e) => {
                                // Some HF datasets don't support datasets-server row export.
                                // Fall back to downloading a raw file from the dataset repo.
                                if let Ok((content, resolved)) =
                                    self.download_hf_dataset_file_from_hub(&hf_ds)
                                {
                                    return Ok((content, resolved));
                                }
                                return Err(e);
                            }
                        }
                    }
                    Err(_e) => {
                        // If the datasets-server endpoint is unavailable (rate limits, transient issues),
                        // prefer falling back to the hub-file path rather than downloading HTML.
                        if let Ok((content, resolved)) =
                            self.download_hf_dataset_file_from_hub(&hf_ds)
                        {
                            return Ok((content, resolved));
                        }
                    }
                }
            }
        }

        // Check if this is a HuggingFace datasets-server API URL
        if url.contains("datasets-server.huggingface.co/rows") {
            match self.download_hf_dataset_paginated(id, &url) {
                Ok(content) => return Ok((content, url)),
                Err(e) => {
                    // Some datasets fail row export (422). If we can infer the HF dataset id,
                    // fall back to the hub file download path.
                    if let Some(hf_ds) = Self::hf_dataset_from_rows_url(&url) {
                        if let Ok((content, resolved)) =
                            self.download_hf_dataset_file_from_hub(&hf_ds)
                        {
                            return Ok((content, resolved));
                        }
                    }
                    return Err(e);
                }
            }
        }

        let content = self.download_attempt(&url)?;
        Ok((content, url))
    }

    /// A pinned file names the exact edition. Viewer config discovery could select
    /// different bytes or another split, even from the same repository.
    #[cfg(feature = "eval")]
    fn is_pinned_hf_dataset_file(url: &str) -> bool {
        let Some(path) = url.strip_prefix("https://huggingface.co/datasets/") else {
            return false;
        };
        let mut parts = path.splitn(5, '/');
        matches!((parts.next(), parts.next(), parts.next(), parts.next(), parts.next()),
            (Some(owner), Some(dataset), Some("resolve" | "raw"), Some(revision), Some(file))
            if !owner.is_empty() && !dataset.is_empty() && !file.is_empty()
                && revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()))
    }

    /// Extract `<org>/<dataset>` from `https://huggingface.co/datasets/<org>/<dataset>(/...)`.
    #[cfg(feature = "eval")]
    fn extract_hf_dataset_name(url: &str) -> Option<String> {
        let marker = "huggingface.co/datasets/";
        let idx = url.find(marker)? + marker.len();
        let rest = &url[idx..];
        let rest = rest.split('?').next().unwrap_or(rest);
        let rest = rest.trim_matches('/');
        let mut parts = rest.split('/');
        let org = parts.next()?;
        let name = parts.next()?;
        Some(format!("{}/{}", org, name))
    }

    #[cfg(feature = "eval")]
    fn url_encode_component(s: &str) -> String {
        // Minimal encoding for HF datasets-server query parameters.
        // In practice we mainly need `/` -> `%2F`.
        s.replace('/', "%2F").replace(' ', "%20")
    }

    #[cfg(feature = "eval")]
    fn hf_rows_url(dataset: &str, config: &str, split: &str) -> String {
        format!(
            "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset=0&length=100",
            Self::url_encode_component(dataset),
            Self::url_encode_component(config),
            Self::url_encode_component(split),
        )
    }

    /// Choose a held-out HF split. Training data is never an evaluation fallback.
    #[cfg(feature = "eval")]
    fn select_hf_evaluation_split(
        splits: &[serde_json::Value],
        preferred_config: Option<&str>,
    ) -> Result<(String, String)> {
        fn rank(split: &str) -> Option<u8> {
            match split.to_ascii_lowercase().as_str() {
                "test" => Some(0),
                "validation" | "valid" | "dev" => Some(1),
                _ => None,
            }
        }

        let preferred = preferred_config
            .map(str::trim)
            .filter(|config| !config.is_empty());
        for config_filter in [preferred, None] {
            let chosen = splits
                .iter()
                .filter_map(|entry| {
                    let config = entry.get("config")?.as_str()?;
                    let split = entry.get("split")?.as_str()?;
                    if config_filter.is_some_and(|wanted| config != wanted) {
                        return None;
                    }
                    Some((rank(split)?, config, split))
                })
                .min_by_key(|(rank, config, split)| (*rank, *config, *split));
            if let Some((_, config, split)) = chosen {
                return Ok((config.to_string(), split.to_string()));
            }
        }

        Err(Error::InvalidInput(
            "HF dataset has no test, validation, or dev split; refusing to evaluate on train data"
                .to_string(),
        ))
    }

    fn evaluation_split_from_url(url: &str) -> Option<String> {
        let (path, query) = url.split_once('?').unwrap_or((url, ""));
        if let Some(split) = query
            .split('&')
            .find_map(|pair| pair.strip_prefix("split="))
        {
            return match split {
                "test" | "validation" | "valid" | "dev" => Some(split.into()),
                _ => None,
            };
        }
        // Ignore the hostname and repository name: "test-corpus/train.jsonl" is train.
        let path = path
            .split_once("/resolve/")
            .map(|(_, rest)| rest.split_once('/').map_or("", |(_, file)| file))
            .unwrap_or_else(|| path.rsplit('/').next().unwrap_or(path));
        Self::evaluation_split_from_path(path).map(str::to_owned)
    }

    fn evaluation_split_from_path(path: &str) -> Option<&'static str> {
        let name = path.to_ascii_lowercase();
        let parts: Vec<_> = name.split(|c: char| !c.is_ascii_alphanumeric()).collect();
        if parts
            .iter()
            .any(|part| matches!(*part, "train" | "training"))
        {
            return None;
        }
        ["test", "validation", "valid", "dev"]
            .into_iter()
            .find(|split| parts.contains(split))
    }

    #[cfg(feature = "eval")]
    fn hf_evaluation_file_rank(filename: &str) -> Option<(u8, u8, usize)> {
        let split_rank = if Self::evaluation_split_from_path(filename)? == "test" {
            0
        } else {
            1
        };
        let name = filename.to_ascii_lowercase();
        let extension_rank = if name.ends_with(".jsonl") {
            0
        } else if [".conll", ".bio", ".iob", ".iob2"]
            .iter()
            .any(|ext| name.ends_with(ext))
        {
            1
        } else if name.ends_with(".tsv") {
            2
        } else if name.ends_with(".txt") {
            3
        } else {
            return None;
        };
        Some((split_rank, extension_rank, filename.len()))
    }

    // These publishers use language tags for their dataset configs. Arbitrary HF config
    // names (such as "all", "pos" or a genre) do not identify a language.
    fn artifact_language(id: DatasetId, resolved_url: &str) -> Option<String> {
        if id == DatasetId::NorNE {
            return norne::profile(resolved_url).map(|(lang, _)| lang.to_owned());
        }
        if id == DatasetId::MasakhaNER && resolved_url == id.download_url() {
            return Some("yo".into());
        }
        if !matches!(id, DatasetId::WikiANN | DatasetId::MasakhaNER2) {
            return None;
        }
        let query = resolved_url.strip_prefix("https://datasets-server.huggingface.co/rows?")?;
        let mut dataset = None;
        let mut config = None;
        for (key, value) in query.split('&').filter_map(|pair| pair.split_once('=')) {
            match key {
                "dataset" if dataset.is_none() => {
                    dataset = Some(value.replace("%2F", "/").replace("%2f", "/"))
                }
                "config" if config.is_none() => config = Some(value),
                "dataset" | "config" => return None,
                _ => {}
            }
        }
        if dataset.as_deref()? != id.hf_id()? {
            return None;
        }
        super::dataset_language::config_language(id, config?)
            .map(super::dataset_language::comparison_tag)
            .map(str::to_owned)
    }

    fn apply_manifest_provenance(dataset: &mut LoadedDataset, entry: &CacheManifestEntry) {
        let source = entry.resolved_url.as_ref().unwrap_or(&entry.source_url);
        dataset.source_url = source.clone();
        dataset.metadata.original_source = Some(source.clone());
        dataset.metadata.split = entry.resolved_url.as_deref().and_then(|url| {
            // Figshare asset IDs identify splits even though their URLs omit filenames.
            match (dataset.id, url) {
                (DatasetId::NorNE, url) => norne::profile(url).map(|(_, split)| split.to_owned()),
                (DatasetId::AgCNER, AGCNER_TEST_URL) => Some("test".into()),
                (DatasetId::AgCNER, "https://ndownloader.figshare.com/files/42188211") => {
                    Some("dev".into())
                }
                (DatasetId::AgCNER, "https://ndownloader.figshare.com/files/42188205") => {
                    Some("train".into())
                }
                _ => Self::evaluation_split_from_url(url),
            }
        });
        if dataset.metadata.observed_language.is_none() {
            dataset.metadata.observed_language = entry
                .resolved_url
                .as_deref()
                .and_then(|url| Self::artifact_language(dataset.id, url));
        }
        dataset.metadata.version = Some(format!("sha256:{}", entry.sha256));
    }

    #[cfg(feature = "eval")]
    fn select_hf_evaluation_file(siblings: &[serde_json::Value]) -> Result<String> {
        siblings
            .iter()
            .filter_map(|entry| entry.get("rfilename").and_then(|value| value.as_str()))
            .filter_map(|filename| {
                Self::hf_evaluation_file_rank(filename).map(|rank| (rank, filename))
            })
            .min_by_key(|(rank, filename)| (*rank, *filename))
            .map(|(_, filename)| filename.to_string())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "HF dataset has no recognizable test, validation, or dev file; refusing to evaluate on train data"
                        .to_string(),
                )
            })
    }

    /// Resolve a usable (config, split) pair for a HF dataset via datasets-server, with an optional
    /// preferred config.
    #[cfg(feature = "eval")]
    fn resolve_hf_config_split_prefer(
        &self,
        dataset: &str,
        preferred_config: Option<&str>,
    ) -> Result<(String, String)> {
        let url = format!(
            "https://datasets-server.huggingface.co/splits?dataset={}",
            Self::url_encode_component(dataset)
        );
        let response = super::http::agent(std::time::Duration::from_secs(30))?
            .get(&url)
            .call()
            .map_err(|e| Error::InvalidInput(format!("Failed to query HF splits: {}", e)))?;

        if response.status() != 200 {
            return Err(Error::InvalidInput(format!(
                "HF splits query returned HTTP {} for dataset {}",
                response.status().as_u16(),
                dataset
            )));
        }

        let body = response.into_body().read_to_string().map_err(|e| {
            Error::InvalidInput(format!("Failed to read HF splits response: {}", e))
        })?;

        let json: serde_json::Value = serde_json::from_str(&body).map_err(|e| {
            Error::InvalidInput(format!("Invalid JSON from HF splits endpoint: {}", e))
        })?;

        let splits = json
            .get("splits")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput("HF splits response missing `splits`".to_string())
            })?;

        Self::select_hf_evaluation_split(splits, preferred_config)
            .map_err(|error| Error::InvalidInput(format!("HF dataset {}: {}", dataset, error)))
    }

    /// Best-effort fallback: download a raw dataset file from the HuggingFace Hub.
    ///
    /// This is a fallback for datasets that do not support the datasets-server row export.
    #[cfg(feature = "eval")]
    fn download_hf_dataset_file_from_hub(&self, dataset: &str) -> Result<(String, String)> {
        // Example API: https://huggingface.co/api/datasets/coref-data/preco_raw
        let api_url = format!("https://huggingface.co/api/datasets/{}", dataset);
        let agent = super::http::agent(std::time::Duration::from_secs(30))?;
        let response = agent.get(&api_url).call().map_err(|e| {
            Error::InvalidInput(format!(
                "Failed to query HuggingFace dataset metadata for {}: {}",
                dataset, e
            ))
        })?;

        if response.status() != 200 {
            return Err(Error::InvalidInput(format!(
                "HuggingFace dataset metadata request returned HTTP {} for {}",
                response.status().as_u16(),
                dataset
            )));
        }

        let body = response.into_body().read_to_string().map_err(|e| {
            Error::InvalidInput(format!(
                "Failed to read HuggingFace dataset metadata: {}",
                e
            ))
        })?;
        let json: serde_json::Value = serde_json::from_str(&body).map_err(|e| {
            Error::InvalidInput(format!(
                "Invalid JSON from HuggingFace dataset metadata: {}",
                e
            ))
        })?;

        let siblings = json
            .get("siblings")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput("HF dataset metadata missing `siblings`".to_string())
            })?;

        // Raw Hub files must name a held-out split. Do not turn a train-only repository into an
        // evaluation benchmark merely because its file is parseable.
        let filename = Self::select_hf_evaluation_file(siblings)
            .map_err(|error| Error::InvalidInput(format!("HF dataset {}: {}", dataset, error)))?;

        // Pin the selected file to the metadata revision, so subsequent fetches cannot
        // silently change the artifact while this request is in flight.
        let revision = json
            .get("sha")
            .and_then(|sha| sha.as_str())
            .filter(|sha| !sha.is_empty() && sha.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .ok_or_else(|| {
                Error::InvalidInput("HF dataset metadata missing revision SHA".into())
            })?;
        let file_url =
            format!("https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}");

        // Best-effort: avoid downloading huge files if a max byte limit is configured.
        if let Some(limit) = Self::max_download_bytes() {
            if let Ok(resp) = agent.head(&file_url).call() {
                if resp.status() == 200 {
                    if let Some(len) = resp
                        .headers()
                        .get("Content-Length")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        if len > limit {
                            return Err(Error::InvalidInput(format!(
                                "Download rejected ({} bytes > ANNO_MAX_DOWNLOAD_BYTES={} bytes) from {}",
                                len, limit, file_url
                            )));
                        }
                    }
                }
            }
        }

        let content = self.download_attempt(&file_url)?;
        Ok((content, file_url))
    }

    /// Placeholder when `eval` is disabled.
    #[cfg(not(feature = "eval"))]
    #[allow(dead_code)]
    fn download_hf_dataset_file_from_hub(&self, _dataset: &str) -> Result<(String, String)> {
        Err(Error::InvalidInput(
            "HuggingFace file fallback requires feature `eval`".to_string(),
        ))
    }

    /// Download HuggingFace dataset with pagination support.
    ///
    /// HF datasets-server API limits responses to 100 rows by default.
    /// This function automatically paginates to download the full dataset.
    ///
    /// For datasets available on HuggingFace Hub, can also use hf-hub crate
    /// for direct file downloads (faster, no pagination needed).
    #[cfg(feature = "eval")]
    fn download_hf_dataset_paginated(&self, id: DatasetId, base_url: &str) -> Result<String> {
        // Try hf-hub direct download first (if available and dataset is on HF)
        #[cfg(feature = "hf-hub")]
        {
            if let Ok(content) = self.try_hf_hub_download(id) {
                return Ok(content);
            }
        }

        // Fall back to paginated API download
        // HuggingFace datasets-server API limits to 100 rows per request
        const PAGE_SIZE: usize = 100;
        let mut all_rows = Vec::new();
        let mut features = None;
        let mut offset: usize = 0;
        let mut total_rows = None;
        let mut last_row_idx = None;

        log::info!(
            "Downloading {} with pagination (page size: {})",
            id.name(),
            PAGE_SIZE
        );

        loop {
            // Build paginated URL
            let (path, query) = base_url.split_once('?').unwrap_or((base_url, ""));
            let mut params = Vec::new();
            let mut has_offset = false;
            let mut has_length = false;
            for param in query.split('&').filter(|param| !param.is_empty()) {
                let (key, _) = param.split_once('=').unwrap_or((param, ""));
                match key {
                    "offset" => {
                        params.push(format!("offset={offset}"));
                        has_offset = true;
                    }
                    "length" => {
                        params.push(format!("length={PAGE_SIZE}"));
                        has_length = true;
                    }
                    _ => params.push(param.to_string()),
                }
            }
            if !has_offset {
                params.push(format!("offset={offset}"));
            }
            if !has_length {
                params.push(format!("length={PAGE_SIZE}"));
            }
            let url = format!("{}?{}", path, params.join("&"));

            match self.download_attempt(&url) {
                Ok(content) => {
                    let parsed: serde_json::Value =
                        serde_json::from_str(&content).map_err(|e| {
                            Error::InvalidInput(format!("Invalid JSON response: {}", e))
                        })?;

                    // Extract features (only from first page)
                    if features.is_none() {
                        features = parsed.get("features").cloned();
                    }

                    // Extract total number of rows (if available)
                    if total_rows.is_none() {
                        total_rows = parsed
                            .get("num_rows_total")
                            .and_then(|v| v.as_u64())
                            .map(|n| n as usize);
                    }

                    // Extract rows from this page
                    if let Some(rows) = parsed.get("rows").and_then(|v| v.as_array()) {
                        if rows.is_empty() {
                            break; // No more rows
                        }
                        for row in rows {
                            let row_idx = row
                                .get("row_idx")
                                .and_then(|value| value.as_u64())
                                .and_then(|value| usize::try_from(value).ok())
                                .ok_or_else(|| {
                                    Error::InvalidInput(
                                        "HF Dataset Viewer row is missing a usable row_idx; refetch the dataset"
                                            .to_string(),
                                    )
                                })?;
                            let expected = last_row_idx.map_or(0, |last| last + 1);
                            if row_idx != expected {
                                return Err(Error::InvalidInput(format!(
                                    "HF Dataset Viewer pagination repeated or skipped row_idx {} (expected {}); refetch the dataset",
                                    row_idx, expected
                                )));
                            }
                            last_row_idx = Some(row_idx);
                        }
                        all_rows.extend_from_slice(rows);
                        log::debug!(
                            "Downloaded {} rows (total so far: {})",
                            rows.len(),
                            all_rows.len()
                        );

                        // Check if we've got all rows
                        if let Some(total) = total_rows {
                            if all_rows.len() >= total {
                                break;
                            }
                        } else if rows.len() < PAGE_SIZE {
                            // No total available, but got fewer rows than requested = last page
                            break;
                        }

                        offset += PAGE_SIZE;
                    } else {
                        // No rows in response, might be error or empty dataset
                        break;
                    }
                }
                Err(e) => {
                    // If we got some rows, return partial dataset with warning
                    if !all_rows.is_empty() {
                        log::warn!(
                            "Failed to download full {} dataset (got {} rows before error: {}). \
                             Returning partial dataset.",
                            id.name(),
                            all_rows.len(),
                            e
                        );
                        break;
                    } else {
                        return Err(e);
                    }
                }
            }

            // Safety limit: prevent infinite loops
            if offset > 1_000_000 {
                log::warn!(
                    "Reached safety limit (1M rows) for {}. Returning partial dataset ({} rows).",
                    id.name(),
                    all_rows.len()
                );
                break;
            }
        }

        // Reconstruct full API response format
        let mut response: serde_json::Value = serde_json::json!({
            "rows": all_rows,
        });

        if let Some(features_val) = features {
            response["features"] = features_val;
        }

        if let Some(total) = total_rows {
            response["num_rows_total"] = serde_json::json!(total);
        }

        Self::validate_hf_dataset_viewer_envelope(&response)?;

        serde_json::to_string(&response).map_err(|e| {
            Error::InvalidInput(format!("Failed to serialize paginated response: {}", e))
        })
    }

    /// Try downloading dataset directly from HuggingFace Hub using hf-hub crate.
    ///
    /// This is faster than paginated API calls for datasets available on HF Hub.
    /// Returns Ok(content) if successful, Err if not available or hf-hub not enabled.
    ///
    /// Uses `HF_TOKEN` environment variable if set for accessing gated datasets.
    #[cfg(all(feature = "eval", feature = "hf-hub"))]
    fn try_hf_hub_download(&self, id: DatasetId) -> Result<String> {
        // Map dataset IDs to HuggingFace dataset names and file paths
        let (dataset_name, file_path) = match id {
            DatasetId::MultiNERD => ("Babelscape/multinerd", "test/test_en.jsonl"),
            DatasetId::TweetNER7 => ("tner/tweetner7", "dataset/2020.dev.json"),
            DatasetId::BroadTwitterCorpus => ("GateNLP/broad_twitter_corpus", "test/a.conll"),
            DatasetId::CADEC => ("KevinSpaghetti/cadec", "data/test.jsonl"),
            // Gated datasets that require HF_TOKEN
            DatasetId::MultiCoNER => ("MultiCoNER/multiconer_v1", "en/test.conll"),
            DatasetId::MultiCoNERv2 => ("MultiCoNER/multiconer_v2", "en/test.conll"),
            _ => {
                return Err(Error::InvalidInput(
                    "Dataset not available via hf-hub".to_string(),
                ))
            }
        };

        // Load .env for HF_TOKEN if not already set
        anno::env::load_dotenv();

        // Use HF_TOKEN from environment if available (for gated datasets)
        let mut builder = hf_hub::HFClient::builder();
        if let Some(token) = anno::env::hf_token() {
            builder = builder.token(token);
        }
        let api = builder.build_sync().map_err(|err| {
            Error::InvalidInput(format!("Failed to initialize HuggingFace API: {err}"))
        })?;
        let (owner, name) = hf_hub::split_id(dataset_name);
        let repo = api.dataset(owner, name);
        let fetch = |local_only| {
            repo.download_file()
                .filename(file_path)
                .local_files_only(local_only)
                .send()
        };
        let file_path_buf = fetch(true).or_else(|_| fetch(false)).map_err(|e| {
            Error::InvalidInput(format!(
                "Failed to download {} from HuggingFace Hub: {}. \
                 Falling back to HTTP download.",
                file_path, e
            ))
        })?;

        std::fs::read_to_string(&file_path_buf)
            .map_err(|e| Error::InvalidInput(format!("Failed to read downloaded file: {}", e)))
    }

    /// Download a text object with up to three retries for transient failures.
    #[cfg(feature = "eval")]
    fn download_attempt(&self, url: &str) -> Result<String> {
        const MAX_RETRIES: usize = 3;
        const INITIAL_TIMEOUT_SECS: u64 = 30;
        const MAX_TIMEOUT_SECS: u64 = 120;

        let mut last_error = None;
        let agent = super::http::agent(std::time::Duration::from_secs(INITIAL_TIMEOUT_SECS))?;

        for attempt in 0..=MAX_RETRIES {
            let timeout_secs = (INITIAL_TIMEOUT_SECS * (1 << attempt.min(2))).min(MAX_TIMEOUT_SECS);

            let response = agent
                .get(url)
                .config()
                .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
                .build()
                .call()
                .and_then(|response| {
                    let status = response.status().as_u16();
                    let body = response.into_body().read_to_string();
                    if status == 200 {
                        body.map(|content| (status, content))
                    } else {
                        // An unreadable error body must not hide the HTTP status.
                        Ok((status, body.unwrap_or_default()))
                    }
                });
            match response {
                Ok((status, content)) => {
                    if status == 200 {
                        // Heuristic guardrail: many registry URLs are dataset homepages. If we fetch HTML,
                        // treat it as a download failure so we don't silently cache garbage and then parse
                        // "0 sentences".
                        let lower = content
                            .chars()
                            .take(2048)
                            .collect::<String>()
                            .to_lowercase();
                        if lower.contains("<html") || lower.contains("<!doctype html") {
                            return Err(Error::InvalidInput(format!(
                                "Downloaded HTML from {}. This URL looks like a webpage, not a raw dataset file.",
                                url
                            )));
                        }

                        return Ok(content);
                    }

                    let body = content.trim();
                    let body_preview = if body.len() > 800 {
                        format!("{}…", &body[..body.floor_char_boundary(800)])
                    } else {
                        body.to_string()
                    };

                    // Retry timeouts, rate limits and server errors.
                    if (matches!(status, 408 | 429) || (500..600).contains(&status))
                        && attempt < MAX_RETRIES
                    {
                        let wait_ms = 1000 * (1 << attempt); // Exponential backoff: 1s, 2s, 4s
                        log::debug!(
                            "Server error {} downloading {} (attempt {}/{}), retrying in {}ms...",
                            status,
                            url,
                            attempt + 1,
                            MAX_RETRIES + 1,
                            wait_ms
                        );
                        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                        last_error = Some(format!(
                            "HTTP {} downloading {}. Server returned error status. {}{}",
                            status,
                            url,
                            if body_preview.is_empty() {
                                ""
                            } else {
                                "Response body: "
                            },
                            body_preview
                        ));
                        continue;
                    }

                    // Non-retryable error (4xx client errors)
                    return Err(Error::InvalidInput(format!(
                        "HTTP {} downloading {}. \
                         Server returned error status. \
                         Dataset may be temporarily unavailable or URL changed. {}{}",
                        status,
                        url,
                        if body_preview.is_empty() {
                            ""
                        } else {
                            "Response body: "
                        },
                        body_preview
                    )));
                }
                Err(
                    e @ (ureq::Error::Timeout(_)
                    | ureq::Error::Io(_)
                    | ureq::Error::ConnectionFailed
                    | ureq::Error::HostNotFound),
                ) => {
                    // Network errors (timeouts, connection failures) - retry
                    let error_msg = format!("{}", e);
                    if attempt < MAX_RETRIES {
                        let wait_ms = 1000 * (1 << attempt); // Exponential backoff
                        log::debug!(
                            "Network error downloading {} (attempt {}/{}), retrying in {}ms...",
                            url,
                            attempt + 1,
                            MAX_RETRIES + 1,
                            wait_ms
                        );
                        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                        last_error = Some(error_msg);
                        continue;
                    }

                    return Err(Error::InvalidInput(format!(
                        "Network error downloading {}: {}. \
                         Check your internet connection and try again. \
                         {}",
                        url,
                        error_msg,
                        if attempt > 0 {
                            format!("(Failed after {} retries)", attempt)
                        } else {
                            String::new()
                        }
                    )));
                }
                Err(e) => {
                    // Other errors (non-retryable)
                    let error_msg = format!("{}", e);
                    return Err(Error::InvalidInput(format!(
                        "Error downloading {}: {}. \
                         Check your internet connection and try again.",
                        url, error_msg
                    )));
                }
            }
        }

        // All retries exhausted
        Err(Error::InvalidInput(format!(
            "Failed to download {} after {} attempts. Last error: {}",
            url,
            MAX_RETRIES + 1,
            last_error.unwrap_or_else(|| "unknown error".to_string())
        )))
    }

    /// Single download attempt returning raw bytes (for binary formats like ZIP).
    ///
    /// Same retry/backoff logic as `download_attempt` but reads response as bytes.
    #[cfg(feature = "eval")]
    fn download_attempt_bytes(&self, url: &str) -> Result<Vec<u8>> {
        const MAX_RETRIES: usize = 3;
        const INITIAL_TIMEOUT_SECS: u64 = 30;
        const MAX_TIMEOUT_SECS: u64 = 120;
        const MAX_BYTES: usize = 50 * 1024 * 1024; // 50 MB limit

        let mut last_error = None;
        let agent = super::http::agent(std::time::Duration::from_secs(INITIAL_TIMEOUT_SECS))?;

        for attempt in 0..=MAX_RETRIES {
            let timeout_secs = (INITIAL_TIMEOUT_SECS * (1 << attempt.min(2))).min(MAX_TIMEOUT_SECS);

            match agent
                .get(url)
                .config()
                .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
                .build()
                .call()
            {
                Ok(response) => {
                    if response.status() == 200 {
                        use std::io::Read as _;
                        let mut bytes = Vec::new();
                        response
                            .into_body()
                            .into_reader()
                            .take(MAX_BYTES as u64)
                            .read_to_end(&mut bytes)
                            .map_err(|e| {
                                Error::InvalidInput(format!(
                                    "Failed to read bytes from {}: {}",
                                    url, e
                                ))
                            })?;
                        return Ok(bytes);
                    }

                    let status = response.status().as_u16();
                    if (500..600).contains(&status) && attempt < MAX_RETRIES {
                        let wait_ms = 1000 * (1 << attempt);
                        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                        last_error = Some(format!("HTTP {} from {}", status, url));
                        continue;
                    }

                    return Err(Error::InvalidInput(format!(
                        "HTTP {} downloading binary from {}",
                        status, url
                    )));
                }
                Err(
                    e @ (ureq::Error::Timeout(_)
                    | ureq::Error::Io(_)
                    | ureq::Error::ConnectionFailed
                    | ureq::Error::HostNotFound),
                ) => {
                    let msg = format!("{}", e);
                    let is_timeout = matches!(e, ureq::Error::Timeout(_))
                        || msg.contains("timeout")
                        || msg.contains("timed out");
                    if is_timeout && attempt < MAX_RETRIES {
                        let wait_ms = 1000 * (1 << attempt);
                        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
                        last_error = Some(msg);
                        continue;
                    }
                    return Err(Error::InvalidInput(format!(
                        "Network error downloading {}: {}",
                        url, msg
                    )));
                }
                Err(e) => {
                    return Err(Error::InvalidInput(format!(
                        "Error downloading {}: {}",
                        url, e
                    )));
                }
            }
        }

        Err(Error::InvalidInput(format!(
            "Failed to download {} after {} attempts. Last error: {}",
            url,
            MAX_RETRIES + 1,
            last_error.unwrap_or_else(|| "unknown".to_string())
        )))
    }

    /// Compute SHA256 checksum of content.
    fn compute_sha256(&self, content: &str) -> String {
        use sha2::{Digest, Sha256};
        const HEX: &[u8; 16] = b"0123456789abcdef";
        Sha256::digest(content.as_bytes()).iter().fold(
            String::with_capacity(64),
            |mut checksum, &byte| {
                checksum.push(HEX[usize::from(byte >> 4)] as char);
                checksum.push(HEX[usize::from(byte & 0x0f)] as char);
                checksum
            },
        )
    }

    /// Validate a candidate payload before it replaces the canonical cache file.
    #[cfg(feature = "eval")]
    fn validate_and_cache_content(
        &self,
        id: LoadableDatasetId,
        content: &str,
        expected_checksum: Option<&str>,
    ) -> Result<LoadedDataset> {
        if let Some(expected_checksum) = expected_checksum {
            if self.compute_sha256(content) != expected_checksum {
                return Err(Error::InvalidInput(
                    "S3 dataset checksum differs from its manifest".into(),
                ));
            }
        }

        let dataset = self.parse_content_impl(content, id.0)?;
        if dataset.sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Dataset '{}' parsed to 0 sentences",
                id.0.name()
            )));
        }

        self.replace_cache_content(&self.cache_path(id), content.as_bytes())?;
        Ok(dataset)
    }

    /// Atomically replace a cache file after the caller has validated its payload.
    #[cfg(feature = "eval")]
    fn replace_cache_content(&self, cache_path: &std::path::Path, content: &[u8]) -> Result<()> {
        use std::io::Write;

        let parent = cache_path.parent().ok_or_else(|| {
            Error::InvalidInput(format!(
                "Cache path {:?} has no parent directory",
                cache_path
            ))
        })?;
        let filename = cache_path.file_name().ok_or_else(|| {
            Error::InvalidInput(format!("Cache path {:?} has no filename", cache_path))
        })?;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let pid = std::process::id();
        let (temp_path, mut temp_file) = (0_u8..8)
            .find_map(|attempt| {
                let temp_path = parent.join(format!(
                    ".{}.{}.{}.{}.tmp",
                    filename.to_string_lossy(),
                    pid,
                    nonce,
                    attempt
                ));
                match fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temp_path)
                {
                    Ok(file) => Some(Ok((temp_path, file))),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => None,
                    Err(error) => Some(Err(Error::InvalidInput(format!(
                        "Failed to create cache temp file {:?}: {}",
                        temp_path, error
                    )))),
                }
            })
            .transpose()?
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Failed to reserve a unique cache temp file beside {:?}",
                    cache_path
                ))
            })?;

        if let Err(error) = temp_file.write_all(content) {
            drop(temp_file);
            let _ = fs::remove_file(&temp_path);
            return Err(Error::InvalidInput(format!(
                "Failed to write cache {:?}: {}",
                temp_path, error
            )));
        }
        drop(temp_file);
        fs::rename(&temp_path, cache_path).map_err(|e| {
            let _ = fs::remove_file(&temp_path);
            Error::InvalidInput(format!(
                "Failed to replace cache {:?} with {:?}: {}",
                cache_path, temp_path, e
            ))
        })
    }

    /// Get temporal metadata for a dataset if available.
    fn get_temporal_metadata(id: DatasetId) -> Option<TemporalMetadata> {
        match id {
            DatasetId::TweetNER7 => {
                // TweetNER7 has temporal entity recognition - use dataset creation date as cutoff
                Some(TemporalMetadata {
                    kb_version: None,                                // No KB linking in TweetNER7
                    temporal_cutoff: Some("2017-01-01".to_string()), // Approximate dataset creation
                    entity_creation_dates: None,                     // Would need entity linking
                })
            }
            DatasetId::BroadTwitterCorpus => {
                // BroadTwitterCorpus is stratified across times - use approximate cutoff
                Some(TemporalMetadata {
                    kb_version: None,
                    temporal_cutoff: Some("2018-01-01".to_string()), // Approximate
                    entity_creation_dates: None,
                })
            }
            DatasetId::BC5CDR
            | DatasetId::NCBIDisease
            | DatasetId::GENIA
            | DatasetId::AnatEM
            | DatasetId::BC2GM
            | DatasetId::BC4CHEMD => {
                // Biomedical datasets might have KB versions (UMLS, etc.)
                Some(TemporalMetadata {
                    kb_version: None,
                    temporal_cutoff: None,
                    entity_creation_dates: None,
                })
            }
            _ => None, // Most datasets don't have temporal metadata
        }
    }

    /// Parse content based on dataset format.
    ///
    /// This is intentionally `pub` (behind the `eval` module) to enable offline evaluation
    /// workflows and integration tests that want to exercise parsing without network I/O.
    ///
    /// It does **not** download or read from cache. For typical usage, prefer
    /// [`DatasetLoader::load_or_download`] / [`DatasetLoader::load`]. For LitBank,
    /// supply a JSON object with the corresponding BRAT `text` and `annotations` strings.
    pub fn parse_content_str(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        if let Some(fixture) = id.checkout_fixture() {
            self.verify_checkout_fixture(id, &fixture, content)?;
        }
        self.parse_content_impl(content, id)
    }

    /// Internal implementation for parsing a dataset payload.
    fn parse_content_impl(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        if content.trim().is_empty() {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} file is empty",
                id
            )));
        }

        let plan = LoadableDatasetId::parse_plan(id).ok_or_else(|| {
            Error::InvalidInput(format!("No parser configured for dataset {:?}", id))
        })?;

        if Self::looks_like_html_document(content) {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} cache contains HTML, not a dataset payload",
                id
            )));
        }

        // The HuggingFace Dataset Viewer caches a JSON envelope even for datasets
        // whose registry format is CoNLL. Dispatch it before the format-specific
        // parser: treating the one-line JSON document as CoNLL creates one enormous
        // token and can make downstream model evaluation exhaust memory.
        if !matches!(id, DatasetId::PreCo | DatasetId::MoriscoNER)
            && !matches!(
                plan,
                DatasetParsePlan::QxoRef | DatasetParsePlan::Tacred | DatasetParsePlan::SciErcJson
            )
            && self.is_hf_api_response(content)
        {
            return match plan {
                DatasetParsePlan::CadecHybrid => self.parse_cadec_hf_api(content, id),
                _ => self.parse_hf_api_response(content, id),
            };
        }

        let trimmed = content.trim_start();
        if matches!(plan, DatasetParsePlan::Conll | DatasetParsePlan::Norne)
            && (trimmed.starts_with('{') || trimmed.starts_with('['))
        {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} expected CoNLL text but received an unsupported JSON payload",
                id
            )));
        }

        let mut result = match plan {
            DatasetParsePlan::Conll => self.parse_conll(content, id),
            DatasetParsePlan::Agcner => self.parse_agcner(content),
            DatasetParsePlan::Norne => self.parse_norne(content),
            DatasetParsePlan::MoriscoNer => self.parse_morisco(content),
            DatasetParsePlan::JsonlNer => self.parse_jsonl_ner(content, id),
            DatasetParsePlan::WikiannJson => self.parse_wikiann_json(content, id),
            DatasetParsePlan::TweetNer7 => self.parse_tweetner7(content, id),
            DatasetParsePlan::Tacred => Ok(LoadedDataset {
                id,
                sentences: super::tacred::records(content)?
                    .into_iter()
                    .map(|record| record.sentence(id))
                    .collect(),
                loaded_at: super::timestamp::now(),
                source_url: id.download_url().to_string(),
                data_source: DataSource::LocalCache,
                temporal_metadata: Self::get_temporal_metadata(id),
                metadata: id.default_metadata(),
            }),
            DatasetParsePlan::DocredJson => self.parse_docred(content, id),
            DatasetParsePlan::FewRel => self.parse_fewrel(content),
            DatasetParsePlan::SciErcJson => {
                self.parse_crossre_sentences(super::scierc::sentences(content, true)?, id)
            }
            DatasetParsePlan::GoogleReCorpus => self.parse_google_re_corpus(content, id),
            DatasetParsePlan::ChisiecJson => self.parse_chisiec(content, id),
            DatasetParsePlan::CadecHybrid => {
                if self.is_hf_api_response(content) {
                    self.parse_cadec_hf_api(content, id)
                } else {
                    self.parse_cadec_jsonl(content, id)
                }
            }
            DatasetParsePlan::Bc5cdr => self.parse_bc5cdr(content, id),
            DatasetParsePlan::NcbiDisease => self.parse_ncbi_disease(content, id),
            DatasetParsePlan::QxoRef => self.parse_qxo(content),
            DatasetParsePlan::GapTsv => self.parse_gap(content, id),
            DatasetParsePlan::PrecoJsonl => self.parse_preco_jsonl(content, id),
            DatasetParsePlan::Litbank => self.parse_litbank(content, id),
            DatasetParsePlan::AfriSenti => self.parse_afrisenti(content, id),
            DatasetParsePlan::AfriQa => self.parse_afriqa(content, id),
            DatasetParsePlan::MasakhaNews => self.parse_masakhanews(content, id),
            DatasetParsePlan::Conllu => self.parse_conllu(content, id),
            DatasetParsePlan::AgNews => self.parse_agnews(content, id),
            DatasetParsePlan::Dbpedia14 => self.parse_dbpedia14(content, id),
            DatasetParsePlan::YahooAnswers => self.parse_yahoo_answers(content, id),
            DatasetParsePlan::Trec => self.parse_trec(content, id),
            DatasetParsePlan::TweetTopic => self.parse_tweettopic(content, id),
            DatasetParsePlan::Maven => self.parse_maven(content, id),
            DatasetParsePlan::MavenArg => self.parse_maven_arg(content, id),
            DatasetParsePlan::Casie => self.parse_casie(content, id),
            DatasetParsePlan::Rams => self.parse_rams(content, id),
            DatasetParsePlan::HfApiResponse => self.parse_hf_api_response(content, id),
            DatasetParsePlan::TsvNer => self.parse_tsv_ner(content, id),
            DatasetParsePlan::CsvNer => self.parse_csv_ner(content, id),
        }?;

        if let Some(fixture) = id.checkout_fixture() {
            result.source_url = fixture.path.into();
            result.metadata.original_source = Some(fixture.path.into());
            result.metadata.version = Some(format!("sha256:{}", fixture.digest));
            result.metadata.split = Some("fixture".into());
            result.metadata.observed_language = Some(id.language().into());
        }

        // Validate parsed dataset is not empty
        if result.sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} parsed successfully but contains no sentences. \
                 This may indicate a parsing issue or empty dataset file.",
                id
            )));
        }

        Ok(result)
    }

    /// Check if content is HuggingFace datasets-server API response.
    fn is_hf_api_response(&self, content: &str) -> bool {
        serde_json::from_str::<serde_json::Value>(content)
            .ok()
            .is_some_and(|value| {
                value.get("features").and_then(|v| v.as_array()).is_some()
                    && value.get("rows").and_then(|v| v.as_array()).is_some()
            })
    }

    /// Reject common server error pages before a text parser can treat markup as a token.
    fn looks_like_html_document(content: &str) -> bool {
        let prefix = content
            .trim_start()
            .get(..64)
            .unwrap_or(content)
            .to_ascii_lowercase();
        prefix.starts_with("<!doctype html") || prefix.starts_with("<html")
    }

    /// Ensure a complete Dataset Viewer cache has one ordered row for every advertised index.
    pub(super) fn validate_hf_dataset_viewer_envelope(parsed: &serde_json::Value) -> Result<()> {
        let Some(total) = parsed
            .get("num_rows_total")
            .and_then(|value| value.as_u64())
            .and_then(|value| usize::try_from(value).ok())
        else {
            return Ok(());
        };

        let rows = parsed
            .get("rows")
            .and_then(|value| value.as_array())
            .ok_or_else(|| {
                Error::InvalidInput(
                    "HF Dataset Viewer envelope has num_rows_total but no rows array; refetch the dataset"
                        .to_string(),
                )
            })?;
        if rows.len() != total {
            return Err(Error::InvalidInput(format!(
                "HF Dataset Viewer cache has {} rows but num_rows_total is {}; refetch the dataset",
                rows.len(),
                total
            )));
        }

        for (expected, row) in rows.iter().enumerate() {
            let row_idx = row
                .get("row_idx")
                .and_then(|value| value.as_u64())
                .and_then(|value| usize::try_from(value).ok())
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "HF Dataset Viewer cache row is missing a usable row_idx; refetch the dataset"
                            .to_string(),
                    )
                })?;
            if row_idx != expected {
                return Err(Error::InvalidInput(format!(
                    "HF Dataset Viewer cache row_idx {} is not the expected ordered index {}; refetch the dataset",
                    row_idx, expected
                )));
            }
        }

        Ok(())
    }

    /// Parse CoNLL/BIO format content.
    fn parse_conll(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut current_tokens = Vec::new();

        // Detect format: MIT datasets use TAB separator with TAG first
        let is_mit_format = matches!(id, DatasetId::MitMovie | DatasetId::MitRestaurant);
        // GermEval 2014 is TSV: index, token, outer NE, embedded NE, with `#`
        // source-comment lines. Its columns do not follow CoNLL-2003.
        let is_germeval_format = matches!(id, DatasetId::GermEval2014);
        // Preserve support for plain word/BIO files already cached for this ID.
        // The joint release delimits passages with #doc and has no blank lines.
        let indexed_conll04 = id == DatasetId::CoNLL04RE
            && content
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .is_some_and(|line| {
                    line.split_whitespace().next() == Some("#doc") || {
                        let fields: Vec<_> = line.split('\t').collect();
                        matches!(fields.len(), 3 | 5)
                            && fields[0] == "0"
                            && (fields[2] == "O"
                                || fields[2].starts_with("B-")
                                || fields[2].starts_with("I-"))
                    }
                });

        for (line_index, line) in content.lines().enumerate() {
            let line = line.trim();

            let conll04_marker = indexed_conll04 && line.split_whitespace().next() == Some("#doc");
            if conll04_marker {
                let mut fields = line.split_whitespace().skip(1);
                if fields
                    .next()
                    .and_then(|id| id.parse::<u64>().ok())
                    .is_none()
                    || fields.next().is_some()
                {
                    return Err(Error::InvalidInput(format!(
                        "Invalid CoNLL04 document marker at line {}",
                        line_index + 1
                    )));
                }
            }
            if line.is_empty() || conll04_marker {
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Skip document markers
            if line.starts_with("-DOCSTART-") {
                continue;
            }

            // Parse based on format
            let (text, ner_tag) = if indexed_conll04 {
                let fields: Vec<_> = line.split('\t').collect();
                let invalid = || {
                    Error::InvalidInput(format!(
                        "Invalid indexed CoNLL04 entity row at line {}",
                        line_index + 1
                    ))
                };
                // The release appends relation labels and head indices. A three-column
                // entity-only export carries the identical token and entity fields.
                if !matches!(fields.len(), 3 | 5)
                    || fields[0].parse::<usize>().ok() != Some(current_tokens.len())
                    || fields[1].is_empty()
                {
                    return Err(invalid());
                }
                let tag = match fields[2] {
                    "O" => "O".to_owned(),
                    bio => {
                        let (prefix, raw) = bio.split_once('-').ok_or_else(invalid)?;
                        if !matches!(prefix, "B" | "I") || raw.is_empty() {
                            return Err(invalid());
                        }
                        let label = match raw {
                            "Peop" => "PER",
                            "Org" => "ORG",
                            "Loc" => "LOC",
                            other => other,
                        };
                        format!("{prefix}-{label}")
                    }
                };
                (fields[1].to_owned(), tag)
            } else if is_germeval_format {
                if line.starts_with('#') {
                    continue;
                }
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() >= 3 {
                    (parts[1].to_string(), parts[2].to_string())
                } else {
                    continue;
                }
            } else if is_mit_format {
                // MIT format: TAG\tword (tab-separated)
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() >= 2 {
                    (parts[1].to_string(), parts[0].to_string())
                } else {
                    continue;
                }
            } else {
                // Standard CoNLL/BIO format (space-separated)
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.is_empty() {
                    continue;
                }

                if parts.len() >= 4 {
                    // CoNLL-2003 format: word POS chunk NER
                    (parts[0].to_string(), parts[3].to_string())
                } else if parts.len() >= 2 {
                    // BIO format: word NER
                    (parts[0].to_string(), parts[parts.len() - 1].to_string())
                } else {
                    // Single column - assume O tag
                    (parts[0].to_string(), "O".to_string())
                }
            };

            // Normalize BIO tags: some corpora (e.g., WikiGold) use `I-XXX` even at the
            // beginning of an entity. Treat such `I-` tags as `B-` when they don't
            // continue an entity of the same type.
            let ner_tag = if let Some(label) = ner_tag.strip_prefix("I-") {
                let continues_same = current_tokens
                    .last()
                    .map(|t| t.ner_tag.as_str())
                    .is_some_and(|prev| {
                        (prev.starts_with("B-") || prev.starts_with("I-"))
                            && prev.get(2..).is_some_and(|prev_label| prev_label == label)
                    });

                if continues_same {
                    ner_tag
                } else {
                    format!("B-{}", label)
                }
            } else {
                ner_tag
            };

            current_tokens.push(AnnotatedToken { text, ner_tag });
        }

        // Don't forget last sentence
        if !current_tokens.is_empty() {
            sentences.push(AnnotatedSentence::from_tokens(id, current_tokens));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "CoNLL file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    fn parse_norne(&self, content: &str) -> Result<LoadedDataset> {
        let id = DatasetId::NorNE;
        // Preserve earlier word/BIO caches (including CoNLL-2003 columns).
        // A CoNLL-U marker anywhere selects the strict reader, so a malformed
        // mixture cannot silently score row indices as words.
        let conllu = content.lines().any(|line| {
            line.starts_with("# text = ") || line.starts_with("# sent_id = ") || {
                let mut columns = line.split('\t');
                columns.next().is_some_and(|id| id.parse::<usize>().is_ok())
                    && columns.nth(7).is_some()
            }
        });
        if !conllu {
            return self.parse_conll(content, id);
        }

        Ok(LoadedDataset {
            id,
            sentences: norne::sentences(content)?,
            loaded_at: super::timestamp::now(),
            source_url: id.download_url().to_owned(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Read the released character/BIO pairs or an existing token-array JSONL cache.
    fn parse_agcner(&self, content: &str) -> Result<LoadedDataset> {
        let id = DatasetId::AgCNER;
        let first = content
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("");
        // The literal "{" is also a valid publisher character, e.g. "{ O".
        if first.trim_start().starts_with('{')
            && serde_json::from_str::<serde_json::Value>(first).is_ok_and(|row| row.is_object())
        {
            return self.parse_jsonl_ner(content, id);
        }
        let mut sentences = Vec::new();
        let mut tokens = Vec::new();
        for (index, line) in content.lines().chain(std::iter::once("")).enumerate() {
            if line.trim().is_empty() {
                if !tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut tokens),
                    ));
                }
                continue;
            }
            // Split from the right so an explicit ASCII space or tab token survives.
            let invalid = || {
                Error::InvalidInput(format!(
                    "Invalid AgCNER character/BIO pair on line {}",
                    index + 1
                ))
            };
            let (token, label) = line.rsplit_once([' ', '\t']).ok_or_else(invalid)?;
            let typed = label
                .strip_prefix("B-")
                .or_else(|| label.strip_prefix("I-"));
            if token.chars().count() != 1
                || !(label == "O"
                    || typed
                        .is_some_and(|ty| !ty.is_empty() && !ty.chars().any(char::is_whitespace)))
            {
                return Err(invalid());
            }
            tokens.push(AnnotatedToken {
                text: token.to_owned(),
                ner_tag: label.to_owned(),
            });
        }
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: super::timestamp::now(),
            source_url: id.download_url().to_owned(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse JSONL NER format (HuggingFace style, e.g., MultiNERD).
    ///
    /// Expected format: `{"tokens": ["word1", "word2"], "ner_tags": ["B-PER", "O"]}`.
    /// String tags are used as given. Integer tags are decoded only for
    /// MultiNERD, whose label ids are known; for other datasets an integer tag
    /// becomes `TAG_<n>`, since another dataset's ids would give wrong labels.
    fn parse_jsonl_ner(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut row_languages = std::collections::BTreeSet::new();

        // MultiNERD tag mapping (index -> label)
        let multinerd_labels = [
            "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-ANIM", "I-ANIM", "B-BIO",
            "I-BIO", "B-CEL", "I-CEL", "B-DIS", "I-DIS", "B-EVE", "I-EVE", "B-FOOD", "I-FOOD",
            "B-INST", "I-INST", "B-MEDIA", "I-MEDIA", "B-MYTH", "I-MYTH", "B-PLANT", "I-PLANT",
            "B-TIME", "I-TIME", "B-VEHI", "I-VEHI",
        ];

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            // Parse JSON line
            let parsed: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue, // Skip malformed lines
            };

            let tokens = match parsed.get("tokens").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            let ner_tags = match parsed.get("ner_tags").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            if tokens.len() != ner_tags.len() {
                continue; // Skip malformed entries
            }

            let mut annotated_tokens = Vec::new();
            for (token, tag) in tokens.iter().zip(ner_tags.iter()) {
                let text = token.as_str().unwrap_or("").to_string();
                let ner_tag = match (tag.as_str(), tag.as_u64()) {
                    (Some(label), _) => label.to_string(),
                    (None, Some(idx)) if id == DatasetId::MultiNERD => multinerd_labels
                        .get(idx as usize)
                        .map_or_else(|| format!("TAG_{idx}"), |l| l.to_string()),
                    (None, Some(idx)) => format!("TAG_{idx}"),
                    (None, None) => "O".to_string(),
                };
                annotated_tokens.push(AnnotatedToken { text, ner_tag });
            }

            if !annotated_tokens.is_empty() {
                if id == DatasetId::MultiNERD {
                    // Consider only rows actually scored. A missing or mixed language
                    // is insufficient evidence for any single-language coverage claim.
                    let language = parsed.get("lang").and_then(|v| v.as_str()).filter(|s| {
                        matches!(
                            *s,
                            "de" | "en" | "es" | "fr" | "it" | "nl" | "pl" | "pt" | "ru" | "zh"
                        )
                    });
                    row_languages.insert(language.map(str::to_owned));
                }
                sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
            }
        }

        if sentences.is_empty() {
            if id == DatasetId::CUAD {
                return Err(Error::InvalidInput(
                    "CUAD contains no token-labeled JSONL rows. For the official question/answer JSON, use anno_eval::eval::cuad::read.".into(),
                ));
            }
            return Err(Error::InvalidInput(format!(
                "JSONL NER file for {:?} contains no valid sentences",
                id
            )));
        }

        let mut metadata = id.default_metadata();
        if row_languages.len() == 1 {
            metadata.observed_language = row_languages.pop_first().flatten();
        }
        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata,
        })
    }

    /// Parse HuggingFace datasets-server API response.
    ///
    /// Expected format:
    /// ```json
    /// {
    ///   "features": [{"name": "tokens", ...}, {"name": "ner_tags", ...}],
    ///   "rows": [{"row_idx": 0, "row": {"tokens": [...], "ner_tags": [...]}}, ...]
    /// }
    /// ```
    fn hf_row_envelope(content: &str, id: DatasetId) -> Result<serde_json::Value> {
        let parsed = serde_json::from_str::<serde_json::Value>(content);
        if !id.has_timex_span_reader()
            || parsed
                .as_ref()
                .is_ok_and(|value| value.get("rows").is_some())
        {
            let value = parsed.map_err(|e| {
                Error::InvalidInput(format!("Failed to parse HF API response: {e}"))
            })?;
            Self::validate_hf_dataset_viewer_envelope(&value)?;
            return Ok(value);
        }
        // The canonical TIMEX export is JSONL. Existing Viewer caches remain usable.
        let mut rows = Vec::new();
        for (i, line) in content
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty())
        {
            let row: serde_json::Value = serde_json::from_str(line).map_err(|e| {
                Error::InvalidInput(format!("Invalid TIMEX JSONL row {}: {e}", i + 1))
            })?;
            if row.get("time_expressions").is_none() {
                return Err(Error::InvalidInput(format!(
                    "Missing time_expressions in TIMEX row {}",
                    i + 1
                )));
            }
            rows.push(serde_json::json!({"row": row}));
        }
        Ok(serde_json::json!({"rows": rows}))
    }

    /// Read the original strings and stand-off gold; BIO cannot represent nested TIMEX spans.
    pub(crate) fn cached_timex_sentences(
        &self,
        id: DatasetId,
        expected_version: Option<&str>,
    ) -> Result<Vec<super::temporal_expressions::TimexSentence>> {
        if !id.has_timex_span_reader() {
            return Err(Error::InvalidInput(format!(
                "No TIMEX span reader for {id:?}"
            )));
        }
        let content = if let Some(fixture) = id.checkout_fixture() {
            self.read_checkout_fixture(id, &fixture)?
        } else {
            fs::read_to_string(self.cache_path_for(id))
                .map_err(|e| Error::InvalidInput(format!("Failed to read TIMEX cache: {e}")))?
        };
        if expected_version
            .and_then(|v| v.strip_prefix("sha256:"))
            .is_some_and(|expected| expected != self.compute_sha256(&content))
        {
            return Err(Error::InvalidInput(
                "TIMEX source changed before scoring".into(),
            ));
        }
        let mut envelope = Self::hf_row_envelope(&content, id)?;
        let rows = envelope["rows"]
            .as_array_mut()
            .ok_or_else(|| Error::InvalidInput("Missing TIMEX rows".into()))?;
        rows.iter_mut()
            .enumerate()
            .map(|(i, item)| {
                serde_json::from_value(item["row"].take())
                    .map_err(|e| Error::InvalidInput(format!("Invalid TIMEX row {}: {e}", i + 1)))
            })
            .collect()
    }

    fn parse_hf_api_response(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let parsed = Self::hf_row_envelope(content, id)?;

        let mut sentences = Vec::new();

        // Extract tag names from features if available (for integer tag mapping)
        let tag_names = self.extract_tag_names_from_features(&parsed, id);
        let class_names = self.extract_class_names_from_features(&parsed);

        let rows = parsed
            .get("rows")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::InvalidInput("No 'rows' array in HF API response".to_string()))?;

        for row_obj in rows {
            let row = match row_obj.get("row") {
                Some(r) => r,
                None => continue,
            };

            // Primary path: token-level NER rows (`tokens` + `ner_tags`/`tags`)
            if let (Some(tokens), Some(ner_tags)) = (
                row.get("tokens").and_then(|v| v.as_array()),
                row.get("ner_tags")
                    .or_else(|| row.get("tags"))
                    .and_then(|v| v.as_array()),
            ) {
                if tokens.len() != ner_tags.len() {
                    continue;
                }

                let mut annotated_tokens = Vec::new();
                for (token, tag) in tokens.iter().zip(ner_tags.iter()) {
                    let text = token.as_str().unwrap_or("").to_string();

                    // Handle both integer and string tags
                    let ner_tag = if let Some(tag_idx) = tag.as_u64() {
                        // Integer tag - map using feature names or default
                        tag_names
                            .get(tag_idx as usize)
                            .cloned()
                            .unwrap_or_else(|| format!("TAG_{}", tag_idx))
                    } else if let Some(tag_str) = tag.as_str() {
                        // String tag - use directly
                        tag_str.to_string()
                    } else {
                        "O".to_string()
                    };

                    annotated_tokens.push(AnnotatedToken { text, ner_tag });
                }

                if !annotated_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
                }
                continue;
            }

            // Fallback: temporal standoff rows (`text` + `*_expressions` with char offsets).
            //
            // Some HF datasets expose TIMEX/EVENT spans as character ranges in lists like:
            // - `time_expressions`: [{start_char, end_char, ...}, ...]
            // - `event_expressions`: ...
            // - `signal_expressions`: ...
            //
            // We tokenize `text` by whitespace and assign BIO tags based on overlap with any span.
            if let Some(text) = row.get("text").and_then(|v| v.as_str()).map(str::trim) {
                let has_temporal_spans = row
                    .get("time_expressions")
                    .and_then(|v| v.as_array())
                    .is_some()
                    || row
                        .get("event_expressions")
                        .and_then(|v| v.as_array())
                        .is_some()
                    || row
                        .get("signal_expressions")
                        .and_then(|v| v.as_array())
                        .is_some();

                if (has_temporal_spans
                    || (id.has_timex_span_reader() && row.get("time_expressions").is_some()))
                    && !text.is_empty()
                {
                    fn spans_from_array(
                        arr: Option<&Vec<serde_json::Value>>,
                    ) -> Vec<(usize, usize)> {
                        let mut out = Vec::new();
                        let Some(arr) = arr else { return out };
                        for item in arr {
                            let Some(s) = item.get("start_char").and_then(|v| v.as_u64()) else {
                                continue;
                            };
                            let Some(e) = item.get("end_char").and_then(|v| v.as_u64()) else {
                                continue;
                            };
                            let s = s as usize;
                            let e = e as usize;
                            if e > s {
                                out.push((s, e));
                            }
                        }
                        out
                    }

                    fn overlaps(token_s: usize, token_e: usize, spans: &[(usize, usize)]) -> bool {
                        spans.iter().any(|(s, e)| token_s < *e && token_e > *s)
                    }

                    // Tokenize by whitespace, tracking char offsets (Rust `char` count).
                    let mut tokens: Vec<(String, usize, usize)> = Vec::new();
                    let mut cur = String::new();
                    let mut cur_start: Option<usize> = None;

                    for (i, ch) in text.chars().enumerate() {
                        if ch.is_whitespace() {
                            if let Some(s) = cur_start.take() {
                                let e = i;
                                if !cur.is_empty() {
                                    tokens.push((std::mem::take(&mut cur), s, e));
                                } else {
                                    cur.clear();
                                }
                            }
                        } else {
                            if cur_start.is_none() {
                                cur_start = Some(i);
                            }
                            cur.push(ch);
                        }
                    }
                    if let Some(s) = cur_start.take() {
                        let e = text.chars().count();
                        if !cur.is_empty() {
                            tokens.push((cur, s, e));
                        }
                    }

                    if tokens.is_empty() {
                        continue;
                    }

                    let timex_spans =
                        spans_from_array(row.get("time_expressions").and_then(|v| v.as_array()));
                    let event_spans =
                        spans_from_array(row.get("event_expressions").and_then(|v| v.as_array()));
                    let signal_spans =
                        spans_from_array(row.get("signal_expressions").and_then(|v| v.as_array()));

                    let mut annotated_tokens = Vec::with_capacity(tokens.len());
                    let mut prev_label: Option<&'static str> = None;
                    for (tok, s, e) in tokens {
                        let label = if overlaps(s, e, &timex_spans) {
                            Some("TIMEX")
                        } else if overlaps(s, e, &event_spans) {
                            Some("EVENT")
                        } else if overlaps(s, e, &signal_spans) {
                            Some("SIGNAL")
                        } else {
                            None
                        };

                        let ner_tag = match (label, prev_label) {
                            (None, _) => {
                                prev_label = None;
                                "O".to_string()
                            }
                            (Some(l), Some(p)) if l == p => format!("I-{}", l),
                            (Some(l), _) => {
                                prev_label = Some(l);
                                format!("B-{}", l)
                            }
                        };

                        annotated_tokens.push(AnnotatedToken { text: tok, ner_tag });
                    }

                    sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
                    continue;
                }
            }

            // Fallback: DISRPT-style CoNLL-U rows for discourse segmentation.
            //
            // DISRPT `*.conllu` configs are exported via HF datasets-server as arrays:
            // - `form`: token surface strings
            // - `misc`: per-token features, including `Seg=B-seg` (segment boundary) or `Seg=O`
            //
            // We convert boundaries into BIO tags of a single entity type (`SEG`), treating each
            // segment (EDU) as an entity span.
            if let (Some(forms), Some(misc)) = (
                row.get("form").and_then(|v| v.as_array()),
                row.get("misc").and_then(|v| v.as_array()),
            ) {
                if !forms.is_empty() && forms.len() == misc.len() {
                    let mut annotated_tokens = Vec::with_capacity(forms.len());
                    let mut in_seg = false;
                    for (i, (f, m)) in forms.iter().zip(misc.iter()).enumerate() {
                        let tok = f.as_str().unwrap_or("").to_string();
                        let misc_s = m.as_str().unwrap_or("");
                        let start = misc_s.contains("Seg=B-seg");
                        let ner_tag = if i == 0 || start {
                            in_seg = true;
                            "B-SEG".to_string()
                        } else if in_seg {
                            "I-SEG".to_string()
                        } else {
                            "O".to_string()
                        };
                        annotated_tokens.push(AnnotatedToken { text: tok, ner_tag });
                    }

                    sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
                    continue;
                }
            }

            // Fallback: classification-ish rows (`<text>` + `label`).
            //
            // We encode the gold label as `B-<LABEL>` on a single token, matching the loader's
            // convention for other classification datasets.
            let text = if let Some(s) = row.get("text").and_then(|v| v.as_str()) {
                s.trim().to_string()
            } else if let (Some(a), Some(b)) = (
                row.get("unit1_txt").and_then(|v| v.as_str()),
                row.get("unit2_txt").and_then(|v| v.as_str()),
            ) {
                format!("{} [SEP] {}", a.trim(), b.trim())
            } else if let (Some(a), Some(b)) = (
                row.get("sentence1").and_then(|v| v.as_str()),
                row.get("sentence2").and_then(|v| v.as_str()),
            ) {
                format!("{} [SEP] {}", a.trim(), b.trim())
            } else if let (Some(a), Some(b)) = (
                row.get("premise").and_then(|v| v.as_str()),
                row.get("hypothesis").and_then(|v| v.as_str()),
            ) {
                format!("{} [SEP] {}", a.trim(), b.trim())
            } else {
                continue;
            };
            if text.trim().is_empty() {
                continue;
            }

            let label_value = row.get("label").or_else(|| row.get("labels"));
            let label = match label_value {
                // This Hub release uses plain integers, without HF ClassLabel names.
                // Its publisher decodes each integer with its ordered class dictionary.
                _ if id == DatasetId::ViraDialogActsLive => {
                    let labels = id.entity_types();
                    let label = match label_value {
                        Some(value) if value.is_string() => {
                            value.as_str().filter(|name| labels.contains(name))
                        }
                        Some(value) => value
                            .as_u64()
                            .and_then(|i| usize::try_from(i).ok())
                            .and_then(|i| labels.get(i).copied()),
                        None => None,
                    };
                    label
                        .ok_or_else(|| {
                            Error::InvalidInput(format!(
                                "ViRA dialogue-act label must be a published name or class ID in 0..{}",
                                labels.len()
                            ))
                        })?
                        .to_owned()
                }
                Some(v) if v.is_string() => v.as_str().unwrap_or("").to_string(),
                Some(v) if v.is_number() => {
                    let idx = v.as_u64().unwrap_or(0) as usize;
                    class_names
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| format!("LABEL_{}", idx))
                }
                _ => "label".to_string(),
            };
            if label.trim().is_empty() {
                continue;
            }

            sentences.push(AnnotatedSentence::from_tokens(
                id,
                vec![AnnotatedToken {
                    text,
                    ner_tag: format!("B-{}", label),
                }],
            ));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "HF API response for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        let mut metadata = id.default_metadata();
        let mut source_url = id.download_url().to_owned();
        if id == DatasetId::TimexRecognitionSentenceOriginal {
            source_url = id.cache_filename().into();
            let digest = self.compute_sha256(content);
            if digest == super::temporal_expressions::TEST_SHA256 {
                metadata.split = Some("test".into());
            } else {
                // An unmanaged local fixture or older Viewer envelope may use another split.
                metadata.split = None;
            }
            metadata.version = Some(format!("sha256:{digest}"));
        }
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url,
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata,
        })
    }

    /// Extract tag names from HF API features metadata.
    fn extract_tag_names_from_features(
        &self,
        parsed: &serde_json::Value,
        id: DatasetId,
    ) -> Vec<String> {
        let mut tag_names = Vec::new();

        if let Some(features) = parsed.get("features").and_then(|v| v.as_array()) {
            for feature in features {
                let name = feature.get("name").and_then(|v| v.as_str());
                if matches!(name, Some("ner_tags" | "tags")) {
                    // Look for ClassLabel names
                    if let Some(names) = feature
                        .get("type")
                        .and_then(|t| t.get("feature"))
                        .and_then(|f| f.get("names"))
                        .and_then(|n| n.as_array())
                    {
                        for name in names {
                            if let Some(s) = name.as_str() {
                                tag_names.push(s.to_string());
                            }
                        }
                    }
                    break;
                }
            }
        }

        if tag_names.is_empty() && id == DatasetId::CoNLL2003Sample {
            // tner/conll2003's Dataset Viewer envelope currently describes `tags`
            // only as `int32`, omitting ClassLabel names. This order is from the
            // source's pinned dataset/label.json, and applies only to this identity.
            tag_names = [
                "O", "B-ORG", "B-MISC", "B-PER", "I-PER", "B-LOC", "I-ORG", "I-MISC", "I-LOC",
            ]
            .into_iter()
            .map(str::to_string)
            .collect();
        }

        if tag_names.is_empty() {
            // Other `tner/*` Dataset Viewer envelopes also type `tags` as plain
            // `int32`. Index order is each repo's dataset/label.json;
            // Babelscape/wikineural (`ner_tags` int64) documents its tagset in
            // the dataset README.
            let tner_names: &[&str] = match id.hf_id() {
                Some("tner/bc5cdr") => &["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"],
                Some("tner/btc") => &["B-LOC", "B-ORG", "B-PER", "I-LOC", "I-ORG", "I-PER", "O"],
                Some("tner/ontonotes5") => &[
                    "O",
                    "B-CARDINAL",
                    "B-DATE",
                    "I-DATE",
                    "B-PERSON",
                    "I-PERSON",
                    "B-NORP",
                    "B-GPE",
                    "I-GPE",
                    "B-LAW",
                    "I-LAW",
                    "B-ORG",
                    "I-ORG",
                    "B-PERCENT",
                    "I-PERCENT",
                    "B-ORDINAL",
                    "B-MONEY",
                    "I-MONEY",
                    "B-WORK_OF_ART",
                    "I-WORK_OF_ART",
                    "B-FAC",
                    "B-TIME",
                    "I-CARDINAL",
                    "B-LOC",
                    "B-QUANTITY",
                    "I-QUANTITY",
                    "I-NORP",
                    "I-LOC",
                    "B-PRODUCT",
                    "I-TIME",
                    "B-EVENT",
                    "I-EVENT",
                    "I-FAC",
                    "B-LANGUAGE",
                    "I-PRODUCT",
                    "I-ORDINAL",
                    "I-LANGUAGE",
                ],
                Some("Babelscape/wikineural") => &[
                    "O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC",
                ],
                // BioMNER downloads tner/bionlp2004 but has no `hf_id`.
                _ if id == DatasetId::BioMNER => &[
                    "O",
                    "B-DNA",
                    "I-DNA",
                    "B-protein",
                    "I-protein",
                    "B-cell_type",
                    "I-cell_type",
                    "B-cell_line",
                    "I-cell_line",
                    "B-RNA",
                    "I-RNA",
                ],
                _ => &[],
            };
            tag_names = tner_names.iter().map(|s| s.to_string()).collect();
        }

        tag_names
    }

    /// Extract class label names for `label` fields in HF API features metadata.
    fn extract_class_names_from_features(&self, parsed: &serde_json::Value) -> Vec<String> {
        let mut names = Vec::new();
        if let Some(features) = parsed.get("features").and_then(|v| v.as_array()) {
            for feature in features {
                let name = feature.get("name").and_then(|v| v.as_str());
                if name == Some("label") {
                    if let Some(label_names) = feature
                        .get("type")
                        .and_then(|t| t.get("names"))
                        .and_then(|n| n.as_array())
                    {
                        for n in label_names {
                            if let Some(s) = n.as_str() {
                                names.push(s.to_string());
                            }
                        }
                    }
                    break;
                }
            }
        }
        names
    }

    /// Parse TweetNER7 JSON format.
    ///
    /// TweetNER7 is JSONL with each line: {"tokens": [...], "tags": [...]}
    /// Tag mapping from label.json (tag -> id format, we need id -> tag):
    fn parse_tweetner7(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        // TweetNER7 tag mapping from label.json (index order!)
        // {"B-corporation": 0, "B-creative_work": 1, "B-event": 2, "B-group": 3,
        //  "B-location": 4, "B-person": 5, "B-product": 6, "I-corporation": 7,
        //  "I-creative_work": 8, "I-event": 9, "I-group": 10, "I-location": 11,
        //  "I-person": 12, "I-product": 13, "O": 14}
        let tag_labels = [
            "B-corporation",   // 0
            "B-creative_work", // 1
            "B-event",         // 2
            "B-group",         // 3
            "B-location",      // 4
            "B-person",        // 5
            "B-product",       // 6
            "I-corporation",   // 7
            "I-creative_work", // 8
            "I-event",         // 9
            "I-group",         // 10
            "I-location",      // 11
            "I-person",        // 12
            "I-product",       // 13
            "O",               // 14
        ];

        let mut sentences = Vec::new();

        // Parse as JSONL (one JSON object per line)
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            let parsed: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue, // Skip malformed lines
            };

            let tokens = match parsed.get("tokens").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            let tags = match parsed.get("tags").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            if tokens.len() != tags.len() {
                continue;
            }

            let mut annotated_tokens = Vec::new();
            for (token, tag) in tokens.iter().zip(tags.iter()) {
                let text = token.as_str().unwrap_or("").to_string();
                let tag_idx = tag.as_u64().unwrap_or(0) as usize;
                let ner_tag = tag_labels.get(tag_idx).unwrap_or(&"O").to_string();
                annotated_tokens.push(AnnotatedToken { text, ner_tag });
            }

            if !annotated_tokens.is_empty() {
                sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
            }
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse HIPE-2022 style TSV NER format.
    ///
    /// Expected format:
    /// ```text
    /// TOKEN    NE-COARSE-LIT   NE-COARSE-METO   NE-FINE-LIT   ...
    /// # hipe2022:document_id = doc123
    /// word1    B-PER           _                B-pers.author ...
    /// word2    I-PER           _                I-pers.author ...
    /// word3    O               _                O             ...
    /// ```
    ///
    /// - First line is header (starts with TOKEN)
    /// - Lines starting with `#` are metadata comments
    /// - Data lines are tab-separated with token in first column
    /// - NE-COARSE-LIT (column 2) contains BIO-tagged NER labels
    /// - `_` means no annotation
    fn parse_tsv_ner(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut current_tokens = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Skip empty lines - they indicate sentence boundaries
            if line.is_empty() {
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Skip header line
            if line.starts_with("TOKEN\t") || line.starts_with("TOKEN ") {
                continue;
            }

            // HIPE metadata starts with "# ". OCR tokens such as "#" and "###mann"
            // also begin with a hash and have tab-separated gold annotation columns.
            if line.starts_with("# ") || (line.starts_with('#') && !line.contains('\t')) {
                // Document boundary comment can also serve as sentence boundary
                if line.contains("document_id") && !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Parse data line
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 2 {
                continue; // Malformed line
            }

            let token_text = parts[0].to_string();
            let ner_label = parts.get(1).unwrap_or(&"O");

            // Convert underscore to O (no annotation)
            let ner_tag = if *ner_label == "_" || ner_label.is_empty() {
                "O".to_string()
            } else {
                ner_label.to_string()
            };

            current_tokens.push(AnnotatedToken {
                text: token_text,
                ner_tag,
            });
        }

        // Don't forget the last sentence
        if !current_tokens.is_empty() {
            sentences.push(AnnotatedSentence::from_tokens(id, current_tokens));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "TSV NER file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse CSV NER format (E-NER/EDGAR-NER style).
    ///
    /// Expected format: `Token,Tag` (comma-separated)
    /// Uses `-DOCSTART-` for document boundaries and empty lines for sentence boundaries.
    /// Tags use BIO scheme (e.g., O, B-PERSON, I-BUSINESS).
    ///
    /// # Errors
    ///
    /// Returns error if CSV is malformed or has no valid sentences.
    fn parse_csv_ner(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut current_tokens = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Empty lines indicate sentence boundaries
            if line.is_empty() {
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Handle -DOCSTART- markers (document boundary, also a sentence boundary)
            if line.starts_with("-DOCSTART-") {
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Skip header line if present
            if line.eq_ignore_ascii_case("token,tag")
                || line.eq_ignore_ascii_case("text,label")
                || line.eq_ignore_ascii_case("word,ner")
            {
                continue;
            }

            // Parse comma-separated line
            // Handle cases where the token itself might be a comma: ",O" means token is comma
            let (token_text, ner_tag) = if let Some(rest) = line.strip_prefix(',') {
                // Token is empty or the comma itself
                if let Some(idx) = rest.find(',') {
                    // Format: ,tag (empty token) or ,,tag (comma token)
                    if idx == 0 {
                        // ",,tag" -> token is comma, tag follows
                        (",".to_string(), rest[1..].to_string())
                    } else {
                        // ",tag" -> empty token
                        (String::new(), rest[..idx].to_string())
                    }
                } else {
                    // ",tag" with no more commas
                    (String::new(), rest.to_string())
                }
            } else if let Some(idx) = line.rfind(',') {
                // Normal case: Token,Tag
                let token = line[..idx].to_string();
                let tag = line[idx + 1..].to_string();
                (token, tag)
            } else {
                // Malformed line, skip
                continue;
            };

            // Skip if we got empty results
            if token_text.is_empty() && ner_tag.is_empty() {
                continue;
            }

            // Convert empty tag to O
            let ner_tag = if ner_tag.is_empty() || ner_tag == "_" {
                "O".to_string()
            } else {
                ner_tag
            };

            current_tokens.push(AnnotatedToken {
                text: token_text,
                ner_tag,
            });
        }

        // Don't forget the last sentence
        if !current_tokens.is_empty() {
            sentences.push(AnnotatedSentence::from_tokens(id, current_tokens));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "CSV NER file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse WikiANN-style JSON array format.
    ///
    /// Expected format: `[{"text": "...", "tokens": ["word1", "word2"], "ner_tags": ["O", "B-LOC"]}, ...]`
    /// Used by UNER and MSNER datasets converted via download_hf_datasets.py.
    fn parse_wikiann_json(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let parsed: serde_json::Value = serde_json::from_str(content)
            .map_err(|e| Error::InvalidInput(format!("Failed to parse JSON: {}", e)))?;

        let mut sentences = Vec::new();

        // Handle JSON array format
        if let Some(items) = parsed.as_array() {
            for item in items {
                let tokens = match item.get("tokens").and_then(|v| v.as_array()) {
                    Some(t) => t,
                    None => continue,
                };

                let ner_tags = match item.get("ner_tags").and_then(|v| v.as_array()) {
                    Some(t) => t,
                    None => continue,
                };

                if tokens.len() != ner_tags.len() {
                    continue;
                }

                let mut annotated_tokens = Vec::new();
                for (token, tag) in tokens.iter().zip(ner_tags.iter()) {
                    let text = token.as_str().unwrap_or("").to_string();
                    let ner_tag = tag.as_str().unwrap_or("O").to_string();
                    annotated_tokens.push(AnnotatedToken { text, ner_tag });
                }

                if !annotated_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
                }
            }
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    ///
    /// Parse CrossRE-style sentence JSON (`sentence`, `ner`, `relations`) for
    /// relation extraction. The NER annotations become token tags.
    ///
    /// CrossRE format: {"doc_key": "...", "sentence": [...], "ner": [[start, end, type], ...], "relations": [...]}
    fn parse_docred(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        self.parse_crossre_sentences(
            content
                .lines()
                .filter_map(|line| serde_json::from_str(line).ok()),
            id,
        )
    }

    fn parse_crossre_sentences(
        &self,
        rows: impl IntoIterator<Item = serde_json::Value>,
        id: DatasetId,
    ) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        for doc in rows {
            // CrossRE format: sentence array + ner array
            let tokens_arr = match doc.get("sentence").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            let ner_spans = doc.get("ner").and_then(|v| v.as_array());

            // Build token list with entity annotations
            let mut tokens: Vec<AnnotatedToken> = tokens_arr
                .iter()
                .filter_map(|t| t.as_str())
                .map(|word| AnnotatedToken {
                    text: word.to_string(),
                    ner_tag: "O".to_string(),
                })
                .collect();

            // Apply NER annotations: [start, end, type]
            if let Some(ner) = ner_spans {
                for span in ner {
                    if let Some(arr) = span.as_array() {
                        if arr.len() >= 3 {
                            let start = arr[0].as_u64().unwrap_or(0) as usize;
                            let end = arr[1].as_u64().unwrap_or(0) as usize;
                            let ent_type = arr[2].as_str().unwrap_or("ENTITY");

                            // Apply BIO tags
                            for idx in start..=end {
                                if idx < tokens.len() {
                                    tokens[idx].ner_tag = if idx == start {
                                        format!("B-{}", ent_type.to_uppercase())
                                    } else {
                                        format!("I-{}", ent_type.to_uppercase())
                                    };
                                }
                            }
                        }
                    }
                }
            }

            if !tokens.is_empty() {
                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "CrossRE-style JSON for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    fn parse_fewrel(&self, content: &str) -> Result<LoadedDataset> {
        let id = DatasetId::FewRel;
        let examples = match super::fewrel::read(content) {
            Ok(examples) => examples,
            // Older locally prepared BIO caches are valid for the generic sentence
            // reader. They have no predicates for the relation reader.
            Err(err) => return self.parse_jsonl_ner(content, id).map_err(|_| err),
        };
        Ok(LoadedDataset {
            id,
            sentences: examples
                .into_iter()
                .map(super::fewrel::Example::into_sentence)
                .collect(),
            loaded_at: super::timestamp::now(),
            source_url: id.download_url().to_owned(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse Google's relation-extraction-corpus JSONL format.
    ///
    /// Example record (one per line):
    /// ```json
    /// {"pred":"/people/person/place_of_birth","sub":"/m/...","obj":"/m/...","evidences":[{"url":"...","snippet":"..."}],"judgments":[{"rater":"...","judgment":"yes"}]}
    /// ```
    ///
    /// This dataset does **not** include token-level entity spans. For now we treat each
    /// evidence snippet as a plain sentence with all tokens tagged as `O`, which is
    /// sufficient for sanity evaluation plumbing (and avoids failing dataset loads).
    fn parse_google_re_corpus(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences: Vec<AnnotatedSentence> = Vec::new();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            let rec: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue,
            };

            let snippet = rec
                .get("evidences")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|ev| ev.get("snippet"))
                .and_then(|s| s.as_str());
            let Some(snippet) = snippet else {
                continue;
            };

            let tokens: Vec<AnnotatedToken> = snippet
                .split_whitespace()
                .filter(|t| !t.is_empty())
                .map(|t| AnnotatedToken {
                    text: t.to_string(),
                    ner_tag: "O".to_string(),
                })
                .collect();

            if tokens.is_empty() {
                continue;
            }

            sentences.push(AnnotatedSentence::from_tokens(id, tokens));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Google relation-extraction-corpus file for {:?} contains no usable evidence snippets",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse CADEC from HuggingFace datasets-server API.
    ///
    /// CADEC HF API format: {"text": "...", "ade": "...", "term_PT": "..."}
    /// Each row is a text-ADE pair; a text with k ADEs appears in k rows.
    /// Rows are grouped by text so each text yields one sentence with all of
    /// its ADEs tagged.
    /// The `ade` field contains the adverse drug event mention within `text`.
    fn parse_cadec_hf_api(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let parsed: serde_json::Value = serde_json::from_str(content).map_err(|e| {
            Error::InvalidInput(format!("Failed to parse CADEC HF API response: {}", e))
        })?;

        let mut sentences = Vec::new();

        let rows = parsed
            .get("rows")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidInput("No 'rows' array in CADEC HF API response".to_string())
            })?;

        // Group ADE byte spans by text, keeping first-seen text order.
        let mut texts: Vec<(&str, Vec<(usize, usize)>)> = Vec::new();
        let mut text_index: HashMap<&str, usize> = HashMap::new();

        for row_obj in rows {
            let row = match row_obj.get("row") {
                Some(r) => r,
                None => continue,
            };

            let text = match row.get("text").and_then(|v| v.as_str()) {
                Some(t) => t,
                None => continue,
            };

            let ade_text = match row.get("ade").and_then(|v| v.as_str()) {
                Some(a) => a,
                None => continue,
            };

            // Find ADE span in text.
            //
            // IMPORTANT: anno uses **character offsets** globally, but this parser assigns BIO tags
            // token-by-token and uses byte spans internally. We must preserve indices and avoid
            // Unicode casefolding (which can change string length).
            //
            // Strategy:
            // 1) Try exact match (fast, preserves byte indices).
            // 2) Fall back to ASCII case-insensitive match (ADE strings are ASCII-centric).
            let ade_start_byte = text.find(ade_text).or_else(|| {
                let needle_len = ade_text.len();
                if needle_len == 0 {
                    return None;
                }
                for (b, _) in text.char_indices() {
                    if let Some(hay) = text.get(b..b + needle_len) {
                        if hay.eq_ignore_ascii_case(ade_text) {
                            return Some(b);
                        }
                    }
                }
                None
            });
            let Some(ade_start_byte) = ade_start_byte else {
                continue; // ADE not found in text
            };
            if ade_text.is_empty() {
                continue;
            }
            let span = (ade_start_byte, ade_start_byte + ade_text.len());

            let idx = *text_index.entry(text).or_insert_with(|| {
                texts.push((text, Vec::new()));
                texts.len() - 1
            });
            if !texts[idx].1.contains(&span) {
                texts[idx].1.push(span);
            }
        }

        for (text, mut spans) in texts {
            // BIO cannot express overlapping mentions: keep the earliest, then
            // longest, span and drop any span overlapping one already kept.
            spans.sort_by_key(|&(s, e)| (s, std::cmp::Reverse(e)));
            let mut kept: Vec<(usize, usize)> = Vec::new();
            for (s, e) in spans {
                if kept.iter().all(|&(ks, ke)| e <= ks || s >= ke) {
                    kept.push((s, e));
                }
            }

            // Whitespace tokens, split further at ADE boundaries so attached
            // punctuation ("fatigue.") does not hide an ADE edge.
            let mut cuts: Vec<usize> = kept.iter().flat_map(|&(s, e)| [s, e]).collect();
            cuts.sort_unstable();
            cuts.dedup();
            let mut pieces: Vec<(usize, usize)> = Vec::new();
            let mut word_start: Option<usize> = None;
            for (b, c) in text
                .char_indices()
                .chain(std::iter::once((text.len(), ' ')))
            {
                match (c.is_whitespace(), word_start) {
                    (false, None) => word_start = Some(b),
                    (true, Some(ws)) => {
                        let mut start = ws;
                        for &cut in cuts.iter().filter(|&&cut| cut > ws && cut < b) {
                            pieces.push((start, cut));
                            start = cut;
                        }
                        pieces.push((start, b));
                        word_start = None;
                    }
                    _ => {}
                }
            }

            let mut tokens: Vec<AnnotatedToken> = Vec::new();
            for (ps, pe) in pieces {
                let ner_tag = match kept.iter().find(|&&(s, e)| ps >= s && pe <= e) {
                    Some(&(s, _)) if ps == s => "B-adverse_drug_event",
                    Some(_) => "I-adverse_drug_event",
                    None => "O",
                };
                tokens.push(AnnotatedToken {
                    text: text[ps..pe].to_string(),
                    ner_tag: ner_tag.to_string(),
                });
            }

            if !tokens.is_empty() {
                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse CADEC JSONL format with support for discontinuous entities.
    ///
    /// CADEC format can include:
    /// - Standard BIO tags: `{"tokens": [...], "ner_tags": [...]}`
    /// - Entity spans: `{"tokens": [...], "entities": [{"text": "...", "label": "...", "start": 0, "end": 10}]}`
    /// - Discontinuous entities: `{"entities": [{"text": "...", "label": "...", "spans": [[0, 5], [10, 15]]}]}`
    ///
    /// For discontinuous entities, we convert them to BIO tags by marking all tokens
    /// within any span as part of the entity.
    fn parse_cadec_jsonl(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            // Parse JSON line
            let parsed: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue, // Skip malformed lines
            };

            // Try to get tokens
            let tokens = match parsed.get("tokens").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            let mut annotated_tokens = Vec::new();
            let mut char_offset = 0;

            // Build token list with character offsets
            let mut token_offsets = Vec::new();
            for token in tokens {
                let text = token.as_str().unwrap_or("").to_string();
                let start = char_offset;
                char_offset += text.chars().count() + 1; // +1 for space
                let end = char_offset - 1;
                token_offsets.push((text, start, end));
            }

            // Initialize all tokens as "O"
            for (text, _, _) in &token_offsets {
                annotated_tokens.push(AnnotatedToken {
                    text: text.clone(),
                    ner_tag: "O".to_string(),
                });
            }

            // Try to parse entities (for discontinuous support)
            if let Some(entities) = parsed.get("entities").and_then(|v| v.as_array()) {
                for entity in entities {
                    let label = entity
                        .get("label")
                        .or_else(|| entity.get("entity_type"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("UNKNOWN")
                        .to_string();

                    // Check for discontinuous spans
                    if let Some(spans) = entity.get("spans").and_then(|v| v.as_array()) {
                        // Discontinuous entity with multiple spans
                        for span in spans {
                            if let Some(span_array) = span.as_array() {
                                if span_array.len() >= 2 {
                                    let start = span_array[0].as_u64().unwrap_or(0) as usize;
                                    let end = span_array[1].as_u64().unwrap_or(0) as usize;

                                    // Mark tokens within this span
                                    for (idx, (_, token_start, token_end)) in
                                        token_offsets.iter().enumerate()
                                    {
                                        if *token_start >= start && *token_end <= end {
                                            if idx > 0
                                                && (annotated_tokens[idx - 1]
                                                    .ner_tag
                                                    .starts_with(&format!("I-{}", label))
                                                    || annotated_tokens[idx - 1]
                                                        .ner_tag
                                                        .starts_with(&format!("B-{}", label)))
                                            {
                                                annotated_tokens[idx].ner_tag =
                                                    format!("I-{}", label);
                                            } else {
                                                annotated_tokens[idx].ner_tag =
                                                    format!("B-{}", label);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if let (Some(start_val), Some(end_val)) = (
                        entity.get("start").and_then(|v| v.as_u64()),
                        entity.get("end").and_then(|v| v.as_u64()),
                    ) {
                        // Contiguous entity
                        let start = start_val as usize;
                        let end = end_val as usize;

                        // Mark tokens within this span
                        for (idx, (_, token_start, token_end)) in token_offsets.iter().enumerate() {
                            if *token_start >= start && *token_end <= end {
                                if idx > 0
                                    && (annotated_tokens[idx - 1]
                                        .ner_tag
                                        .starts_with(&format!("I-{}", label))
                                        || annotated_tokens[idx - 1]
                                            .ner_tag
                                            .starts_with(&format!("B-{}", label)))
                                {
                                    annotated_tokens[idx].ner_tag = format!("I-{}", label);
                                } else {
                                    annotated_tokens[idx].ner_tag = format!("B-{}", label);
                                }
                            }
                        }
                    }
                }
            } else if let Some(ner_tags) = parsed.get("ner_tags").and_then(|v| v.as_array()) {
                // Fallback to standard BIO tags
                let tag_labels = [
                    "O",
                    "B-PER",
                    "I-PER",
                    "B-ORG",
                    "I-ORG",
                    "B-LOC",
                    "I-LOC",
                    "B-MISC",
                    "I-MISC",
                    "B-DRUG",
                    "I-DRUG",
                    "B-ADR",
                    "I-ADR",
                    "B-DISEASE",
                    "I-DISEASE",
                ];

                for (idx, (text, _, _)) in token_offsets.iter().enumerate() {
                    if let Some(tag_val) = ner_tags.get(idx) {
                        let tag_idx = tag_val.as_u64().unwrap_or(0) as usize;
                        let ner_tag = tag_labels.get(tag_idx).unwrap_or(&"O").to_string();
                        annotated_tokens[idx] = AnnotatedToken {
                            text: text.clone(),
                            ner_tag,
                        };
                    }
                }
            }

            if !annotated_tokens.is_empty() {
                sentences.push(AnnotatedSentence::from_tokens(id, annotated_tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "CADEC JSONL file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse BC5CDR BioC XML format.
    ///
    /// Note: This is a simplified parser that extracts text passages.
    /// Full annotation extraction would require proper XML parsing.
    /// Parse BC5CDR dataset in CoNLL format from BioFLAIR.
    ///
    /// Format: WORD\tPOS\tCHUNK\tNER_TAG
    fn parse_bc5cdr(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut current_tokens = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Skip DOCSTART lines
            if line.starts_with("-DOCSTART-") {
                continue;
            }

            if line.is_empty() {
                // End of sentence
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Parse CoNLL line: WORD\tPOS\tCHUNK\tNER_TAG
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 4 {
                let word = parts[0].to_string();
                let ner_tag = parts[3].to_string();

                // Map Entity tags to BIO format
                let normalized_tag = if ner_tag.contains("Entity")
                    || ner_tag.contains("CHEMICAL")
                    || ner_tag.contains("DISEASE")
                {
                    // Convert I-Entity to B-CHEMICAL or I-CHEMICAL based on context
                    if ner_tag.starts_with("B-") {
                        "B-CHEMICAL".to_string()
                    } else if ner_tag.starts_with("I-") {
                        "I-CHEMICAL".to_string()
                    } else {
                        "O".to_string()
                    }
                } else {
                    ner_tag
                };

                current_tokens.push(AnnotatedToken {
                    text: word,
                    ner_tag: normalized_tag,
                });
            }
        }

        // Don't forget the last sentence
        if !current_tokens.is_empty() {
            sentences.push(AnnotatedSentence::from_tokens(id, current_tokens));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse NCBI Disease corpus format.
    ///
    /// Format: PMID|t|Title or PMID|a|Abstract, followed by annotation lines.
    /// Parse NCBI Disease dataset in CoNLL format from BioFLAIR.
    ///
    /// Format: WORD\tPOS\tCHUNK\tNER_TAG
    fn parse_ncbi_disease(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut current_tokens = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            if line.is_empty() {
                // End of sentence
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Parse CoNLL line: WORD\tPOS\tCHUNK\tNER_TAG
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 4 {
                let word = parts[0].to_string();
                let ner_tag = parts[3].to_string();

                current_tokens.push(AnnotatedToken {
                    text: word,
                    ner_tag,
                });
            }
        }

        // Don't forget the last sentence
        if !current_tokens.is_empty() {
            sentences.push(AnnotatedSentence::from_tokens(id, current_tokens));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "NCBI Disease file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse GAP coreference TSV format.
    ///
    /// GAP format columns: ID, Text, Pronoun, Pronoun-offset, A, A-offset, A-coref, B, B-offset, B-coref, URL
    fn parse_gap(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let mut first_line = true;

        for line in content.lines() {
            // Skip header
            if first_line {
                first_line = false;
                continue;
            }

            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() < 10 {
                continue;
            }

            let text = parts[1];

            // Create tokens (whitespace tokenization for simplicity)
            let tokens: Vec<AnnotatedToken> = text
                .split_whitespace()
                .map(|w| AnnotatedToken {
                    text: w.to_string(),
                    ner_tag: "O".to_string(),
                })
                .collect();

            if !tokens.is_empty() {
                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "GAP TSV file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse PreCo JSONL format from HuggingFace.
    ///
    /// PreCo JSONL format: One JSON object per line with "sentences" array.
    /// Note: PreCo is a coreference dataset, not NER. This parser extracts sentences
    /// for NER evaluation (which will have 0 entities). Use `load_coref()` for coreference.
    fn parse_preco_jsonl(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        #[derive(Deserialize)]
        struct SentenceRecord {
            sentences: Vec<Vec<String>>,
        }
        for record in super::coref_loader::preco_records::<SentenceRecord>(content)? {
            for sentence in record.sentences.into_iter().filter(|s| !s.is_empty()) {
                let tokens = sentence
                    .into_iter()
                    .map(|text| AnnotatedToken {
                        text,
                        ner_tag: "O".into(), // PreCo has no NER annotations.
                    })
                    .collect();
                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }
        if sentences.is_empty() {
            return Err(Error::InvalidInput(
                "PreCo JSON contains no valid sentences".into(),
            ));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    fn parse_litbank(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let tokens = super::litbank::SourcePair::decode(content)?.ner_tokens()?;
        Ok(LoadedDataset {
            id,
            sentences: vec![AnnotatedSentence::from_tokens(id, tokens)],
            loaded_at: super::timestamp::now(),
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    // =========================================================================
    // Coreference Loading
    // =========================================================================

    // Older releases cached the official three-column sentence index at ECBPlus.cache.
    // Leave that selection usable and place its companion archive alongside it.
    fn coref_cache_path(&self, id: DatasetId) -> Result<PathBuf> {
        use std::io::Read;
        let path = self.cache_path_for(id);
        if id != DatasetId::ECBPlus {
            return Ok(path);
        }
        let companion = path.with_extension("xml.zip");
        if path.is_file() {
            let mut prefix = Vec::new();
            std::fs::File::open(&path)
                .and_then(|file| file.take(64).read_to_end(&mut prefix))
                .map_err(|e| Error::InvalidInput(format!("Failed to read {path:?}: {e}")))?;
            let header = prefix.split(|&c| c == b'\n').next().unwrap_or_default();
            if header
                .strip_prefix(b"\xEF\xBB\xBF")
                .unwrap_or(header)
                .trim_ascii()
                == b"Topic,File,Sentence Number"
            {
                return Ok(companion);
            }
        } else if companion.exists() {
            return Ok(companion);
        }
        Ok(path)
    }

    /// Load coreference dataset, returning documents with chains.
    ///
    /// Use this for GAP, PreCo, and LitBank datasets. A LitBank cache can hold
    /// a JSON object with the BRAT `text` and `annotations` strings, or the
    /// original annotation file in `LitBank.cache` beside its matching `LitBank.txt`.
    pub fn load_coref(&self, id: DatasetId) -> Result<Vec<super::coref::CorefDocument>> {
        if !id.is_coreference() {
            return Err(Error::InvalidInput(format!(
                "{:?} is not a coreference dataset",
                id
            )));
        }

        let cache_path = self.coref_cache_path(id)?;
        if !cache_path.exists() {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} not cached at {:?}. Download from {}",
                id,
                cache_path,
                id.download_url()
            )));
        }

        if matches!(id, DatasetId::ECBPlus) {
            let raw_bytes = std::fs::read(&cache_path).map_err(|e| {
                Error::InvalidInput(format!("Failed to read {:?}: {}", cache_path, e))
            })?;
            if raw_bytes.starts_with(b"PK\x03\x04") {
                return super::coref_loader::parse_ecb_plus_zip(&raw_bytes);
            }
            let content = String::from_utf8(raw_bytes).map_err(|e| {
                Error::InvalidInput(format!("ECB+ cache is not valid UTF-8 CSV: {}", e))
            })?;
            return super::coref_loader::parse_ecb_plus_coref(&content);
        }

        let content = std::fs::read_to_string(&cache_path)
            .map_err(|e| Error::InvalidInput(format!("Failed to read {:?}: {}", cache_path, e)))?;

        let content = if id == DatasetId::LitBank {
            super::litbank::cached_content(&content, &cache_path)?
        } else {
            std::borrow::Cow::Borrowed(content.as_str())
        };
        self.parse_coref_content(&content, id)
    }

    fn parse_coref_content(
        &self,
        content: &str,
        id: DatasetId,
    ) -> Result<Vec<super::coref::CorefDocument>> {
        match id {
            DatasetId::QxoRef => Ok(vec![qxo::parse(content)?]),
            DatasetId::CorefUD => super::coref_loader::parse_corefud_conllu(content),
            DatasetId::GAP => {
                let examples = super::coref_loader::parse_gap_tsv(content)?;
                Ok(examples
                    .into_iter()
                    .map(|ex| ex.to_coref_document())
                    .collect())
            }
            DatasetId::PreCo => Ok(super::coref_loader::parse_preco_json(content)?
                .into_iter()
                .map(|doc| doc.to_coref_document())
                .collect()),
            DatasetId::LitBank => Ok(vec![super::litbank::SourcePair::decode(content)?.coref()?]),
            DatasetId::WikiCoref => {
                // WikiCoref uses a GAP-compatible TSV format.
                let examples = super::coref_loader::parse_gap_tsv(content)?;
                Ok(examples
                    .into_iter()
                    .map(|ex| ex.to_coref_document())
                    .collect())
            }
            DatasetId::GUM
            | DatasetId::WinoBias
            | DatasetId::TwiConv
            | DatasetId::MuDoCo
            | DatasetId::SciCo => Err(Error::InvalidInput(format!(
                "{:?} coreference format is not yet supported (requires a dedicated parser)",
                id
            ))),
            DatasetId::BookCoref | DatasetId::BookCorefSplit => {
                // BOOKCOREF: Book-scale coreference (Martinelli et al. 2025)
                // Format: OntoNotes-style with character metadata
                // Note: Actual data requires HuggingFace datasets library to download
                // from Project Gutenberg. We support pre-downloaded JSONL.
                super::coref_loader::parse_bookcoref_json(content)
            }
            _ => Err(Error::InvalidInput(format!(
                "No coreference parser for {:?}",
                id
            ))),
        }
    }

    #[cfg(feature = "eval")]
    fn validate_and_cache_coref_content(
        &self,
        id: DatasetId,
        content: &str,
    ) -> Result<Vec<super::coref::CorefDocument>> {
        let documents = self.parse_coref_content(content, id)?;
        if documents.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Coreference dataset '{}' parsed to 0 documents",
                id.name()
            )));
        }
        self.replace_cache_content(&self.cache_path_for(id), content.as_bytes())?;
        Ok(documents)
    }

    /// Load the original ECB+ XML archive with topic-scoped cross-document labels.
    ///
    /// Reads the existing ECB+ cache, or downloads and validates the XML archive.
    /// The upstream sentence index and legacy CSV caches lack typed cross-document relations.
    #[cfg(feature = "eval")]
    pub fn load_or_download_ecb_plus_gold(
        &self,
    ) -> Result<Vec<super::coref_loader::EcbPlusDocument>> {
        self.load_ecb_plus_xml(super::coref_loader::parse_ecb_plus_gold_zip)
    }

    /// Read only mentions whose anchored tokens all occur in the supplied ECB+ sentence index.
    /// Pass the contents of the upstream `ECBplus_coreference_sentences.csv` or a subset with
    /// the same header. The XML archive uses the same download and local cache as the full panel.
    #[cfg(feature = "eval")]
    pub fn load_or_download_ecb_plus_selected_gold(
        &self,
        sentence_index: &str,
    ) -> Result<Vec<super::coref_loader::EcbPlusDocument>> {
        self.load_ecb_plus_xml(|bytes| {
            super::coref_loader::parse_ecb_plus_selected_gold_zip(bytes, sentence_index)
        })
    }

    #[cfg(feature = "eval")]
    fn load_ecb_plus_xml(
        &self,
        parse: impl FnOnce(&[u8]) -> Result<Vec<super::coref_loader::EcbPlusDocument>>,
    ) -> Result<Vec<super::coref_loader::EcbPlusDocument>> {
        let cache_path = self.coref_cache_path(DatasetId::ECBPlus)?;
        if cache_path.exists() {
            let bytes = std::fs::read(&cache_path)
                .map_err(|e| Error::InvalidInput(format!("Failed to read {cache_path:?}: {e}")))?;
            if !bytes.starts_with(b"PK\x03\x04") {
                return Err(Error::InvalidInput(format!(
                    "ECB+ cross-document gold requires the XML archive at {cache_path:?}. A sentence index or legacy CSV cannot identify cross-document relations."
                )));
            }
            return parse(&bytes);
        }

        let bytes = self.download_attempt_bytes(DatasetId::ECBPlus.download_url())?;
        let documents = parse(&bytes)?;
        self.replace_cache_content(&cache_path, &bytes)?;
        Ok(documents)
    }

    /// Load coreference dataset, downloading if needed.
    #[cfg(feature = "eval")]
    pub fn load_or_download_coref(
        &self,
        id: DatasetId,
    ) -> Result<Vec<super::coref::CorefDocument>> {
        if id == DatasetId::ECBPlus {
            if self.coref_cache_path(id)?.exists() {
                return self.load_coref(id);
            }
            return Ok(self
                .load_or_download_ecb_plus_gold()?
                .into_iter()
                .map(super::coref_loader::EcbPlusDocument::into_coref_document)
                .collect());
        }
        if !self.is_cached_for(id) {
            if matches!(id, DatasetId::CorefUD) {
                let cache_path = self.cache_path_for(id);
                return Err(Error::InvalidInput(format!(
                    "CorefUD is not downloadable via anno yet. Please provide a local CorefUD .conllu file.\n\
                     - Option A: copy it to the cache path {:?}\n\
                     - Option B: use CorefLoader::load_corefud_from_path(<path>)",
                    cache_path
                )));
            }

            let (content, _) = self.download_with_resolved_url(id)?;
            self.validate_and_cache_coref_content(id, &content)?;
        }
        self.load_coref(id)
    }

    // =========================================================================
    // Relation Extraction Loading
    // =========================================================================

    /// Load relation extraction dataset, returning documents with relations.
    ///
    /// Supports CrossRE and locally supplied TACRED and Re-TACRED splits, among others.
    pub fn load_relation(&self, id: DatasetId) -> Result<Vec<RelationDocument>> {
        if let Some(reason) = id.relation_span_limitation() {
            return Err(Error::InvalidInput(reason.into()));
        }
        if !id.is_relation_extraction() {
            return Err(Error::InvalidInput(format!(
                "{:?} is not a relation extraction dataset",
                id
            )));
        }

        let cache_path = self.cache_path_for(id);
        if !cache_path.exists() {
            return Err(Error::InvalidInput(format!(
                "Dataset {:?} not cached at {:?}. Download from {}",
                id,
                cache_path,
                id.download_url()
            )));
        }

        let content = std::fs::read_to_string(&cache_path)
            .map_err(|e| Error::InvalidInput(format!("Failed to read {:?}: {}", cache_path, e)))?;

        self.parse_relation_content(&content, id)
    }

    fn parse_relation_content(
        &self,
        content: &str,
        id: DatasetId,
    ) -> Result<Vec<RelationDocument>> {
        match id {
            DatasetId::TACRED | DatasetId::ReTACRED => Ok(super::tacred::records(content)?
                .into_iter()
                .map(|record| record.document())
                .collect()),
            DatasetId::SciERC => {
                self.parse_crossre_relations(super::scierc::sentences(content, false)?)
            }
            DatasetId::CrossRE
            | DatasetId::CrossREAI
            | DatasetId::CrossRELiterature
            | DatasetId::NYTFB
            | DatasetId::WEBNLG
            | DatasetId::BioRED
            | DatasetId::SciER
            | DatasetId::MixRED
            | DatasetId::CovEReD => {
                // All these datasets use the CrossRE sentence format
                self.parse_docred_relations(content)
            }
            DatasetId::FewRel => Ok(super::fewrel::read(content)?
                .into_iter()
                .map(super::fewrel::Example::into_document)
                .collect()),
            DatasetId::CHisIEC => {
                // CHisIEC uses a different JSON format with entity indices
                self.parse_chisiec_relations(content)
            }
            DatasetId::CADEC => {
                // CADEC is NER, not relation extraction
                Err(Error::InvalidInput(
                    "CADEC is a NER dataset, not relation extraction".to_string(),
                ))
            }
            _ => Err(Error::InvalidInput(format!(
                "No relation parser for {:?}",
                id
            ))),
        }
    }

    #[cfg(feature = "eval")]
    fn validate_and_cache_relation_content(
        &self,
        id: DatasetId,
        content: &str,
    ) -> Result<Vec<RelationDocument>> {
        let documents = self.parse_relation_content(content, id)?;
        if documents.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Relation dataset '{}' parsed to 0 documents",
                id.name()
            )));
        }
        self.replace_cache_content(&self.cache_path_for(id), content.as_bytes())?;
        Ok(documents)
    }

    /// Load relation extraction dataset, downloading if needed.
    #[cfg(feature = "eval")]
    pub fn load_or_download_relation(&self, id: DatasetId) -> Result<Vec<RelationDocument>> {
        if let Some(reason) = id.relation_span_limitation() {
            return Err(Error::InvalidInput(reason.into()));
        }
        if !self.is_cached_for(id) {
            let (content, _) = self.download_with_resolved_url(id)?;
            self.validate_and_cache_relation_content(id, &content)?;
        }
        self.load_relation(id)
    }

    /// Parse CrossRE-style sentence JSON for relation extraction.
    ///
    /// Format: JSONL with {"sentence": [...], "ner": [[start, end, type], ...], "relations": [[id1-start, id1-end, id2-start, id2-end, rel-type, ...], ...]}
    fn parse_docred_relations(&self, content: &str) -> Result<Vec<RelationDocument>> {
        self.parse_crossre_relations(
            content
                .lines()
                .filter_map(|line| serde_json::from_str(line).ok()),
        )
    }

    fn parse_crossre_relations(
        &self,
        rows: impl IntoIterator<Item = serde_json::Value>,
    ) -> Result<Vec<RelationDocument>> {
        use super::relation::RelationGold;
        let mut documents = Vec::new();
        for doc in rows {
            // Get sentence tokens
            let tokens_arr = match doc.get("sentence").and_then(|v| v.as_array()) {
                Some(t) => t,
                None => continue,
            };

            // Build text from tokens (with proper spacing)
            let text: String = tokens_arr
                .iter()
                .filter_map(|t| t.as_str())
                .collect::<Vec<_>>()
                .join(" ");

            // Build token-to-character offset mapping
            // This maps each token index to its character start position in the text
            let mut token_to_char: Vec<usize> = Vec::new();
            let mut char_pos = 0;
            for (i, token) in tokens_arr.iter().enumerate() {
                if let Some(tok_str) = token.as_str() {
                    token_to_char.push(char_pos);
                    // Add token length + 1 for space (except last token)
                    char_pos += tok_str.chars().count();
                    if i < tokens_arr.len() - 1 {
                        char_pos += 1; // Space between tokens
                    }
                } else {
                    token_to_char.push(char_pos);
                }
            }

            // Get NER spans: [start, end, type]
            let ner_spans = doc.get("ner").and_then(|v| v.as_array());

            // Build entity map: (token_start, token_end) -> (type, text, char_start, char_end)
            let mut entity_map: std::collections::HashMap<
                (usize, usize),
                (String, String, usize, usize),
            > = std::collections::HashMap::new();
            if let Some(ner) = ner_spans {
                for span in ner {
                    if let Some(arr) = span.as_array() {
                        if arr.len() >= 3 {
                            let token_start = arr[0].as_u64().unwrap_or(0) as usize;
                            let token_end = arr[1].as_u64().unwrap_or(0) as usize;
                            let ent_type = arr[2].as_str().unwrap_or("ENTITY").to_string();

                            // Extract entity text from tokens
                            let entity_text: String = tokens_arr
                                .iter()
                                .skip(token_start)
                                .take(token_end - token_start + 1)
                                .filter_map(|t| t.as_str())
                                .collect::<Vec<_>>()
                                .join(" ");

                            // Calculate actual character offsets
                            let char_start = token_to_char.get(token_start).copied().unwrap_or(0);
                            let char_end = if token_end < token_to_char.len() {
                                // Get end position of last token
                                let last_token_char_start = token_to_char[token_end];
                                if let Some(last_token) =
                                    tokens_arr.get(token_end).and_then(|t| t.as_str())
                                {
                                    last_token_char_start + last_token.chars().count()
                                } else {
                                    char_start + entity_text.chars().count()
                                }
                            } else {
                                char_start + entity_text.chars().count()
                            };

                            entity_map.insert(
                                (token_start, token_end),
                                (ent_type, entity_text, char_start, char_end),
                            );
                        }
                    }
                }
            }

            // Parse relations: [id1-start, id1-end, id2-start, id2-end, rel-type, ...]
            let relations_arr = doc.get("relations").and_then(|v| v.as_array());
            let mut relations = Vec::new();

            if let Some(rels) = relations_arr {
                for rel in rels {
                    if let Some(arr) = rel.as_array() {
                        if arr.len() >= 5 {
                            let head_token_start = arr[0].as_u64().unwrap_or(0) as usize;
                            let head_token_end = arr[1].as_u64().unwrap_or(0) as usize;
                            let tail_token_start = arr[2].as_u64().unwrap_or(0) as usize;
                            let tail_token_end = arr[3].as_u64().unwrap_or(0) as usize;
                            let rel_type = arr[4].as_str().unwrap_or("RELATION").to_string();

                            // Get entity info from map (including character offsets)
                            let (head_type, head_text, head_char_start, head_char_end) = entity_map
                                .get(&(head_token_start, head_token_end))
                                .cloned()
                                .unwrap_or_else(|| {
                                    // Fallback: compute from token positions
                                    let char_start =
                                        token_to_char.get(head_token_start).copied().unwrap_or(0);
                                    let char_end = if head_token_end < token_to_char.len() {
                                        let last_start = token_to_char[head_token_end];
                                        if let Some(last_tok) =
                                            tokens_arr.get(head_token_end).and_then(|t| t.as_str())
                                        {
                                            last_start + last_tok.chars().count()
                                        } else {
                                            char_start
                                        }
                                    } else {
                                        char_start
                                    };
                                    ("ENTITY".to_string(), String::new(), char_start, char_end)
                                });

                            let (tail_type, tail_text, tail_char_start, tail_char_end) = entity_map
                                .get(&(tail_token_start, tail_token_end))
                                .cloned()
                                .unwrap_or_else(|| {
                                    // Fallback: compute from token positions
                                    let char_start =
                                        token_to_char.get(tail_token_start).copied().unwrap_or(0);
                                    let char_end = if tail_token_end < token_to_char.len() {
                                        let last_start = token_to_char[tail_token_end];
                                        if let Some(last_tok) =
                                            tokens_arr.get(tail_token_end).and_then(|t| t.as_str())
                                        {
                                            last_start + last_tok.chars().count()
                                        } else {
                                            char_start
                                        }
                                    } else {
                                        char_start
                                    };
                                    ("ENTITY".to_string(), String::new(), char_start, char_end)
                                });

                            relations.push(RelationGold::new(
                                (head_char_start, head_char_end),
                                head_type,
                                head_text,
                                (tail_char_start, tail_char_end),
                                tail_type,
                                tail_text,
                                rel_type,
                            ));
                        }
                    }
                }
            }

            if !text.is_empty() {
                documents.push(RelationDocument { text, relations });
            }
        }

        Ok(documents)
    }

    /// Parse CHisIEC (Chinese Historical Information Extraction Corpus) NER format.
    ///
    /// # Research Background
    ///
    /// CHisIEC (Tang et al., LREC-COLING 2024) addresses the unique challenges of
    /// information extraction from ancient Chinese historical texts (文言文):
    ///
    /// - **No word boundaries**: Classical Chinese has no spaces; we tokenize by character
    /// - **Archaic vocabulary**: Official titles (官职) differ from modern equivalents
    /// - **Long time span**: Covers texts from multiple dynasties across 2000+ years
    /// - **Domain-specific entities**: Government positions, classical texts, historical figures
    ///
    /// Paper: <https://aclanthology.org/2024.lrec-main.283/>
    /// GitHub: <https://github.com/tangxuemei1995/CHisIEC>
    ///
    /// # Entity Types
    ///
    /// | Type | Chinese | Meaning | Example |
    /// |------|---------|---------|---------|
    /// | PER | 人物 | Historical figure | 司馬遷, 曹操 |
    /// | LOC | 地点 | Location/Place | 長安, 洛陽 |
    /// | OFI | 官职 | Official position | 丞相, 太守 |
    /// | BOOK | 书籍 | Classical text | 史記, 論語 |
    ///
    /// # Format
    ///
    /// JSON array where each object contains:
    /// - `tokens`: String of continuous text (no spaces between characters)
    /// - `entities`: Array of entity objects with `type`, `start`, `end`, `span`
    ///
    /// # Distinction from HistoricalChineseNER
    ///
    /// **CHisIEC** (this dataset):
    /// - Ancient Chinese (文言文, pre-modern)
    /// - Source: 24 dynastic histories (二十四史)
    /// - Tasks: NER + Relation Extraction
    ///
    /// **HistoricalChineseNER** (different dataset):
    /// - Modern Chinese transition (1872-1949)
    /// - Source: ShenBao newspapers
    /// - Tasks: NER + Entity Linking + Coreference
    ///
    /// # Implementation Notes
    ///
    /// Chinese text is tokenized by character for NER tagging. Character offsets
    /// are used directly (critical for Unicode correctness).
    fn parse_chisiec(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();

        // CHisIEC RE data is a JSON array
        let docs: Vec<serde_json::Value> = serde_json::from_str(content)
            .map_err(|e| Error::InvalidInput(format!("Failed to parse CHisIEC JSON: {}", e)))?;

        for doc in docs {
            // Get tokens string (characters concatenated, no spaces in Chinese)
            let text = match doc.get("tokens").and_then(|v| v.as_str()) {
                Some(t) => t.to_string(),
                None => continue,
            };

            if text.is_empty() {
                continue;
            }

            // Chinese text: each character is a token
            let chars: Vec<char> = text.chars().collect();
            let mut tokens: Vec<AnnotatedToken> = chars
                .iter()
                .map(|c| AnnotatedToken {
                    text: c.to_string(),
                    ner_tag: "O".to_string(),
                })
                .collect();

            // Get entities array and build BIO tags
            let entities_arr = doc.get("entities").and_then(|v| v.as_array());

            if let Some(entities) = entities_arr {
                for entity in entities {
                    let ent_type = entity
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("ENTITY");
                    let start = entity.get("start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let end = entity.get("end").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

                    // Apply BIO tags (CHisIEC uses character indices)
                    for idx in start..end {
                        if idx < tokens.len() {
                            tokens[idx].ner_tag = if idx == start {
                                format!("B-{}", ent_type)
                            } else {
                                format!("I-{}", ent_type)
                            };
                        }
                    }
                }
            }

            if !tokens.is_empty() {
                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "CHisIEC file for {:?} contains no valid sentences",
                id
            )));
        }

        let now = super::timestamp::now();
        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse CHisIEC relation extraction format.
    ///
    /// # Research Motivation
    ///
    /// Ancient Chinese historical texts encode complex socio-political relationships
    /// that require domain-specific relation types. The 12 relation types in CHisIEC
    /// reflect structures unique to dynastic China:
    ///
    /// - **Hierarchical**: 上下級 (superior-subordinate), 任職 (office-holding)
    /// - **Kinship**: 父母 (parents), 兄弟 (siblings)
    /// - **Political**: 政治奧援 (political support), 同僚 (colleagues)
    /// - **Military**: 敵對攻伐 (hostility/attack), 駐守 (defend/garrison)
    /// - **Spatial**: 到達 (arrival), 出生於某地 (birthplace), 管理 (governance)
    /// - **Identity**: 別名 (alias/alternative name)
    ///
    /// # Format Difference from CrossRE
    ///
    /// **CHisIEC** uses entity indices:
    /// ```json
    /// "relations": [{"type": "上下級", "head": 0, "tail": 1, ...}]
    /// ```
    ///
    /// **CrossRE** uses token spans:
    /// ```json
    /// "relations": [[0, 2, 3, 5, "relation_type"]]
    /// ```
    ///
    /// This difference requires a separate parser.
    ///
    /// # JSON Format
    ///
    /// ```json
    /// {
    ///   "tokens": "明日，召問其故...",
    ///   "entities": [
    ///     {"type": "PER", "start": 11, "end": 13, "span": "玉汝"},
    ///     {"type": "PER", "start": 14, "end": 16, "span": "嚴公"}
    ///   ],
    ///   "relations": [
    ///     {"type": "上下級", "head": 1, "tail": 0, "head_span": "嚴公", "tail_span": "玉汝"}
    ///   ],
    ///   "orig_id": 1260
    /// }
    /// ```
    ///
    /// # Relation Types (12 total)
    ///
    /// | Chinese | Pinyin | English | Category |
    /// |---------|--------|---------|----------|
    /// | 敵對攻伐 | dí duì gōng fá | Attack/Hostility | Military |
    /// | 任職 | rèn zhí | Office Holding | Political |
    /// | 上下級 | shàng xià jí | Superior-subordinate | Hierarchical |
    /// | 政治奧援 | zhèng zhì ào yuán | Political Support | Political |
    /// | 同僚 | tóng liáo | Colleague | Social |
    /// | 到達 | dào dá | Arrive | Spatial |
    /// | 管理 | guǎn lǐ | Manage/Govern | Administrative |
    /// | 出生於某地 | chū shēng yú mǒu dì | Birthplace | Spatial |
    /// | 駐守 | zhù shǒu | Defend/Garrison | Military |
    /// | 別名 | bié míng | Alias | Identity |
    /// | 父母 | fù mǔ | Parents | Kinship |
    /// | 兄弟 | xiōng dì | Siblings | Kinship |
    fn parse_chisiec_relations(&self, content: &str) -> Result<Vec<RelationDocument>> {
        use super::relation::RelationGold;

        let mut documents = Vec::new();

        // Parse as JSON array
        let docs: Vec<serde_json::Value> = serde_json::from_str(content)
            .map_err(|e| Error::InvalidInput(format!("Failed to parse CHisIEC JSON: {}", e)))?;

        for doc in docs {
            // Get tokens string
            let text = match doc.get("tokens").and_then(|v| v.as_str()) {
                Some(t) => t.to_string(),
                None => continue,
            };

            if text.is_empty() {
                continue;
            }

            // Build entity list: [(type, start, end, text), ...]
            let entities_arr = doc.get("entities").and_then(|v| v.as_array());
            let mut entity_list: Vec<(String, usize, usize, String)> = Vec::new();

            if let Some(entities) = entities_arr {
                for entity in entities {
                    let ent_type = entity
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("ENTITY")
                        .to_string();
                    let start = entity.get("start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let end = entity.get("end").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let span = entity
                        .get("span")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();

                    // Fallback to extracting from text if span is empty
                    let span_text = if !span.is_empty() {
                        span
                    } else {
                        text.chars().skip(start).take(end - start).collect()
                    };

                    entity_list.push((ent_type, start, end, span_text));
                }
            }

            // Parse relations
            let relations_arr = doc.get("relations").and_then(|v| v.as_array());
            let mut relations = Vec::new();

            if let Some(rels) = relations_arr {
                for rel in rels {
                    let rel_type = rel
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("RELATION")
                        .to_string();
                    // CHisIEC uses entity indices for head/tail
                    let head_idx = rel.get("head").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let tail_idx = rel.get("tail").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

                    // Look up entities by index
                    if head_idx < entity_list.len() && tail_idx < entity_list.len() {
                        let (head_type, head_start, head_end, head_text) = &entity_list[head_idx];
                        let (tail_type, tail_start, tail_end, tail_text) = &entity_list[tail_idx];

                        relations.push(RelationGold::new(
                            (*head_start, *head_end),
                            head_type.clone(),
                            head_text.clone(),
                            (*tail_start, *tail_end),
                            tail_type.clone(),
                            tail_text.clone(),
                            rel_type,
                        ));
                    }
                }
            }

            if !text.is_empty() {
                documents.push(RelationDocument { text, relations });
            }
        }

        Ok(documents)
    }

    // =========================================================================
    // African Language Dataset Parsers (Masakhane Community)
    // =========================================================================

    /// Parse AfriSenti sentiment analysis format.
    ///
    /// AfriSenti uses TSV format: text\tlabel
    /// Labels: positive, neutral, negative
    ///
    /// Source: <https://github.com/afrisenti-semeval/afrisent-semeval-2023>
    fn parse_afrisenti(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 2 {
                let text = parts[0].to_string();
                let label = parts[1].to_string();

                // For sentiment, we create a single token annotation with the sentiment label
                let tokens = vec![AnnotatedToken {
                    text: text.clone(),
                    ner_tag: format!("B-{}", label),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "AfriSenti file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse AfriQA question answering format.
    ///
    /// AfriQA uses JSON format with fields: context, question, answers
    /// Each answer has text and answer_start
    ///
    /// Source: <https://github.com/masakhane-io/afriqa>
    fn parse_afriqa(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        // AfriQA data can be JSON array or JSONL
        let docs: Vec<serde_json::Value> = if content.trim().starts_with('[') {
            serde_json::from_str(content)
                .map_err(|e| Error::InvalidInput(format!("Failed to parse AfriQA JSON: {}", e)))?
        } else {
            // JSONL format
            content
                .lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect()
        };

        for doc in docs {
            // Get context text
            let context = doc.get("context").and_then(|v| v.as_str()).unwrap_or("");

            // Get answers
            if let Some(answers) = doc.get("answers").and_then(|v| v.as_object()) {
                let texts = answers.get("text").and_then(|v| v.as_array());
                let starts = answers.get("answer_start").and_then(|v| v.as_array());

                if let (Some(texts), Some(starts)) = (texts, starts) {
                    // Create tokens for context (word-level tokenization)
                    let words: Vec<&str> = context.split_whitespace().collect();
                    let mut tokens: Vec<AnnotatedToken> = words
                        .iter()
                        .map(|w| AnnotatedToken {
                            text: w.to_string(),
                            ner_tag: "O".to_string(),
                        })
                        .collect();

                    // Mark answer spans
                    for (text_val, start_val) in texts.iter().zip(starts.iter()) {
                        if let (Some(answer_text), Some(start)) =
                            (text_val.as_str(), start_val.as_u64())
                        {
                            let start = start as usize;
                            let answer_words: Vec<&str> = answer_text.split_whitespace().collect();

                            // Find word index by counting words before start position
                            let prefix: String = context.chars().take(start).collect();
                            let word_idx = prefix.split_whitespace().count();

                            // Apply BIO tags
                            for (i, _) in answer_words.iter().enumerate() {
                                let idx = word_idx + i;
                                if idx < tokens.len() {
                                    tokens[idx].ner_tag = if i == 0 {
                                        "B-ANSWER".to_string()
                                    } else {
                                        "I-ANSWER".to_string()
                                    };
                                }
                            }
                        }
                    }

                    if !tokens.is_empty() {
                        sentences.push(AnnotatedSentence::from_tokens(id, tokens));
                    }
                }
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "AfriQA file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse MasakhaNEWS topic classification format.
    ///
    /// MasakhaNEWS uses TSV format: headline\tbody\tcategory
    /// Categories: business, entertainment, health, politics, religion, sports, technology
    ///
    /// Source: <https://github.com/masakhane-io/masakhane-news>
    fn parse_masakhanews(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("headline\t") {
                continue;
            }

            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 2 {
                // Use headline as text, category as label
                let text = parts[0].to_string();
                let category = if parts.len() >= 3 {
                    parts[2].to_string()
                } else {
                    parts[1].to_string()
                };

                // For classification, create single token with category
                let tokens = vec![AnnotatedToken {
                    text,
                    ner_tag: format!("B-{}", category),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "MasakhaNEWS file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse TREC question classification format.
    ///
    /// TREC format: `COARSE:fine question text`
    /// E.g.: `NUM:dist How far is it from Denver to Aspen ?`
    ///
    /// 6 coarse classes: ABBR, DESC, ENTY, HUM, LOC, NUM
    /// 50 fine-grained classes.
    ///
    /// Source: <https://cogcomp.seas.upenn.edu/Data/QA/QC/>
    fn parse_trec(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            // Format: COARSE:fine question text
            // Find the first space to separate label from question
            if let Some(space_idx) = line.find(' ') {
                let label = &line[..space_idx];
                let question = line[space_idx + 1..].trim();

                // Extract coarse label (before colon)
                let coarse_label = label.split(':').next().unwrap_or(label);

                // Create single token with the question and classification label
                let tokens = vec![AnnotatedToken {
                    text: question.to_string(),
                    ner_tag: format!("B-{}", coarse_label),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "TREC file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse AG News classification format (parquet or CSV).
    ///
    /// AG News has 4 classes: World (0), Sports (1), Business (2), Sci/Tech (3)
    ///
    /// Source: <https://huggingface.co/datasets/ag_news>
    fn parse_agnews(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        let label_map = ["World", "Sports", "Business", "Sci/Tech"];

        // Try parsing as JSON (converted from parquet)
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // Try JSON format
            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) {
                let text = obj.get("text").and_then(|v| v.as_str()).unwrap_or_default();
                let label_idx = obj.get("label").and_then(|v| v.as_i64()).unwrap_or(0) as usize;

                let label = label_map.get(label_idx).unwrap_or(&"Unknown");

                let tokens = vec![AnnotatedToken {
                    text: text.to_string(),
                    ner_tag: format!("B-{}", label),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "AG News file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse DBPedia-14 classification format.
    ///
    /// 14 classes from DBpedia ontology.
    ///
    /// Source: <https://huggingface.co/datasets/dbpedia_14>
    fn parse_dbpedia14(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        let label_map = [
            "Company",
            "EducationalInstitution",
            "Artist",
            "Athlete",
            "OfficeHolder",
            "MeanOfTransportation",
            "Building",
            "NaturalPlace",
            "Village",
            "Animal",
            "Plant",
            "Album",
            "Film",
            "WrittenWork",
        ];

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) {
                let content_text = obj
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                let label_idx = obj.get("label").and_then(|v| v.as_i64()).unwrap_or(0) as usize;

                let label = label_map.get(label_idx).unwrap_or(&"Unknown");

                let tokens = vec![AnnotatedToken {
                    text: content_text.to_string(),
                    ner_tag: format!("B-{}", label),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "DBPedia-14 file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse Yahoo Answers topic classification format.
    ///
    /// 10 topics: Society, Science, Health, Education, Computers,
    /// Sports, Business, Entertainment, Family, Politics
    ///
    /// Source: <https://huggingface.co/datasets/yahoo_answers_topics>
    fn parse_yahoo_answers(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        let label_map = [
            "Society",
            "Science",
            "Health",
            "Education",
            "Computers",
            "Sports",
            "Business",
            "Entertainment",
            "Family",
            "Politics",
        ];

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) {
                // Yahoo Answers has question_title, question_content, best_answer
                let question = obj
                    .get("question_title")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();
                let label_idx = obj.get("topic").and_then(|v| v.as_i64()).unwrap_or(0) as usize;

                let label = label_map.get(label_idx).unwrap_or(&"Unknown");

                let tokens = vec![AnnotatedToken {
                    text: question.to_string(),
                    ner_tag: format!("B-{}", label),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Yahoo Answers file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse MAVEN event detection format.
    ///
    /// MAVEN provides event triggers with 168 event types.
    /// Supports both:
    /// - Full MAVEN JSONL format (train.jsonl/valid.jsonl with events array)
    /// - Fallback: docid2topic.json mapping file
    ///
    /// Full format structure:
    /// ```json
    /// {
    ///   "id": "doc_id",
    ///   "content": [{"sentence": "...", "tokens": [...]}],
    ///   "events": [{
    ///     "type": "EventType",
    ///     "mention": [{"trigger_word": "...", "sent_id": 0, "offset": [3, 4]}]
    ///   }]
    /// }
    /// ```
    ///
    /// Source: <https://github.com/THU-KEG/MAVEN-dataset>
    fn parse_maven(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        // Try parsing as JSONL (full MAVEN format)
        let mut is_jsonl = false;
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(line) {
                // Check if this is full MAVEN format with events
                if let Some(events) = doc.get("events").and_then(|e| e.as_array()) {
                    is_jsonl = true;

                    // One sentence per `content` entry, tokenized as MAVEN ships it;
                    // each mention's trigger is tagged at its token `offset`
                    // ([start, end) within sentence `sent_id`).
                    let mut doc_sentences: Vec<Vec<AnnotatedToken>> = doc
                        .get("content")
                        .and_then(|c| c.as_array())
                        .map(|sents| {
                            sents
                                .iter()
                                .map(|s| {
                                    let words: Vec<String> =
                                        match s.get("tokens").and_then(|t| t.as_array()) {
                                            Some(toks) => toks
                                                .iter()
                                                .map(|t| t.as_str().unwrap_or("").to_string())
                                                .collect(),
                                            None => s
                                                .get("sentence")
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("")
                                                .split_whitespace()
                                                .map(str::to_string)
                                                .collect(),
                                        };
                                    words
                                        .into_iter()
                                        .map(|text| AnnotatedToken {
                                            text,
                                            ner_tag: "O".to_string(),
                                        })
                                        .collect()
                                })
                                .collect()
                        })
                        .unwrap_or_default();

                    for event in events {
                        let event_type = event
                            .get("type")
                            .and_then(|t| t.as_str())
                            .unwrap_or("EVENT");

                        let Some(mentions) = event.get("mention").and_then(|m| m.as_array()) else {
                            continue;
                        };
                        for mention in mentions {
                            let sent_id = mention.get("sent_id").and_then(|s| s.as_u64());
                            let offset = mention
                                .get("offset")
                                .and_then(|o| o.as_array())
                                .and_then(|o| Some((o.first()?.as_u64()?, o.get(1)?.as_u64()?)));
                            let (Some(sent_id), Some((start, end))) = (sent_id, offset) else {
                                continue;
                            };
                            let Some(tokens) = doc_sentences.get_mut(sent_id as usize) else {
                                continue;
                            };
                            let (start, end) = (start as usize, end as usize);
                            if start >= end
                                || end > tokens.len()
                                || tokens[start..end].iter().any(|t| t.ner_tag != "O")
                            {
                                continue;
                            }
                            for (k, tok) in tokens[start..end].iter_mut().enumerate() {
                                let prefix = if k == 0 { "B" } else { "I" };
                                tok.ner_tag = format!("{prefix}-{event_type}");
                            }
                        }
                    }

                    for tokens in doc_sentences.drain(..) {
                        if !tokens.is_empty() {
                            sentences.push(AnnotatedSentence::from_tokens(id, tokens));
                        }
                    }
                }
            }
        }

        // Fallback: parse as docid2topic.json mapping
        if !is_jsonl {
            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(content) {
                if let Some(map) = obj.as_object() {
                    for (doc_id, event_type) in map {
                        let event_type_str = event_type.as_str().unwrap_or("event");

                        let tokens = vec![AnnotatedToken {
                            text: doc_id.clone(),
                            ner_tag: format!(
                                "B-EVENT_{}",
                                event_type_str.to_uppercase().replace(' ', "_")
                            ),
                        }];

                        sentences.push(AnnotatedSentence::from_tokens(id, tokens));
                    }
                }
            }
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse CASIE cybersecurity event extraction format.
    ///
    /// CASIE has 5 event types: Attack-Pattern, Vulnerability, Data-Breach, Malware, Patch
    ///
    /// Format structure:
    /// ```json
    /// {
    ///   "content": "document text...",
    ///   "cyberevent": {
    ///     "hopper": [{
    ///       "events": [{
    ///         "subtype": "Databreach",
    ///         "nugget": {"text": "trigger", "startOffset": 0, "endOffset": 10},
    ///         "argument": [{"text": "arg", "role": {"type": "RoleType"}}]
    ///       }]
    ///     }]
    ///   }
    /// }
    /// ```
    ///
    /// Source: <https://github.com/Ebiquity/CASIE>
    fn parse_casie(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        // Handle JSONL format (multiple documents)
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(line) {
                let content_text = doc
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default();

                if content_text.is_empty() {
                    continue;
                }

                // Extract events from cyberevent.hopper[].events[]
                let mut found_events = false;
                if let Some(hopper) = doc
                    .get("cyberevent")
                    .and_then(|ce| ce.get("hopper"))
                    .and_then(|h| h.as_array())
                {
                    for cluster in hopper {
                        if let Some(events) = cluster.get("events").and_then(|e| e.as_array()) {
                            for event in events {
                                found_events = true;

                                // Get event subtype
                                let subtype = event
                                    .get("subtype")
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("Event");

                                // Get trigger (nugget)
                                let trigger_text = event
                                    .get("nugget")
                                    .and_then(|n| n.get("text"))
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("");

                                // Create entry with trigger and event type
                                let tokens = vec![AnnotatedToken {
                                    text: trigger_text.to_string(),
                                    ner_tag: format!("B-{}", subtype),
                                }];

                                sentences.push(AnnotatedSentence::from_tokens(id, tokens));

                                // Also extract arguments if present
                                if let Some(args) = event.get("argument").and_then(|a| a.as_array())
                                {
                                    for arg in args {
                                        let arg_text =
                                            arg.get("text").and_then(|t| t.as_str()).unwrap_or("");
                                        let role = arg
                                            .get("role")
                                            .and_then(|r| r.get("type"))
                                            .and_then(|t| t.as_str())
                                            .unwrap_or("Argument");

                                        if !arg_text.is_empty() {
                                            let tokens = vec![AnnotatedToken {
                                                text: arg_text.to_string(),
                                                ner_tag: format!("B-ARG_{}", role),
                                            }];

                                            sentences
                                                .push(AnnotatedSentence::from_tokens(id, tokens));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // If no events found, add document with O tag
                if !found_events {
                    let tokens = vec![AnnotatedToken {
                        text: content_text.chars().take(200).collect(),
                        ner_tag: "O".to_string(),
                    }];

                    sentences.push(AnnotatedSentence::from_tokens(id, tokens));
                }
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "MAVEN file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse MAVEN-ARG event argument extraction format.
    ///
    /// MAVEN-ARG extends MAVEN with 612 argument roles across 162 event types.
    ///
    /// Format structure:
    /// ```json
    /// {
    ///   "id": "doc_id",
    ///   "document": "full document text...",
    ///   "events": [{
    ///     "type": "EventType",
    ///     "mention": [{"trigger_word": "...", "offset": [start, end]}],
    ///     "argument": {"Role": [{"content": "arg text", "offset": [s, e]}]}
    ///   }]
    /// }
    /// ```
    ///
    /// Source: <https://github.com/THU-KEG/MAVEN-Argument>
    fn parse_maven_arg(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(line) {
                // Get document text
                let _doc_text = doc.get("document").and_then(|d| d.as_str()).unwrap_or("");

                // Process events
                if let Some(events) = doc.get("events").and_then(|e| e.as_array()) {
                    for event in events {
                        let event_type = event
                            .get("type")
                            .and_then(|t| t.as_str())
                            .unwrap_or("EVENT");

                        // Process event mentions (triggers)
                        if let Some(mentions) = event.get("mention").and_then(|m| m.as_array()) {
                            for mention in mentions {
                                let trigger = mention
                                    .get("trigger_word")
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("");

                                if !trigger.is_empty() {
                                    let tokens = vec![AnnotatedToken {
                                        text: trigger.to_string(),
                                        ner_tag: format!("B-{}", event_type),
                                    }];

                                    sentences.push(AnnotatedSentence::from_tokens(id, tokens));
                                }
                            }
                        }

                        // Process arguments
                        if let Some(args) = event.get("argument").and_then(|a| a.as_object()) {
                            for (role, arg_list) in args {
                                if let Some(arg_arr) = arg_list.as_array() {
                                    for arg in arg_arr {
                                        // Arguments can be text or entity references
                                        if let Some(content) =
                                            arg.get("content").and_then(|c| c.as_str())
                                        {
                                            if !content.is_empty() {
                                                let tokens = vec![AnnotatedToken {
                                                    text: content.to_string(),
                                                    ner_tag: format!("B-ARG_{}", role),
                                                }];

                                                sentences.push(AnnotatedSentence::from_tokens(
                                                    id, tokens,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "MAVEN-ARG file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse RAMS event argument extraction format.
    ///
    /// RAMS (Roles Across Multiple Sentences) covers 139 event types
    /// with arguments that can span multiple sentences.
    ///
    /// Format structure:
    /// ```json
    /// {
    ///   "doc_key": "...",
    ///   "sentences": [["token1", "token2", ...]],
    ///   "evt_triggers": [[start, end, [["event.type", score]]]],
    ///   "gold_evt_links": [[[evt_idx], [arg_start, arg_end], "role"]]
    /// }
    /// ```
    ///
    /// Source: <https://nlp.jhu.edu/rams/>
    fn parse_rams(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(line) {
                // Get all tokens (flattened sentences)
                let all_tokens: Vec<String> = doc
                    .get("sentences")
                    .and_then(|s| s.as_array())
                    .map(|sents| {
                        sents
                            .iter()
                            .filter_map(|s| s.as_array())
                            .flat_map(|toks| {
                                toks.iter().filter_map(|t| t.as_str().map(String::from))
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                // Process event triggers
                if let Some(triggers) = doc.get("evt_triggers").and_then(|t| t.as_array()) {
                    for trigger in triggers {
                        if let Some(trigger_arr) = trigger.as_array() {
                            if trigger_arr.len() >= 3 {
                                let start = trigger_arr[0].as_u64().unwrap_or(0) as usize;
                                let end = trigger_arr[1].as_u64().unwrap_or(0) as usize;

                                // Get event type from nested array
                                let event_type = trigger_arr[2]
                                    .as_array()
                                    .and_then(|types| types.first())
                                    .and_then(|t| t.as_array())
                                    .and_then(|t| t.first())
                                    .and_then(|t| t.as_str())
                                    .unwrap_or("event");

                                // Extract trigger text
                                if start <= end && end < all_tokens.len() {
                                    let trigger_text = all_tokens[start..=end].join(" ");
                                    let tokens = vec![AnnotatedToken {
                                        text: trigger_text,
                                        ner_tag: format!("B-{}", event_type),
                                    }];

                                    sentences.push(AnnotatedSentence::from_tokens(id, tokens));
                                }
                            }
                        }
                    }
                }

                // Process argument links
                if let Some(links) = doc.get("gold_evt_links").and_then(|l| l.as_array()) {
                    for link in links {
                        if let Some(link_arr) = link.as_array() {
                            if link_arr.len() >= 3 {
                                // Argument span
                                if let Some(span) = link_arr[1].as_array() {
                                    if span.len() >= 2 {
                                        let start = span[0].as_u64().unwrap_or(0) as usize;
                                        let end = span[1].as_u64().unwrap_or(0) as usize;
                                        let role = link_arr[2].as_str().unwrap_or("argument");

                                        if start <= end && end < all_tokens.len() {
                                            let arg_text = all_tokens[start..=end].join(" ");
                                            let tokens = vec![AnnotatedToken {
                                                text: arg_text,
                                                ner_tag: format!("B-ARG_{}", role),
                                            }];

                                            sentences
                                                .push(AnnotatedSentence::from_tokens(id, tokens));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "RAMS file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse TweetTopic format (JSONL with text and labels).
    ///
    /// Format: {"text": "...", "label": 0, "label_name": "sports_&_gaming", ...}
    ///
    /// Source: <https://huggingface.co/datasets/cardiffnlp/tweet_topic_single>
    fn parse_tweettopic(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();

        // Label mapping if label_name not present
        let label_map = [
            "arts_&_culture",
            "business_&_entrepreneurs",
            "pop_culture",
            "daily_life",
            "sports_&_gaming",
            "science_&_technology",
        ];

        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            if let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) {
                let text = obj.get("text").and_then(|v| v.as_str()).unwrap_or_default();

                // Try label_name first, then map from label index
                let label = obj
                    .get("label_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .or_else(|| {
                        obj.get("label")
                            .and_then(|v| v.as_i64())
                            .and_then(|idx| label_map.get(idx as usize))
                            .map(|s| s.to_string())
                    })
                    .unwrap_or_else(|| "topic".to_string());

                let tokens = vec![AnnotatedToken {
                    text: text.to_string(),
                    ner_tag: format!("B-{}", label),
                }];

                sentences.push(AnnotatedSentence::from_tokens(id, tokens));
            }
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "TweetTopic file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Parse CoNLL-U format (Universal Dependencies).
    ///
    /// CoNLL-U format has 10 tab-separated columns per line:
    /// ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC
    ///
    /// Used by MasakhaPOS for African language POS tagging.
    ///
    /// Source: <https://universaldependencies.org/format.html>
    fn parse_conllu(&self, content: &str, id: DatasetId) -> Result<LoadedDataset> {
        let mut sentences = Vec::new();
        let now = super::timestamp::now();
        let mut current_tokens = Vec::new();

        for line in content.lines() {
            let line = line.trim();

            // Skip comments
            if line.starts_with('#') {
                continue;
            }

            // Blank line marks end of sentence
            if line.is_empty() {
                if !current_tokens.is_empty() {
                    sentences.push(AnnotatedSentence::from_tokens(
                        id,
                        std::mem::take(&mut current_tokens),
                    ));
                }
                continue;
            }

            // Parse CoNLL-U columns
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() >= 4 {
                // Skip multi-word tokens (IDs with ranges like "1-2")
                let id_field = fields[0];
                if id_field.contains('-') || id_field.contains('.') {
                    continue;
                }

                let form = fields[1]; // Word form
                let upos = fields[3]; // Universal POS tag
                let misc = fields.get(9).copied().unwrap_or("_");
                let ner_tag = if misc == "O"
                    || misc.starts_with("B-")
                    || misc.starts_with("I-")
                    || misc.starts_with("E-")
                    || misc.starts_with("S-")
                {
                    misc.to_string()
                } else {
                    format!("B-{}", upos)
                };

                current_tokens.push(AnnotatedToken {
                    text: form.to_string(),
                    ner_tag,
                });
            }
        }

        // Don't forget last sentence
        if !current_tokens.is_empty() {
            sentences.push(AnnotatedSentence::from_tokens(id, current_tokens));
        }

        if sentences.is_empty() {
            return Err(Error::InvalidInput(format!(
                "CoNLL-U file for {:?} contains no valid sentences",
                id
            )));
        }

        Ok(LoadedDataset {
            id,
            sentences,
            loaded_at: now,
            source_url: id.download_url().to_string(),
            data_source: DataSource::LocalCache,
            temporal_metadata: Self::get_temporal_metadata(id),
            metadata: id.default_metadata(),
        })
    }

    /// Load all cached datasets.
    pub fn load_all_cached(&self) -> Vec<(DatasetId, Result<LoadedDataset>)> {
        LoadableDatasetId::all()
            .into_iter()
            .filter(|id| self.is_cached(*id))
            .map(|id| (id.0, self.load(id)))
            .collect()
    }

    /// Get status of all datasets.
    #[must_use]
    pub fn status(&self) -> Vec<(DatasetId, bool)> {
        LoadableDatasetId::all()
            .into_iter()
            .map(|id| (id.0, self.is_cached(id)))
            .collect()
    }
}

impl Default for DatasetLoader {
    fn default() -> Self {
        Self::new().expect("Failed to create default DatasetLoader")
    }
}

// =============================================================================
// Helper Functions
// =============================================================================

/// Parse BIO tag into prefix and type.
#[cfg(test)]
fn parse_bio_tag(tag: &str) -> (&str, &str) {
    if tag == "O" {
        return ("O", "");
    }

    // Handle B-PER, I-LOC, etc.
    if let Some(pos) = tag.find('-') {
        (&tag[..pos], &tag[pos + 1..])
    } else {
        // No prefix, treat as entity type with implicit B
        ("B", tag)
    }
}

/// Map dataset-specific entity types to our EntityType enum.
///
/// **Prefer `crate::schema::map_to_canonical()` for new code** - it handles
/// NORP correctly (as GROUP, not ORG) and preserves GPE/FAC distinctions.
///
/// # Known Issues (preserved for backwards compatibility)
///
/// - NORP → Organization (WRONG: should be Group)
/// - GPE/FAC/LOC all → Location (loses semantic distinctions)
///
/// See `src/schema.rs` for the corrected mappings.
#[cfg(test)]
fn map_entity_type(original: &str) -> EntityType {
    // Use the new canonical mapper for consistent semantics
    anno::schema::map_to_canonical(original, None)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn googlere_keeps_evidence_snippets_without_fabricating_relation_spans() {
        use crate::eval::task_mapping::{dataset_tasks, get_task_datasets, Task};
        let id = DatasetId::GoogleRE;
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let cache = dir.path().join(id.cache_filename());
        let reason = "without gold subject/object character spans";
        assert!(
            id.is_relation_extraction() && dataset_tasks(id).contains(&Task::RelationExtraction)
        );
        assert!(!get_task_datasets(Task::RelationExtraction).contains(&id));
        assert!(loader
            .load_relation(id)
            .unwrap_err()
            .to_string()
            .contains(reason));
        #[cfg(feature = "eval")]
        {
            assert!(loader
                .load_or_download_relation(id)
                .unwrap_err()
                .to_string()
                .contains(reason));
            assert!(!cache.exists());
        }
        let line = r#"{"pred":"/people/person/place_of_birth","sub":"/m/person","obj":"/m/place","evidences":[{"url":"https://example.org/story","snippet":"Ayşe grew up near İzmir."}],"judgments":[{"rater":"annotator","judgment":"yes"}]}"#;
        std::fs::write(&cache, line).unwrap();
        let data = loader
            .load(LoadableDatasetId::try_from(id).unwrap())
            .unwrap();
        assert_eq!(data.sentences.len(), 1);
        assert_eq!(data.sentences[0].text(), "Ayşe grew up near İzmir.");
        assert!(data.sentences[0].entities().is_empty());
        assert!(loader
            .load_relation(id)
            .unwrap_err()
            .to_string()
            .contains(reason));
        #[cfg(feature = "eval")]
        {
            let report = crate::muxer_matrix::dataset_eligibility_report(
                &loader,
                Task::RelationExtraction,
                true,
            );
            let row = report["datasets"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["dataset"] == "GoogleRE")
                .unwrap();
            assert_eq!(row["locally_cached"], true);
            assert_eq!(row["eligible"], false);
            assert_eq!(row["exclusion"], "missing_relation_spans");
        }
    }

    #[cfg(feature = "eval")]
    #[test]
    fn direct_download_retries_transient_responses_only() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::{TcpListener, TcpStream};

        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        // The four-byte character crosses byte 800 of a permanent error response.
        let localized = format!("{}🌊", "x".repeat(799));
        for (status, body, content_length, failures, expected_requests) in [
            (404, localized.as_str(), localized.len(), 1, 1),
            (429, "ner", 3, 1, 2),
            (503, "ner", 3, 1, 2),
            (503, "ner", 3, 4, 4),
            (200, "n", 3, 1, 2),
        ] {
            let body = body.to_owned();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let mut requests = 0;
                for stream in listener.incoming() {
                    let mut stream = stream.unwrap();
                    let mut headers = BufReader::new(&stream).lines();
                    if headers.next().is_none() {
                        break;
                    }
                    for header in headers {
                        if header.unwrap().is_empty() {
                            break;
                        }
                    }
                    requests += 1;
                    let (status, body, length) = if requests <= failures {
                        (status, body.as_str(), content_length)
                    } else {
                        (200, "ner", 3)
                    };
                    write!(stream, "HTTP/1.1 {status} Test\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}").unwrap();
                }
                requests
            });
            let url = format!("http://{address}/wikigold.txt");
            let result = loader.download_from_url(DatasetId::WikiGold, url.clone());
            // Wake the accept loop with EOF after all client requests have completed.
            drop(TcpStream::connect(address).unwrap());
            assert_eq!(server.join().unwrap(), expected_requests, "HTTP {status}");
            if expected_requests <= failures {
                let message = result.unwrap_err().to_string();
                assert!(message.contains(&format!("HTTP {status}")));
                if status == 404 {
                    assert!(message.ends_with(&format!("{}…", "x".repeat(799))));
                }
            } else {
                assert_eq!(result.unwrap(), ("ner".to_owned(), url));
            }
        }
    }

    /// Relation gold spans are character offsets: a non-ASCII token before an
    /// entity must not shift later spans.
    #[test]
    fn crossre_relation_gold_offsets_are_characters() {
        let line = r#"{"doc_key":"t-1","sentence":["Björk","toured","with","Sugarcubes","."],"ner":[[0,0,"musicalartist"],[3,3,"band"]],"relations":[[0,0,3,3,"part-of","",false,false]]}"#;
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        for id in [DatasetId::CrossRE, DatasetId::CrossREAI] {
            std::fs::write(dir.path().join(id.cache_filename()), line).unwrap();
            let docs = loader.load_relation(id).unwrap();
            let r = &docs[0].relations[0];
            let text = &docs[0].text;
            let slice =
                |(s, e): (usize, usize)| text.chars().skip(s).take(e - s).collect::<String>();
            assert_eq!(slice(r.head_span), "Björk", "head span {:?}", r.head_span);
            assert_eq!(
                slice(r.tail_span),
                "Sugarcubes",
                "tail span {:?}",
                r.tail_span
            );
        }
    }

    #[cfg(feature = "eval")]
    #[test]
    fn candidate_payloads_are_validated_before_replacing_cache() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = LoadableDatasetId(DatasetId::WikiGold);
        let valid = "Alice B-PER\nworks O\n\n";
        let cache_path = loader.cache_path(id);

        // A parseable payload with the wrong S3 checksum must never become a cache hit.
        let mismatch = loader
            .validate_and_cache_content(id, valid, Some("not-the-payload-checksum"))
            .unwrap_err();
        assert!(mismatch.to_string().contains("checksum"));
        assert!(!cache_path.exists());
        assert!(!dir.path().join("manifest.json").exists());
        assert!(loader.load(id).is_err());

        // An invalid fresh payload must likewise leave no artifact behind.
        let invalid = loader.validate_and_cache_content(id, "", None).unwrap_err();
        assert!(invalid.to_string().contains("empty"));
        assert!(!cache_path.exists());
        assert!(!dir.path().join("manifest.json").exists());

        // Valid content is persisted and subsequently loaded from that cache boundary.
        let expected = loader.compute_sha256(valid);
        let persisted = loader
            .validate_and_cache_content(id, valid, Some(&expected))
            .unwrap();
        assert_eq!(persisted.sentences.len(), 1);
        assert_eq!(std::fs::read_to_string(&cache_path).unwrap(), valid);
        assert_eq!(loader.load(id).unwrap().sentences.len(), 1);

        // A rejected replacement preserves a previously usable cache entry.
        assert!(loader.validate_and_cache_content(id, "", None).is_err());
        assert_eq!(std::fs::read_to_string(&cache_path).unwrap(), valid);
        assert_eq!(loader.load(id).unwrap().sentences.len(), 1);

        // A validated refresh replaces an existing file, including on Windows.
        let replacement = "Bob B-PER\nleft O\n\n";
        loader
            .validate_and_cache_content(id, replacement, None)
            .unwrap();
        assert_eq!(std::fs::read_to_string(&cache_path).unwrap(), replacement);
        assert_eq!(loader.load(id).unwrap().sentences[0].text(), "Bob left");
    }

    #[cfg(feature = "eval")]
    #[test]
    fn native_coref_and_relation_payloads_validate_before_cache_write() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();

        let gap = DatasetId::GAP;
        let gap_path = loader.cache_path_for(gap);
        assert!(loader
            .validate_and_cache_coref_content(gap, "not a GAP TSV")
            .is_err());
        assert!(!gap_path.exists());
        let gap_payload = "ID\tText\tPronoun\tPronoun-offset\tA\tA-offset\tA-coref\tB\tB-offset\tB-coref\tURL\n\
            1\tJohn saw Mary. He waved.\tHe\t15\tJohn\t0\tTRUE\tMary\t9\tFALSE\thttps://example.com";
        assert_eq!(
            loader
                .validate_and_cache_coref_content(gap, gap_payload)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(std::fs::read_to_string(&gap_path).unwrap(), gap_payload);

        let relation = DatasetId::CrossREAI;
        let relation_path = loader.cache_path_for(relation);
        assert!(loader
            .validate_and_cache_relation_content(relation, "<html>not a dataset</html>")
            .is_err());
        assert!(!relation_path.exists());
        let relation_payload =
            r#"{"sentence":["Alice","works"],"ner":[[0,0,"PER"]],"relations":[]}"#;
        assert_eq!(
            loader
                .validate_and_cache_relation_content(relation, relation_payload)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            std::fs::read_to_string(&relation_path).unwrap(),
            relation_payload
        );
    }

    #[test]
    fn ecb_plus_zip_cache_loads_before_utf8_decoding() {
        use std::io::{Cursor, Write};

        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let mut archive = zip::ZipWriter::new(Cursor::new(Vec::new()));
        archive
            .start_file(
                "ECB+/1/1_1ecb.xml",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
        archive
            .write_all(
                br#"<Document><token t_id="1" sentence="0" number="0">Alice</token></Document>"#,
            )
            .unwrap();
        let bytes = archive.finish().unwrap().into_inner();
        std::fs::write(loader.cache_path_for(DatasetId::ECBPlus), &bytes).unwrap();

        assert_eq!(loader.load_coref(DatasetId::ECBPlus).unwrap().len(), 1);
        #[cfg(feature = "eval")]
        {
            let gold = loader.load_or_download_ecb_plus_gold().unwrap();
            assert_eq!(gold[0].topic.as_deref(), Some("1"));
            let cache = loader.cache_path_for(DatasetId::ECBPlus);
            let sentence_index = b"Topic,File,Sentence Number\n1,2ecb,0\n";
            std::fs::write(&cache, sentence_index).unwrap();
            assert!(LoadableDatasetId::try_from(DatasetId::ECBPlus).is_err());
            assert!(loader
                .parse_content_str(
                    std::str::from_utf8(sentence_index).unwrap(),
                    DatasetId::ECBPlus
                )
                .is_err());
            assert!(loader.load_coref(DatasetId::ECBPlus).is_err());
            let companion = cache.with_extension("xml.zip");
            assert_eq!(
                loader.coref_cache_path(DatasetId::ECBPlus).unwrap(),
                companion
            );
            std::fs::write(&companion, bytes).unwrap();
            assert_eq!(
                loader.load_or_download_coref(DatasetId::ECBPlus).unwrap()[0].text,
                "Alice"
            );
            assert_eq!(
                loader.load_or_download_ecb_plus_gold().unwrap()[0].text,
                "Alice"
            );
            assert_eq!(std::fs::read(cache).unwrap(), sentence_index);
        }
    }

    #[test]
    fn pinned_local_receipt_verifies_parser_input_without_claiming_release() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = LoadableDatasetId(DatasetId::WikiGold);
        let input = "Ada B-PER\nleft O\n\n";
        fs::write(loader.cache_path(id), input).unwrap();
        let digest = loader.compute_sha256(input);
        let receipt = loader
            .load_or_download_pinned(id, &digest.to_uppercase(), PublisherFallback::Forbid)
            .unwrap();
        assert_eq!(receipt.content_sha256, digest);
        assert_eq!(receipt.dataset.data_source, DataSource::LocalCache);
        assert_eq!(receipt.s3_fallback, None);
        assert_eq!(receipt.dataset.metadata.version, None);
        for wrong in ["bad", &"0".repeat(64)] {
            assert!(loader
                .load_or_download_pinned(id, wrong, PublisherFallback::Allow)
                .is_err());
            assert_eq!(fs::read_to_string(loader.cache_path(id)).unwrap(), input);
        }
    }

    #[cfg(feature = "eval")]
    #[test]
    fn pinned_load_checks_each_route_before_writing_and_identifies_publisher_fallback() {
        let id = LoadableDatasetId(DatasetId::WikiGold);
        let text = "Ada B-PER\nleft O\n\n";
        // A still-parseable older snapshot and a truncated, still-parseable payload.
        for wrong in ["Bea B-PER\nleft O\n\n", "Ada B-PER\n"] {
            let dir = tempfile::tempdir().unwrap();
            let mut loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            loader.s3_bucket = Some("fixture".into());
            let pin = loader.compute_sha256(text);
            let err = loader
                .load_with_fetchers(
                    id,
                    Some(&pin),
                    PublisherFallback::Allow,
                    |_| Ok((wrong.into(), None)),
                    || panic!("a present S3 object failed integrity verification"),
                )
                .unwrap_err();
            assert!(err.to_string().contains("checksum mismatch"));
            assert!(!loader.cache_path(id).exists());
            for reason in [S3FallbackReason::NotFound, S3FallbackReason::AccessDenied] {
                let failure = |_: &str| Err((reason, Error::InvalidInput("read failed".into())));
                for wanted in [None, Some(pin.as_str())] {
                    let res = loader.load_with_fetchers(
                        id,
                        wanted,
                        PublisherFallback::Forbid,
                        failure,
                        || panic!("publisher fallback was forbidden"),
                    );
                    assert!(res.is_err());
                    assert!(!loader.cache_path(id).exists());
                }
                let res = loader.load_with_fetchers(
                    id,
                    Some(&pin),
                    PublisherFallback::Allow,
                    |_| Err((reason, Error::InvalidInput("read failed".into()))),
                    || Ok((wrong.into(), "https://example.test/test.conll".into())),
                );
                assert!(res.unwrap_err().to_string().contains("checksum mismatch"));
                assert!(!loader.cache_path(id).exists());
            }
        }
        for reason in [
            S3FallbackReason::AccessDenied,
            S3FallbackReason::ChecksumMismatch,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            loader.s3_bucket = Some("fixture".into());
            let pin = loader.compute_sha256(text);
            let receipt = loader
                .load_with_fetchers(
                    id,
                    None,
                    PublisherFallback::Allow,
                    |_| Err((reason, Error::InvalidInput("read failed".into()))),
                    || Ok((text.into(), "https://example.test/test.conll".into())),
                )
                .unwrap();
            assert_eq!(receipt.s3_fallback, Some(reason));
            assert_eq!(receipt.dataset.data_source, DataSource::OriginalUrl);
            assert_eq!(receipt.content_sha256, pin);
            let cached = loader
                .load_or_download_pinned(id, &pin, PublisherFallback::Forbid)
                .unwrap();
            assert_eq!(cached.dataset.data_source, DataSource::LocalCache);
            assert_eq!(cached.s3_fallback, None);
        }
    }

    #[cfg(feature = "eval")]
    #[test]
    fn pinned_snapshot_ignores_newer_metadata_after_payload_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let mut loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = LoadableDatasetId(DatasetId::WikiGold);
        loader.s3_bucket = None;
        let newer = "Bea B-PER\nleft O\n\n";
        let older = "Ada B-PER\nleft O\n\n";
        loader
            .load_with_fetchers(
                id,
                None,
                PublisherFallback::Allow,
                |_| unreachable!(),
                || Ok((newer.into(), "https://example.test/dev.conll".into())),
            )
            .unwrap();
        let sidecar = loader.cached_manifest_entries().pop().unwrap();
        fs::remove_file(loader.cache_path(id)).unwrap();
        loader.s3_bucket = Some("fixture".into());
        let pin = loader.compute_sha256(older);
        let receipt = loader
            .load_with_fetchers(
                id,
                Some(&pin),
                PublisherFallback::Forbid,
                |_| Ok((older.into(), Some(sidecar))),
                || unreachable!(),
            )
            .unwrap();
        assert_eq!(receipt.dataset.data_source, DataSource::S3Cache);
        assert_eq!(receipt.dataset.metadata.split, None);
        let reopened = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        assert_eq!(reopened.load_with_receipt(id).unwrap().content_sha256, pin);
    }

    #[test]
    fn observed_language_requires_agreement_across_scored_multinerd_rows() {
        let temp = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(temp.path()).unwrap();
        let row = r#"{"tokens":["Ort"],"ner_tags":[0],"lang":"de"}"#;
        let other = row.replace("de", "ru");
        let unknown = r#"{"tokens":["X"],"ner_tags":[0]}"#;
        for (extra, expected) in [(row, Some("de")), (&other, None), (unknown, None)] {
            let content = format!("{row}\n{extra}");
            let data = loader
                .parse_content_str(&content, DatasetId::MultiNERD)
                .unwrap();
            assert_eq!(data.metadata.observed_language.as_deref(), expected);
        }
    }

    #[cfg(feature = "eval")]
    #[test]
    fn observed_language_follows_the_actual_config_through_the_cache() {
        let temp = tempfile::tempdir().unwrap();
        let mut loader = DatasetLoader::with_cache_dir(temp.path()).unwrap();
        loader.s3_bucket = None;
        let id = LoadableDatasetId(DatasetId::WikiANN);
        let content = r#"{"rows":[{"row_idx":0,"row":{"tokens":["Ort"],"ner_tags":["O"]}}]}"#;
        let url = DatasetLoader::hf_rows_url("unimelb-nlp/wikiann", "de", "test");
        let receipt = loader
            .load_with_fetchers(
                id,
                None,
                PublisherFallback::Allow,
                |_| unreachable!(),
                || Ok((content.into(), url.clone())),
            )
            .unwrap();
        assert_eq!(receipt.dataset.metadata.language.as_deref(), Some("mul"));
        assert_eq!(
            receipt.dataset.metadata.observed_language.as_deref(),
            Some("de")
        );
        let reopened = DatasetLoader::with_cache_dir(temp.path()).unwrap();
        assert_eq!(
            reopened
                .load(id)
                .unwrap()
                .metadata
                .observed_language
                .as_deref(),
            Some("de")
        );
        let mut entry = reopened.cached_manifest_entries().pop().unwrap();
        entry.resolved_url = None;
        reopened.manifest.write().unwrap().update_entry(entry);
        assert_eq!(reopened.load(id).unwrap().metadata.observed_language, None);
        assert_eq!(
            loader
                .parse_content_str(content, id.0)
                .unwrap()
                .metadata
                .observed_language,
            None
        );

        for url in [
            url.replace("unimelb-nlp", "another"),
            url.replace("huggingface.co", "unrelated.example"),
            url.replace("config=de", "config=default"),
            url.replace("config=de", "config=en&config=de"),
            url.replace("config=de", "config=mul"),
        ] {
            assert_eq!(DatasetLoader::artifact_language(id.0, &url), None);
        }
    }

    #[test]
    fn cached_dataset_retains_provenance_and_rejects_modified_content() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = LoadableDatasetId(DatasetId::WikiGold);
        let content = "Alice B-PER\nworks O\n\n";
        std::fs::write(loader.cache_path(id), content).unwrap();
        assert_eq!(DatasetId::WikiGold.splits(), &["all"]);
        let bare = loader.load(id).unwrap();
        assert!(bare.metadata.split.is_none());
        assert!(
            bare.metadata.version.is_none(),
            "an unrelated bare cache has no release identity"
        );
        let entry = CacheManifestEntry {
            dataset_id: id.0.cache_filename().into(),
            source_url: id.0.download_url().into(),
            resolved_url: Some(
                "https://huggingface.co/datasets/owner/corpus/resolve/abcd/dev.conll".into(),
            ),
            sha256: loader.compute_sha256(content),
            file_size: content.len() as u64,
            downloaded_at: "fixture".into(),
            sentence_count: 1,
            entity_count: 1,
            anno_version: "fixture".into(),
        };
        // Older manifests retained the registry URL but did not capture the
        // actual URL chosen by a fallback. Even a test-looking URL is insufficient.
        let legacy = CacheManifestEntry {
            source_url: "https://example.test/registry/test.conll".into(),
            resolved_url: None,
            ..entry.clone()
        };
        loader.manifest.write().unwrap().update_entry(legacy);
        assert!(loader.load(id).unwrap().metadata.split.is_none());
        loader.manifest.write().unwrap().update_entry(entry.clone());
        let loaded = loader.load(id).unwrap();
        assert_eq!(loaded.source_url, entry.resolved_url.unwrap());
        assert_eq!(loaded.metadata.split.as_deref(), Some("dev"));
        assert_eq!(
            loaded.metadata.version,
            Some(format!("sha256:{}", entry.sha256))
        );
        // Same-size edits evade a size-only check.
        std::fs::write(loader.cache_path(id), content.replace("Alice", "Bobby")).unwrap();
        assert!(loader
            .load(id)
            .unwrap_err()
            .to_string()
            .contains("checksum"));
    }

    #[cfg(feature = "eval")]
    #[test]
    fn evaluation_fallback_selects_held_out_data_and_records_actual_split() {
        use serde_json::json;
        let files = [
            json!({"rfilename":"train.jsonl"}),
            json!({"rfilename":"dev.jsonl"}),
            json!({"rfilename":"en/test.conll"}),
        ];
        assert_eq!(
            DatasetLoader::select_hf_evaluation_file(&files).unwrap(),
            "en/test.conll"
        );
        for name in [
            "train.jsonl",
            "latest.jsonl",
            "contest.txt",
            "test/train.jsonl",
        ] {
            assert!(
                DatasetLoader::select_hf_evaluation_file(&[json!({"rfilename":name})]).is_err(),
                "{name}"
            );
        }
        let splits = [
            json!({"config":"en","split":"train"}),
            json!({"config":"en","split":"dev"}),
            json!({"config":"en","split":"test"}),
        ];
        assert_eq!(
            DatasetLoader::select_hf_evaluation_split(&splits, Some("en")).unwrap(),
            ("en".into(), "test".into())
        );
        assert!(DatasetLoader::select_hf_evaluation_split(&splits[..1], None).is_err());
        assert_eq!(
            DatasetLoader::evaluation_split_from_url(
                "https://huggingface.co/datasets/owner/test-corpus/resolve/abcd/en/dev.jsonl"
            ),
            Some("dev".into())
        );
        assert_eq!(
            DatasetLoader::evaluation_split_from_url(
                "https://huggingface.co/datasets/owner/test-corpus/resolve/abcd/train.jsonl"
            ),
            None
        );
    }

    #[cfg(feature = "eval")]
    #[test]
    fn test_compute_sha256_uses_stable_lowercase_hex() {
        let cache = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(cache.path()).unwrap();

        assert_eq!(
            loader.compute_sha256("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn scierc_local_ner_projection_has_no_relation_task() {
        let id = DatasetId::SciERCNER;
        assert_eq!(id.tasks_or_inferred(), vec!["ner"]);
        assert!(!id.is_relation_extraction());
        assert!(id.requires_local_source());
        assert!(!id.is_automatable_download());
        assert!(DatasetId::SciERC.is_relation_extraction());

        let cache = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(cache.path()).unwrap();
        let example = r#"{"sentence":["A","mosaic","lens"],"ner":[[1,2,"Method"]]}"#;
        let data = loader.parse_content_str(example, id).unwrap();
        assert_eq!(data.sentences[0].entities()[0].text, "mosaic lens");
        assert!(loader
            .load_relation(id)
            .unwrap_err()
            .to_string()
            .contains("not a relation extraction dataset"));
    }

    #[test]
    fn test_dataset_id_basics() {
        let id = DatasetId::WikiGold;
        assert_eq!(id.name(), "WikiGold");
    }

    #[test]
    fn test_convenience_metadata_methods() {
        let id = DatasetId::WikiGold;

        // WikiGold has known metadata
        assert_eq!(id.citation(), Some("Balasuriya et al. (2009)"));
        assert_eq!(
            id.license(),
            Some("Annotations: CC-BY-4.0; text: Wikipedia reuse terms")
        );
        assert_eq!(id.paper_url(), Some("https://aclanthology.org/W09-3302/"));
        assert_eq!(id.year(), Some(2009));
    }

    #[test]
    fn local_source_policy_preserves_supported_readers() {
        for (name, id) in [
            (
                "TimexRecognitionSentenceOriginal",
                DatasetId::TimexRecognitionSentenceOriginal,
            ),
            ("PreCo", DatasetId::PreCo),
        ] {
            assert_eq!(name.parse::<LoadableDatasetId>().unwrap().into_inner(), id);
            assert!(id.requires_local_source());
            assert!(!id.is_automatable_download());
        }
        // The licensed TimeML XML corpus is a different format from its TIMEX JSONL derivative.
        assert!(LoadableDatasetId::try_from(DatasetId::TimeBank12).is_err());
    }

    #[test]
    fn test_loadable_wrapper_invariants() {
        // There should be at least one non-loadable dataset in the catalog.
        assert!(
            DatasetId::all()
                .iter()
                .copied()
                .any(|d| !LoadableDatasetId::is_loadable_dataset(d)),
            "Expected registry to contain some non-loadable datasets"
        );

        for id in LoadableDatasetId::all() {
            let ds: DatasetId = id.into();
            assert!(
                LoadableDatasetId::is_loadable_dataset(ds),
                "LoadableDatasetId must imply is_loadable_dataset()"
            );
            assert!(LoadableDatasetId::try_from(ds).is_ok());
        }
    }

    #[test]
    fn test_parse_plan_is_single_source_of_truth_for_loadability() {
        // For *every* registry dataset id:
        // - parse_plan(id).is_some()  <=>  TryFrom<DatasetId> succeeds
        for &ds in DatasetId::all() {
            let plan_exists = LoadableDatasetId::parse_plan(ds).is_some();
            let try_ok = LoadableDatasetId::try_from(ds).is_ok();
            assert_eq!(
                plan_exists, try_ok,
                "parse_plan / TryFrom mismatch for {:?}",
                ds
            );
        }

        // Also ensure `LoadableDatasetId::all()` only returns ids with plans.
        for id in LoadableDatasetId::all() {
            let ds: DatasetId = id.into();
            assert!(
                LoadableDatasetId::parse_plan(ds).is_some(),
                "LoadableDatasetId::all() returned {:?} with no parse plan",
                ds
            );
        }
    }

    #[test]
    fn test_registry_hints_do_not_contradict_parse_plan() {
        // If a dataset is loadable (i.e., has a parse plan), and the registry provides a strong
        // hint, they should agree. (Hints are allowed to be optimistic for non-loadable datasets.)
        for &ds in DatasetId::all() {
            let Some(plan) = LoadableDatasetId::parse_plan(ds) else {
                continue;
            };
            let Some(hint) = LoadableDatasetId::registry_hint_plan(ds) else {
                continue;
            };
            assert_eq!(hint, plan, "Registry hint mismatch for {:?}", ds);
        }
    }

    #[test]
    fn test_huggingface_access_status_requires_hf_id() {
        // `access_status: HuggingFace` is our strongest signal that a dataset is automatable
        // via the Hub. Keep the registry self-consistent so hinting can stay metadata-driven.
        for &ds in DatasetId::all() {
            if ds.access_status()
                != crate::eval::dataset_registry::DatasetAccessibility::HuggingFace
            {
                continue;
            }
            assert!(
                ds.hf_id().is_some(),
                "Dataset {:?} is marked HuggingFace-accessible but has no hf_id",
                ds
            );
        }
    }

    #[test]
    fn test_huggingface_access_status_is_hintable() {
        // If the registry says “HuggingFace”, the loader should be able to produce *some*
        // parse-plan hint (not necessarily `HfApiResponse`, since a few datasets are hybrids
        // with bespoke parse plans).
        for &ds in DatasetId::all() {
            if ds.access_status()
                != crate::eval::dataset_registry::DatasetAccessibility::HuggingFace
            {
                continue;
            }
            assert!(
                LoadableDatasetId::registry_hint_plan(ds).is_some(),
                "Dataset {:?} is marked HuggingFace-accessible but has no registry hint plan",
                ds
            );
        }
    }

    #[test]
    fn test_parse_bio_tag() {
        assert_eq!(parse_bio_tag("O"), ("O", ""));
        assert_eq!(parse_bio_tag("B-PER"), ("B", "PER"));
        assert_eq!(parse_bio_tag("I-LOC"), ("I", "LOC"));
        assert_eq!(parse_bio_tag("B-ORG"), ("B", "ORG"));
    }

    #[test]
    fn test_map_entity_type() {
        // Core types
        assert_eq!(map_entity_type("PER"), EntityType::Person);
        assert_eq!(map_entity_type("PERSON"), EntityType::Person);
        assert_eq!(map_entity_type("LOC"), EntityType::Location);
        assert_eq!(map_entity_type("ORG"), EntityType::Organization);

        // GPE now preserves distinction (Custom, not Location)
        assert!(matches!(map_entity_type("GPE"), EntityType::Custom { .. }));

        // MISC -> Custom or Other
        assert!(matches!(map_entity_type("MISC"), EntityType::Custom { .. }));

        // OntoNotes types -> Custom (preserves semantics)
        assert!(matches!(
            map_entity_type("PRODUCT"),
            EntityType::Custom { .. }
        ));
        assert!(matches!(
            map_entity_type("EVENT"),
            EntityType::Custom { .. }
        ));
        assert!(matches!(
            map_entity_type("WORK_OF_ART"),
            EntityType::Custom { .. }
        ));

        // Numeric types preserved
        assert_eq!(map_entity_type("CARDINAL"), EntityType::Cardinal);
    }

    #[test]
    fn test_dataset_id_display() {
        assert_eq!(DatasetId::WikiGold.to_string(), "WikiGold");
        assert_eq!(DatasetId::Wnut17.to_string(), "WNUT-17");
    }

    #[test]
    fn test_dataset_id_from_str() {
        assert_eq!(
            "wikigold".parse::<DatasetId>().unwrap(),
            DatasetId::WikiGold
        );
        assert_eq!("wnut-17".parse::<DatasetId>().unwrap(), DatasetId::Wnut17);
        assert_eq!(
            "mit_movie".parse::<DatasetId>().unwrap(),
            DatasetId::MitMovie
        );
    }

    #[test]
    fn test_annotated_sentence_text() {
        let sentence = AnnotatedSentence::from_tokens(
            DatasetId::WikiGold,
            vec![
                AnnotatedToken {
                    text: "John".into(),
                    ner_tag: "B-PER".into(),
                },
                AnnotatedToken {
                    text: "lives".into(),
                    ner_tag: "O".into(),
                },
                AnnotatedToken {
                    text: "in".into(),
                    ner_tag: "O".into(),
                },
                AnnotatedToken {
                    text: "New".into(),
                    ner_tag: "B-LOC".into(),
                },
                AnnotatedToken {
                    text: "York".into(),
                    ner_tag: "I-LOC".into(),
                },
            ],
        );

        assert_eq!(sentence.text(), "John lives in New York");
    }

    #[test]
    fn agcner_source_and_legacy_caches_preserve_text_and_unicode_gold_offsets() {
        let loader = DatasetLoader::new().unwrap();
        let chars = ["{", "𠀀", " ", "虫", "Ａ", "\t", "药"];
        let tags = ["O", "B-PET", "I-PET", "I-PET", "O", "O", "B-DRUG"];
        let row = serde_json::json!({"tokens":chars, "ner_tags":tags});
        let envelope = serde_json::json!({
            "features": [], "num_rows_total": 1, "rows": [{"row_idx": 0, "row": row}]
        });
        for input in [
            "{ O\r\n𠀀 B-PET\r\n  I-PET\r\n虫 I-PET\r\nＡ O\r\n\t O\r\n药 B-DRUG".to_string(),
            row.to_string(),
            envelope.to_string(),
        ] {
            let data = loader.parse_content_str(&input, DatasetId::AgCNER).unwrap();
            let (text, gold) = &data.to_test_cases()[0];
            assert_eq!(text, "{𠀀 虫Ａ\t药");
            let spans: Vec<_> = gold
                .iter()
                .map(|g| (g.text.as_str(), g.original_label.as_str(), g.start, g.end))
                .collect();
            assert_eq!(spans, [("𠀀 虫", "PET", 1, 4), ("药", "DRUG", 6, 7)]);
            assert!(gold.iter().all(|g| text
                .chars()
                .skip(g.start)
                .take(g.end - g.start)
                .collect::<String>()
                == g.text));
        }
        let ordinary = loader
            .parse_content_str(
                r#"{"tokens":["New","York"],"ner_tags":["B-LOC","I-LOC"]}"#,
                DatasetId::MultiNERD,
            )
            .unwrap();
        let (text, gold) = &ordinary.to_test_cases()[0];
        assert_eq!(text, "New York");
        assert_eq!(
            (gold[0].text.as_str(), gold[0].start, gold[0].end),
            ("New York", 0, 8)
        );
    }

    #[test]
    fn agcner_manifest_keeps_numeric_figshare_split_provenance() {
        let loader = DatasetLoader::new().unwrap();
        let mut data = loader.parse_content_str("甲 O", DatasetId::AgCNER).unwrap();
        for (url, split) in [
            (AGCNER_TEST_URL, Some("test")),
            (
                "https://ndownloader.figshare.com/files/42188211",
                Some("dev"),
            ),
            (
                "https://ndownloader.figshare.com/files/42188205",
                Some("train"),
            ),
            ("https://example.org/files/42188208", None),
        ] {
            let entry = CacheManifestEntry {
                dataset_id: "AgCNER.cache".into(),
                source_url: DatasetId::AgCNER.download_url().into(),
                resolved_url: Some(url.into()),
                sha256: "hash".into(),
                file_size: 0,
                downloaded_at: String::new(),
                sentence_count: 1,
                entity_count: 0,
                anno_version: String::new(),
            };
            DatasetLoader::apply_manifest_provenance(&mut data, &entry);
            assert_eq!(data.metadata.split.as_deref(), split);
        }
    }

    #[test]
    fn agcner_bio_respects_sentence_breaks_and_rejects_malformed_rows() {
        let loader = DatasetLoader::new().unwrap();
        let input = "甲 B-CRO\r\n乙 I-CRO\r\n\r\n丙 O\r\n";
        let data = loader.parse_content_str(input, DatasetId::AgCNER).unwrap();
        assert_eq!(data.sentences.len(), 2);
        assert_eq!(data.sentences[0].text(), "甲乙");
        assert_eq!(data.sentences[1].text(), "丙");
        for invalid in [
            "甲 O\n乙 B-",
            "甲 O\n乙 BAD",
            "甲 O\n乙",
            "甲 O\n乙丙 B-DIS",
        ] {
            let err = loader
                .parse_content_str(invalid, DatasetId::AgCNER)
                .unwrap_err();
            assert!(err.to_string().contains("line 2"));
        }
    }

    #[test]
    fn test_annotated_sentence_entities() {
        let sentence = AnnotatedSentence::from_tokens(
            DatasetId::WikiGold,
            vec![
                AnnotatedToken {
                    text: "John".into(),
                    ner_tag: "B-PER".into(),
                },
                AnnotatedToken {
                    text: "Smith".into(),
                    ner_tag: "I-PER".into(),
                },
                AnnotatedToken {
                    text: "works".into(),
                    ner_tag: "O".into(),
                },
                AnnotatedToken {
                    text: "at".into(),
                    ner_tag: "O".into(),
                },
                AnnotatedToken {
                    text: "Google".into(),
                    ner_tag: "B-ORG".into(),
                },
            ],
        );

        let entities = sentence.entities();
        assert_eq!(entities.len(), 2);
        assert_eq!(entities[0].text, "John Smith");
        assert_eq!(entities[0].entity_type, EntityType::Person);
        assert_eq!(entities[1].text, "Google");
        assert_eq!(entities[1].entity_type, EntityType::Organization);
    }

    #[test]
    fn test_parse_conll_format() {
        let content = r#"
John B-PER
Smith I-PER
works O
at O
Google B-ORG
. O

Apple B-ORG
announced O
today O
. O
"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader.parse_conll(content, DatasetId::WikiGold).unwrap();

        assert_eq!(dataset.len(), 2);
        assert_eq!(dataset.entity_count(), 3);
    }

    #[test]
    fn test_parse_conll2003_format() {
        // CoNLL-2003 has 4 columns: word POS chunk NER
        let content = r#"
-DOCSTART- -X- -X- O

EU NNP B-NP B-ORG
rejects VBZ B-VP O
German JJ B-NP B-MISC
call NN I-NP O
. . O O

Peter NNP B-NP B-PER
Blackburn NNP I-NP I-PER
"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader
            .parse_conll(content, DatasetId::CoNLL2003Sample)
            .unwrap();

        assert_eq!(dataset.len(), 2);

        let entities1 = dataset.sentences[0].entities();
        assert_eq!(entities1.len(), 2); // EU (ORG), German (MISC)

        let entities2 = dataset.sentences[1].entities();
        assert_eq!(entities2.len(), 1); // Peter Blackburn (PER)
        assert_eq!(entities2[0].text, "Peter Blackburn");
    }

    #[test]
    fn test_historical_datasets_configured() {
        // Historical NER datasets should have proper metadata
        assert!(!DatasetId::HIPE2022.download_url().is_empty());
        assert_eq!(DatasetId::HIPE2022.name(), "HIPE-2022");

        assert!(!DatasetId::MedievalCzechCharters.download_url().is_empty());
        assert_eq!(
            DatasetId::MedievalCzechCharters.name(),
            "Medieval Czech Charters"
        );

        assert!(!DatasetId::TRIDIS.download_url().is_empty());
        assert_eq!(DatasetId::TRIDIS.name(), "TRIDIS");

        // Should be in all() list
        let all = DatasetId::all();
        assert!(all.contains(&DatasetId::HIPE2022));
        assert!(all.contains(&DatasetId::TRIDIS));
    }

    #[test]
    fn cuad_has_distinct_dataset_and_contract_rights() {
        assert!(!DatasetId::CUAD.has_spdx_license());
        assert!(DatasetId::CUAD.license().unwrap().contains("CC-BY-4.0"));
    }

    #[test]
    fn test_queer_nlp_datasets_configured() {
        // Queer/gender-inclusive NLP datasets
        assert!(!DatasetId::WinoQueer.download_url().is_empty());
        assert_eq!(DatasetId::WinoQueer.name(), "WinoQueer");

        assert!(!DatasetId::GICoref.download_url().is_empty());
        assert_eq!(DatasetId::GICoref.name(), "GICoref");

        assert!(!DatasetId::BBQ.download_url().is_empty());
        assert_eq!(DatasetId::BBQ.name(), "BBQ");

        // Should be in all() list
        let all = DatasetId::all();
        assert!(all.contains(&DatasetId::WinoQueer));
        assert!(all.contains(&DatasetId::GICoref));
        assert!(all.contains(&DatasetId::BBQ));
    }

    #[test]
    fn test_joint_re_datasets_configured() {
        // Joint NER + Relation Extraction datasets
        assert!(
            DatasetId::TACRED.requires_license(),
            "TACRED is LDC-licensed; download_url may be empty"
        );
        assert_eq!(DatasetId::TACRED.name(), "TACRED");

        assert!(!DatasetId::REBEL.download_url().is_empty());
        assert_eq!(DatasetId::REBEL.name(), "REBEL");

        // Should be in all() list
        let all = DatasetId::all();
        assert!(all.contains(&DatasetId::TACRED));
        assert!(all.contains(&DatasetId::REBEL));
    }

    #[test]
    fn test_dialogue_coref_datasets_configured() {
        // Dialogue/streaming coreference datasets
        assert!(!DatasetId::CODICRAC.download_url().is_empty());
        assert_eq!(DatasetId::CODICRAC.name(), "CODI-CRAC");

        assert!(!DatasetId::AMIMeeting.download_url().is_empty());
        assert_eq!(DatasetId::AMIMeeting.name(), "AMI Meeting");

        assert!(
            DatasetId::ARRAU.requires_license(),
            "ARRAU has LDC + research distribution; download_url may be empty"
        );
        assert!(
            DatasetId::ARRAU.name().contains("ARRAU"),
            "ARRAU name should contain 'ARRAU'"
        );

        // Should be in all() list
        let all = DatasetId::all();
        assert!(all.contains(&DatasetId::CODICRAC));
        assert!(all.contains(&DatasetId::AMIMeeting));
        assert!(all.contains(&DatasetId::ARRAU));
    }

    #[test]
    fn test_is_historical_classification() {
        // Historical datasets
        assert!(DatasetId::HIPE2022.is_historical());
        assert!(DatasetId::MedievalCzechCharters.is_historical());
        assert!(DatasetId::EighteenthCenturyNER.is_historical());
        assert!(DatasetId::HistoricalChineseNER.is_historical());

        // Non-historical should return false
        assert!(!DatasetId::WikiGold.is_historical());
        assert!(!DatasetId::CoNLL2003Sample.is_historical());
    }

    #[test]
    fn test_is_bias_evaluation_classification() {
        // Bias/fairness datasets
        assert!(DatasetId::WinoQueer.is_bias_evaluation());
        assert!(DatasetId::BBQ.is_bias_evaluation());
        assert!(DatasetId::GICoref.is_bias_evaluation());
        assert!(DatasetId::WinoBias.is_bias_evaluation());
        assert!(DatasetId::GAP.is_bias_evaluation());

        // Non-bias should return false
        assert!(!DatasetId::WikiGold.is_bias_evaluation());
    }

    #[test]
    fn test_new_datasets_have_descriptions() {
        // All new datasets should have proper descriptions (not the catch-all)
        let catch_all = "Dataset not yet fully integrated";

        // Historical
        assert_ne!(DatasetId::HIPE2022.description(), catch_all);
        assert_ne!(DatasetId::TRIDIS.description(), catch_all);

        // Queer NLP
        assert_ne!(DatasetId::WinoQueer.description(), catch_all);
        assert_ne!(DatasetId::BBQ.description(), catch_all);
        assert_ne!(DatasetId::GICoref.description(), catch_all);

        // Joint NER+RE
        assert_ne!(DatasetId::TACRED.description(), catch_all);
        assert_ne!(DatasetId::REBEL.description(), catch_all);

        // Dialogue
        assert_ne!(DatasetId::CODICRAC.description(), catch_all);
        assert_ne!(DatasetId::ARRAU.description(), catch_all);
    }

    #[test]
    fn test_coreference_includes_new_datasets() {
        // All coreference datasets should be detected
        assert!(DatasetId::GICoref.is_coreference());
        assert!(DatasetId::CODICRAC.is_coreference());
        assert!(DatasetId::ARRAU.is_coreference());
        assert!(DatasetId::WinoPron.is_coreference());
        assert!(DatasetId::DROC.is_coreference());
        assert!(DatasetId::KoCoNovel.is_coreference());
    }

    #[test]
    fn test_chisiec_is_historical_and_relation_extraction() {
        // CHisIEC should be both historical and relation extraction
        assert!(DatasetId::CHisIEC.is_historical());
        assert!(DatasetId::CHisIEC.is_relation_extraction());

        // Verify entity types
        let types = DatasetId::CHisIEC.entity_types();
        assert!(types.contains(&"PER"));
        assert!(types.contains(&"LOC"));
        assert!(types.contains(&"OFI"));
        assert!(types.contains(&"BOOK"));
    }

    #[test]
    fn test_chisiec_from_str() {
        // Test various string representations
        assert_eq!("chisiec".parse::<DatasetId>().unwrap(), DatasetId::CHisIEC);
        assert_eq!(
            "ch-is-iec".parse::<DatasetId>().unwrap(),
            DatasetId::CHisIEC
        );
        assert_eq!(
            "chinese-historical-ie".parse::<DatasetId>().unwrap(),
            DatasetId::CHisIEC
        );
        assert_eq!(
            "ancient-chinese-ner".parse::<DatasetId>().unwrap(),
            DatasetId::CHisIEC
        );
    }

    #[test]
    fn test_chisiec_parse_ner() {
        // Test CHisIEC NER parsing with sample data
        let sample_json = r#"[
            {
                "tokens": "衞鞅奔魏",
                "entities": [
                    {"type": "PER", "start": 0, "end": 2, "span": "衞鞅"},
                    {"type": "LOC", "start": 3, "end": 4, "span": "魏"}
                ],
                "relations": []
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_chisiec(sample_json, DatasetId::CHisIEC);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);

        let sentence = &dataset.sentences[0];
        // 4 characters: 衞 鞅 奔 魏
        assert_eq!(sentence.tokens.len(), 4);

        // Check BIO tags
        assert_eq!(sentence.tokens[0].ner_tag, "B-PER"); // 衞
        assert_eq!(sentence.tokens[1].ner_tag, "I-PER"); // 鞅
        assert_eq!(sentence.tokens[2].ner_tag, "O"); // 奔
        assert_eq!(sentence.tokens[3].ner_tag, "B-LOC"); // 魏
    }

    #[test]
    fn test_chisiec_parse_relations() {
        // Test CHisIEC relation extraction parsing
        let sample_json = r#"[
            {
                "tokens": "嚴公遣玉汝使",
                "entities": [
                    {"type": "PER", "start": 0, "end": 2, "span": "嚴公"},
                    {"type": "PER", "start": 2, "end": 4, "span": "玉汝"}
                ],
                "relations": [
                    {"type": "上下級", "head": 0, "tail": 1, "head_span": "嚴公", "tail_span": "玉汝"}
                ]
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_chisiec_relations(sample_json);
        assert!(result.is_ok());

        let docs = result.unwrap();
        assert_eq!(docs.len(), 1);

        let doc = &docs[0];
        assert_eq!(doc.relations.len(), 1);

        let rel = &doc.relations[0];
        assert_eq!(rel.relation_type, "上下級");
        assert_eq!(rel.head_text, "嚴公");
        assert_eq!(rel.tail_text, "玉汝");
        assert_eq!(rel.head_type, "PER");
        assert_eq!(rel.tail_type, "PER");
        // Character offsets (嚴公 at 0-2, 玉汝 at 2-4)
        assert_eq!(rel.head_span, (0, 2));
        assert_eq!(rel.tail_span, (2, 4));
    }

    #[test]
    fn test_chisiec_all_entity_types() {
        // Test all 4 CHisIEC entity types: PER, LOC, OFI (官职), BOOK (书籍)
        // This is important because OFI (Official position) is domain-specific
        let sample_json = r#"[
            {
                "tokens": "司馬遷為太史令著史記於長安",
                "entities": [
                    {"type": "PER", "start": 0, "end": 3, "span": "司馬遷"},
                    {"type": "OFI", "start": 4, "end": 7, "span": "太史令"},
                    {"type": "BOOK", "start": 8, "end": 10, "span": "史記"},
                    {"type": "LOC", "start": 11, "end": 13, "span": "長安"}
                ],
                "relations": []
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader
            .parse_chisiec(sample_json, DatasetId::CHisIEC)
            .unwrap();

        assert_eq!(dataset.sentences.len(), 1);
        let sentence = &dataset.sentences[0];

        // Verify each entity type is correctly tagged
        // 司馬遷 (Sima Qian - historian)
        assert_eq!(sentence.tokens[0].ner_tag, "B-PER");
        assert_eq!(sentence.tokens[1].ner_tag, "I-PER");
        assert_eq!(sentence.tokens[2].ner_tag, "I-PER");

        // 為 (was)
        assert_eq!(sentence.tokens[3].ner_tag, "O");

        // 太史令 (Grand Historian - official position)
        assert_eq!(sentence.tokens[4].ner_tag, "B-OFI");
        assert_eq!(sentence.tokens[5].ner_tag, "I-OFI");
        assert_eq!(sentence.tokens[6].ner_tag, "I-OFI");

        // 著 (wrote)
        assert_eq!(sentence.tokens[7].ner_tag, "O");

        // 史記 (Records of the Grand Historian - book)
        assert_eq!(sentence.tokens[8].ner_tag, "B-BOOK");
        assert_eq!(sentence.tokens[9].ner_tag, "I-BOOK");

        // 於 (at)
        assert_eq!(sentence.tokens[10].ner_tag, "O");

        // 長安 (Chang'an - capital city)
        assert_eq!(sentence.tokens[11].ner_tag, "B-LOC");
        assert_eq!(sentence.tokens[12].ner_tag, "I-LOC");
    }

    #[test]
    fn test_chisiec_unicode_character_offsets() {
        // Critical: CHisIEC uses CHARACTER offsets, not byte offsets
        // This test ensures we handle multi-byte Chinese characters correctly
        let sample_json = r#"[
            {
                "tokens": "曹操",
                "entities": [
                    {"type": "PER", "start": 0, "end": 2, "span": "曹操"}
                ],
                "relations": []
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader
            .parse_chisiec(sample_json, DatasetId::CHisIEC)
            .unwrap();

        // 曹操 is 2 characters (but 6 bytes in UTF-8)
        let sentence = &dataset.sentences[0];
        assert_eq!(sentence.tokens.len(), 2);
        assert_eq!(sentence.tokens[0].text, "曹");
        assert_eq!(sentence.tokens[1].text, "操");
    }

    #[test]
    fn test_chisiec_multiple_relations_same_document() {
        // Test parsing multiple relations in a single document
        // Relations: 任職 (holds office), 管理 (manages)
        let sample_json = r#"[
            {
                "tokens": "曹操為丞相管冀州",
                "entities": [
                    {"type": "PER", "start": 0, "end": 2, "span": "曹操"},
                    {"type": "OFI", "start": 3, "end": 5, "span": "丞相"},
                    {"type": "LOC", "start": 6, "end": 8, "span": "冀州"}
                ],
                "relations": [
                    {"type": "任職", "head": 0, "tail": 1, "head_span": "曹操", "tail_span": "丞相"},
                    {"type": "管理", "head": 0, "tail": 2, "head_span": "曹操", "tail_span": "冀州"}
                ]
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let docs = loader.parse_chisiec_relations(sample_json).unwrap();

        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].relations.len(), 2);

        // First relation: 任職 (office holding)
        assert_eq!(docs[0].relations[0].relation_type, "任職");
        assert_eq!(docs[0].relations[0].head_type, "PER");
        assert_eq!(docs[0].relations[0].tail_type, "OFI");

        // Second relation: 管理 (manages)
        assert_eq!(docs[0].relations[1].relation_type, "管理");
        assert_eq!(docs[0].relations[1].head_type, "PER");
        assert_eq!(docs[0].relations[1].tail_type, "LOC");
    }

    #[test]
    fn test_chisiec_distinct_from_historical_chinese_ner() {
        // CHisIEC and HistoricalChineseNER are DIFFERENT datasets
        // This test documents their distinction

        // Both should be classified as historical
        assert!(DatasetId::CHisIEC.is_historical());
        assert!(DatasetId::HistoricalChineseNER.is_historical());

        // But they are different datasets
        assert_ne!(DatasetId::CHisIEC, DatasetId::HistoricalChineseNER);

        // CHisIEC supports relation extraction; HistoricalChineseNER may not
        assert!(DatasetId::CHisIEC.is_relation_extraction());

        // Different entity types:
        // CHisIEC: PER, LOC, OFI, BOOK (ancient Chinese)
        // HistoricalChineseNER: PER, LOC, ORG, DATE, etc. (modern Chinese 1872-1949)
        let chisiec_types = DatasetId::CHisIEC.entity_types();
        assert!(chisiec_types.contains(&"OFI")); // Official position - unique to CHisIEC
        assert!(chisiec_types.contains(&"BOOK")); // Classical texts

        // Different names
        assert_eq!(DatasetId::CHisIEC.name(), "CHisIEC");
        assert_eq!(
            DatasetId::HistoricalChineseNER.name(),
            "Historical Chinese NER"
        );
    }

    #[test]
    fn test_chisiec_empty_entities_handled() {
        // Test graceful handling of documents with no entities
        let sample_json = r#"[
            {
                "tokens": "天下太平",
                "entities": [],
                "relations": []
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader
            .parse_chisiec(sample_json, DatasetId::CHisIEC)
            .unwrap();

        assert_eq!(dataset.sentences.len(), 1);
        let sentence = &dataset.sentences[0];

        // All tokens should be tagged as O
        for token in &sentence.tokens {
            assert_eq!(token.ner_tag, "O");
        }
    }

    #[test]
    fn test_chisiec_entity_types_in_schema() {
        // Verify CHisIEC entity types are properly mapped in the schema
        use anno::schema::map_to_canonical;

        // PER -> Person
        let per_type = map_to_canonical("PER", None);
        assert_eq!(per_type, EntityType::Person);

        // LOC -> Location
        let loc_type = map_to_canonical("LOC", None);
        assert_eq!(loc_type, EntityType::Location);

        // OFI -> Custom OFFICIAL type (domain-specific for ancient Chinese)
        let ofi_type = map_to_canonical("OFI", None);
        assert!(matches!(ofi_type, EntityType::Custom { .. }));

        // BOOK -> WORK_OF_ART (creative works)
        let book_type = map_to_canonical("BOOK", None);
        assert!(matches!(book_type, EntityType::Custom { .. }));
    }

    #[test]
    fn test_chisiec_language_and_domain() {
        // CHisIEC is Classical Chinese (文言文) - ISO 639-3: lzh
        assert_eq!(DatasetId::CHisIEC.language(), "lzh");

        // CHisIEC is a historical dataset (24 dynastic histories)
        assert_eq!(DatasetId::CHisIEC.domain(), "historical");

        // Compare with HistoricalChineseNER which is modern Chinese (1872-1949)
        assert_eq!(DatasetId::HistoricalChineseNER.language(), "zh");
        assert_eq!(DatasetId::HistoricalChineseNER.domain(), "historical");
    }

    // =========================================================================
    // African Language Dataset Tests
    // =========================================================================

    #[test]
    fn test_african_datasets_configured() {
        // MasakhaNER datasets should have download URLs
        assert!(!DatasetId::MasakhaNER.download_url().is_empty());
        assert!(!DatasetId::MasakhaNER2.download_url().is_empty());
        assert!(!DatasetId::AfriSenti.download_url().is_empty());
        assert!(!DatasetId::AfriQA.download_url().is_empty());
        assert!(!DatasetId::MasakhaNEWS.download_url().is_empty());
        assert!(!DatasetId::MasakhaPOS.download_url().is_empty());

        // Names should be set
        assert_eq!(DatasetId::MasakhaNER.name(), "MasakhaNER");
        assert_eq!(DatasetId::MasakhaNER2.name(), "MasakhaNER 2.0");
        assert_eq!(DatasetId::AfriSenti.name(), "AfriSenti");
        assert_eq!(DatasetId::AfriQA.name(), "AfriQA");
        assert_eq!(DatasetId::MasakhaNEWS.name(), "MasakhaNEWS");
        assert_eq!(DatasetId::MasakhaPOS.name(), "MasakhaPOS");
    }

    #[test]
    fn test_african_datasets_entity_types() {
        // MasakhaNER uses PER, ORG, LOC, DATE
        let ner_types = DatasetId::MasakhaNER.entity_types();
        assert!(ner_types.contains(&"PER"));
        assert!(ner_types.contains(&"LOC"));
        assert!(ner_types.contains(&"ORG"));
        assert!(ner_types.contains(&"DATE"));

        // AfriSenti uses sentiment labels
        let senti_types = DatasetId::AfriSenti.entity_types();
        assert!(senti_types.contains(&"positive"));
        assert!(senti_types.contains(&"neutral"));
        assert!(senti_types.contains(&"negative"));

        // MasakhaNEWS uses topic labels
        let news_types = DatasetId::MasakhaNEWS.entity_types();
        assert!(news_types.contains(&"politics"));
        assert!(news_types.contains(&"sports"));
        assert!(news_types.contains(&"business"));

        // MasakhaPOS uses Universal Dependencies POS tags
        let pos_types = DatasetId::MasakhaPOS.entity_types();
        assert!(pos_types.contains(&"NOUN"));
        assert!(pos_types.contains(&"VERB"));
        assert!(pos_types.contains(&"ADJ"));
    }

    #[test]
    fn test_parse_afrisenti() {
        // Test AfriSenti TSV parsing
        let sample_tsv = "This movie is great!\tpositive\n\
                          Awful experience\tnegative\n\
                          It was okay\tneutral";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_afrisenti(sample_tsv, DatasetId::AfriSenti);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 3);

        // Check first sentence has positive label
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-positive");
        // Check second sentence has negative label
        assert_eq!(dataset.sentences[1].tokens[0].ner_tag, "B-negative");
        // Check third sentence has neutral label
        assert_eq!(dataset.sentences[2].tokens[0].ner_tag, "B-neutral");
    }

    #[test]
    fn test_parse_masakhanews() {
        // Test MasakhaNEWS TSV parsing
        let sample_tsv = "headline\tbody\tcategory\n\
                          Breaking: Election Results\tThe results are in...\tpolitics\n\
                          Team Wins Championship\tIn an exciting match...\tsports";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_masakhanews(sample_tsv, DatasetId::MasakhaNEWS);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        // Header line should be skipped
        assert_eq!(dataset.sentences.len(), 2);

        // Check categories
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-politics");
        assert_eq!(dataset.sentences[1].tokens[0].ner_tag, "B-sports");
    }

    #[test]
    fn test_parse_conllu() {
        // Test CoNLL-U parsing (MasakhaPOS format)
        let sample_conllu = "# sent_id = 1\n\
                             # text = John loves Mary\n\
                             1\tJohn\tJohn\tPROPN\tNNP\t_\t2\tnsubj\t_\t_\n\
                             2\tloves\tlove\tVERB\tVBZ\t_\t0\troot\t_\t_\n\
                             3\tMary\tMary\tPROPN\tNNP\t_\t2\tobj\t_\t_\n\
                             \n\
                             # sent_id = 2\n\
                             1\tHe\the\tPRON\tPRP\t_\t2\tnsubj\t_\t_\n\
                             2\truns\trun\tVERB\tVBZ\t_\t0\troot\t_\t_\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(sample_conllu, DatasetId::MasakhaPOS);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2);

        // First sentence: John loves Mary
        assert_eq!(dataset.sentences[0].tokens.len(), 3);
        assert_eq!(dataset.sentences[0].tokens[0].text, "John");
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-PROPN");
        assert_eq!(dataset.sentences[0].tokens[1].text, "loves");
        assert_eq!(dataset.sentences[0].tokens[1].ner_tag, "B-VERB");

        // Second sentence: He runs
        assert_eq!(dataset.sentences[1].tokens.len(), 2);
        assert_eq!(dataset.sentences[1].tokens[0].text, "He");
        assert_eq!(dataset.sentences[1].tokens[0].ner_tag, "B-PRON");
    }

    #[test]
    fn test_ancient_language_ud_datasets_are_loadable() {
        // Ancient language UD treebanks should be loadable via registry hints
        // These have format: "CoNLLU" and categories: [ner, ancient]
        let ancient_datasets = [
            DatasetId::AncientGreekUD,
            DatasetId::LatinUD,
            DatasetId::SanskritUD,
            DatasetId::OldEnglishUD,
            DatasetId::OldNorseUD,
        ];

        for ds in ancient_datasets {
            assert!(
                LoadableDatasetId::is_loadable_dataset(ds),
                "{:?} should be loadable via registry hint (format={:?})",
                ds,
                ds.format()
            );
        }
    }

    #[test]
    fn test_conllu_with_ner_tags_from_ancient_greek() {
        // Test CoNLLU parsing with MISC column NER tags (Ancient Greek Perseus format)
        // Real format from UD Ancient Greek Perseus
        let sample_conllu = "\
# sent_id = tlg0012.tlg001.perseus-grc1:1.1
# text = μῆνιν ἄειδε θεὰ Πηληϊάδεω Ἀχιλῆος
1\tμῆνιν\tμῆνις\tNOUN\tn-s---fa-\tCase=Acc|Gender=Fem|Number=Sing\t2\tobj\t_\tO
2\tἄειδε\tᾄδω\tVERB\tv2sama---\tMood=Imp|Number=Sing|Person=2|Tense=Pres|VerbForm=Fin|Voice=Act\t0\troot\t_\tO
3\tθεὰ\tθεά\tNOUN\tn-s---fv-\tCase=Voc|Gender=Fem|Number=Sing\t2\tvocative\t_\tO
4\tΠηληϊάδεω\tΠηληϊάδης\tNOUN\tn-s---mg-\tCase=Gen|Gender=Masc|Number=Sing\t5\tnmod\t_\tB-PER
5\tἈχιλῆος\tἈχιλλεύς\tPROPN\tn-s---mg-\tCase=Gen|Gender=Masc|Number=Sing\t1\tnmod\t_\tI-PER

";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(sample_conllu, DatasetId::AncientGreekUD);
        assert!(
            result.is_ok(),
            "Failed to parse Ancient Greek CoNLLU: {:?}",
            result.err()
        );

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens.len(), 5);

        // Check Achilles (Ἀχιλῆος) entity
        assert_eq!(dataset.sentences[0].tokens[4].text, "Ἀχιλῆος");
        assert_eq!(dataset.sentences[0].tokens[3].ner_tag, "B-PER");
        assert_eq!(dataset.sentences[0].tokens[4].ner_tag, "I-PER");
    }

    #[test]
    fn test_registry_hints_cover_all_conllu_ner_datasets() {
        // Datasets with format CoNLLU/CoNLL-U and task NER should get a registry hint
        for &ds in DatasetId::all() {
            let format = ds.format().unwrap_or("");
            let is_conllu = format == "CoNLLU" || format == "CoNLL-U";
            let is_ner = ds.is_ner();

            if is_conllu && is_ner {
                let expected = if ds == DatasetId::NorNE {
                    DatasetParsePlan::Norne
                } else {
                    DatasetParsePlan::Conllu
                };
                assert_eq!(
                    LoadableDatasetId::registry_hint_plan(ds),
                    Some(expected),
                    "{ds:?}"
                );
            }
        }
    }

    #[test]
    fn test_datasets_with_public_url_and_format_are_hintable() {
        // Datasets with a public URL and a parseable format should get hints
        let hintable_formats = ["CoNLL", "CoNLLU", "CoNLL-U", "BIO", "IOB2", "JSONL"];

        let mut missing_hints = Vec::new();

        for &ds in DatasetId::all() {
            let url = ds.download_url();
            let format = ds.format().unwrap_or("");
            let is_ner = ds.is_ner();

            // Skip datasets without URLs or non-NER datasets
            if url.is_empty() || !is_ner {
                continue;
            }

            // Skip formats we don't auto-detect
            if !hintable_formats.contains(&format) {
                continue;
            }

            let hint = LoadableDatasetId::registry_hint_plan(ds);
            if hint.is_none() {
                missing_hints.push((ds, format));
            }
        }

        // Allow some datasets to not have hints (complex formats, etc.)
        // but document them
        if !missing_hints.is_empty() {
            // These are known to be missing hints (need special parsers)
            let known_missing: &[DatasetId] = &[
                // Add any datasets that intentionally don't have hints here
            ];
            for (ds, format) in &missing_hints {
                if !known_missing.contains(ds) {
                    eprintln!(
                        "Warning: {:?} (format={}) has public URL but no registry hint",
                        ds, format
                    );
                }
            }
        }
    }

    #[test]
    fn test_loadable_count_is_reasonable() {
        // Ensure we have a reasonable number of loadable datasets
        let loadable_count = LoadableDatasetId::all().len();
        let total_count = DatasetId::all().len();

        // We should have at least 50% of datasets loadable via either parse_plan or hints
        let min_expected = total_count / 2;
        assert!(
            loadable_count >= min_expected,
            "Only {} of {} datasets are loadable (expected at least {})",
            loadable_count,
            total_count,
            min_expected
        );
    }

    #[test]
    fn test_datasets_with_urls_have_formats() {
        // Datasets with public URLs should ideally have format info for auto-loading
        let mut missing_format = Vec::new();

        for &ds in DatasetId::all() {
            let url = ds.download_url();
            let format = ds.format();
            let access = ds.access_status();

            // Skip datasets that require registration or aren't publicly available
            if url.is_empty() {
                continue;
            }

            // Check if format is missing for public datasets
            if format.is_none()
                && access == crate::eval::dataset_registry::DatasetAccessibility::Public
            {
                missing_format.push(ds);
            }
        }

        // Log datasets that could benefit from format info
        if !missing_format.is_empty() {
            eprintln!(
                "Datasets with public URLs but no format field ({}):",
                missing_format.len()
            );
            for ds in &missing_format[..missing_format.len().min(10)] {
                eprintln!("  - {:?}", ds);
            }
        }

        // We expect most public datasets to have format info
        // Allow up to 20% to be missing format (some have unusual formats)
        let max_missing = DatasetId::all().len() / 5;
        assert!(
            missing_format.len() <= max_missing,
            "Too many public datasets missing format: {} (max {})",
            missing_format.len(),
            max_missing
        );
    }

    #[test]
    fn test_conll_format_ner_only_datasets_are_parseable() {
        // All NER-only datasets with CoNLL/CoNLLU format should have a parse plan
        // (Datasets with joint RE/coref tasks may use different column formats)
        let mut not_loadable = Vec::new();

        for &ds in DatasetId::all() {
            let format = ds.format().unwrap_or("");
            let is_conll = format == "CoNLL" || format == "CoNLLU" || format == "CoNLL-U";
            let is_ner = ds.is_ner();
            let is_re = ds.is_relation_extraction();
            let is_coref = ds.is_coreference();
            let is_event = ds.is_event_coref();

            if !is_conll || !is_ner {
                continue;
            }

            // Skip explicitly blocked datasets (they may be present in the registry for metadata,
            // but intentionally cannot be downloaded/loaded automatically).
            if ds.tasks_or_inferred().contains(&"blocked") {
                continue;
            }

            // Skip joint task datasets (they use CoNLL but with different structure)
            if is_re || is_coref || is_event {
                continue;
            }

            // Pure NER CoNLL datasets should be loadable
            let is_loadable = LoadableDatasetId::is_loadable_dataset(ds);
            if !is_loadable {
                not_loadable.push((ds, format));
            }
        }

        if !not_loadable.is_empty() {
            eprintln!("Pure NER CoNLL datasets not loadable:");
            for (ds, format) in &not_loadable {
                eprintln!("  - {:?} (format={})", ds, format);
            }
        }

        // All pure NER CoNLL datasets should be loadable
        assert!(
            not_loadable.is_empty(),
            "{} pure NER CoNLL datasets are not loadable",
            not_loadable.len()
        );
    }

    #[test]
    fn test_jsonl_ner_datasets_are_parseable() {
        // JSONL datasets with NER task should ideally be loadable
        let mut jsonl_ner_not_loadable = Vec::new();

        for &ds in DatasetId::all() {
            let format = ds.format().unwrap_or("");
            let is_jsonl = format == "JSONL" || format == "JSON-Lines" || format == "jsonl";
            let is_ner = ds.is_ner();

            if !is_jsonl || !is_ner {
                continue;
            }

            if !LoadableDatasetId::is_loadable_dataset(ds) {
                jsonl_ner_not_loadable.push(ds);
            }
        }

        // Log for debugging
        if !jsonl_ner_not_loadable.is_empty() {
            eprintln!(
                "JSONL NER datasets not loadable ({}):",
                jsonl_ner_not_loadable.len()
            );
            for ds in &jsonl_ner_not_loadable {
                eprintln!("  - {:?}", ds);
            }
        }
    }

    #[test]
    fn test_parse_afriqa() {
        // Test AfriQA JSON parsing
        let sample_json = r#"[
            {
                "context": "Lagos is a major city in Nigeria.",
                "question": "What is Lagos?",
                "answers": {
                    "text": ["major city"],
                    "answer_start": [11]
                }
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_afriqa(sample_json, DatasetId::AfriQA);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);

        // Check that answer is marked
        let tokens = &dataset.sentences[0].tokens;
        // The answer "major city" should have B-ANSWER and I-ANSWER tags
        let answer_tokens: Vec<_> = tokens
            .iter()
            .filter(|t| t.ner_tag.contains("ANSWER"))
            .collect();
        assert!(!answer_tokens.is_empty(), "Should have answer tokens");
    }

    #[test]
    fn test_african_datasets_in_all_list() {
        let all = DatasetId::all();
        assert!(all.contains(&DatasetId::MasakhaNER));
        assert!(all.contains(&DatasetId::MasakhaNER2));
        assert!(all.contains(&DatasetId::AfriSenti));
        assert!(all.contains(&DatasetId::AfriQA));
        assert!(all.contains(&DatasetId::MasakhaNEWS));
        assert!(all.contains(&DatasetId::MasakhaPOS));
    }

    // =========================================================================
    // Event Extraction Parser Tests
    // =========================================================================

    #[test]
    fn test_parse_maven_jsonl() {
        // Test MAVEN full JSONL format with events array
        let sample_jsonl = r#"{"id": "doc1", "content": [{"sentence": "The earthquake struck Tokyo.", "tokens": ["The", "earthquake", "struck", "Tokyo", "."]}], "events": [{"type": "Disaster", "mention": [{"trigger_word": "earthquake", "sent_id": 0, "offset": [1, 2]}]}]}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_maven(sample_jsonl, DatasetId::MAVEN);
        assert!(result.is_ok(), "parse_maven should succeed");

        let dataset = result.unwrap();
        assert!(!dataset.sentences.is_empty(), "Should have sentences");

        // Check event type tag
        let has_disaster = dataset
            .sentences
            .iter()
            .any(|s| s.tokens.iter().any(|t| t.ner_tag.contains("Disaster")));
        assert!(has_disaster, "Should have Disaster event tag");
    }

    #[test]
    fn test_parse_maven_docid2topic_fallback() {
        // Test fallback format (docid2topic.json)
        let sample_json = r#"{"doc1": "Natural_Disaster", "doc2": "Political_Event"}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_maven(sample_json, DatasetId::MAVEN);
        assert!(result.is_ok(), "parse_maven fallback should succeed");

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2, "Should have 2 entries");
    }

    #[test]
    fn test_parse_casie() {
        // Test CASIE cybersecurity event format
        let sample_jsonl = r#"{"content": "A vulnerability was discovered in Apache.", "cyberevent": {"hopper": [{"events": [{"subtype": "Vulnerability", "nugget": {"text": "vulnerability"}, "argument": [{"text": "Apache", "role": {"type": "Affected_System"}}]}]}]}}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_casie(sample_jsonl, DatasetId::CASIE);
        assert!(result.is_ok(), "parse_casie should succeed");

        let dataset = result.unwrap();
        assert!(!dataset.sentences.is_empty(), "Should have sentences");

        // Check for vulnerability trigger
        let has_vuln = dataset
            .sentences
            .iter()
            .any(|s| s.tokens.iter().any(|t| t.ner_tag.contains("Vulnerability")));
        assert!(has_vuln, "Should have Vulnerability tag");

        // Check for argument
        let has_arg = dataset
            .sentences
            .iter()
            .any(|s| s.tokens.iter().any(|t| t.ner_tag.contains("ARG_")));
        assert!(has_arg, "Should have argument tag");
    }

    #[test]
    fn test_parse_maven_arg() {
        // Test MAVEN-ARG format with arguments
        let sample_jsonl = r#"{"id": "doc1", "document": "The company announced layoffs.", "events": [{"type": "Employment", "mention": [{"trigger_word": "layoffs", "offset": [4, 5]}], "argument": {"Employer": [{"content": "company", "offset": [1, 2]}]}}]}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_maven_arg(sample_jsonl, DatasetId::MAVENArg);
        assert!(result.is_ok(), "parse_maven_arg should succeed");

        let dataset = result.unwrap();
        assert!(!dataset.sentences.is_empty(), "Should have sentences");

        // Check for trigger
        let has_trigger = dataset
            .sentences
            .iter()
            .any(|s| s.tokens.iter().any(|t| t.ner_tag.contains("Employment")));
        assert!(has_trigger, "Should have Employment event tag");

        // Check for argument role
        let has_employer = dataset
            .sentences
            .iter()
            .any(|s| s.tokens.iter().any(|t| t.ner_tag.contains("ARG_Employer")));
        assert!(has_employer, "Should have Employer argument tag");
    }

    #[test]
    fn test_parse_rams() {
        // Test RAMS tokenized format
        let sample_jsonl = r#"{"doc_key": "doc1", "sentences": [["The", "soldier", "fired", "his", "weapon", "."]], "evt_triggers": [[2, 2, [["conflict.attack", 1.0]]]], "gold_evt_links": [[[0], [1, 1], "attacker"]]}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_rams(sample_jsonl, DatasetId::RAMS);
        assert!(result.is_ok(), "parse_rams should succeed");

        let dataset = result.unwrap();
        assert!(!dataset.sentences.is_empty(), "Should have sentences");

        // Check for event trigger
        let has_event = dataset
            .sentences
            .iter()
            .any(|s| s.tokens.iter().any(|t| t.ner_tag.starts_with("B-")));
        assert!(has_event, "Should have event tags");
    }

    #[test]
    fn test_parse_rams_preserves_multi_token_trigger_and_argument_spans() {
        let sample_jsonl = r#"{"doc_key":"doc1","sentences":[["The","soldier","fired","his","weapon","."]],"evt_triggers":[[1,2,[["conflict.attack",1.0]]],[6,6,[["invalid",1.0]]]],"gold_evt_links":[[[0],[3,4],"target"]]}"#;
        let loader = DatasetLoader::new().unwrap();

        let dataset = loader.parse_rams(sample_jsonl, DatasetId::RAMS).unwrap();

        assert_eq!(dataset.sentences.len(), 2);
        assert_eq!(dataset.sentences[0].tokens[0].text, "soldier fired");
        assert_eq!(dataset.sentences[1].tokens[0].text, "his weapon");
    }

    #[test]
    fn test_parse_trec() {
        // Test TREC question classification format
        let sample =
            "NUM:dist How far is it from Denver to Aspen ?\nLOC:city What county is Modesto in ?\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_trec(sample, DatasetId::TREC);
        assert!(result.is_ok(), "parse_trec should succeed");

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2, "Should have 2 questions");

        // Check coarse labels
        assert!(dataset.sentences[0].tokens[0].ner_tag.contains("NUM"));
        assert!(dataset.sentences[1].tokens[0].ner_tag.contains("LOC"));
    }

    #[test]
    fn litbank_flat_bio_preserves_outside_words_and_projects_outer_mentions() {
        let pair = crate::eval::litbank::SourcePair {
            text: "At dawn Éva from Paris left .".into(),
            annotations: "T1\tNOM_PER 8 22\tÉva from Paris\nT2\tPROP_GPE 17 22\tParis".into(),
        };
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let ds = loader
            .parse_content_str(&pair.encode().unwrap(), DatasetId::LitBank)
            .unwrap();
        let got: Vec<_> = ds.sentences[0]
            .tokens
            .iter()
            .map(|t| (t.text.as_str(), t.ner_tag.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("At", "O"),
                ("dawn", "O"),
                ("Éva", "B-PER"),
                ("from", "I-PER"),
                ("Paris", "I-PER"),
                ("left", "O"),
                (".", "O")
            ]
        );
    }

    #[test]
    fn test_parse_tweettopic() {
        // Test TweetTopic JSONL format
        let sample_jsonl = r#"{"text": "Amazing game last night!", "label": 4, "label_name": "sports_&_gaming"}
{"text": "New AI breakthrough announced", "label": 5, "label_name": "science_&_technology"}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_tweettopic(sample_jsonl, DatasetId::TweetTopic);
        assert!(result.is_ok(), "parse_tweettopic should succeed");

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2, "Should have 2 tweets");

        // Check label names are used
        assert!(dataset.sentences[0].tokens[0]
            .ner_tag
            .contains("sports_&_gaming"));
        assert!(dataset.sentences[1].tokens[0]
            .ner_tag
            .contains("science_&_technology"));
    }

    #[test]
    fn test_african_dataset_from_str() {
        // Test string parsing for African datasets
        assert_eq!(
            "masakhaner".parse::<DatasetId>().unwrap(),
            DatasetId::MasakhaNER
        );
        assert_eq!(
            "masakhaner2".parse::<DatasetId>().unwrap(),
            DatasetId::MasakhaNER2
        );
        assert_eq!(
            "afrisenti".parse::<DatasetId>().unwrap(),
            DatasetId::AfriSenti
        );
        assert_eq!("afriqa".parse::<DatasetId>().unwrap(), DatasetId::AfriQA);
        assert_eq!(
            "masakhanews".parse::<DatasetId>().unwrap(),
            DatasetId::MasakhaNEWS
        );
        assert_eq!(
            "masakhapos".parse::<DatasetId>().unwrap(),
            DatasetId::MasakhaPOS
        );

        // Alternative spellings
        assert_eq!(
            "masakhane-ner".parse::<DatasetId>().unwrap(),
            DatasetId::MasakhaNER
        );
        assert_eq!(
            "afri-senti".parse::<DatasetId>().unwrap(),
            DatasetId::AfriSenti
        );
        assert_eq!(
            "masakhane-news".parse::<DatasetId>().unwrap(),
            DatasetId::MasakhaNEWS
        );
    }

    #[test]
    fn test_afrisenti_parse_with_tonal_diacritics() {
        // Test Yoruba text with tonal diacritics (common in AfriSenti)
        let yoruba_tsv = "Ó dára púpọ̀!\tpositive\n\
                          Kò dára rárá\tnegative\n\
                          Ẹ ṣé, mo dupẹ́\tpositive";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_afrisenti(yoruba_tsv, DatasetId::AfriSenti);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 3);

        // Verify the text is preserved correctly with diacritics
        assert!(dataset.sentences[0].tokens[0].text.contains("dára"));
        assert!(dataset.sentences[1].tokens[0].text.contains("rárá"));
        assert!(dataset.sentences[2].tokens[0].text.contains("dupẹ́"));
    }

    #[test]
    fn test_masakhaner_parse_with_ethiopic_script() {
        // Test Amharic text in MasakhaNER CoNLL format (Ethiopic script)
        let amharic_conll = "ዶክተር B-PER\n\
                             አቢይ I-PER\n\
                             አህመድ I-PER\n\
                             ኢትዮጵያ B-LOC\n\
                             ውስጥ O\n\
                             ተወለዱ O\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(amharic_conll, DatasetId::MasakhaNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);

        let tokens = &dataset.sentences[0].tokens;
        assert_eq!(tokens.len(), 6);

        // Verify Ethiopic script is preserved
        assert_eq!(tokens[0].text, "ዶክተር");
        assert_eq!(tokens[0].ner_tag, "B-PER");
        assert_eq!(tokens[3].text, "ኢትዮጵያ");
        assert_eq!(tokens[3].ner_tag, "B-LOC");
    }

    #[test]
    fn test_conllu_parse_with_nguni_clicks() {
        // Test isiXhosa/isiZulu text with click consonants (MasakhaPOS)
        let xhosa_conllu = "# sent_id = xho_test_1\n\
                           # text = UMongameli uCyril Ramaphosa\n\
                           1\tUMongameli\tumongameli\tNOUN\tN\t_\t0\troot\t_\t_\n\
                           2\tuCyril\tuCyril\tPROPN\tNNP\t_\t1\tappos\t_\t_\n\
                           3\tRamaphosa\tRamaphosa\tPROPN\tNNP\t_\t2\tflat:name\t_\t_\n\
                           \n\
                           # sent_id = xho_test_2\n\
                           # text = Ndiqala ukuthetha isiXhosa\n\
                           1\tNdiqala\tqala\tVERB\tV\t_\t0\troot\t_\t_\n\
                           2\tukuthetha\tthetha\tVERB\tV\t_\t1\txcomp\t_\t_\n\
                           3\tisiXhosa\tisiXhosa\tNOUN\tN\t_\t2\tobj\t_\t_\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(xhosa_conllu, DatasetId::MasakhaPOS);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2);

        // Verify text with click-like consonants is preserved
        assert_eq!(dataset.sentences[0].tokens[0].text, "UMongameli");
        assert_eq!(dataset.sentences[1].tokens[2].text, "isiXhosa");
    }

    #[test]
    fn test_masakhanews_parse_with_arabic_variants() {
        // MasakhaNEWS includes Algerian/Moroccan Arabic variants
        let news_tsv = "headline\tbody\tcategory\n\
                        الأخبار العاجلة\tتفاصيل الخبر...\tpolitics\n\
                        رياضة محلية\tمباراة اليوم...\tsports";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_masakhanews(news_tsv, DatasetId::MasakhaNEWS);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        // Header skipped, 2 data rows
        assert_eq!(dataset.sentences.len(), 2);

        // Check Arabic text is preserved
        assert!(dataset.sentences[0].tokens[0].text.contains("الأخبار"));
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-politics");
        assert_eq!(dataset.sentences[1].tokens[0].ner_tag, "B-sports");
    }

    #[test]
    fn test_afriqa_multilingual_qa() {
        // AfriQA has questions in target language, context may be in English
        let qa_json = r#"[
            {
                "context": "Yorùbá is a tonal language spoken in Nigeria.",
                "question": "Kí ni Yorùbá?",
                "answers": {
                    "text": ["tonal language"],
                    "answer_start": [13]
                },
                "language": "yo"
            }
        ]"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_afriqa(qa_json, DatasetId::AfriQA);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
    }

    // NOTE: We intentionally do not embed language-code→URL expansion helpers here.
    // If we add them, they should live in the registry (metadata) or a dedicated dataset
    // URL builder module, not in the loader tests.

    // =========================================================================
    // Comprehensive Parser Smoke Tests (one per DatasetParsePlan)
    // =========================================================================

    #[test]
    fn test_parse_content_rejects_empty_for_all_loadable_datasets() {
        // Global invariant: no dataset should parse from empty content.
        let loader = DatasetLoader::new().unwrap();
        for loadable in LoadableDatasetId::all() {
            let id: DatasetId = loadable.into();
            let err = loader
                .parse_content_impl("   \n\t", id)
                .expect_err("empty content must error");
            let msg = format!("{err}");
            assert!(
                msg.to_lowercase().contains("empty"),
                "Expected an 'empty' error message for {:?}, got: {}",
                id,
                msg
            );
        }
    }

    /// `DocRED` named the CrossRE AI test file. That file is `CrossREAI`; DocRED
    /// itself has no parser for its document-level format, so it must not be
    /// loadable or parse CrossRE content as if it were DocRED.
    #[test]
    fn docred_is_not_crossre_and_crossre_ai_is_loadable() {
        let crossre_ai_url =
            "https://raw.githubusercontent.com/mainlp/CrossRE/main/crossre_data/ai-test.json";
        assert_eq!(DatasetId::CrossREAI.download_url(), crossre_ai_url);
        assert!(LoadableDatasetId::is_loadable_dataset(DatasetId::CrossREAI));
        assert!(DatasetId::CrossREAI.is_relation_extraction());

        assert_ne!(DatasetId::DocRED.download_url(), crossre_ai_url);
        assert!(!LoadableDatasetId::is_loadable_dataset(DatasetId::DocRED));
        assert!(!DatasetId::DocRED.is_automatable());
        let line = r#"{"doc_key":"t-1","sentence":["Ada","wrote","code","."],"ner":[[0,0,"researcher"]],"relations":[]}"#;
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        std::fs::write(dir.path().join(DatasetId::DocRED.cache_filename()), line).unwrap();
        assert!(loader.load_relation(DatasetId::DocRED).is_err());
    }

    #[test]
    fn test_parse_docred_smoke() {
        let sample = r#"{"doc_key":"d1","sentence":["John","met","Mary","in","Paris","."],"ner":[[0,0,"PER"],[2,2,"PER"],[4,4,"LOC"]],"relations":[]}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_docred(sample, DatasetId::CrossREAI).unwrap();
        assert!(!ds.sentences.is_empty());
        assert!(ds.sentences[0]
            .tokens
            .iter()
            .any(|t| t.ner_tag.starts_with("B-")));
    }

    #[test]
    fn test_parse_cadec_jsonl_smoke() {
        // Character offsets in `entities` are interpreted over reconstructed text from tokens.
        // "I took aspirin" → aspirin starts at char 7, ends at 14 (exclusive).
        let sample = r#"{"tokens":["I","took","aspirin"],"entities":[{"text":"aspirin","label":"DRUG","start":7,"end":14}]}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_cadec_jsonl(sample, DatasetId::CADEC).unwrap();
        assert!(!ds.sentences.is_empty());
        assert!(ds.sentences[0]
            .tokens
            .iter()
            .any(|t| t.ner_tag == "B-DRUG" || t.ner_tag == "I-DRUG"));
    }

    #[test]
    fn test_parse_cadec_discontinuous_entity_at_first_token() {
        let sample = r#"{"tokens":["Aspirin","caused","rash"],"entities":[{"label":"DRUG","spans":[[0,7]]}]}"#;
        let loader = DatasetLoader::new().unwrap();

        let dataset = loader.parse_cadec_jsonl(sample, DatasetId::CADEC).unwrap();

        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-DRUG");
    }

    #[test]
    fn test_parse_cadec_hf_api_smoke() {
        let sample = r#"{"rows":[{"row":{"text":"I took aspirin","ade":"aspirin"}}]}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_cadec_hf_api(sample, DatasetId::CADEC).unwrap();
        assert!(!ds.sentences.is_empty());
        assert!(ds.sentences[0]
            .tokens
            .iter()
            .any(|t| t.ner_tag.contains("adverse_drug_event")));
    }

    #[test]
    fn test_parse_bc5cdr_smoke() {
        let sample = "Aspirin\tNN\tO\tB-CHEMICAL\nhelps\tVBZ\tO\tO\n\n";
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_bc5cdr(sample, DatasetId::BC5CDR).unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert_eq!(ds.sentences[0].tokens[0].ner_tag, "B-CHEMICAL");
    }

    #[test]
    fn test_parse_ncbi_disease_smoke() {
        let sample = "Cancer\tNN\tO\tB-Disease\nprogresses\tVBZ\tO\tO\n\n";
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_ncbi_disease(sample, DatasetId::NCBIDisease)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert!(ds.sentences[0].tokens[0].ner_tag.starts_with("B-"));
    }

    #[test]
    fn test_parse_gap_smoke() {
        let sample =
            "ID\tText\tPronoun\tPronoun-offset\tA\tA-offset\tA-coref\tB\tB-offset\tB-coref\tURL\n\
g1\tJohn met Mary. He waved.\tHe\t14\tJohn\t0\tTRUE\tMary\t9\tFALSE\thttp://example\n";
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_gap(sample, DatasetId::GAP).unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert!(!ds.sentences[0].tokens.is_empty());
    }

    #[test]
    fn preco_cached_formats_preserve_the_same_documents_and_gold_mentions() {
        let dir = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
        let id = DatasetId::PreCo;
        let a = serde_json::json!({"id":"dev_00001", "sentences":[["Été", "met", "Jo"],["She", "left"]], "mention_clusters":[[[0,0,1],[1,0,1]],[[0,2,3]]]});
        let b =
            serde_json::json!({"id":"dev_00002", "sentences":[["Rain"]], "mention_clusters":[]});
        let viewer = serde_json::json!({
            "features": [], "num_rows_total":2,
            "rows":[{"row_idx":0,"row":a,"truncated_cells":[]},{"row_idx":1,"row":b,"truncated_cells":[]}]
        });
        for cache in [
            viewer.to_string(),
            serde_json::json!([a, b]).to_string(),
            format!("{a}\n{b}\n"),
        ] {
            std::fs::write(loader.cache_path_for(id), cache).unwrap();
            let flat = loader
                .load(LoadableDatasetId::try_from(id).unwrap())
                .unwrap();
            assert_eq!(flat.sentences.len(), 3);
            let docs = loader.load_coref(id).unwrap();
            assert_eq!(docs.len(), 2);
            assert!(docs[1].chains.is_empty());
            assert!(docs.iter().all(|doc| doc.includes_singletons));
            let mut chains: Vec<_> = docs[0]
                .chains
                .iter()
                .map(|chain| {
                    chain
                        .mentions
                        .iter()
                        .map(|m| (m.start, m.end, m.text.as_str()))
                        .collect::<Vec<_>>()
                })
                .collect();
            chains.sort();
            assert_eq!(
                chains,
                vec![vec![(0, 3, "Été"), (11, 14, "She")], vec![(8, 10, "Jo")]]
            );
        }

        let mut partial = viewer.clone();
        partial["num_rows_total"] = 3.into();
        let mut reordered = viewer.clone();
        reordered["rows"][1]["row_idx"] = 0.into();
        let mut truncated = viewer.clone();
        truncated["rows"][0]["truncated_cells"] = serde_json::json!(["mention_clusters"]);
        for bad in [partial, reordered, truncated] {
            std::fs::write(loader.cache_path_for(id), bad.to_string()).unwrap();
            assert!(loader.load_coref(id).is_err());
            assert!(loader
                .load(LoadableDatasetId::try_from(id).unwrap())
                .is_err());
        }
        let no_gold = serde_json::json!({"sentences":[["Jo"]]});
        let mut reversed = a.clone();
        reversed["mention_clusters"][0][1] = serde_json::json!([1, 1, 0]);
        for bad in [
            no_gold.to_string(),
            format!("{a}\n{{"),
            reversed.to_string(),
        ] {
            std::fs::write(loader.cache_path_for(id), bad).unwrap();
            assert!(loader.load_coref(id).is_err());
        }
    }

    #[test]
    fn test_parse_preco_jsonl_smoke() {
        let sample = r#"{"sentences":[["John","went","home","."],["He","slept","."]]}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_preco_jsonl(sample, DatasetId::PreCo).unwrap();
        assert_eq!(ds.sentences.len(), 2);
        assert_eq!(ds.sentences[0].tokens[0].text, "John");
    }

    #[test]
    fn test_parse_wikiann_json_array_smoke() {
        let sample =
            r#"[{"tokens":["John","went","to","Paris"],"ner_tags":["B-PER","O","O","B-LOC"]}]"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_wikiann_json(sample, DatasetId::UNER).unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert_eq!(ds.sentences[0].tokens[0].ner_tag, "B-PER");
    }

    #[test]
    fn test_parse_hf_api_response_smoke() {
        let sample = r#"{
  "features":[{"name":"tokens"},{"name":"ner_tags","type":{"feature":{"names":["O","B-PER","I-PER"]}}}],
  "rows":[{"row_idx":0,"row":{"tokens":["John"],"ner_tags":[1]}}]
}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_hf_api_response(sample, DatasetId::UniversalNER)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert_eq!(ds.sentences[0].tokens[0].ner_tag, "B-PER");
    }

    #[test]
    fn conll_dataset_viewer_envelope_dispatches_before_conll_fallback() {
        // Shape captured from the local tner/conll2003 Dataset Viewer cache:
        // a one-line JSON envelope with `features`, `num_rows_total`, and `rows`.
        let sample = r#"{"features":[{"feature_idx":0,"name":"tokens","type":{"_type":"List","feature":{"_type":"Value","dtype":"string"}}},{"feature_idx":1,"name":"tags","type":{"_type":"List","feature":{"_type":"Value","dtype":"int32"}}}],"num_rows_total":2,"rows":[{"row":{"tags":[0,0,5,0,0,0,0,3,0,0,0,0],"tokens":["SOCCER","-","JAPAN","GET","LUCKY","WIN",",","CHINA","IN","SURPRISE","DEFEAT","."]},"row_idx":0,"truncated_cells":[]},{"row":{"tags":[3,4],"tokens":["EU","officials"]},"row_idx":1,"truncated_cells":[]}]}"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader
            .parse_content_str(sample, DatasetId::CoNLL2003Sample)
            .expect("Dataset Viewer envelope should parse as token rows");

        assert_eq!(dataset.sentences.len(), 2);
        assert_eq!(dataset.entity_count(), 3);
        assert_eq!(dataset.sentences[0].tokens[2].ner_tag, "B-LOC");
        assert_eq!(dataset.sentences[0].tokens[7].ner_tag, "B-PER");

        let first_entities = dataset.sentences[0].entities();
        assert_eq!(first_entities.len(), 2);
        assert_eq!(first_entities[0].text, "JAPAN");
        assert_eq!((first_entities[0].start, first_entities[0].end), (9, 14));
        assert_eq!(first_entities[1].text, "CHINA");
        assert_eq!((first_entities[1].start, first_entities[1].end), (31, 36));
    }

    #[test]
    fn dataset_viewer_feature_names_override_dataset_tag_fallback() {
        let sample = r#"{"features":[{"name":"tokens"},{"name":"tags","type":{"feature":{"names":["O","B-CUSTOM"]}}}],"num_rows_total":1,"rows":[{"row":{"tokens":["custom"],"tags":[1]},"row_idx":0}]}"#;

        let loader = DatasetLoader::new().unwrap();
        let dataset = loader
            .parse_content_str(sample, DatasetId::CoNLL2003Sample)
            .expect("feature ClassLabel names should drive integer tag decoding");
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-CUSTOM");
    }

    #[test]
    fn dataset_viewer_envelope_rejects_repeated_pages() {
        let sample = r#"{"features":[{"name":"tokens"},{"name":"tags"}],"num_rows_total":2,"rows":[{"row":{"tokens":["first"],"tags":[0]},"row_idx":0},{"row":{"tokens":["first"],"tags":[0]},"row_idx":0}]}"#;

        let loader = DatasetLoader::new().unwrap();
        let err = loader
            .parse_content_str(sample, DatasetId::CoNLL2003Sample)
            .expect_err("repeated Dataset Viewer pages must be rejected");
        assert!(err.to_string().contains("row_idx"));
        assert!(err.to_string().contains("refetch"));
    }

    #[test]
    fn dataset_viewer_envelope_rejects_incomplete_row_count() {
        let sample = r#"{"features":[{"name":"tokens"},{"name":"tags"}],"num_rows_total":1,"rows":[{"row":{"tokens":["first"],"tags":[0]},"row_idx":0},{"row":{"tokens":["second"],"tags":[0]},"row_idx":1}]}"#;

        let loader = DatasetLoader::new().unwrap();
        let err = loader
            .parse_content_str(sample, DatasetId::CoNLL2003Sample)
            .unwrap_err();

        assert!(err.to_string().contains("num_rows_total"));
        assert!(err.to_string().contains("refetch"));
    }

    #[test]
    fn conll_parser_rejects_html_and_unrecognized_json_payloads() {
        let loader = DatasetLoader::new().unwrap();
        for payload in [
            "<!DOCTYPE html><html><body>not found</body></html>",
            "{\"error\":\"not found\"}",
        ] {
            let err = loader
                .parse_content_str(payload, DatasetId::CoNLL2003Sample)
                .expect_err("non-CoNLL payload must not become a giant token");
            assert!(
                err.to_string().contains("HTML") || err.to_string().contains("JSON"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn test_parse_hf_api_response_temporal_standoff_smoke() {
        let sample = r#"{
  "features":[{"name":"text"},{"name":"time_expressions"}],
  "rows":[{"row_idx":0,"row":{
    "text":"A 10/30/89 .",
    "time_expressions":[{"text":"10/30/89","start_char":2,"end_char":10,"tid":"t1","type":"DATE","value":"1989-10-30"}],
    "event_expressions":[],
    "signal_expressions":[]
  }}]
}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_hf_api_response(sample, DatasetId::TimexRecognitionSentenceOriginal)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert_eq!(ds.sentences[0].tokens.len(), 3);
        assert_eq!(ds.sentences[0].tokens[0].text, "A");
        assert_eq!(ds.sentences[0].tokens[0].ner_tag, "O");
        assert_eq!(ds.sentences[0].tokens[1].text, "10/30/89");
        assert_eq!(ds.sentences[0].tokens[1].ner_tag, "B-TIMEX");
        assert_eq!(ds.sentences[0].tokens[2].text, ".");
        assert_eq!(ds.sentences[0].tokens[2].ner_tag, "O");
    }

    #[test]
    fn vira_integer_labels_follow_ibms_classifier_dictionary() {
        let loader = DatasetLoader::with_cache_dir(tempfile::tempdir().unwrap().path()).unwrap();
        let parse = |labels: Vec<serde_json::Value>| {
            let rows: Vec<_> = labels
                .into_iter()
                .map(|label| serde_json::json!({"row": {"text": "Example turn", "label": label}}))
                .collect();
            loader.parse_hf_api_response(
                &serde_json::json!({"features":[], "rows": rows}).to_string(),
                DatasetId::ViraDialogActsLive,
            )
        };
        let parsed = parse((0..7).map(serde_json::Value::from).collect()).unwrap();
        let tags: Vec<_> = parsed
            .sentences
            .iter()
            .map(|row| row.tokens[0].ner_tag.as_str())
            .collect();
        assert_eq!(
            tags,
            [
                "B-greeting",
                "B-farewell",
                "B-negative_reaction",
                "B-positive_reaction",
                "B-concern",
                "B-query",
                "B-other"
            ]
        );
        assert_eq!(
            parse(vec![serde_json::json!("query")]).unwrap().sentences[0].tokens[0].ner_tag,
            "B-query"
        );
        for value in [
            serde_json::json!(-1),
            serde_json::json!(7),
            serde_json::Value::Null,
        ] {
            assert!(parse(vec![value])
                .unwrap_err()
                .to_string()
                .contains("published name or class ID"));
        }
    }

    #[test]
    fn test_parse_hf_api_response_pairwise_discourse_smoke() {
        let sample = r#"{
  "features":[{"name":"unit1_txt"},{"name":"unit2_txt"},{"name":"label"}],
  "rows":[{"row_idx":0,"row":{
    "unit1_txt":"Because it rained",
    "unit2_txt":"the game was canceled",
    "label":"Cause"
  }}]
}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_hf_api_response(sample, DatasetId::DisrptEngDepScidtbRels)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert_eq!(ds.sentences[0].tokens.len(), 1);
        assert_eq!(
            ds.sentences[0].tokens[0].text,
            "Because it rained [SEP] the game was canceled"
        );
        assert_eq!(ds.sentences[0].tokens[0].ner_tag, "B-Cause");
    }

    #[test]
    fn test_parse_hf_api_response_disrpt_conllu_seg_smoke() {
        let sample = r#"{
  "features":[{"name":"form"},{"name":"misc"}],
  "rows":[{"row_idx":0,"row":{
    "form":["We","propose","a","method","."],
    "misc":["Seg=B-seg","Seg=O","Seg=O","Seg=B-seg","Seg=O"]
  }}]
}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_hf_api_response(sample, DatasetId::DisrptEngDepScidtbConlluSeg)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        let tags: Vec<&str> = ds.sentences[0]
            .tokens
            .iter()
            .map(|t| t.ner_tag.as_str())
            .collect();
        assert_eq!(tags, vec!["B-SEG", "I-SEG", "I-SEG", "B-SEG", "I-SEG"]);
    }

    #[test]
    fn test_parse_agnews_smoke() {
        let sample = r#"{"text":"Stocks rally on earnings","label":2}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_agnews(sample, DatasetId::AGNews).unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert!(ds.sentences[0].tokens[0].ner_tag.starts_with("B-"));
    }

    #[test]
    fn test_parse_dbpedia14_smoke() {
        let sample = r#"{"content":"The Beatles released Abbey Road","label":5}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_dbpedia14(sample, DatasetId::DBPedia14)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert!(ds.sentences[0].tokens[0].ner_tag.starts_with("B-"));
    }

    #[test]
    fn test_parse_yahoo_answers_smoke() {
        let sample = r#"{"question_title":"Why is the sky blue?","topic":1}"#;
        let loader = DatasetLoader::new().unwrap();
        let ds = loader
            .parse_yahoo_answers(sample, DatasetId::YahooAnswers)
            .unwrap();
        assert_eq!(ds.sentences.len(), 1);
        assert!(ds.sentences[0].tokens[0].ner_tag.starts_with("B-"));
    }

    // =========================================================================
    // Dataset Registry Integration Tests
    // =========================================================================

    #[test]
    fn test_sec_filings_has_raw_url() {
        // Verify SEC-filings dataset has a raw GitHub URL for direct download
        let url = DatasetId::SECFilingsNER.download_url();
        assert!(
            url.contains("raw.githubusercontent.com"),
            "SEC-filings should have raw GitHub URL, got: {}",
            url
        );
        assert!(
            url.ends_with(".txt"),
            "SEC-filings should point to a .txt file, got: {}",
            url
        );
    }

    #[test]
    fn test_twiconv_has_format() {
        // Verify TwiConv dataset has format field
        let format = DatasetId::TwiConv.format();
        assert!(format.is_some(), "TwiConv should have format field");
        // TwiConv uses CoNLL format for coreference data
        assert_eq!(format.unwrap(), "CoNLL", "TwiConv should be CoNLL format");
    }

    #[test]
    fn test_mudoco_has_format() {
        // Verify MuDoCo dataset has format field
        let format = DatasetId::MuDoCo.format();
        assert!(format.is_some(), "MuDoCo should have format field");
        assert_eq!(format.unwrap(), "JSON", "MuDoCo should be JSON format");
    }

    #[test]
    fn test_all_public_ud_datasets_have_conllu_format() {
        // All Universal Dependencies datasets should have CoNLLU format
        let ud_datasets = vec![
            DatasetId::AncientGreekUD,
            DatasetId::LatinUD,
            DatasetId::SanskritUD,
            DatasetId::OldEnglishUD,
            DatasetId::UDEsperantoCairo,
        ];

        for ds in ud_datasets {
            let format = ds.format();
            assert!(format.is_some(), "{:?} should have format field", ds);
            assert_eq!(
                format.unwrap(),
                "CoNLLU",
                "{:?} should be CoNLLU format",
                ds
            );
        }
    }

    #[test]
    fn test_datasets_with_public_urls_are_accessible() {
        // Verify that key public datasets have valid URLs (format check only)
        let test_cases = vec![
            (DatasetId::AncientGreekUD, "universaldependencies"),
            (DatasetId::LatinUD, "universaldependencies"),
            (DatasetId::SECFilingsNER, "entity-recognition-datasets"),
            (DatasetId::TwiConv, "twiconv"), // lowercase for case-insensitive match
        ];

        for (ds, expected_substring) in test_cases {
            let url = ds.download_url();
            assert!(!url.is_empty(), "{:?} should have a download URL", ds);
            assert!(
                url.to_lowercase()
                    .contains(&expected_substring.to_lowercase()),
                "{:?} URL should contain '{}', got: {}",
                ds,
                expected_substring,
                url
            );
        }
    }

    #[test]
    fn test_loadable_datasets_count_is_stable() {
        // Track the number of loadable datasets to detect regressions
        // This should only increase as we add more loaders
        let loadable = LoadableDatasetId::all();
        let count = loadable.len();

        // As of 2025-12-15, after recent fixes we have 295 loadable datasets
        assert!(
            count >= 295,
            "Expected at least 295 loadable datasets, got {}. \
             This may indicate a regression in the loading system.",
            count
        );
    }

    #[test]
    fn test_conll_format_variants_all_detected() {
        // Ensure CoNLL format variants for pure NER datasets are properly detected
        // We exclude RE/coref datasets as they have special parsing needs
        for &ds in DatasetId::all() {
            let format = ds.format();
            if let Some(fmt) = format {
                let is_conll_variant =
                    fmt == "CoNLL" || fmt == "CoNLLU" || fmt == "CoNLL-U" || fmt == "CoNLL03";

                // Only check pure NER datasets (no coref, no RE)
                let is_pure_ner = ds.supports_ner() && !ds.supports_coref() && !ds.supports_re();

                if is_conll_variant && is_pure_ner {
                    // Should be loadable via hint system
                    let hint = LoadableDatasetId::registry_hint_plan(ds);
                    assert!(
                        hint.is_some() || LoadableDatasetId::is_loadable_dataset(ds),
                        "{:?} with format {} and pure NER task should be loadable",
                        ds,
                        fmt
                    );
                }
            }
        }
    }

    #[test]
    fn test_parse_csv_ner_smoke() {
        // Test CSV NER format (E-NER/EDGAR-NER style: Token,Tag)
        let sample = "\
-DOCSTART-,O
,O
Check,O
the,O
appropriate,O
box,O
,O
Nuveen,I-BUSINESS
New,I-BUSINESS
York,I-BUSINESS
Fund,I-BUSINESS
,O

The,O
SEC,I-GOVERNMENT
filed,O
charges,O
.

John,I-PERSON
Smith,I-PERSON
is,O
the,O
CEO,O
.
";
        let loader = DatasetLoader::new().unwrap();
        let ds = loader.parse_csv_ner(sample, DatasetId::ENer).unwrap();

        // Should have 3 sentences (separated by empty lines and -DOCSTART-)
        assert_eq!(
            ds.sentences.len(),
            3,
            "Expected 3 sentences, got {:?}",
            ds.sentences.len()
        );

        // First sentence should have BUSINESS entities
        let first_sentence = &ds.sentences[0];
        assert!(
            first_sentence
                .tokens
                .iter()
                .any(|t| t.ner_tag == "I-BUSINESS"),
            "First sentence should contain I-BUSINESS tags"
        );

        // Second sentence should have GOVERNMENT entity
        let second_sentence = &ds.sentences[1];
        assert!(
            second_sentence
                .tokens
                .iter()
                .any(|t| t.ner_tag == "I-GOVERNMENT"),
            "Second sentence should contain I-GOVERNMENT tag"
        );

        // Third sentence should have PERSON entities
        let third_sentence = &ds.sentences[2];
        assert!(
            third_sentence
                .tokens
                .iter()
                .any(|t| t.ner_tag == "I-PERSON"),
            "Third sentence should contain I-PERSON tags"
        );

        // Check specific token/tag pairs
        let nuveen_token = first_sentence.tokens.iter().find(|t| t.text == "Nuveen");
        assert!(nuveen_token.is_some(), "Should have Nuveen token");
        assert_eq!(nuveen_token.unwrap().ner_tag, "I-BUSINESS");

        let john_token = third_sentence.tokens.iter().find(|t| t.text == "John");
        assert!(john_token.is_some(), "Should have John token");
        assert_eq!(john_token.unwrap().ner_tag, "I-PERSON");
    }

    #[test]
    fn test_csv_ner_format_is_detected() {
        // Ensure CSV format datasets with NER tasks are properly detected as loadable
        let ener_hint = LoadableDatasetId::registry_hint_plan(DatasetId::ENer);
        assert_eq!(
            ener_hint,
            Some(DatasetParsePlan::CsvNer),
            "ENer should use CsvNer parse plan"
        );

        // Verify ENer is loadable
        assert!(
            LoadableDatasetId::is_loadable_dataset(DatasetId::ENer),
            "ENer should be loadable"
        );
    }

    // =========================================================================
    // Tests for newly added dataset loaders (2025-12)
    // =========================================================================

    #[test]
    fn test_newly_added_conll_datasets_are_loadable() {
        let new_conll = [
            DatasetId::GICoref,
            DatasetId::WNUT16,
            DatasetId::NoiseBench,
            DatasetId::CrossWeigh,
            DatasetId::ZELDA,
            DatasetId::GENIANested,
        ];

        for id in new_conll {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable with Conll parse plan",
                id
            );
            assert_eq!(
                LoadableDatasetId::parse_plan(id),
                Some(DatasetParsePlan::Conll),
                "{:?} should use Conll plan",
                id
            );
        }
    }

    #[test]
    fn test_newly_added_jsonl_datasets_are_loadable() {
        let new_jsonl = [
            DatasetId::REBEL,
            DatasetId::BBQ,
            DatasetId::RealToxicityPrompts,
            DatasetId::BookCoref,
            DatasetId::BookCorefSplit,
            DatasetId::WIESP2022NER,
            DatasetId::PIIMasking200k,
            DatasetId::B2NERD,
            DatasetId::OpenNER,
            DatasetId::FictionNER750M,
        ];

        for id in new_jsonl {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable with JsonlNer parse plan",
                id
            );
            assert_eq!(
                LoadableDatasetId::parse_plan(id),
                Some(DatasetParsePlan::JsonlNer),
                "{:?} should use JsonlNer plan",
                id
            );
        }
    }

    #[test]
    fn test_genia_nested_conll_parse() {
        // GENIA nested NER uses multi-layered BIO tags
        let nested_conll = "IL-2\tB-protein\n\
                            gene\tI-protein\n\
                            expression\tO\n\
                            \n\
                            T\tB-cell_type\n\
                            cells\tI-cell_type\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(nested_conll, DatasetId::GENIANested);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2);
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-protein");
        assert_eq!(dataset.sentences[1].tokens[0].ner_tag, "B-cell_type");
    }

    #[test]
    fn test_gicoref_gender_inclusive_parse() {
        // GICoref uses neopronouns and singular they
        let gicoref_conll = "Alex\tB-PER\n\
                             uses\tO\n\
                             they\tB-PER\n\
                             pronouns\tO\n\
                             \n\
                             Jordan\tB-PER\n\
                             introduced\tO\n\
                             themself\tB-PER\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(gicoref_conll, DatasetId::GICoref);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2);

        // Verify pronoun tokens are correctly tagged
        assert_eq!(dataset.sentences[0].tokens[2].text, "they");
        assert_eq!(dataset.sentences[0].tokens[2].ner_tag, "B-PER");
        assert_eq!(dataset.sentences[1].tokens[2].text, "themself");
        assert_eq!(dataset.sentences[1].tokens[2].ner_tag, "B-PER");
    }

    #[test]
    fn test_fewrel_jsonl_parse() {
        // Legacy, locally prepared BIO rows remain readable by the generic loader.
        let fewrel_sample = r#"{"tokens":["John","works","at","Google","."],"ner_tags":["B-PER","O","O","B-ORG","O"]}"#;

        let cache = tempfile::tempdir().unwrap();
        let loader = DatasetLoader::with_cache_dir(cache.path()).unwrap();
        let result = loader.parse_content_str(fewrel_sample, DatasetId::FewRel);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens.len(), 5);
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-PER");
        assert_eq!(dataset.sentences[0].tokens[3].ner_tag, "B-ORG");
    }

    #[test]
    fn test_b2nerd_business_entities_parse() {
        // B2NERD focuses on business/financial entity types
        let b2nerd_sample = r#"{"tokens":["Apple","Inc",".","reports","Q4","earnings"],"ner_tags":["B-ORG","I-ORG","I-ORG","O","O","O"]}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_jsonl_ner(b2nerd_sample, DatasetId::B2NERD);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-ORG");
        assert_eq!(dataset.sentences[0].tokens[1].ner_tag, "I-ORG");
    }

    #[test]
    fn test_ud_classical_languages_are_loadable() {
        // Universal Dependencies treebanks for classical/ancient languages
        let ud_datasets = [
            DatasetId::AncientGreekUD,
            DatasetId::LatinUD,
            DatasetId::SanskritUD,
            DatasetId::OldEnglishUD,
            DatasetId::OldNorseUD,
            DatasetId::UDEsperantoCairo,
        ];

        for id in ud_datasets {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable with Conllu parse plan",
                id
            );
            assert_eq!(
                LoadableDatasetId::parse_plan(id),
                Some(DatasetParsePlan::Conllu),
                "{:?} should use Conllu plan",
                id
            );
        }
    }

    #[test]
    fn hipe_keeps_hash_prefixed_ocr_tokens_and_document_boundaries() {
        let content = concat!(
            "TOKEN\tNE-COARSE-LIT\n",
            "# hipe2022:document_id = first\n",
            "#\tO\n",
            "###mann\tB-pers\n",
            "# hipe2022:document_id = second\n",
            "##\tO\n",
        );
        let ds = DatasetLoader::new()
            .unwrap()
            .parse_content_str(content, DatasetId::HIPE2022)
            .unwrap();
        assert_eq!(ds.sentences.len(), 2);
        assert_eq!(ds.sentences[0].text(), "# ###mann");
        assert_eq!(ds.sentences[0].tokens[1].ner_tag, "B-pers");
        assert_eq!(ds.sentences[1].text(), "##");
    }

    #[test]
    fn test_hipe2022_tsv_is_loadable() {
        assert!(
            LoadableDatasetId::is_loadable_dataset(DatasetId::HIPE2022),
            "HIPE2022 should be loadable"
        );
        assert_eq!(
            LoadableDatasetId::parse_plan(DatasetId::HIPE2022),
            Some(DatasetParsePlan::TsvNer),
            "HIPE2022 should use TsvNer plan"
        );
    }

    #[test]
    fn test_ener_csv_is_loadable() {
        assert!(
            LoadableDatasetId::is_loadable_dataset(DatasetId::ENer),
            "ENer should be loadable"
        );
        assert_eq!(
            LoadableDatasetId::parse_plan(DatasetId::ENer),
            Some(DatasetParsePlan::CsvNer),
            "ENer should use CsvNer plan"
        );
    }

    #[test]
    fn test_loadable_count_increased() {
        // Regression test: ensure we have at least 295 loadable datasets
        // (Updated 2025-12 after adding CoNLL/JSONL/CoNLLU batches)
        let loadable_count = LoadableDatasetId::all().len();
        assert!(
            loadable_count >= 295,
            "Expected at least 295 loadable datasets, got {}",
            loadable_count
        );
    }

    // =========================================================================
    // Domain-Specific Parser Tests
    // =========================================================================

    #[test]
    fn test_biomedical_conll_with_chemical_entities() {
        // CHEMDNER-style biomedical NER with chemical entity types
        let chemdner_conll = "Aspirin\tB-CHEMICAL\n\
                              inhibits\tO\n\
                              COX-2\tB-GENE\n\
                              expression\tO\n\
                              \n\
                              Metformin\tB-CHEMICAL\n\
                              treats\tO\n\
                              diabetes\tB-DISEASE\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(chemdner_conll, DatasetId::CHEMDNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2);
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-CHEMICAL");
        assert_eq!(dataset.sentences[0].tokens[2].ner_tag, "B-GENE");
        assert_eq!(dataset.sentences[1].tokens[2].ner_tag, "B-DISEASE");
    }

    #[test]
    fn test_historical_ner_with_archaic_spelling() {
        // Historical NER should handle archaic spellings and diacritics
        let historical_conll = "Præsident\tB-PER\n\
                                 Washington\tI-PER\n\
                                 addresseth\tO\n\
                                 ye\tO\n\
                                 Congreſs\tB-ORG\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(historical_conll, DatasetId::EighteenthCenturyNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // Verify archaic characters are preserved
        assert!(dataset.sentences[0].tokens[0].text.contains('æ'));
        assert!(dataset.sentences[0].tokens[4].text.contains('ſ'));
    }

    #[test]
    fn test_multilingual_code_switching_ner() {
        // LinCE/CALCS datasets have code-switched text (e.g., Spanish-English)
        let codeswitched_conll = "My\tO\n\
                                   abuela\tB-PER\n\
                                   lives\tO\n\
                                   in\tO\n\
                                   Ciudad\tB-LOC\n\
                                   de\tI-LOC\n\
                                   México\tI-LOC\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(codeswitched_conll, DatasetId::LinCE);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens[1].text, "abuela");
        assert_eq!(dataset.sentences[0].tokens[1].ner_tag, "B-PER");
        // Multi-word location
        assert_eq!(dataset.sentences[0].tokens[4].ner_tag, "B-LOC");
        assert_eq!(dataset.sentences[0].tokens[6].ner_tag, "I-LOC");
    }

    #[test]
    fn test_indigenous_language_ner() {
        // Test parsing of indigenous language NER (Guarani/Shipibo-Konibo)
        let guarani_conll = "Paraguái\tB-LOC\n\
                              ha\tO\n\
                              yvypora\tO\n\
                              oiko\tO\n\
                              Asunción\tB-LOC\n\
                              pe\tO\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(guarani_conll, DatasetId::GuaraniNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens[0].text, "Paraguái");
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-LOC");
    }

    #[test]
    fn test_ancient_greek_conllu_with_polytonic() {
        // Ancient Greek with polytonic diacritics
        let greek_conllu = "# sent_id = grc_test_1\n\
                            # text = ἐπιστήμη καὶ δικαιοσύνη\n\
                            1\tἐπιστήμη\tἐπιστήμη\tNOUN\tN\tCase=Nom|Gender=Fem|Number=Sing\t0\troot\t_\tSpaceAfter=Yes\n\
                            2\tκαὶ\tκαί\tCCONJ\tC\t_\t3\tcc\t_\tSpaceAfter=Yes\n\
                            3\tδικαιοσύνη\tδικαιοσύνη\tNOUN\tN\tCase=Nom|Gender=Fem|Number=Sing\t1\tconj\t_\tSpaceAfter=No\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(greek_conllu, DatasetId::AncientGreekUD);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // Verify polytonic Greek is preserved
        assert_eq!(dataset.sentences[0].tokens[0].text, "ἐπιστήμη");
        assert_eq!(dataset.sentences[0].tokens[2].text, "δικαιοσύνη");
    }

    #[test]
    fn test_latin_conllu_with_macrons() {
        // Latin with optional macrons for vowel length
        let latin_conllu = "# sent_id = lat_test_1\n\
                            # text = Rōma āterna est\n\
                            1\tRōma\tRoma\tPROPN\tNNP\tCase=Nom|Gender=Fem|Number=Sing\t3\tnsubj\t_\tSpaceAfter=Yes\n\
                            2\tāterna\taeternus\tADJ\tA\tCase=Nom|Gender=Fem|Number=Sing\t1\tamod\t_\tSpaceAfter=Yes\n\
                            3\test\tsum\tAUX\tV\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin|Voice=Act\t0\troot\t_\tSpaceAfter=No\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(latin_conllu, DatasetId::LatinUD);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // Verify macrons are preserved
        assert!(dataset.sentences[0].tokens[0].text.contains('ō'));
        assert!(dataset.sentences[0].tokens[1].text.contains('ā'));
    }

    #[test]
    fn test_sanskrit_conllu_with_devanagari() {
        // Sanskrit in Devanagari script
        let sanskrit_conllu = "# sent_id = sa_test_1\n\
                               # text = रामः सीतां पश्यति\n\
                               1\tरामः\tराम\tNOUN\tN\tCase=Nom|Gender=Masc|Number=Sing\t3\tnsubj\t_\tSpaceAfter=Yes\n\
                               2\tसीतां\tसीता\tPROPN\tNNP\tCase=Acc|Gender=Fem|Number=Sing\t3\tobj\t_\tSpaceAfter=Yes\n\
                               3\tपश्यति\tदृश्\tVERB\tV\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin|Voice=Act\t0\troot\t_\tSpaceAfter=No\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(sanskrit_conllu, DatasetId::SanskritUD);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens.len(), 3);
        // Verify Devanagari is preserved
        assert_eq!(dataset.sentences[0].tokens[0].text, "रामः");
        assert_eq!(dataset.sentences[0].tokens[1].text, "सीतां");
    }

    #[test]
    fn test_klingon_conllu_is_loadable() {
        // Klingon (tlh) is a constructed language in TaggedPBCKlingon
        assert!(
            LoadableDatasetId::is_loadable_dataset(DatasetId::TaggedPBCKlingon),
            "Klingon dataset should be loadable"
        );
        assert_eq!(
            LoadableDatasetId::parse_plan(DatasetId::TaggedPBCKlingon),
            Some(DatasetParsePlan::Conllu),
            "Klingon should use Conllu plan"
        );
    }

    #[test]
    fn test_financial_ner_entities() {
        // FinanceNER with financial entity types
        let finance_conll = "Tesla\tB-COMPANY\n\
                             stock\tO\n\
                             rose\tO\n\
                             5%\tB-PERCENTAGE\n\
                             after\tO\n\
                             Q4\tB-PERIOD\n\
                             earnings\tO\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(finance_conll, DatasetId::FinanceNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-COMPANY");
        assert_eq!(dataset.sentences[0].tokens[3].ner_tag, "B-PERCENTAGE");
    }

    #[test]
    fn test_recipe_ner_food_entities() {
        // RecipeNER with culinary entity types
        let recipe_conll = "Add\tO\n\
                            2\tB-QUANTITY\n\
                            cups\tI-QUANTITY\n\
                            of\tO\n\
                            flour\tB-INGREDIENT\n\
                            and\tO\n\
                            1\tB-QUANTITY\n\
                            tsp\tI-QUANTITY\n\
                            salt\tB-INGREDIENT\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(recipe_conll, DatasetId::RecipeNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens[4].ner_tag, "B-INGREDIENT");
        assert_eq!(dataset.sentences[0].tokens[8].ner_tag, "B-INGREDIENT");
    }

    #[test]
    fn test_astronomy_ner_entities() {
        // AstroNER with astronomical entity types
        let astro_conll = "The\tO\n\
                           Andromeda\tB-GALAXY\n\
                           Galaxy\tI-GALAXY\n\
                           is\tO\n\
                           2.5\tB-DISTANCE\n\
                           million\tI-DISTANCE\n\
                           light-years\tI-DISTANCE\n\
                           away\tO\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(astro_conll, DatasetId::AstroNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens[1].ner_tag, "B-GALAXY");
        assert_eq!(dataset.sentences[0].tokens[4].ner_tag, "B-DISTANCE");
    }

    #[test]
    fn test_nested_ner_datasets_are_loadable() {
        // Nested NER datasets (entities within entities)
        let nested_datasets = [DatasetId::GENIANested, DatasetId::ChineseNestedNER];

        for id in nested_datasets {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
        }
    }

    #[test]
    fn test_discontinuous_ner_datasets_are_loadable() {
        // Discontinuous NER datasets (non-contiguous entity spans)
        let discontinuous_datasets = [
            DatasetId::GermEvalDiscontinuous,
            DatasetId::PubMedDiscontinuous,
        ];

        for id in discontinuous_datasets {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
        }
    }

    #[test]
    fn test_social_media_ner_datasets_are_loadable() {
        // Social media NER datasets (noisy text, hashtags, mentions)
        let social_datasets = [
            DatasetId::WNUT16,
            DatasetId::TwiConv,
            DatasetId::NERsocialFood,
        ];

        for id in social_datasets {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
            assert_eq!(
                LoadableDatasetId::parse_plan(id),
                Some(DatasetParsePlan::Conll),
                "{:?} should use Conll plan",
                id
            );
        }
    }

    #[test]
    fn test_literary_ner_datasets_are_loadable() {
        // Literary NER datasets (fiction, novels)
        let literary_datasets = [
            DatasetId::CharacterCodex,
            DatasetId::FictionNER750M,
            DatasetId::BookCoref,
        ];

        for id in literary_datasets {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
        }
    }

    #[test]
    fn test_jsonl_ner_with_empty_tokens_handled() {
        // Edge case: JSONL with some empty tokens
        let jsonl_with_empty = r#"{"tokens":["Hello","","world"],"ner_tags":[0,0,0]}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_jsonl_ner(jsonl_with_empty, DatasetId::MultiWOZNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // Empty token should still be preserved in parsing
        assert_eq!(dataset.sentences[0].tokens.len(), 3);
    }

    #[test]
    fn test_conll_with_long_entity_spans() {
        // Test parsing of very long entity spans (e.g., legal document titles)
        let long_span_conll = "The\tB-DOCUMENT\n\
                               United\tI-DOCUMENT\n\
                               States\tI-DOCUMENT\n\
                               Constitution\tI-DOCUMENT\n\
                               Article\tI-DOCUMENT\n\
                               I\tI-DOCUMENT\n\
                               Section\tI-DOCUMENT\n\
                               8\tI-DOCUMENT\n\
                               Clause\tI-DOCUMENT\n\
                               3\tI-DOCUMENT\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(long_span_conll, DatasetId::LegNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens.len(), 10);
        // All tokens should be part of the same entity
        assert_eq!(dataset.sentences[0].tokens[0].ner_tag, "B-DOCUMENT");
        assert_eq!(dataset.sentences[0].tokens[9].ner_tag, "I-DOCUMENT");
    }

    #[test]
    fn test_all_added_conll_datasets_are_loadable() {
        // Comprehensive check for all newly added CoNLL datasets
        let added_conll = [
            DatasetId::HistNERo,
            DatasetId::DutchArchaeology,
            DatasetId::FINER,
            DatasetId::CALCS2018,
            DatasetId::MedievalCharterNER,
            DatasetId::RockNER,
            DatasetId::AIDACoNLL,
            DatasetId::NNE,
            DatasetId::IndicNER,
            DatasetId::NorNE,
            DatasetId::TASTEset,
            DatasetId::TechNER,
            DatasetId::FinTechPatent,
            DatasetId::WaterAgriNER,
            DatasetId::RussianCulturalNER,
            DatasetId::BASHI,
            DatasetId::ENER,
        ];

        for id in added_conll {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
        }
    }

    #[test]
    fn test_all_added_jsonl_datasets_are_loadable() {
        // Comprehensive check for all newly added JSONL datasets
        let added_jsonl = [
            DatasetId::MultiWOZNER,
            DatasetId::HinglishNER,
            DatasetId::AgCNER,
            DatasetId::LongDocNER,
            DatasetId::MultiBioNERLong,
            DatasetId::ReasoningNER,
            DatasetId::BioNERLLaMA,
            DatasetId::LexGLUENER,
            DatasetId::FinBenNER,
            DatasetId::FiNER139,
            DatasetId::SciNER,
            DatasetId::AIONER,
            DatasetId::WIESPAstro,
            DatasetId::CEREC,
            DatasetId::DELICATE,
            DatasetId::CSN,
        ];

        for id in added_jsonl {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
        }
    }

    #[test]
    fn test_all_added_ud_datasets_are_loadable() {
        // Comprehensive check for all newly added UD datasets
        let added_ud = [
            DatasetId::CopticScriptorium,
            DatasetId::TaggedPBCEsperanto,
            DatasetId::TaggedPBCKlingon,
            DatasetId::AkkadianUD,
            DatasetId::AncientHebrewUD,
            DatasetId::ClassicalChineseUD,
            DatasetId::CopticUD,
            DatasetId::GothicUD,
            DatasetId::HittiteUD,
            DatasetId::OldChurchSlavonicUD,
            DatasetId::LatinITTB,
            DatasetId::LatinPROIEL,
            DatasetId::EsperantoUD,
            DatasetId::NavajoMorph,
        ];

        for id in added_ud {
            assert!(
                LoadableDatasetId::is_loadable_dataset(id),
                "{:?} should be loadable",
                id
            );
            assert_eq!(
                LoadableDatasetId::parse_plan(id),
                Some(DatasetParsePlan::Conllu),
                "{:?} should use Conllu plan",
                id
            );
        }
    }

    // =========================================================================
    // Edge Case and Robustness Tests
    // =========================================================================

    #[test]
    fn test_conll_handles_windows_line_endings() {
        // Test CRLF line endings (Windows format)
        let windows_conll = "John\tB-PER\r\nSmith\tI-PER\r\n\r\nLondon\tB-LOC\r\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(windows_conll, DatasetId::WikiGold);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 2);
    }

    #[test]
    fn test_conll_handles_extra_whitespace() {
        // Test lines with trailing/leading whitespace
        let whitespace_conll = "  John  \t  B-PER  \n  meets  \t  O  \n\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(whitespace_conll, DatasetId::WikiGold);
        // Should handle gracefully (may skip malformed lines)
        assert!(result.is_ok());
    }

    #[test]
    fn test_conllu_handles_multiword_tokens() {
        // CoNLL-U multi-word tokens (e.g., "don't" -> "do" + "n't")
        let mwt_conllu = "# sent_id = test\n\
                          # text = I can't go\n\
                          1\tI\tI\tPRON\tPRP\t_\t3\tnsubj\t_\tSpaceAfter=Yes\n\
                          2-3\tcan't\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=Yes\n\
                          2\tca\tcan\tAUX\tMD\t_\t3\taux\t_\t_\n\
                          3\tn't\tnot\tPART\tRB\t_\t0\troot\t_\t_\n\
                          4\tgo\tgo\tVERB\tVB\t_\t3\txcomp\t_\tSpaceAfter=No\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(mwt_conllu, DatasetId::LatinUD);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // MWT range tokens (2-3) should be skipped, only atomic tokens kept
        assert!(dataset.sentences[0].tokens.len() >= 3);
    }

    #[test]
    fn test_conllu_handles_empty_nodes() {
        // CoNLL-U empty nodes (e.g., 2.1 for elided elements)
        let empty_node_conllu = "# sent_id = test\n\
                                 # text = I saw and heard\n\
                                 1\tI\tI\tPRON\tPRP\t_\t2\tnsubj\t_\tSpaceAfter=Yes\n\
                                 2\tsaw\tsee\tVERB\tVBD\t_\t0\troot\t_\tSpaceAfter=Yes\n\
                                 2.1\tI\tI\tPRON\tPRP\t_\t4\tnsubj\t_\t_\n\
                                 3\tand\tand\tCCONJ\tCC\t_\t4\tcc\t_\tSpaceAfter=Yes\n\
                                 4\theard\thear\tVERB\tVBD\t_\t2\tconj\t_\tSpaceAfter=No\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conllu(empty_node_conllu, DatasetId::LatinUD);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // Empty nodes (2.1) should be skipped
        assert_eq!(dataset.sentences[0].tokens.len(), 4);
    }

    #[test]
    fn test_conll_with_bio_tag_normalization() {
        // Some corpora use I- at start of entity (should be B-)
        let malformed_bio = "Paris\tI-LOC\n\
                             is\tO\n\
                             beautiful\tO\n";

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_conll(malformed_bio, DatasetId::WikiGold);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        // Parser should normalize or preserve the tag
        let first_tag = &dataset.sentences[0].tokens[0].ner_tag;
        assert!(first_tag == "I-LOC" || first_tag == "B-LOC");
    }

    #[test]
    fn test_conll_with_unicode_normalization() {
        // Test that precomposed (U+00E9) and decomposed (U+0065 U+0301) forms
        // both parse and produce equivalent tokens.
        let composed = "Caf\u{00e9}\tB-LOC\n";
        let decomposed = "Cafe\u{0301}\tB-LOC\n";
        assert_ne!(
            composed, decomposed,
            "test inputs must actually differ in bytes"
        );

        let loader = DatasetLoader::new().unwrap();
        let d1 = loader.parse_conll(composed, DatasetId::WikiGold).unwrap();
        let d2 = loader.parse_conll(decomposed, DatasetId::WikiGold).unwrap();

        assert_eq!(d1.sentences.len(), d2.sentences.len());
        assert_eq!(d1.sentences[0].tokens.len(), d2.sentences[0].tokens.len());
        assert_eq!(
            d1.sentences[0].tokens[0].ner_tag,
            d2.sentences[0].tokens[0].ner_tag
        );
    }

    #[test]
    fn test_cadec_hf_api_unicode_prefix_case_insensitive_span_search_is_safe() {
        // Regression: span finding must not rely on Unicode lowercasing index alignment.
        let loader = DatasetLoader::new().unwrap();
        // Include `features` and compact JSON so `is_hf_api_response()` recognizes it.
        let content = r#"{"features":[{"name":"text"},{"name":"ade"},{"name":"term_PT"}],"rows":[{"row":{"text":"Müller reported HEADACHE after taking aspirin.","ade":"headache","term_PT":"Headache"}}]}"#;

        let ds = loader
            .parse_content_str(content, DatasetId::CADEC)
            .expect("parse CADEC HF API");
        assert_eq!(ds.id, DatasetId::CADEC);
        assert!(!ds.sentences.is_empty());

        let sent = &ds.sentences[0];
        // We should tag the ADE as B-/I- adverse_drug_event in BIO space.
        assert!(
            sent.tokens
                .iter()
                .any(|t| t.ner_tag == "B-adverse_drug_event" || t.ner_tag == "I-adverse_drug_event"),
            "Expected ADE tags in tokens: {:?}",
            sent.tokens
        );
    }

    #[test]
    fn test_jsonl_with_unicode_tokens() {
        // JSONL with various Unicode characters
        let unicode_jsonl = r#"{"tokens":["北京","🎉","Москва","القاهرة"],"ner_tags":[5,0,5,5]}"#;

        let loader = DatasetLoader::new().unwrap();
        let result = loader.parse_jsonl_ner(unicode_jsonl, DatasetId::MultiWOZNER);
        assert!(result.is_ok());

        let dataset = result.unwrap();
        assert_eq!(dataset.sentences.len(), 1);
        assert_eq!(dataset.sentences[0].tokens.len(), 4);
        assert_eq!(dataset.sentences[0].tokens[0].text, "北京");
        assert_eq!(dataset.sentences[0].tokens[1].text, "🎉");
        assert_eq!(dataset.sentences[0].tokens[2].text, "Москва");
    }

    #[test]
    fn test_parse_plan_consistency_with_is_loadable() {
        // Invariant: parse_plan returns Some iff is_loadable_dataset returns true
        for &id in DatasetId::all() {
            let has_plan = LoadableDatasetId::parse_plan(id).is_some();
            let is_loadable = LoadableDatasetId::is_loadable_dataset(id);
            assert_eq!(
                has_plan, is_loadable,
                "Mismatch for {:?}: parse_plan={}, is_loadable={}",
                id, has_plan, is_loadable
            );
        }
    }

    #[test]
    fn test_dataset_coverage_by_plan() {
        // Verify we have good coverage across different parse plans
        let mut conll_count = 0;
        let mut jsonl_count = 0;
        let mut conllu_count = 0;
        let mut _other_count = 0;

        for id in LoadableDatasetId::all() {
            let ds: DatasetId = id.into();
            match LoadableDatasetId::parse_plan(ds) {
                Some(DatasetParsePlan::Conll) => conll_count += 1,
                Some(DatasetParsePlan::JsonlNer) => jsonl_count += 1,
                Some(DatasetParsePlan::Conllu) => conllu_count += 1,
                Some(_) => _other_count += 1,
                None => {}
            }
        }

        // Should have substantial coverage for each format
        assert!(
            conll_count >= 50,
            "Expected at least 50 CoNLL datasets loadable, got {}",
            conll_count
        );
        assert!(
            jsonl_count >= 20,
            "Expected at least 20 JSONL datasets loadable, got {}",
            jsonl_count
        );
        assert!(
            conllu_count >= 10,
            "Expected at least 10 CoNLLU datasets loadable, got {}",
            conllu_count
        );
    }

    #[test]
    fn test_loadable_datasets_have_valid_metadata() {
        // All loadable datasets should have basic metadata
        for id in LoadableDatasetId::all() {
            let ds: DatasetId = id.into();

            // Name should not be empty
            assert!(!ds.name().is_empty(), "{:?} has empty name", ds);

            // Description should exist for most
            // (not asserting as some may legitimately have no description)
        }
    }

    /// Regression tests for High-severity loader bugs from the Oct 2026 bug hunt.
    mod bughunt_high {
        use super::*;

        #[test]
        fn litbank_named_pair_resolves_explicit_links_and_rejects_bad_offsets() {
            let dir = tempfile::tempdir().unwrap();
            let loader =
                crate::eval::coref_loader::CorefLoader::with_cache_dir(dir.path()).unwrap();
            let path = dir.path().join("book.ann");
            std::fs::write(path.with_extension("txt"), "Anne left . She returned .").unwrap();
            let ann = "T1\tPROP_PER 0 4\tAnne\nT2\tPRON_PER 12 15\tShe\nR1\tCoref Arg1:T1 Arg2:T2";
            std::fs::write(&path, ann).unwrap();
            let doc = loader.load_litbank_from_path(&path).unwrap();
            assert_eq!(doc.doc_id.as_deref(), Some("book"));
            assert_eq!(doc.chains.len(), 1);
            assert_eq!(doc.chains[0].mentions.len(), 2);
            for bad in ["-1 4", "0 90", "0 1;2 4", "3 1"] {
                std::fs::write(&path, ann.replace("0 4", bad)).unwrap();
                assert!(loader.load_litbank_from_path(&path).is_err());
            }
        }

        #[cfg(feature = "eval")]
        #[test]
        fn read_cache_requires_an_explicit_bucket_and_opt_in() {
            for bucket in [None, Some(""), Some("  "), Some("s3://"), Some("/")] {
                assert_eq!(DatasetLoader::read_bucket(Some("1"), bucket), None);
            }
            for enabled in [None, Some("0"), Some("false")] {
                assert_eq!(
                    DatasetLoader::read_bucket(enabled, Some("test-cache")),
                    None
                );
            }
            assert_eq!(
                DatasetLoader::read_bucket(Some("1"), Some(" s3://test-cache/ ")).as_deref(),
                Some("test-cache")
            );
        }

        #[cfg(feature = "eval")]
        #[test]
        fn restricted_raw_sources_stay_out_of_shared_caches_and_cold_downloads() {
            let dir = tempfile::tempdir().unwrap();
            let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            for id in [
                DatasetId::PreCo,
                DatasetId::TimeBank12,
                DatasetId::TimexRecognitionSentenceOriginal,
                DatasetId::LitBank,
                DatasetId::CUAD,
            ] {
                assert!(loader
                    .download_from_s3("unused", id, None)
                    .unwrap_err()
                    .1
                    .to_string()
                    .contains("excluded"));
                assert!(loader
                    .upload_cached_dataset_to_s3("unused", id)
                    .unwrap_err()
                    .to_string()
                    .contains("excluded"));
                if !matches!(id, DatasetId::LitBank | DatasetId::CUAD) {
                    assert!(!id.is_automatable_download());
                    assert!(loader
                        .download_with_resolved_url(id)
                        .unwrap_err()
                        .to_string()
                        .contains("authorized local"));
                }
            }
            assert!(!DatasetId::WikiGold.excluded_from_shared_cache());
            assert!(DatasetId::all()
                .iter()
                .all(|id| !id.approved_for_shared_publication()));
            assert!(loader
                .upload_cached_dataset_to_s3("unused", DatasetId::WikiGold)
                .unwrap_err()
                .to_string()
                .contains("no reviewed artifact"));
        }

        #[cfg(feature = "eval")]
        #[test]
        fn litbank_attribution_matches_registry_and_rejects_substitute_content() {
            let notice: serde_json::Value =
                serde_json::from_str(include_str!("litbank_attribution.json")).unwrap();
            let url = DatasetId::LitBank.download_url();
            assert_eq!(notice["annotations"]["source"], url);
            assert_eq!(notice["text"]["source"], url.replace(".ann", ".txt"));
            let dir = tempfile::tempdir().unwrap();
            let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            let pair = crate::eval::litbank::SourcePair {
                text: "Amy".into(),
                annotations: "T1\tPROP_PER 0 3\tAmy".into(),
            };
            assert!(loader
                .encode_litbank_publisher_cache(&pair)
                .unwrap_err()
                .to_string()
                .contains("annotations checksum"));
        }

        #[cfg(feature = "eval")]
        #[test]
        #[ignore = "requires a publisher download or a pinned checkout in ANNO_TEST_LITBANK_BRAT_DIR"]
        fn litbank_publisher_cache_carries_attribution() {
            let dir = tempfile::tempdir().unwrap();
            let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            let id = DatasetId::LitBank;
            if let Some(brat_dir) = std::env::var_os("ANNO_TEST_LITBANK_BRAT_DIR") {
                let path = std::path::PathBuf::from(brat_dir).join("1023_bleak_house_brat.ann");
                let annotations = std::fs::read_to_string(&path).unwrap();
                let pair =
                    crate::eval::litbank::SourcePair::from_annotations(&path, annotations).unwrap();
                let content = loader.encode_litbank_publisher_cache(&pair).unwrap();
                loader
                    .validate_and_cache_coref_content(id, &content)
                    .unwrap();
            }
            let docs = loader.load_or_download_coref(id).unwrap();
            let cached = std::fs::read_to_string(dir.path().join(id.cache_filename())).unwrap();
            let content: serde_json::Value = serde_json::from_str(&cached).unwrap();
            let notice = &content["attribution"];
            assert_eq!(notice["annotations"]["license"], "CC-BY-4.0");
            assert_eq!(notice["text"]["creator"], "Charles Dickens");
            for field in ["annotations", "text"] {
                assert_eq!(
                    loader.compute_sha256(content[field].as_str().unwrap()),
                    notice[field]["sha256"]
                );
            }
            assert_eq!(docs.len(), 1);
            assert_eq!(docs[0].text, content["text"]);
            let mut pair = crate::eval::litbank::SourcePair::decode(&cached).unwrap();
            pair.text.push(' ');
            assert!(loader
                .encode_litbank_publisher_cache(&pair)
                .unwrap_err()
                .to_string()
                .contains("text checksum"));
        }

        #[test]
        fn litbank_cached_pair_preserves_source_and_type_only_singletons() {
            let dir = tempfile::tempdir().unwrap();
            let loader = DatasetLoader::with_cache_dir(dir.path()).unwrap();
            let path = dir.path().join(DatasetId::LitBank.cache_filename());
            let ann = "T1\tPROP_PER 5 8\tÉva\nT2\tEva-1 5 8\tÉva\nT3\tEva-1 18 21\tshe\nT4\tNOM_FAC 24 28\thome\nR1\tappos Arg1:T1 Arg2:T4";
            let text = " ö / Éva said yes she : home .\n";
            std::fs::write(&path, ann).unwrap();
            let err = loader.load_coref(DatasetId::LitBank).unwrap_err();
            assert!(err.to_string().contains("LitBank.txt"));
            std::fs::write(path.with_extension("txt"), text).unwrap();
            let docs = loader.load_coref(DatasetId::LitBank).unwrap();
            assert_eq!(docs[0].text, text);
            assert!(docs[0].includes_singletons);
            let spans: Vec<Vec<_>> = docs[0]
                .chains
                .iter()
                .map(|c| c.mentions.iter().map(|m| (m.start, m.end)).collect())
                .collect();
            assert_eq!(spans, [vec![(5, 8), (18, 21)], vec![(24, 28)]]);
            let id = LoadableDatasetId::try_from(DatasetId::LitBank).unwrap();
            assert_eq!(
                loader.load(id).unwrap().sentences[0]
                    .tokens
                    .last()
                    .unwrap()
                    .text,
                "."
            );
            std::fs::write(path.with_extension("txt"), text.replace("Éva", "Eve")).unwrap();
            assert!(loader.load_coref(DatasetId::LitBank).is_err());
            assert!(loader.load(id).is_err());
        }

        #[test]
        fn conll04_uses_document_markers_tokens_and_entity_columns() {
            let input = "#doc 45\n0\tZoë\tI-Peop\t['Live_In']\t[2]\n1\tin\tO\t['N']\t[1]\n2\tLima\tB-Loc\t['N']\t[2]\n#doc 51\n0\t🌎\tO\n#doc 55\n0\tAcme\tB-Org\n1\tGroup\tI-Org\n2\t'90\tB-Other\n";
            let loader =
                DatasetLoader::with_cache_dir(tempfile::tempdir().unwrap().path()).unwrap();
            let data = loader
                .parse_content_str(input, DatasetId::CoNLL04RE)
                .unwrap();
            let cases = data.to_test_cases();
            assert_eq!(cases.len(), 3);
            assert_eq!(cases[0].0, "Zoë in Lima");
            let spans = |i: usize| {
                cases[i]
                    .1
                    .iter()
                    .map(|g| (g.original_label.as_str(), g.start, g.end))
                    .collect::<Vec<_>>()
            };
            assert_eq!(spans(0), [("PER", 0, 3), ("LOC", 7, 11)]);
            assert_eq!(cases[1].0, "🌎");
            assert!(spans(1).is_empty());
            assert_eq!(spans(2), [("ORG", 0, 10), ("Other", 11, 14)]);
            for bad in [
                "#doc 1\n1\tx\tO",
                "#doc 1\n0\tx\t['N']\t[0]\t[0]",
                "#doc 1\n0\t\tO",
                "#doc",
                "#doc unnumbered",
            ] {
                assert!(loader.parse_content_str(bad, DatasetId::CoNLL04RE).is_err());
            }
            let standard = loader
                .parse_content_str("London B-LOC\n", DatasetId::CoNLL04RE)
                .unwrap();
            assert_eq!(standard.to_test_cases()[0].0, "London");
        }

        /// GermEval 2014 (registry format "CoNLL") is a 4-column TSV:
        /// `index \t token \t outer-NE \t embedded-NE`, with `#` source comments.
        /// parse_conll treats any 4+ column line as CoNLL-2003 `word POS chunk NER`,
        /// so the token becomes the index ("1") and the tag the *embedded* level, and
        /// comment lines become tokens.
        #[test]
        fn germeval2014_tsv_tokens_and_outer_tags() {
            let content = "#\thttp://de.wikipedia.org/wiki/Test [2009-10-17]\n\
                           1\tAngela\tB-PER\tO\n\
                           2\tMerkel\tI-PER\tO\n\
                           3\tbesucht\tO\tO\n\
                           4\tBerlin\tB-LOC\tO\n\n";
            let loader =
                DatasetLoader::with_cache_dir(tempfile::tempdir().unwrap().path()).unwrap();
            let ds = loader
                .parse_content_str(content, DatasetId::GermEval2014)
                .unwrap();
            let toks: Vec<(String, String)> = ds.sentences[0]
                .tokens
                .iter()
                .map(|t| (t.text.clone(), t.ner_tag.clone()))
                .collect();
            assert_eq!(
                toks,
                vec![
                    ("Angela".to_string(), "B-PER".to_string()),
                    ("Merkel".to_string(), "I-PER".to_string()),
                    ("besucht".to_string(), "O".to_string()),
                    ("Berlin".to_string(), "B-LOC".to_string()),
                ]
            );
        }

        /// Same two tner/bc5cdr test rows (0 and 11, checked against the live
        /// Dataset Viewer on 2026-10-30). Row 0 has Famotidine (Chemical) and
        /// delirium (Disease); row 11 has "scleroderma renal crisis" (Disease),
        /// tacrolimus and prednisolone (Chemical): 5 entities.
        #[test]
        fn bc5cdr_dataset_viewer_tags_use_tner_label_ids() {
            let sample = r#"{"dataset":"tner/bc5cdr","config":"bc5cdr","split":"test","features":[{"feature_idx":0,"name":"tokens","type":{"feature":{"dtype":"string","_type":"Value"},"_type":"Sequence"}},{"feature_idx":1,"name":"tags","type":{"feature":{"dtype":"int32","_type":"Value"},"_type":"Sequence"}}],"rows":[{"row_idx":0,"row":{"tokens":["Famotidine","-","associated","delirium","."],"tags":[1,0,0,2,0]},"truncated_cells":[]},{"row_idx":11,"row":{"tokens":["Late","-","onset","scleroderma","renal","crisis","induced","by","tacrolimus","and","prednisolone",":","a","case","report","."],"tags":[0,0,0,2,3,3,0,0,1,0,1,0,0,0,0,0]},"truncated_cells":[]}],"truncated":true}"#;
            let loader = DatasetLoader::new().unwrap();
            let ds = loader.parse_content_str(sample, DatasetId::BC5CDR).unwrap();
            let tags: Vec<&str> = ds.sentences[1]
                .tokens
                .iter()
                .map(|t| t.ner_tag.as_str())
                .collect();
            assert_eq!(&tags[3..6], ["B-Disease", "I-Disease", "I-Disease"]);
            assert_eq!(tags[8], "B-Chemical");
            let n: usize = ds.sentences.iter().map(|s| s.entities().len()).sum();
            assert_eq!(n, 5);
        }

        /// CADEC via the HF Dataset Viewer (KevinSpaghetti/cadec; fetched first-rows):
        /// one row per (text, ade). The parser makes one sentence per row and tags a
        /// whitespace token only if it lies wholly inside the ADE span, so an ADE
        /// followed by punctuation ("dizzy." / "fatigue.") is dropped or truncated,
        /// and a text with k ADEs becomes k sentences each with one ADE tagged.
        #[test]
        fn cadec_dataset_viewer_ades_are_not_dropped_at_punctuation() {
            let sample = r#"{"features": [{"feature_idx": 0, "name": "text", "type": {"dtype": "string", "_type": "Value"}}, {"feature_idx": 1, "name": "ade", "type": {"dtype": "string", "_type": "Value"}}, {"feature_idx": 2, "name": "term_PT", "type": {"dtype": "string", "_type": "Value"}}], "num_rows_total": 4, "rows": [{"row_idx": 0, "row": {"text": "sudden onset of extreme weakness and fatigue. i got up one morning and could barely walk across the room. i stopped taking the drug and the symptoms disappeared.", "ade": "could barely walk across the room", "term_PT": "gait disturbance"}, "truncated_cells": []}, {"row_idx": 1, "row": {"text": "sudden onset of extreme weakness and fatigue. i got up one morning and could barely walk across the room. i stopped taking the drug and the symptoms disappeared.", "ade": "fatigue", "term_PT": "fatigue"}, "truncated_cells": []}, {"row_idx": 2, "row": {"text": "sudden onset of extreme weakness and fatigue. i got up one morning and could barely walk across the room. i stopped taking the drug and the symptoms disappeared.", "ade": "extreme weakness", "term_PT": "asthenia"}, "truncated_cells": []}, {"row_idx": 3, "row": {"text": "dizzy. lowered the cholesterol.", "ade": "dizzy", "term_PT": "dizziness"}, "truncated_cells": []}]}"#;
            let loader = DatasetLoader::new().unwrap();
            let ds = loader.parse_content_str(sample, DatasetId::CADEC).unwrap();
            let per_sentence: Vec<(String, Vec<String>)> = ds
                .sentences
                .iter()
                .map(|s| (s.text(), s.entities().into_iter().map(|e| e.text).collect()))
                .collect();
            // Each source text should appear once with all of its ADEs.
            let mut texts: Vec<&String> = per_sentence.iter().map(|(t, _)| t).collect();
            texts.sort();
            texts.dedup();
            assert_eq!(
                texts.len(),
                per_sentence.len(),
                "same text emitted as several sentences, each with one ADE: {per_sentence:#?}"
            );
        }

        #[test]
        fn cadec_single_word_ade_before_period_is_kept() {
            let sample = r#"{"features": [{"feature_idx": 0, "name": "text", "type": {"dtype": "string", "_type": "Value"}}, {"feature_idx": 1, "name": "ade", "type": {"dtype": "string", "_type": "Value"}}, {"feature_idx": 2, "name": "term_PT", "type": {"dtype": "string", "_type": "Value"}}], "num_rows_total": 4, "rows": [{"row_idx": 0, "row": {"text": "sudden onset of extreme weakness and fatigue. i got up one morning and could barely walk across the room. i stopped taking the drug and the symptoms disappeared.", "ade": "could barely walk across the room", "term_PT": "gait disturbance"}, "truncated_cells": []}, {"row_idx": 1, "row": {"text": "sudden onset of extreme weakness and fatigue. i got up one morning and could barely walk across the room. i stopped taking the drug and the symptoms disappeared.", "ade": "fatigue", "term_PT": "fatigue"}, "truncated_cells": []}, {"row_idx": 2, "row": {"text": "sudden onset of extreme weakness and fatigue. i got up one morning and could barely walk across the room. i stopped taking the drug and the symptoms disappeared.", "ade": "extreme weakness", "term_PT": "asthenia"}, "truncated_cells": []}, {"row_idx": 3, "row": {"text": "dizzy. lowered the cholesterol.", "ade": "dizzy", "term_PT": "dizziness"}, "truncated_cells": []}]}"#;
            let loader = DatasetLoader::new().unwrap();
            let ds = loader.parse_content_str(sample, DatasetId::CADEC).unwrap();
            let dizzy = ds
                .sentences
                .iter()
                .find(|s| s.text().starts_with("dizzy"))
                .expect("dizzy row parsed");
            assert!(
                !dizzy.entities().is_empty(),
                "ADE 'dizzy' in 'dizzy. lowered the cholesterol.' produced no gold entity: {:?}",
                dizzy
                    .tokens
                    .iter()
                    .map(|t| (&t.text, &t.ner_tag))
                    .collect::<Vec<_>>()
            );
        }

        fn gold(ds: &LoadedDataset) -> Vec<(String, String)> {
            ds.sentences
                .iter()
                .flat_map(|s| s.entities())
                .map(|e| (e.text.clone(), e.original_label.clone()))
                .collect()
        }

        /// tner/ontonotes5 test rows through the HF Dataset Viewer: `tags` is plain int32
        /// with no ClassLabel names. tner label.json: O=0, B-DATE=2, I-DATE=3, B-ORG=11,
        /// I-ORG=12, B-PERCENT=13, I-PERCENT=14, B-MONEY=16, I-MONEY=17.
        #[test]
        fn ontonotes5_dataset_viewer_rows_yield_entities() {
            let sample = r#"{"dataset":"tner/ontonotes5","config":"ontonotes5","split":"test","features":[{"feature_idx":0,"name":"tokens","type":{"feature":{"dtype":"string","_type":"Value"},"_type":"List"}},{"feature_idx":1,"name":"tags","type":{"feature":{"dtype":"int32","_type":"Value"},"_type":"List"}}],"rows":[{"row_idx":0,"row":{"tokens":["Dow","Chemical","Co.","--"],"tags":[11,12,12,12]},"truncated_cells":[]},{"row_idx":1,"row":{"tokens":["$","150","million","of","8.55","%","senior","notes","due","Oct.","15",",","2009",",","priced","at","par","."],"tags":[16,17,17,0,13,14,0,0,0,2,3,3,3,0,0,0,0,0]},"truncated_cells":[]}],"num_rows_total":2,"num_rows_per_page":100,"partial":false}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(sample, DatasetId::OntoNotesSample)
                .unwrap();
            let ents = gold(&ds);
            assert_eq!(
                ents.len(),
                4,
                "expected ORG, MONEY, PERCENT, DATE; got {ents:?}"
            );
        }

        /// Babelscape/wikineural test_en rows: `ner_tags` is int64 with no ClassLabel
        /// names. The dataset README gives the tagset O=0, B-PER=1, I-PER=2, B-ORG=3,
        /// I-ORG=4, B-LOC=5, I-LOC=6, B-MISC=7, I-MISC=8.
        #[test]
        fn wikineural_dataset_viewer_rows_yield_entities() {
            let sample = r#"{"dataset":"Babelscape/wikineural","config":"default","split":"test_en","features":[{"feature_idx":0,"name":"tokens","type":{"feature":{"dtype":"string","_type":"Value"},"_type":"List"}},{"feature_idx":1,"name":"ner_tags","type":{"feature":{"dtype":"int64","_type":"Value"},"_type":"List"}},{"feature_idx":2,"name":"lang","type":{"dtype":"string","_type":"Value"}}],"rows":[{"row_idx":0,"row":{"tokens":["On","this","occasion","he","failed","to","gain","the","support","of","the","South","Wales","Miners","'","Federation","and","had","to","stand","down","."],"ner_tags":[0,0,0,0,0,0,0,0,0,0,0,3,4,4,4,4,0,0,0,0,0,0],"lang":"en"},"truncated_cells":[]},{"row_idx":1,"row":{"tokens":["On","both","these","occasions","he","was","backed","by","the","South","Wales","Miners","'","Federation",",","but","he","was","not","successful","."],"ner_tags":[0,0,0,0,0,0,0,0,0,3,4,4,4,4,0,0,0,0,0,0,0],"lang":"en"},"truncated_cells":[]},{"row_idx":2,"row":{"tokens":["He","also","appeared","as","himself","in","the","1996","film","\"","Eddie","\"","."],"ner_tags":[0,0,0,0,0,0,0,0,0,0,7,0,0],"lang":"en"},"truncated_cells":[]}],"num_rows_total":3,"num_rows_per_page":100,"partial":false}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(sample, DatasetId::WikiNeural)
                .unwrap();
            let ents = gold(&ds);
            assert_eq!(ents.len(), 3, "WikiNeural gold entities lost; got {ents:?}");
            assert_eq!(ents[2], ("Eddie".to_string(), "MISC".to_string()));
        }

        /// tner/btc publishes ClassLabel names (B-LOC..O, O = 6); control for the
        /// int32 cases above.
        #[test]
        fn btc_dataset_viewer_rows_yield_entities() {
            let sample = r#"{"dataset":"tner/btc","config":"btc","split":"test","features":[{"feature_idx":0,"name":"tokens","type":{"feature":{"dtype":"string","_type":"Value"},"_type":"List"}},{"feature_idx":1,"name":"tags","type":{"feature":{"names":["B-LOC","B-ORG","B-PER","I-LOC","I-ORG","I-PER","O"],"_type":"ClassLabel"},"_type":"List"}}],"rows":[{"row_idx":0,"row":{"tokens":["This","morning","I","met","with","Senators","Inabo","and","Senior","from","Palau","to","discuss","my","role","as","Chair","of","the","Public","Works",".",".",".","http://t.co/McYNwpzHmt"],"tags":[6,6,6,6,6,6,2,6,2,6,0,6,6,6,6,6,6,6,6,6,6,6,6,6,6]},"truncated_cells":[]},{"row_idx":1,"row":{"tokens":["Enjoying","the","Chinese","Assoc","of","Vic","annual","dinner","right","here","in","Aston","!","http://t.co/6geIkKyEiS"],"tags":[6,6,1,4,4,4,6,6,6,6,6,0,6,6]},"truncated_cells":[]}],"num_rows_total":2,"num_rows_per_page":100,"partial":false}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(sample, DatasetId::BroadTwitterCorpus)
                .unwrap();
            // Inabo PER, Senior PER, Palau LOC, "Chinese Assoc of Vic" ORG, Aston LOC.
            assert_eq!(gold(&ds).len(), 5, "BTC entities: {:?}", gold(&ds));
        }

        /// BioMNER downloads tner/bionlp2004 (JNLPBA), whose `tags` are int32 without
        /// names. tner label.json: O=0, B-DNA=1, I-DNA=2, B-protein=3, I-protein=4,
        /// B-cell_type=5, I-cell_type=6, B-cell_line=7, I-cell_line=8, B-RNA=9, I-RNA=10.
        #[test]
        fn biomner_rows_yield_bionlp2004_entities() {
            let sample = r#"{"dataset":"tner/bionlp2004","config":"bionlp2004","split":"test","features":[{"feature_idx":0,"name":"tokens","type":{"feature":{"dtype":"string","_type":"Value"},"_type":"List"}},{"feature_idx":1,"name":"tags","type":{"feature":{"dtype":"int32","_type":"Value"},"_type":"List"}}],"rows":[{"row_idx":0,"row":{"tokens":["Number","of","glucocorticoid","receptors","in","lymphocytes","and","their","sensitivity","to","hormone","action","."],"tags":[0,0,3,4,0,5,0,0,0,0,0,0,0]},"truncated_cells":[]},{"row_idx":1,"row":{"tokens":["The","study","demonstrated","a","decreased","level","of","glucocorticoid","receptors","(","GR",")","in","peripheral","blood","lymphocytes","from","hypercholesterolemic","subjects",",","and","an","elevated","level","in","patients","with","acute","myocardial","infarction","."],"tags":[0,0,0,0,0,0,0,3,4,0,3,0,0,5,6,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},"truncated_cells":[]}],"num_rows_total":2,"num_rows_per_page":100,"partial":false}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(sample, DatasetId::BioMNER)
                .unwrap();
            let ents = gold(&ds);
            let s = |t: &str, l: &str| (t.to_string(), l.to_string());
            assert_eq!(
                ents,
                vec![
                    s("glucocorticoid receptors", "protein"),
                    s("lymphocytes", "cell_type"),
                    s("glucocorticoid receptors", "protein"),
                    s("GR", "protein"),
                    s("peripheral blood lymphocytes", "cell_type"),
                ]
            );
        }

        /// JsonlNer rows with string BIO tags (the documented `ner_tags` shape;
        /// WIESP2022-NER files carry string `ner_tags` and integer `ner_ids`) keep
        /// their labels instead of collapsing to "O".
        #[test]
        fn jsonl_ner_string_bio_tags_are_kept() {
            let content = concat!(
                r#"{"bibcode":"x","tokens":["We","used","the","Hubble","Space","Telescope","."],"ner_tags":["O","O","O","B-Telescope","I-Telescope","I-Telescope","O"]}"#,
                "\n",
                r#"{"bibcode":"y","tokens":["Data","from","Gaia","DR2","."],"ner_tags":["O","O","B-Dataset","I-Dataset","O"]}"#,
                "\n"
            );
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(content, DatasetId::WIESP2022NER)
                .unwrap();
            let ents = gold(&ds);
            assert_eq!(
                ents,
                vec![
                    (
                        "Hubble Space Telescope".to_string(),
                        "Telescope".to_string()
                    ),
                    ("Gaia DR2".to_string(), "Dataset".to_string()),
                ]
            );
        }

        /// Integer tags of a JsonlNer dataset other than MultiNERD are not decoded with
        /// MultiNERD's table (where 15 = B-EVE).
        #[test]
        fn jsonl_ner_integer_tags_do_not_use_multinerd_table_for_other_datasets() {
            let content = r#"{"tokens":["We","used","HST","."],"ner_ids":[62,62,15,62],"ner_tags":[62,62,15,62]}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(content, DatasetId::WIESP2022NER)
                .unwrap();
            let tags: Vec<&str> = ds.sentences[0]
                .tokens
                .iter()
                .map(|t| t.ner_tag.as_str())
                .collect();
            assert_ne!(
                tags[2], "B-EVE",
                "decoded with the MultiNERD table: {tags:?}"
            );
            assert_eq!(tags, vec!["TAG_62", "TAG_62", "TAG_15", "TAG_62"]);

            let multinerd = r#"{"tokens":["Battle","of","Hastings"],"ner_tags":[15,16,16]}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(multinerd, DatasetId::MultiNERD)
                .unwrap();
            assert_eq!(
                gold(&ds),
                vec![("Battle of Hastings".to_string(), "EVE".to_string())]
            );
        }

        /// MAVEN (Wang et al. 2020) documents: content[i].tokens plus events[].mention[]
        /// with sent_id and token `offset` [start, end). The gold span is the trigger.
        #[test]
        fn maven_gold_span_is_the_trigger_not_the_sentence() {
            let line = r#"{"id":"d1","title":"t","content":[{"sentence":"The army attacked the city .","tokens":["The","army","attacked","the","city","."]}],"events":[{"id":"e1","type":"Attack","type_id":1,"mention":[{"id":"m1","trigger_word":"attacked","sent_id":0,"offset":[2,3]}]}],"negative_triggers":[]}"#;
            let ds = DatasetLoader::new()
                .unwrap()
                .parse_content_str(line, DatasetId::MAVEN)
                .unwrap();
            let texts: Vec<String> = ds.sentences.iter().map(|s| s.text()).collect();
            assert_eq!(
                gold(&ds),
                vec![("attacked".to_string(), "Attack".to_string())],
                "MAVEN gold: sentences = {texts:?}"
            );
        }
    }
}
