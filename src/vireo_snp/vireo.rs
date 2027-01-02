//! Donor deconvolution for multiplexed scRNA-seq data (Vireo).
//!
//! This module provides the main entry point for fitting the Vireo SNP model:
//! a fluent builder ([`FitBuilder`]) for the public Rust API, a result
//! type ([`FitResult`]), and an optional command-line interface gated
//! behind the `cli` feature. The implementation is a translation of the
//! original Python `vireoSNP` package by Yuanhua Huang.

use crate::vireo_snp::plot::base_plot;
use crate::vireo_snp::utils::io_utils;
use crate::vireo_snp::utils::vcf_utils;
use crate::vireo_snp::utils::vireo_base;
use crate::vireo_snp::utils::vireo_wrap::{self, VireoWrapResult};
use ndarray::Axis;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// Check regular-file destinations before replacing any existing files.
pub(crate) fn check_output_paths(inputs: &[PathBuf], outputs: &[PathBuf]) -> std::io::Result<()> {
    for (i, dst) in outputs.iter().enumerate() {
        if outputs[..i].contains(dst) {
            return Err(std::io::Error::other(format!(
                "duplicate output {}",
                dst.display()
            )));
        }
        match dst.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
            Ok(meta) if !meta.is_file() => {
                return Err(std::io::Error::other(format!(
                    "not a regular output file: {}",
                    dst.display()
                )))
            }
            Ok(_) => {}
        }
        for other in inputs.iter().chain(&outputs[..i]) {
            if other.try_exists()? && same_file::is_same_file(dst, other)? {
                return Err(std::io::Error::other(format!(
                    "conflicting paths: {} and {}",
                    dst.display(),
                    other.display()
                )));
            }
        }
    }
    Ok(())
}

/// Identity pass-through used as a placeholder hook for progress reporting,
/// mirroring the Python `show_progress` helper.
pub fn show_progress<T>(rv: T) -> T {
    rv
}

/// Convenience `Result` alias whose error variant is [`VireoError`].
pub type Result<T> = std::result::Result<T, VireoError>;

/// Errors that can be produced while loading inputs, fitting the model, or
/// writing Vireo outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VireoError {
    MissingCellData,
    MissingDonorConfig,
    CreateOutputDirFailed(String),
    ReadCellSnpFailed(String),
    ReadVartrixFailed(String),
    ReadCellVcfFailed(String),
    ReadCellVcfGenoInfoFailed(String),
    ReadDonorVcfFailed(String),
    VariantMatchFailed,
    MissingGenotypeTag(String),
    ParseDonorGenotypeFailed(String),
    MissingLayer(&'static str),
    InvalidCellRange(String),
    ModelFitFailed,
    DonorOutputFailed(String),
    DonorVcfOutputFailed(String),
    FitFailed,
    OutputFailed(String),
    /// The cell data holds no variants.
    NoVariants,
    /// Donors were given, but the cell data does not say which variants it has.
    MissingVariantInfo,
    /// No variant is in both the cell data and the donor VCF.
    NoMatchingVariants,
    PlotFailed(String),
    CliMissingValue(String),
    CliInvalidValue {
        option: String,
        value: String,
    },
    CliUnknownOption(String),
}

impl fmt::Display for VireoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VireoError::MissingCellData => write!(f, "cellSNP data path is required"),
            VireoError::MissingDonorConfig => {
                write!(f, "either a donor VCF or a donor count is required")
            }
            VireoError::CreateOutputDirFailed(path) => {
                write!(f, "failed to create output directory {path}")
            }
            VireoError::ReadCellSnpFailed(path) => {
                write!(f, "failed to read cellSNP directory {path}")
            }
            VireoError::ReadVartrixFailed(path) => {
                write!(f, "failed to read vartrix inputs {path}")
            }
            VireoError::ReadCellVcfFailed(path) => write!(f, "failed to read cell VCF {path}"),
            VireoError::ReadCellVcfGenoInfoFailed(path) => {
                write!(f, "failed to materialize AD/DP layers from cell VCF {path}")
            }
            VireoError::ReadDonorVcfFailed(path) => write!(f, "failed to read donor VCF {path}"),
            VireoError::VariantMatchFailed => write!(f, "failed to match cell and donor variants"),
            VireoError::MissingGenotypeTag(tag) => {
                write!(
                    f,
                    "donor VCF is missing genotype tag {tag}; try another tag, e.g. GT"
                )
            }
            VireoError::ParseDonorGenotypeFailed(tag) => {
                write!(f, "failed to parse donor genotype tag {tag}")
            }
            VireoError::MissingLayer(layer) => write!(f, "cell data is missing {layer} layer"),
            VireoError::InvalidCellRange(range) => write!(f, "invalid cell range {range}"),
            VireoError::ModelFitFailed => write!(f, "vireo model fit failed"),
            VireoError::DonorOutputFailed(path) => {
                write!(f, "failed to write donor assignment outputs to {path}")
            }
            VireoError::DonorVcfOutputFailed(path) => {
                write!(f, "failed to write donor genotype VCF to {path}")
            }
            VireoError::FitFailed => write!(f, "vireo fit failed"),
            VireoError::OutputFailed(path) => write!(f, "failed to write vireo outputs to {path}"),
            VireoError::NoVariants => write!(f, "cell data does not contain any variants"),
            VireoError::MissingVariantInfo => write!(
                f,
                "no variant information is loaded; give base.vcf.gz as the fourth vartrix file"
            ),
            VireoError::NoMatchingVariants => {
                write!(f, "no matching variants between cell data and donor VCF")
            }
            VireoError::PlotFailed(path) => write!(f, "failed to write plots to {path}"),
            VireoError::CliMissingValue(option) => {
                write!(f, "missing value for command-line option {option}")
            }
            VireoError::CliInvalidValue { option, value } => {
                write!(f, "invalid value {value} for command-line option {option}")
            }
            VireoError::CliUnknownOption(option) => {
                write!(f, "unknown command-line option {option}")
            }
        }
    }
}

impl std::error::Error for VireoError {}

/// Alias for [`VireoSnpBuilder`] used as the entry point of the fluent fit API.
pub type FitBuilder = VireoSnpBuilder;
/// Alias for [`VireoSnpResult`] returned from [`VireoSnpBuilder::run`].
pub type FitResult = VireoSnpResult;

/// Begin building a Vireo fit from the given cell data path (a cellSNP folder
/// or VCF file). Equivalent to `VireoSnpBuilder::new().cell_data(...)`.
pub fn fit(cell_data: impl Into<String>) -> FitBuilder {
    VireoSnpBuilder::new().cell_data(cell_data)
}

/// Preserve input names and skip generated identifiers already in use.
fn complete_donor_names(names: &mut Vec<String>, n: usize) -> Result<()> {
    let used = names.iter().collect::<std::collections::HashSet<_>>();
    if used.len() != names.len() || names.len() > n {
        return Err(VireoError::ModelFitFailed);
    }
    let generated = (names.len()..)
        .map(|i| format!("donor{i}"))
        .filter(|name| !used.contains(name))
        .take(n - names.len())
        .collect::<Vec<_>>();
    names.extend(generated);
    Ok(())
}

/// Restrict the cells in `cell_dat` to the half-open range `[start, end)`,
/// subsetting both the sample list and every count layer in place.
fn subset_cell_range(cell_dat: &mut io_utils::CellData, start: usize, end: usize) -> Result<()> {
    if start >= end {
        return Err(VireoError::InvalidCellRange(format!("{start}-{end}")));
    }
    if !cell_dat.samples.is_empty() {
        if end > cell_dat.samples.len() {
            return Err(VireoError::InvalidCellRange(format!("{start}-{end}")));
        }
        cell_dat.samples = cell_dat.samples[start..end].to_vec();
    }
    for mat in cell_dat.layers.values_mut() {
        *mat = mat
            .select_columns(start..end)
            .ok_or_else(|| VireoError::InvalidCellRange(format!("{start}-{end}")))?;
    }
    Ok(())
}

/// Builder for a Vireo SNP demultiplexing run.
///
/// The fields mirror the command-line options exposed by the original Python
/// `vireo` CLI. Use [`VireoSnpBuilder::new`] (or [`fit`]) together with the
/// chainable setter methods, then call [`VireoSnpBuilder::run`] to execute
/// the model.
#[derive(Clone, Debug)]
pub struct VireoSnpBuilder {
    pub cell_data: Option<String>,
    pub vartrix_data: Option<String>,
    pub donor_file: Option<String>,
    pub n_donor: Option<i64>,
    pub out_dir: Option<String>,
    pub cell_range: Option<(usize, usize)>,
    pub geno_tag: String,
    pub no_doublet: bool,
    pub n_init: i64,
    pub n_extra_donor: i64,
    pub extra_donor_mode: String,
    pub force_learn_gt: bool,
    pub ase_mode: bool,
    pub check_ambient: bool,
    pub nproc: usize,
    pub rand_seed: Option<u64>,
    pub write_outputs: bool,
    pub no_plot: bool,
}

/// Output of a successful Vireo fit: the raw model result together with the
/// donor/cell labels and per-cell variant counts needed to write reports.
#[derive(Clone, Debug, PartialEq)]
pub struct VireoSnpResult {
    pub result: VireoWrapResult,
    pub donor_names: Vec<String>,
    pub cell_names: Vec<String>,
    pub n_vars: Vec<f64>,
    pub out_dir: Option<String>,
}

impl Default for VireoSnpBuilder {
    fn default() -> Self {
        Self {
            cell_data: None,
            vartrix_data: None,
            donor_file: None,
            n_donor: None,
            out_dir: None,
            cell_range: None,
            geno_tag: "PL".to_string(),
            no_doublet: false,
            n_init: 50,
            n_extra_donor: 0,
            extra_donor_mode: "distance".to_string(),
            force_learn_gt: false,
            ase_mode: false,
            check_ambient: false,
            nproc: 1,
            rand_seed: None,
            write_outputs: false,
            no_plot: false,
        }
    }
}

impl VireoSnpBuilder {
    /// Create a new builder with default options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the cell genotype input: a cellSNP folder or a VCF file containing
    /// AD/DP information. Maps to the Python `--cellData/-c` option.
    pub fn cell_data(mut self, path: impl Into<String>) -> Self {
        self.cell_data = Some(path.into());
        self
    }

    /// Provide cell genotypes as comma-separated vartrix outputs
    /// (`alt.mtx,ref.mtx,barcodes.tsv[,SNPs.vcf.gz]`). When set, this takes
    /// precedence over [`cell_data`](Self::cell_data).
    pub fn vartrix_data(mut self, files: impl Into<String>) -> Self {
        self.vartrix_data = Some(files.into());
        self
    }

    /// Path to a donor genotype VCF. The donor VCF should already be filtered
    /// by sample and region (e.g. with `bcftools -s` / `-R`).
    pub fn donor_file(mut self, path: impl Into<String>) -> Self {
        self.donor_file = Some(path.into());
        self
    }

    /// Alias for [`donor_file`](Self::donor_file) that reads more naturally
    /// in user-facing code.
    pub fn with_donors(self, path: impl Into<String>) -> Self {
        self.donor_file(path)
    }

    /// Number of donors to demultiplex into. May exceed the number of donors
    /// in `donor_file`, in which case extra donor genotypes are learned.
    pub fn n_donor(mut self, value: i64) -> Self {
        self.n_donor = Some(value);
        self
    }

    /// Alias for [`n_donor`](Self::n_donor).
    pub fn infer_donors(self, value: i64) -> Self {
        self.n_donor(value)
    }

    /// Directory to write outputs into. Setting this also enables output
    /// writing ([`write_outputs`](Self::write_outputs)).
    pub fn out_dir(mut self, path: impl Into<String>) -> Self {
        self.out_dir = Some(path.into());
        self.write_outputs = true;
        self
    }

    /// FORMAT tag to read donor genotypes from (e.g. `GT`, `GP`, `PL`).
    /// Defaults to `PL`.
    pub fn geno_tag(mut self, value: impl Into<String>) -> Self {
        self.geno_tag = value.into();
        self
    }

    /// Restrict processing to the half-open cell index range `[start, end)`.
    pub fn cell_range(mut self, start: usize, end: usize) -> Self {
        self.cell_range = Some((start, end));
        self
    }

    /// Alias for [`geno_tag`](Self::geno_tag).
    pub fn genotype_tag(self, value: impl Into<String>) -> Self {
        self.geno_tag(value)
    }

    /// If `true`, skip doublet detection.
    pub fn no_doublet(mut self, value: bool) -> Self {
        self.no_doublet = value;
        self
    }

    /// Convenience setter expressed positively: enable (`true`) or disable
    /// (`false`) doublet checking.
    pub fn doublets(mut self, value: bool) -> Self {
        self.no_doublet = !value;
        self
    }

    /// If `true`, treat any donor genotypes from the donor VCF as a prior
    /// only and re-learn them. Equivalent to `--forceLearnGT`.
    pub fn learn_genotypes(mut self, value: bool) -> Self {
        self.force_learn_gt = value;
        self
    }

    /// Number of random initialisations used when genotypes need to be
    /// learned. Defaults to 50.
    pub fn n_init(mut self, value: i64) -> Self {
        self.n_init = value;
        self
    }

    /// Number of extra donors to seed during pre-clustering when learning
    /// genotypes. The default of 0 disables extra donors.
    pub fn extra_donor(mut self, value: i64) -> Self {
        self.n_extra_donor = value;
        self
    }

    /// Strategy for searching among extra donors: `"size"` (n_cell per donor)
    /// or `"distance"` (GT distance between donors). Defaults to `"distance"`.
    pub fn extra_donor_mode(mut self, value: impl Into<String>) -> Self {
        self.extra_donor_mode = value.into();
        self
    }

    /// If `true`, treat donor GT as a prior only and re-learn the donor
    /// genotypes during fitting.
    pub fn force_learn_gt(mut self, value: bool) -> Self {
        self.force_learn_gt = value;
        self
    }

    /// Enable SNP-specific allelic ratios (ASE mode).
    pub fn ase_mode(mut self, value: bool) -> Self {
        self.ase_mode = value;
        self
    }

    /// Enable detection of ambient RNAs in each cell (under development).
    pub fn check_ambient(mut self, value: bool) -> Self {
        self.check_ambient = value;
        self
    }

    /// Number of subprocesses for computing; trades memory for speed. Values
    /// below 1 are clamped to 1.
    pub fn nproc(mut self, value: usize) -> Self {
        self.nproc = value.max(1);
        self
    }

    /// Seed for random initialisation.
    pub fn rand_seed(mut self, value: u64) -> Self {
        self.rand_seed = Some(value);
        self
    }

    /// Alias for [`rand_seed`](Self::rand_seed).
    pub fn seed(self, value: u64) -> Self {
        self.rand_seed(value)
    }

    /// Whether to write outputs to disk. When [`out_dir`](Self::out_dir) is
    /// set this is enabled automatically.
    pub fn write_outputs(mut self, value: bool) -> Self {
        self.write_outputs = value;
        self
    }

    /// If `true`, suppress GT-distance plotting.
    pub fn no_plot(mut self, value: bool) -> Self {
        self.no_plot = value;
        self
    }

    fn validate_options(&self) -> Result<()> {
        let invalid = |option: &str, value: String| VireoError::CliInvalidValue {
            option: option.into(),
            value,
        };
        let fits = |n: i64| {
            usize::try_from(n).is_ok_and(|n| std::alloc::Layout::array::<String>(n).is_ok())
        };
        if let Some(n) = self.n_donor {
            if n <= 0 || !fits(n) {
                return Err(invalid("--nDonor", n.to_string()));
            }
        }
        if self.n_init <= 0 || !fits(self.n_init) {
            return Err(invalid("--nInit", self.n_init.to_string()));
        }
        if self.n_extra_donor < 0 || !fits(self.n_extra_donor) {
            return Err(invalid("--extraDonor", self.n_extra_donor.to_string()));
        }
        if self.nproc == 0 {
            return Err(invalid("--nproc", "0".into()));
        }
        if !matches!(self.extra_donor_mode.as_str(), "distance" | "size") {
            return Err(invalid("--extraDonorMode", self.extra_donor_mode.clone()));
        }
        if let Some((start, end)) = self.cell_range {
            if start >= end {
                return Err(VireoError::InvalidCellRange(format!("{start}-{end}")));
            }
        }
        Ok(())
    }

    /// Run the fit, returning `Some(result)` on success or `None` on failure.
    /// Use [`run`](Self::run) when an explicit error is needed.
    pub fn fit(self) -> Option<VireoSnpResult> {
        self.run().ok()
    }

    /// Execute the configured Vireo SNP fit.
    ///
    /// Loads cell genotype data (cellSNP folder, VCF, or vartrix outputs),
    /// optionally subsets cells, matches against donor genotypes if provided,
    /// runs the Vireo model, and (when an output directory is configured)
    /// writes donor assignments, a GT plot, and the inferred donor VCF.
    pub fn run(mut self) -> Result<FitResult> {
        self.validate_options()?;
        let input_path = self
            .vartrix_data
            .as_deref()
            .and_then(|v| v.split(',').next())
            .or(self.cell_data.as_deref())
            .filter(|p| !p.is_empty())
            .ok_or(VireoError::MissingCellData)?;
        let out_dir = if self.write_outputs {
            let path = self.out_dir.clone().unwrap_or_else(|| {
                Path::new(input_path)
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join("vireo")
                    .to_string_lossy()
                    .into_owned()
            });
            if path.is_empty() {
                return Err(VireoError::CreateOutputDirFailed(path));
            }
            Some(path)
        } else {
            None
        };
        let mut inputs: Vec<PathBuf> = if let Some(files) = &self.vartrix_data {
            files
                .split(',')
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .collect()
        } else if Path::new(input_path).is_dir() {
            [
                "cellSNP.base.vcf.gz",
                "cellSNP.base.vcf",
                "cellSNP.samples.tsv",
                "cellSNP.tag.AD.mtx",
                "cellSNP.tag.DP.mtx",
            ]
            .iter()
            .map(|name| Path::new(input_path).join(name))
            .collect()
        } else {
            vec![PathBuf::from(input_path)]
        };
        inputs.extend(self.donor_file.as_ref().map(PathBuf::from));
        let mut cell_dat = if let Some(vartrix_data) = &self.vartrix_data {
            let mut files: Vec<&str> = vartrix_data.split(',').collect();
            if files.len() == 3 {
                files.push("");
            }
            if files.len() != 4 {
                return Err(VireoError::ReadVartrixFailed(vartrix_data.clone()));
            }
            let vcf_file = if files[3].is_empty() {
                None
            } else {
                Some(files[3])
            };
            io_utils::read_vartrix(files[0], files[1], files[2], vcf_file)
                .ok_or_else(|| VireoError::ReadVartrixFailed(vartrix_data.clone()))?
        } else if let Some(cell_data_path) = &self.cell_data {
            if Path::new(cell_data_path).is_dir() {
                io_utils::read_cellSNP(cell_data_path, None)
                    .ok_or_else(|| VireoError::ReadCellSnpFailed(cell_data_path.clone()))?
            } else {
                let cell_vcf = vcf_utils::load_VCF(cell_data_path, true, true, true, None)
                    .ok_or_else(|| VireoError::ReadCellVcfFailed(cell_data_path.clone()))?;
                let layers = match &cell_vcf.geno_info {
                    Some(value) => {
                        let keys = ["AD".to_string(), "DP".to_string()];
                        vcf_utils::read_sparse_GeneINFO(value, Some(&keys), None).ok_or_else(
                            || VireoError::ReadCellVcfGenoInfoFailed(cell_data_path.clone()),
                        )?
                    }
                    _ => {
                        return Err(VireoError::ReadCellVcfGenoInfoFailed(
                            cell_data_path.clone(),
                        ))
                    }
                };
                io_utils::CellData {
                    variants: cell_vcf.variants,
                    fixed_info: cell_vcf.fixed_info,
                    contigs: cell_vcf.contigs,
                    comments: cell_vcf.comments,
                    samples: cell_vcf.samples,
                    layers,
                }
            }
        } else {
            return Err(VireoError::MissingCellData);
        };
        if let Some((start, end)) = self.cell_range {
            subset_cell_range(&mut cell_dat, start, end)?;
        }
        let n_var = cell_dat
            .layers
            .get("AD")
            .ok_or(VireoError::MissingLayer("AD"))?
            .nrows();
        if n_var == 0 {
            return Err(VireoError::NoVariants);
        }
        let mut donor_gpb = None;
        let mut donor_names_in = None;
        let mut learn_gt = true;
        if let Some(donor_file) = self.donor_file {
            if cell_dat.variants.is_empty() {
                return Err(VireoError::MissingVariantInfo);
            }
            let geno_tags = [self.geno_tag.clone()];
            let donor_vcf = vcf_utils::load_VCF(&donor_file, true, true, false, Some(&geno_tags))
                .ok_or_else(|| VireoError::ReadDonorVcfFailed(donor_file.clone()))?;
            // As the original: at least a tenth of the variants must have the tag.
            let n_tagged = donor_vcf.n_snp_tagged.first().copied().unwrap_or(0);
            if (n_tagged as f64) < 0.1 * donor_vcf.variants.len() as f64 {
                return Err(VireoError::MissingGenotypeTag(self.geno_tag.clone()));
            }
            let (cell_matched, donor_vcf) = io_utils::match_donor_VCF(cell_dat, donor_vcf)
                .ok_or(VireoError::VariantMatchFailed)?;
            cell_dat = cell_matched;
            if cell_dat.variants.is_empty() {
                return Err(VireoError::NoMatchingVariants);
            }
            let geno = match &donor_vcf.geno_info {
                Some(m) => m
                    .string_matrices
                    .get(&self.geno_tag)
                    .ok_or_else(|| VireoError::MissingGenotypeTag(self.geno_tag.clone()))?
                    .clone(),
                _ => return Err(VireoError::MissingGenotypeTag(self.geno_tag.clone())),
            };
            let donor_gpb_arr = vcf_utils::parse_donor_GPb(&geno, &self.geno_tag, 0.0)
                .ok_or_else(|| VireoError::ParseDonorGenotypeFailed(self.geno_tag.clone()))?;
            let donor_count = donor_gpb_arr.shape()[1] as i64;
            if donor_count == 0
                || donor_gpb_arr.shape()[1] != donor_vcf.samples.len()
                || donor_gpb_arr.shape()[0] != cell_dat.variants.len()
            {
                return Err(VireoError::ReadDonorVcfFailed(donor_file));
            }
            donor_gpb = Some(donor_gpb_arr);
            donor_names_in = Some(donor_vcf.samples);
            learn_gt = *self.n_donor.get_or_insert(donor_count) > donor_count;
        }
        learn_gt |= self.force_learn_gt;
        let n_donor = self.n_donor.ok_or(VireoError::MissingDonorConfig)? as usize;
        let n_extra_donor = if learn_gt { self.n_extra_donor } else { 0 };
        let n_init = if learn_gt { self.n_init } else { 1 };
        let mut take_layer = |name| {
            let layer = cell_dat.layers.remove(name);
            layer.ok_or(VireoError::MissingLayer(name))
        };
        let ad_arr = take_layer("AD")?;
        let dp_arr = take_layer("DP")?;
        let n_vars_vec: Vec<f64> = dp_arr.column_nnz().into_iter().map(|n| n as f64).collect();
        let res = vireo_wrap::vireo_wrap(
            &ad_arr,
            &dp_arr,
            donor_gpb.as_ref(),
            Some(n_donor),
            learn_gt,
            n_init as usize,
            self.rand_seed,
            !self.no_doublet,
            20,
            3,
            n_extra_donor as usize,
            Some(&self.extra_donor_mode),
            self.check_ambient,
            self.nproc,
            self.ase_mode,
            false,
            3,
        )
        .ok_or(VireoError::ModelFitFailed)?;
        // Name the fitted donors only after the wrapper has checked the requested dimensions.
        let mut donor_names = donor_names_in.clone().unwrap_or_default();
        if let Some(gpb) = &donor_gpb {
            if n_donor < gpb.shape()[1] {
                let (_, idx, _) = vireo_base::optimal_match(
                    &vireo_wrap::flatten_gt_by_donor(&res.gt_prob),
                    &vireo_wrap::flatten_gt_by_donor(gpb),
                    Some(1),
                    false,
                )
                .ok_or(VireoError::ModelFitFailed)?;
                donor_names = idx
                    .iter()
                    .map(|&i| donor_names.get(i).cloned())
                    .collect::<Option<_>>()
                    .ok_or(VireoError::ModelFitFailed)?;
            }
        }
        complete_donor_names(&mut donor_names, n_donor)?;
        let cell_names = if cell_dat.samples.is_empty() {
            (0..dp_arr.ncols()).map(|i| format!("cell{i}")).collect()
        } else {
            cell_dat.samples.clone()
        };
        if let Some(out_dir) = &out_dir {
            let dir = Path::new(out_dir);
            let mut outputs = [
                "_log.txt",
                "summary.tsv",
                "donor_ids.tsv",
                "prob_singlet.tsv.gz",
                "prob_doublet.tsv.gz",
            ]
            .iter()
            .map(|file| dir.join(file))
            .collect::<Vec<_>>();
            if res.ambient_psi.is_some() {
                outputs.push(dir.join("prop_ambient.tsv"));
            }
            if learn_gt && !cell_dat.variants.is_empty() {
                outputs.push(dir.join("GT_donors.vireo.vcf.gz"));
            }
            let covered: Vec<_> =
                if cfg!(feature = "plotting") && !self.no_plot && self.vartrix_data.is_none() {
                    dp_arr
                        .row_sums()
                        .iter()
                        .enumerate()
                        .filter(|(_, &depth)| depth > 3.0 * n_donor as f64)
                        .map(|(i, _)| i)
                        .collect()
                } else {
                    Vec::new()
                };
            if !covered.is_empty() {
                let ext = base_plot::default_plot_format();
                outputs.push(dir.join(format!("fig_GT_distance_estimated.{ext}")));
                if learn_gt && donor_gpb.is_some() {
                    outputs.push(dir.join(format!("fig_GT_distance_input.{ext}")));
                }
            }
            fs::create_dir_all(dir)
                .map_err(|_| VireoError::CreateOutputDirFailed(out_dir.clone()))?;
            check_output_paths(&inputs, &outputs)
                .map_err(|e| VireoError::OutputFailed(format!("{out_dir}: {e}")))?;
            if io_utils::write_donor_id(out_dir, &donor_names, &cell_names, &n_vars_vec, &res)
                .is_none()
            {
                return Err(VireoError::DonorOutputFailed(out_dir.clone()));
            }
            if !covered.is_empty() {
                let donor_gpb_for_plot = donor_gpb
                    .as_ref()
                    .filter(|_| learn_gt)
                    .map(|gpb| gpb.select(Axis(0), &covered));
                let donor_names_in_for_plot = if learn_gt {
                    donor_names_in.as_deref()
                } else {
                    None
                };
                base_plot::plot_GT(
                    out_dir,
                    &res.gt_prob.select(Axis(0), &covered),
                    &donor_names,
                    donor_gpb_for_plot.as_ref(),
                    donor_names_in_for_plot,
                )
                .ok_or_else(|| VireoError::PlotFailed(out_dir.clone()))?;
            }
        }
        if let Some(out_dir) = out_dir
            .as_ref()
            .filter(|_| learn_gt && !cell_dat.variants.is_empty())
        {
            let donor_reads = |counts: &io_utils::CountMatrix| counts.dot(&res.id_prob);
            let geno_info = donor_reads(&ad_arr)
                .zip(donor_reads(&dp_arr))
                .and_then(|(ad, dp)| vcf_utils::GenoINFO_maker(&res.gt_prob, &ad, &dp))
                .ok_or_else(|| VireoError::DonorVcfOutputFailed(out_dir.clone()))?;
            let out_dat = vcf_utils::VcfData {
                variants: cell_dat.variants,
                fixed_info: cell_dat.fixed_info,
                contigs: cell_dat.contigs,
                comments: cell_dat.comments,
                samples: donor_names.clone(),
                geno_info: Some(vcf_utils::VcfGenoInfo {
                    string_matrices: geno_info,
                    ..Default::default()
                }),
                n_snp_tagged: Vec::new(),
            };
            let out_vcf = format!("{out_dir}/GT_donors.vireo.vcf.gz");
            if vcf_utils::write_VCF(&out_vcf, &out_dat, None).is_none() {
                return Err(VireoError::DonorVcfOutputFailed(out_vcf));
            }
        }
        Ok(VireoSnpResult {
            result: res,
            donor_names,
            cell_names,
            n_vars: n_vars_vec,
            out_dir,
        })
    }
}

impl VireoSnpResult {
    /// Write the donor-id assignment tables for this fit into `out_dir`,
    /// creating the directory if it does not already exist.
    pub fn write_outputs(&self, out_dir: impl AsRef<str>) -> Result<()> {
        let out_dir = out_dir.as_ref();
        if out_dir.is_empty() || fs::create_dir_all(out_dir).is_err() {
            return Err(VireoError::OutputFailed(out_dir.to_string()));
        }
        if io_utils::write_donor_id(
            out_dir,
            &self.donor_names,
            &self.cell_names,
            &self.n_vars,
            &self.result,
        )
        .is_none()
        {
            return Err(VireoError::OutputFailed(out_dir.to_string()));
        }
        Ok(())
    }
}

/// Advance `index` past `option` and return the next positional argument,
/// or an error if the value is missing or starts with `-`.
#[cfg(feature = "cli")]
fn cli_value(args: &[String], index: &mut usize, option: &str) -> Result<String> {
    *index += 1;
    let value = args
        .get(*index)
        .ok_or_else(|| VireoError::CliMissingValue(option.to_string()))?;
    if value.is_empty() || value.starts_with('-') {
        return Err(VireoError::CliMissingValue(option.to_string()));
    }
    Ok(value.clone())
}

/// Like [`cli_value`] but additionally parses the value into `T` via
/// [`FromStr`](std::str::FromStr), returning [`VireoError::CliInvalidValue`]
/// on parse failure.
#[cfg(feature = "cli")]
fn parse_cli_value<T>(args: &[String], index: &mut usize, option: &str) -> Result<T>
where
    T: std::str::FromStr,
{
    let value = cli_value(args, index, option)?;
    value.parse::<T>().map_err(|_| VireoError::CliInvalidValue {
        option: option.to_string(),
        value,
    })
}

/// Parse a slice of CLI arguments (typically `env::args().skip(1)`) into a
/// configured [`VireoSnpBuilder`]. Supports the same option names as the
/// original Python `vireo` CLI (e.g. `--cellData`, `--nDonor`, `--outDir`).
#[cfg(feature = "cli")]
pub fn builder_from_cli_args(args: &[String]) -> Result<VireoSnpBuilder> {
    let args = &crate::cli_args::split_equals(args).map_err(VireoError::CliUnknownOption)?[..];
    let mut builder = VireoSnpBuilder::new().write_outputs(true);
    let mut i = 0;
    while i < args.len() {
        let option = args[i].clone();
        match option.as_str() {
            "--cellData" | "-c" => {
                let v = cli_value(args, &mut i, &option)?;
                builder = builder.cell_data(v);
            }
            "--vartrixData" => {
                let v = cli_value(args, &mut i, &option)?;
                builder = builder.vartrix_data(v);
            }
            "--donorFile" | "-d" => {
                let v = cli_value(args, &mut i, &option)?;
                builder = builder.donor_file(v);
            }
            "--nDonor" | "-N" => {
                let v = parse_cli_value::<i64>(args, &mut i, &option)?;
                builder = builder.n_donor(v);
            }
            "--outDir" | "-o" => {
                let v = cli_value(args, &mut i, &option)?;
                builder = builder.out_dir(v);
            }
            "--genoTag" | "-t" => {
                let v = cli_value(args, &mut i, &option)?;
                builder = builder.geno_tag(v);
            }
            "--noDoublet" => builder = builder.no_doublet(true),
            "--noPlot" => builder = builder.no_plot(true),
            "--cellRange" => {
                let value = cli_value(args, &mut i, &option)?;
                let parts: Vec<&str> = value.split('-').collect();
                if parts.len() != 2 {
                    return Err(VireoError::InvalidCellRange(value));
                }
                let start = parts[0]
                    .parse::<usize>()
                    .map_err(|_| VireoError::InvalidCellRange(value.clone()))?;
                let end = parts[1]
                    .parse::<usize>()
                    .map_err(|_| VireoError::InvalidCellRange(value.clone()))?;
                builder = builder.cell_range(start, end);
            }
            "--nInit" | "-M" => {
                let v = parse_cli_value::<i64>(args, &mut i, &option)?;
                builder = builder.n_init(v);
            }
            "--extraDonor" => {
                let v = parse_cli_value::<i64>(args, &mut i, &option)?;
                builder = builder.extra_donor(v);
            }
            "--extraDonorMode" => {
                let v = cli_value(args, &mut i, &option)?;
                builder = builder.extra_donor_mode(v);
            }
            "--forceLearnGT" => builder = builder.force_learn_gt(true),
            "--ASEmode" => builder = builder.ase_mode(true),
            "--callAmbientRNAs" => builder = builder.check_ambient(true),
            "--nproc" | "-p" => {
                let v = parse_cli_value::<usize>(args, &mut i, &option)?;
                if v == 0 {
                    return Err(VireoError::CliInvalidValue {
                        option,
                        value: "0".into(),
                    });
                }
                builder = builder.nproc(v);
            }
            "--randSeed" => {
                let v = parse_cli_value::<u64>(args, &mut i, &option)?;
                builder = builder.rand_seed(v);
            }
            value if value.starts_with('-') => {
                return Err(VireoError::CliUnknownOption(value.to_string()));
            }
            value => {
                return Err(VireoError::CliUnknownOption(value.to_string()));
            }
        }
        i += 1;
    }
    builder.validate_options()?;
    Ok(builder)
}

/// Parse `args`, run the fit and return the underlying wrapper result.
/// Returns `Ok(None)` when no arguments were supplied (matching the Python
/// CLI behaviour of printing usage in that case).
#[cfg(feature = "cli")]
pub fn run_cli(args: &[String]) -> Result<Option<VireoWrapResult>> {
    if args.is_empty() {
        return Ok(None);
    }
    let builder = builder_from_cli_args(args)?;
    Ok(Some(builder.run()?.result))
}

#[cfg(feature = "cli")]
const USAGE: &str = "\
Usage: vireoSNP [options]

  -c, --cellData PATH     cell genotype VCF, or cellSNP output folder
  -N, --nDonor N          number of donors to demultiplex
  -o, --outDir DIR        output directory [default: $cellFilePath/vireo]
      --vartrixData LIST  alt.mtx,ref.mtx,barcodes.tsv[,SNPs.vcf.gz]
  -d, --donorFile FILE    donor genotype VCF
  -t, --genoTag TAG       donor genotype tag: GT, GP or PL [default: PL]
      --noDoublet         do not check for doublets
  -M, --nInit N           random initialisations when learning genotypes [default: 50]
      --extraDonor N      extra donors in the first search [default: 0]
      --extraDonorMode M  size or distance [default: distance]
      --forceLearnGT      use the donor genotypes as prior only
      --ASEmode           one allelic ratio per SNP
      --noPlot            do not plot genotype distances
      --randSeed N        seed for random initialisation
      --cellRange A-B     range of cells to process, e.g. 0-10000 [default: all]
      --callAmbientRNAs   detect ambient RNA in each cell (under development)
  -p, --nproc N           more than 1: run in parallel [default: 1]
  -h, --help              show this help";

/// Command-line entry point of `vireoSNP`. Ends the process with a non-zero
/// status when no arguments were given or the run fails.
#[cfg(feature = "cli")]
pub fn main() {
    crate::cli_args::run_program("vireoSNP", USAGE, |args| {
        run_cli(args).map(|_| ()).map_err(|err| err.to_string())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_model_settings_before_io() {
        for builder in [
            fit("missing").n_donor(-2),
            fit("missing").n_donor(i64::MAX),
            fit("missing").extra_donor(-1),
            fit("missing").n_init(0),
            fit("missing").extra_donor_mode("bad"),
        ] {
            assert!(matches!(
                builder.run(),
                Err(VireoError::CliInvalidValue { .. })
            ));
        }
        assert!(matches!(
            fit("missing").cell_range(1, 1).run(),
            Err(VireoError::InvalidCellRange(_))
        ));
    }
    #[test]
    #[cfg(feature = "cli")]
    fn invalid_numbers_rejected_by_cli() {
        for arg in [
            "--nproc=0",
            "--nDonor=0",
            "--nInit=0",
            "--extraDonor=-1",
            "--cellRange=7-7",
        ] {
            assert!(builder_from_cli_args(&[arg.to_string()]).is_err());
        }
        assert_eq!(fit("test").nproc(0).nproc, 1);
    }
    #[test]
    fn generated_labels_do_not_duplicate_input_names() {
        let mut names = vec!["donor1".to_string()];
        complete_donor_names(&mut names, 3).unwrap();
        assert_eq!(names, ["donor1", "donor2", "donor3"]);
        assert!(complete_donor_names(&mut vec!["x".into(), "x".into()], 2).is_err());
    }
    #[test]
    fn output_preflight_rejects_duplicate_and_input_paths() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("input");
        fs::write(&file, b"original").unwrap();
        let paths = [file.clone()];
        assert!(check_output_paths(&paths, &paths).is_err());
        assert!(check_output_paths(&[], &[file.clone(), file]).is_err());
        assert!(check_output_paths(&[], &[dir.path().to_owned()]).is_err());
    }
    #[test]
    fn disabled_output_skips_directory_creation() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("file");
        fs::write(&file, b"original").unwrap();
        let builder = fit("missing")
            .n_donor(1)
            .out_dir(file.to_str().unwrap())
            .write_outputs(false);
        assert!(matches!(
            builder.run(),
            Err(VireoError::ReadCellVcfFailed(_))
        ));
    }
}
