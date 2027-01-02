//! Utility functions for processing VCF files.
//!
//! Port of `vireoSNP/utils/vcf_utils.py` by Yuanhua Huang (24/06/2019).

use super::io_utils::{valid_field, Output};
use crate::vireo_snp::utils::count_matrix::CountMatrix;
use crate::vireo_snp::utils::vireo_base;
use flate2::read::MultiGzDecoder;
use ndarray::{Array2, Array3};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};

/// Per-sample genotype information parsed from a VCF.
///
/// Holds dense per-tag string vectors (for the sparse layout, one value per
/// non-missing entry), dense per-tag string matrices (variant x sample, for
/// the non-sparse layout), and integer vectors used to describe the sparse
/// CSR layout (`indices`, `indptr`, `shape`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VcfGenoInfo {
    pub string_vecs: BTreeMap<String, Vec<String>>,
    pub string_matrices: BTreeMap<String, Vec<Vec<String>>>,
    pub i64_vecs: BTreeMap<String, Vec<i64>>,
}

/// Full contents of a VCF file as returned by [`load_VCF`].
///
/// Mirrors the dictionary returned by the Python `load_VCF`: variant ids,
/// fixed columns, contig/comment header lines, sample ids, optional genotype
/// information, and per-format-tag tagged-variant counts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VcfData {
    pub variants: Vec<String>,
    pub fixed_info: BTreeMap<String, Vec<String>>,
    pub contigs: Vec<String>,
    pub comments: Vec<String>,
    pub samples: Vec<String>,
    pub geno_info: Option<VcfGenoInfo>,
    pub n_snp_tagged: Vec<i64>,
}

impl VcfGenoInfo {
    fn sparse_shape(&self) -> Option<(usize, usize)> {
        let &[n, m] = self.i64_vecs.get("shape")?.as_slice() else {
            return None;
        };
        let columns = u32::try_from(n).ok()? as usize;
        let rows = u32::try_from(m).ok()? as usize;
        let offsets = self.i64_vecs.get("indptr")?;
        let indices = self.i64_vecs.get("indices")?;
        if offsets.len() != rows.checked_add(1)?
            || offsets.first() != Some(&0)
            || offsets.last().copied()? != indices.len() as i64
            || !offsets.is_sorted()
            || indices.iter().any(|&col| col < 0 || col >= n)
            || self.string_vecs.values().any(|v| v.len() != indices.len())
        {
            return None;
        }
        Some((columns, rows))
    }
}

impl VcfData {
    pub(super) fn valid_shape(&self) -> bool {
        let n = self.variants.len();
        let m = self.samples.len();
        self.fixed_info.values().all(|v| v.len() == n)
            && self.geno_info.as_ref().is_none_or(|g| {
                g.string_matrices
                    .values()
                    .all(|rows| rows.len() == n && rows.iter().all(|row| row.len() == m))
                    && ((g.i64_vecs.is_empty() && g.string_vecs.is_empty())
                        || g.sparse_shape() == Some((m, n)))
            })
    }
}

/// Result of matching donors between two VCF files via [`match_VCF_samples`].
///
/// Contains both the matched-only and full donor-by-donor genotype
/// probability difference matrices together with the donor id labels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VcfSampleMatchResult {
    pub matched_gpb_diff: Array2<f64>,
    pub matched_donors1: Vec<String>,
    pub matched_donors2: Vec<String>,
    pub full_gpb_diff: Array2<f64>,
    pub full_donors1: Vec<String>,
    pub full_donors2: Vec<String>,
    pub matched_n_var: usize,
}

/// Columnar gene annotation table used by [`snp_gene_match`].
///
/// Equivalent to the `pandas.DataFrame` with columns chrom/start/stop/gene in
/// the Python implementation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeneData {
    pub chrom: Vec<String>,
    pub start: Vec<i64>,
    pub stop: Vec<i64>,
    pub gene: Vec<String>,
}

/// Parse per-sample genotype information for every variant in `sample_dat`.
///
/// All variants are required to share the same FORMAT specification (taken
/// from `format_list`, or from the first variant when `None`). When `sparse`
/// is true the result is emitted as a CSR-like sparse layout (`indices`,
/// `indptr`, `shape`); otherwise dense per-tag string matrices are produced.
///
/// Returns the parsed [`VcfGenoInfo`] together with the per-format-tag count
/// of variants that carried that tag, or `None` if `sample_dat` is empty or
/// the formats are inconsistent in sparse mode.
pub fn parse_sample_info(
    sample_dat: &[Vec<String>],
    sparse: bool,
    format_list: Option<&[String]>,
) -> Option<(VcfGenoInfo, Vec<i64>)> {
    let n = sample_dat.first()?.len().checked_sub(1)?;
    let mut builder = SampleBuilder::new(n, sparse, format_list);
    for row in sample_dat {
        builder.push(row.first()?, row.iter().skip(1).map(String::as_str))?;
    }
    builder.finish()
}

// Stream one row at a time, keeping only the requested fields. A sample may
// omit trailing FORMAT values. This matters even for dense files (e.g. "./.").
struct SampleBuilder {
    n: usize,
    sparse: bool,
    keys: Option<Vec<String>>,
    counts: Vec<i64>,
    info: VcfGenoInfo,
    indices: Vec<i64>,
    offsets: Vec<i64>,
}

fn valid_keys(keys: &[&str]) -> bool {
    !keys.is_empty()
        && keys
            .iter()
            .enumerate()
            .all(|(i, k)| valid_field(k) && !k.contains(':') && !keys[..i].contains(k))
}

impl SampleBuilder {
    fn new(n: usize, sparse: bool, format_list: Option<&[String]>) -> Self {
        Self {
            n,
            sparse,
            keys: format_list.map(<[String]>::to_vec),
            counts: Vec::new(),
            info: VcfGenoInfo::default(),
            indices: Vec::new(),
            offsets: vec![0],
        }
    }

    fn push<'a>(&mut self, format: &str, samples: impl Iterator<Item = &'a str>) -> Option<()> {
        let tags: Vec<_> = format.split(':').collect();
        if !valid_keys(&tags) {
            return None;
        }
        let keys = self
            .keys
            .get_or_insert_with(|| tags.iter().map(|x| x.to_string()).collect());
        if self.counts.is_empty() {
            if !valid_keys(&keys.iter().map(String::as_str).collect::<Vec<_>>()) {
                return None;
            }
            self.counts.resize(keys.len(), 0);
        }
        let positions: Vec<_> = keys
            .iter()
            .map(|k| tags.iter().position(|t| t == k))
            .collect();
        if self.sparse && (tags.len() != keys.len() || positions.iter().any(Option::is_none)) {
            return None;
        }

        let mut dense = Vec::new();
        if self.sparse {
            for k in keys.iter() {
                self.info.string_vecs.entry(k.clone()).or_default();
            }
        } else {
            for (i, p) in positions.iter().enumerate() {
                self.counts[i] += i64::from(p.is_some());
                dense.push(Vec::with_capacity(self.n));
            }
        }
        let mut seen = 0;
        let mut parts = Vec::with_capacity(tags.len());
        for (i, sample) in samples.enumerate() {
            if i >= self.n || sample.is_empty() {
                return None;
            }
            seen += 1;
            if self.sparse && sample == "." {
                continue;
            }
            parts.clear();
            parts.extend(sample.split(':'));
            if parts.len() > tags.len() || parts.contains(&"") {
                return None;
            }
            if self.sparse {
                if parts.iter().all(|x| *x == ".") {
                    continue;
                }
                self.indices.push(i as i64);
            }
            for (j, p) in positions.iter().enumerate() {
                let value = p
                    .and_then(|k| parts.get(k))
                    .copied()
                    .unwrap_or(".")
                    .to_owned();
                if self.sparse {
                    self.info.string_vecs.get_mut(&keys[j])?.push(value);
                } else {
                    dense[j].push(value);
                }
            }
        }
        if seen != self.n {
            return None;
        }
        if self.sparse {
            self.offsets.push(self.indices.len() as i64);
            self.counts.fill(self.indices.len() as i64);
        } else {
            for (k, col) in keys.iter().zip(dense) {
                self.info
                    .string_matrices
                    .entry(k.clone())
                    .or_default()
                    .push(col);
            }
        }
        Some(())
    }

    fn finish(mut self) -> Option<(VcfGenoInfo, Vec<i64>)> {
        if self.counts.is_empty() {
            return None;
        }
        if self.sparse {
            self.info.i64_vecs.insert(
                "shape".into(),
                vec![self.n as i64, (self.offsets.len() - 1) as i64],
            );
            self.info.i64_vecs.insert("indices".into(), self.indices);
            self.info.i64_vecs.insert("indptr".into(), self.offsets);
        }
        Some((self.info, self.counts))
    }
}

const FIXED: [&str; 8] = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"];

/// Load a complete VCF file (plain text, `.gz` or `.bgz`).
///
/// Initially designed for cellSNP output. Requires that all variants share
/// the same FORMAT list and that a `#CHROM` header line is present with the
/// sample ids. Also supports general VCF files (e.g. multi-sample
/// genotypes); the whole file is held in memory, so prefer pre-filtering
/// with bcftools for large inputs.
///
/// # Arguments
///
/// * `path` - path to the VCF; `.gz` / `.bgz` are decompressed transparently.
/// * `biallelic_only` - drop variants whose REF or ALT is multi-character.
/// * `load_sample` - if false, only the fixed columns are populated.
/// * `sparse` - emit `GenoINFO` as a sparse CSR layout instead of dense
///   matrices.
/// * `format_list` - FORMAT tags to retain (defaults to the FORMAT of the
///   first variant).
///
/// Returns `None` on I/O errors or malformed input.
pub fn load_VCF(
    path: &str,
    biallelic_only: bool,
    load_sample: bool,
    sparse: bool,
    format_list: Option<&[String]>,
) -> Option<VcfData> {
    let file = File::open(path).ok()?;
    let reader: Box<dyn Read> = if path.ends_with(".gz") || path.ends_with(".bgz") {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut reader = BufReader::new(reader);
    let mut line = String::new();
    let mut result = VcfData::default();
    let mut columns = [const { Vec::new() }; 8];
    let mut header = false;
    let mut sample_data = None;
    loop {
        line.clear();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let text = line.trim_end_matches(['\r', '\n']);
        if text.starts_with("##") && !header {
            if text.starts_with("##contig=") {
                result.contigs.push(text.to_owned());
            }
            result.comments.push(text.to_owned());
            continue;
        }
        if let Some(fields) = text.strip_prefix('#') {
            if header {
                return None;
            }
            let mut fields = fields.split('\t');
            if fields.by_ref().take(8).ne(FIXED) {
                return None;
            }
            header = true;
            if let Some(tag) = fields.next() {
                if tag != "FORMAT" {
                    return None;
                }
                if load_sample {
                    result.samples = fields.map(str::to_owned).collect();
                    let mut unique = std::collections::HashSet::new();
                    if result.samples.is_empty()
                        || result
                            .samples
                            .iter()
                            .any(|s| !valid_field(s) || !unique.insert(s))
                    {
                        return None;
                    }
                    sample_data = Some(SampleBuilder::new(
                        result.samples.len(),
                        sparse,
                        format_list,
                    ));
                }
            } else if load_sample {
                return None;
            }
            continue;
        }
        if !header {
            return None;
        }
        let mut fields = text.split('\t');
        let mut fixed = [""; 8];
        for value in &mut fixed {
            *value = fields.next().filter(|s| !s.is_empty())?;
        }
        let [chrom, pos, _, reference, alt, _, _, _] = fixed;
        if biallelic_only && (reference.len() > 1 || alt.len() > 1) {
            continue;
        }
        if let Some(data) = &mut sample_data {
            data.push(fields.next()?, fields)?;
        }
        for (column, value) in columns.iter_mut().zip(fixed) {
            column.push(value.to_owned());
        }
        result
            .variants
            .push(format!("{chrom}_{pos}_{reference}_{alt}"));
    }
    if !header {
        return None;
    }
    if let Some(data) = sample_data {
        let (info, counts) = data.finish()?;
        result.geno_info = Some(info);
        result.n_snp_tagged = counts;
    }
    result.fixed_info = FIXED.into_iter().map(str::to_owned).zip(columns).collect();
    Some(result)
}

/// Write VCF data to an HDF5 file.
///
/// Stores variant ids, sample ids, contig/comment header lines, the
/// `FixedINFO` columns, and (when present) `GenoINFO` string vectors,
/// dense string matrices, and integer vectors used by the sparse layout.
/// Returns `None` if creation or any dataset write fails.
pub fn write_VCF_to_hdf5(vcf_dat: &VcfData, out_file: &str) -> Option<()> {
    if !vcf_dat.valid_shape() {
        return None;
    }
    let output = Output::new(out_file)?;
    let mut file = hdf5_pure_rust::WritableFile::create(output.file.path()).ok()?;
    for (key, values) in [
        ("contigs", &vcf_dat.contigs),
        ("samples", &vcf_dat.samples),
        ("variants", &vcf_dat.variants),
        ("comments", &vcf_dat.comments),
    ] {
        if !values.is_empty() {
            let data: Vec<&str> = values.iter().map(String::as_str).collect();
            file.new_dataset_builder(key)
                .write_vlen_utf8_strings(&data)
                .ok()?;
        }
    }
    if !vcf_dat.fixed_info.is_empty() {
        let mut group = file.create_group("FixedINFO").ok()?;
        for (key, values) in &vcf_dat.fixed_info {
            let data: Vec<&str> = values.iter().map(String::as_str).collect();
            group
                .new_dataset_builder(key.as_str())
                .write_vlen_utf8_strings(&data)
                .ok()?;
        }
    }
    if let Some(geno_info) = &vcf_dat.geno_info {
        let mut group = file.create_group("GenoINFO").ok()?;
        for (key, values) in &geno_info.string_vecs {
            let data: Vec<&str> = values.iter().map(String::as_str).collect();
            group
                .new_dataset_builder(key.as_str())
                .write_vlen_utf8_strings(&data)
                .ok()?;
        }
        for (key, rows) in &geno_info.string_matrices {
            let flat: Vec<&str> = rows.iter().flatten().map(String::as_str).collect();
            let shape = (rows.len(), rows.first().map_or(0, Vec::len));
            group
                .new_dataset_builder(key.as_str())
                .shape(&[shape.0 as u64, shape.1 as u64])
                .write_vlen_utf8_strings(&flat)
                .ok()?;
            let shape_key = format!("{key}_shape");
            let shape_data = [shape.0 as i64, shape.1 as i64];
            group
                .new_dataset_builder(shape_key.as_str())
                .write::<i64>(&shape_data)
                .ok()?;
        }
        for (key, values) in &geno_info.i64_vecs {
            group
                .new_dataset_builder(key.as_str())
                .write::<i64>(values)
                .ok()?;
        }
    }
    file.flush().ok()?;
    drop(file);
    output.finish()
}

/// Convert sparse `GenoINFO` entries (e.g. `AD`, `DP`) into variant-by-cell
/// count matrices.
///
/// For each requested key the comma-separated value is split and `axes[i]`
/// (Python-style; negative indices count from the end) selects which
/// component to keep. Missing values (`.`) are read as `0`.
pub fn read_sparse_GeneINFO(
    geno_info: &VcfGenoInfo,
    keys: Option<&[String]>,
    axes: Option<&[i64]>,
) -> Option<BTreeMap<String, CountMatrix>> {
    let keys = keys
        .map(|x| x.to_vec())
        .unwrap_or_else(|| vec!["AD".to_string(), "DP".to_string()]);
    let axes = axes
        .map(|x| x.to_vec())
        .unwrap_or_else(|| vec![-1; keys.len()]);
    if axes.len() != keys.len() {
        return None;
    }
    let shape = geno_info.sparse_shape()?;
    let indptr = geno_info.i64_vecs.get("indptr")?;
    let indices = geno_info.i64_vecs.get("indices")?;
    let mut rv = BTreeMap::new();
    for (ki, key) in keys.iter().enumerate() {
        let values = geno_info.string_vecs.get(key)?;
        let mut entries = Vec::with_capacity(values.len());
        for row in 0..shape.1 {
            let start = indptr[row] as usize;
            let end = indptr[row + 1] as usize;
            for p in start..end {
                let col = indices[p] as usize;
                let axis = axes[ki];
                let idx = usize::try_from(axis.unsigned_abs()).ok()?;
                let part = if values[p] == "." {
                    "."
                } else if axis < 0 {
                    values[p].split(',').nth_back(idx - 1)?
                } else {
                    values[p].split(',').nth(idx)?
                };
                let count = if part == "." {
                    0.0
                } else {
                    part.parse::<f64>().ok()?
                };
                if !count.is_finite() || count < 0.0 {
                    return None;
                }
                entries.push((row as u32, col as u32, count));
            }
        }
        let counts = CountMatrix::from_entries(shape.1, shape.0, entries)?;
        rv.insert(key.clone(), counts);
    }
    Some(rv)
}

/// Build per-sample `GT`, `AD`, `DP`, and `PL` strings from estimated
/// genotype probabilities and read counts.
///
/// `gt_prob` is the (variant, sample, genotype) probability tensor; the
/// most likely genotype yields `GT` (`0/0`, `1/0`, `1/1`), probabilities
/// are clipped at `1e-10` before being converted to Phred-scaled `PL`,
/// and rounded `AD` / `DP` reads are emitted as integers.
pub fn GenoINFO_maker(
    gt_prob: &Array3<f64>,
    ad_reads: &ndarray::Array2<f64>,
    dp_reads: &ndarray::Array2<f64>,
) -> Option<BTreeMap<String, Vec<Vec<String>>>> {
    if gt_prob.shape()[2] != 3
        || gt_prob.iter().any(|v| !v.is_finite() || *v < 0.0)
        || ad_reads
            .iter()
            .chain(dp_reads)
            .any(|v| !v.is_finite() || *v < 0.0 || *v >= i64::MAX as f64)
        || gt_prob.shape()[0] != ad_reads.nrows()
        || gt_prob.shape()[1] != ad_reads.ncols()
        || ad_reads.raw_dim() != dp_reads.raw_dim()
    {
        return None;
    }
    let mut gt_prob = gt_prob.clone();
    gt_prob.mapv_inplace(|v| v.max(1e-10));
    let labels = ["0/0", "1/0", "1/1"];
    // Through an integer, since -0.0 would become "-0". Halves go to even, as in NumPy.
    let integer = |x: f64| (x.round_ties_even() as i64).to_string();
    let mut gt = Vec::new();
    let mut pl = Vec::new();
    let mut ad = Vec::new();
    let mut dp = Vec::new();
    for i in 0..gt_prob.shape()[0] {
        let mut gt_row = Vec::new();
        let mut pl_row = Vec::new();
        let mut ad_row = Vec::new();
        let mut dp_row = Vec::new();
        for j in 0..gt_prob.shape()[1] {
            let mut best = 0usize;
            for g in 1..gt_prob.shape()[2] {
                if gt_prob[[i, j, g]] > gt_prob[[i, j, best]] {
                    best = g;
                }
            }
            gt_row.push(labels[best].to_string());
            pl_row.push(
                (0..gt_prob.shape()[2])
                    .map(|g| integer(-10.0 * gt_prob[[i, j, g]].log10()))
                    .collect::<Vec<_>>()
                    .join(","),
            );
            ad_row.push(integer(ad_reads[[i, j]]));
            dp_row.push(integer(dp_reads[[i, j]]));
        }
        gt.push(gt_row);
        pl.push(pl_row);
        ad.push(ad_row);
        dp.push(dp_row);
    }
    let mut rv = BTreeMap::new();
    rv.insert("GT".to_string(), gt);
    rv.insert("AD".to_string(), ad);
    rv.insert("DP".to_string(), dp);
    rv.insert("PL".to_string(), pl);
    Some(rv)
}

/// Write `vcf_dat` to disk as a VCF file.
///
/// Standard descriptions replace matching `##FORMAT` lines for the selected
/// `GT`, `AD`, `DP` and `PL` tags. Other definitions are preserved. Files ending
/// in `.gz` or `.bgz` use ordinary gzip compression (without a BGZF index).
pub fn write_VCF(out_file: &str, vcf_dat: &VcfData, geno_tags: Option<&[String]>) -> Option<()> {
    let geno_tags = geno_tags
        .map(|x| x.to_vec())
        .unwrap_or_else(|| vec!["GT".into(), "AD".into(), "DP".into(), "PL".into()]);
    if !vcf_dat.valid_shape()
        || !vcf_dat.samples.iter().all(|s| valid_field(s))
        || (!geno_tags.is_empty()
            && !valid_keys(&geno_tags.iter().map(String::as_str).collect::<Vec<_>>()))
        || vcf_dat
            .comments
            .iter()
            .any(|s| s.contains(['\n', '\r', '\0']))
    {
        return None;
    }
    let output = Output::new(out_file)?;
    let file = std::io::BufWriter::new(output.file.reopen().ok()?);
    if out_file.ends_with(".gz") || out_file.ends_with(".bgz") {
        let mut f = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        write_VCF_to(&mut f, vcf_dat, geno_tags)?;
        f.finish().ok()?.flush().ok()?;
    } else {
        let mut f = file;
        write_VCF_to(&mut f, vcf_dat, geno_tags)?;
        f.flush().ok()?;
    }
    output.finish()
}

/// Write the text of a VCF file to `f`; see [`write_VCF`].
fn write_VCF_to(f: &mut impl Write, vcf_dat: &VcfData, geno_tags: Vec<String>) -> Option<()> {
    for line in &vcf_dat.comments {
        let mut tag_found = false;
        if line.starts_with("##FORMAT=<ID=") {
            for tag in &geno_tags {
                if matches!(tag.as_str(), "GT" | "AD" | "DP" | "PL")
                    && line.starts_with(&format!("##FORMAT=<ID={tag},"))
                {
                    tag_found = true;
                }
            }
        }
        if !tag_found && writeln!(f, "{line}").is_err() {
            return None;
        }
    }
    for tag in &geno_tags {
        let line = match tag.as_str() {
            "GT" => "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
            "AD" => "##FORMAT=<ID=AD,Number=1,Type=Integer,Description=\"Read depth for each allele\">",
            "DP" => "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Read Depth\">",
            "PL" => "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled genotype likelihoods\">",
            _ => continue,
        };
        if writeln!(f, "{line}").is_err() {
            return None;
        }
    }
    let samples = vcf_dat.samples.clone();
    let geno_tags = if samples.is_empty() {
        Vec::new()
    } else {
        geno_tags
    };
    let mut columns = vec![
        "CHROM".to_string(),
        "POS".to_string(),
        "ID".to_string(),
        "REF".to_string(),
        "ALT".to_string(),
        "QUAL".to_string(),
        "FILTER".to_string(),
        "INFO".to_string(),
    ];
    if !geno_tags.is_empty() {
        columns.push("FORMAT".to_string());
        columns.extend(samples.iter().cloned());
    }
    if writeln!(f, "#{}", columns.join("\t")).is_err() {
        return None;
    }
    let variants = &vcf_dat.variants;
    let fixed_info = &vcf_dat.fixed_info;
    let geno_info = vcf_dat.geno_info.as_ref();
    let fixed_cols = ["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"];
    for i in 0..variants.len() {
        let mut line = Vec::new();
        for col in fixed_cols {
            let values = match fixed_info.get(col) {
                Some(v) => v,
                _ => return None,
            };
            let value = values.get(i).filter(|v| valid_field(v))?;
            line.push(value.clone());
        }
        if !geno_tags.is_empty() {
            let geno_info = geno_info?;
            line.push(geno_tags.join(":"));
            for s in 0..samples.len() {
                let mut values = Vec::new();
                for tag in &geno_tags {
                    let rows = match geno_info.string_matrices.get(tag) {
                        Some(v) => v,
                        _ => return None,
                    };
                    let row = rows.get(i)?;
                    let value = row.get(s).filter(|v| valid_field(v) && !v.contains(':'))?;
                    values.push(value.clone());
                }
                line.push(values.join(":"));
            }
        }
        if writeln!(f, "{}", line.join("\t")).is_err() {
            return None;
        }
    }
    Some(())
}

/// Parse a donor genotype-probability tensor from raw FORMAT strings.
///
/// `tag` selects the encoding: `GT` (hard genotype), `GP` (genotype
/// probabilities) or `PL` (Phred-scaled likelihoods). `min_prob` is added
/// to every entry before per-sample renormalisation.
///
/// Returns a `(variants, samples, 3)` tensor of normalised probabilities.
pub fn parse_donor_GPb(gt_dat: &[Vec<String>], tag: &str, min_prob: f64) -> Option<Array3<f64>> {
    if !matches!(tag, "GT" | "GP" | "PL") || !min_prob.is_finite() || min_prob < 0.0 {
        return None;
    }
    if gt_dat.is_empty() {
        return Some(Array3::<f64>::zeros((0, 0, 3)));
    }
    let n_sample = gt_dat[0].len();
    if gt_dat.iter().any(|row| row.len() != n_sample) {
        return None;
    }
    if n_sample > 0 {
        vireo_base::check_shape(&[gt_dat.len(), n_sample, 3])?;
    }
    let mut gt_prob = Array3::<f64>::zeros((gt_dat.len(), n_sample, 3));
    for i in 0..gt_dat.len() {
        for j in 0..gt_dat[i].len() {
            let prob = parse_GT_code(&gt_dat[i][j], tag)?;
            for g in 0..3 {
                gt_prob[[i, j, g]] = prob[g] + min_prob;
            }
            let sum: f64 = (0..3).map(|g| gt_prob[[i, j, g]]).sum();
            if !sum.is_finite() || sum <= 0.0 {
                return None;
            }
            for g in 0..3 {
                gt_prob[[i, j, g]] /= sum;
            }
        }
    }
    Some(gt_prob)
}

/// Decode a single FORMAT cell into a three-element genotype probability
/// vector for the given `tag` (`GT`, `GP`, or `PL`).
///
/// Missing values and partially missing GT calls yield a flat `1/3` prior.
pub fn parse_GT_code(code: &str, tag: &str) -> Option<[f64; 3]> {
    if !matches!(tag, "GT" | "GP" | "PL") {
        return None;
    }
    if matches!(code, "." | "./." | ".|.") {
        return Some([1.0 / 3.0; 3]);
    }
    if tag == "GT" {
        if code.split(['/', '|']).any(|allele| allele == ".") {
            return Some([1.0 / 3.0; 3]);
        }
        let index = match code {
            "0" | "0/0" | "0|0" => 0,
            "0/1" | "1/0" | "0|1" | "1|0" => 1,
            "1" | "1/1" | "1|1" => 2,
            _ => return None,
        };
        let mut prob = [0.0; 3];
        prob[index] = 1.0;
        return Some(prob);
    }
    let mut prob = [0.0f64; 3];
    let mut values = code.split(',');
    for p in &mut prob {
        *p = values.next()?.parse().ok()?;
        if !p.is_finite() || *p < 0.0 {
            return None;
        }
    }
    if values.next().is_some() {
        return None;
    }
    if tag == "PL" {
        let min = prob.iter().copied().fold(f64::INFINITY, f64::min);
        prob = prob.map(|v| 10f64.powf(-0.1 * (v - min) - 0.025));
    }
    Some(prob)
}

/// Match variant ids between two lists, tolerating an inconsistent
/// `chr` prefix.
///
/// First tries a direct match; if every entry is unmatched, retries after
/// prepending `chr` to the first list, and finally to the second list.
/// Returns, for each entry of `snp_ids1`, the matching index in
/// `snps_ids2` (or `None`).
pub fn match_SNPs(snp_ids1: &[String], snps_ids2: &[String]) -> Vec<Option<usize>> {
    let mut map2 = HashMap::with_capacity(snps_ids2.len());
    for (i, id2) in snps_ids2.iter().enumerate() {
        map2.entry(id2.as_str()).or_insert(i);
    }
    let mut out: Vec<Option<usize>> = snp_ids1
        .iter()
        .map(|id1| map2.get(id1.as_str()).copied())
        .collect();
    if out.iter().all(Option::is_none) {
        out = snp_ids1
            .iter()
            .map(|id1| {
                let id1_chr = format!("chr{id1}");
                map2.get(id1_chr.as_str()).copied()
            })
            .collect();
    }
    if out.iter().all(Option::is_none) {
        let mut chr_map2 = HashMap::with_capacity(snps_ids2.len());
        for (i, id2) in snps_ids2.iter().enumerate() {
            chr_map2.entry(format!("chr{id2}")).or_insert(i);
        }
        out = snp_ids1
            .iter()
            .map(|id1| chr_map2.get(id1).copied())
            .collect();
    }
    out
}

/// Match donors between two VCF files via genotype probabilities.
///
/// For best performance, pre-subset the inputs with
/// `bcftools view large.vcf.gz -R small.vcf.gz -Oz -o sub.vcf.gz`.
///
/// # Arguments
///
/// * `vcf_file1`, `vcf_file2` - VCF paths (plain, gzip, or bgzip).
/// * `gt_tag1`, `gt_tag2` - FORMAT tag used to derive genotype probabilities
///   in each file (`GT`, `GP`, or `PL`).
///
/// Variants are matched first (allowing `chr` mismatches), then donors are
/// aligned via [`vireo_base::optimal_match`]; the result reports both the
/// matched and full donor-by-donor probability difference matrices.
pub fn match_VCF_samples(
    vcf_file1: &str,
    vcf_file2: &str,
    gt_tag1: &str,
    gt_tag2: &str,
) -> Option<VcfSampleMatchResult> {
    let gt_tags1 = [gt_tag1.to_string()];
    let gt_tags2 = [gt_tag2.to_string()];
    let vcf0 = load_VCF(vcf_file1, true, true, false, Some(&gt_tags1))?;
    let vcf1 = load_VCF(vcf_file2, true, true, false, Some(&gt_tags2))?;
    if vcf0.n_snp_tagged.first() == Some(&0) || vcf1.n_snp_tagged.first() == Some(&0) {
        return None;
    }
    let var0 = vcf0.variants;
    let var1 = vcf1.variants;
    let donor0 = vcf0.samples;
    let donor1 = vcf1.samples;
    let geno0 = vcf0.geno_info.as_ref()?.string_matrices.get(gt_tag1)?;
    let geno1 = vcf1.geno_info.as_ref()?.string_matrices.get(gt_tag2)?;
    let gpb0 = parse_donor_GPb(geno0, gt_tag1, 0.0)?;
    let gpb1 = parse_donor_GPb(geno1, gt_tag2, 0.0)?;
    let pairs: Vec<(usize, usize)> = match_SNPs(&var1, &var0)
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|j| (i, j)))
        .collect();
    if pairs.is_empty() {
        return None;
    }
    let n_gt = 3;
    vireo_base::check_shape(&[pairs.len(), n_gt, donor0.len().max(donor1.len())])?;
    let mut flat0 = ndarray::Array2::<f64>::zeros((pairs.len() * n_gt, donor0.len()));
    let mut flat1 = ndarray::Array2::<f64>::zeros((pairs.len() * n_gt, donor1.len()));
    for (pair_idx, &(i1, i0)) in pairs.iter().enumerate() {
        for g in 0..n_gt {
            let row = pair_idx * n_gt + g;
            for d0 in 0..donor0.len() {
                flat0[[row, d0]] = gpb0[[i0, d0, g]];
            }
            for d1 in 0..donor1.len() {
                flat1[[row, d1]] = gpb1[[i1, d1, g]];
            }
        }
    }
    let (idx0, idx1, diff) = vireo_base::optimal_match(&flat0, &flat1, Some(1), true)?;
    let diff = diff?;
    let mut matched = ndarray::Array2::<f64>::zeros((idx0.len(), idx1.len()));
    for (i, &d0) in idx0.iter().enumerate() {
        for (j, &d1) in idx1.iter().enumerate() {
            matched[[i, j]] = diff[[d0, d1]];
        }
    }
    Some(VcfSampleMatchResult {
        matched_gpb_diff: matched,
        matched_donors1: idx0.iter().map(|&i| donor0[i].clone()).collect(),
        matched_donors2: idx1.iter().map(|&i| donor1[i].clone()).collect(),
        full_gpb_diff: diff,
        full_donors1: donor0,
        full_donors2: donor1,
        matched_n_var: pairs.len(),
    })
}

/// Match genes to a list of SNPs using their chromosome and position.
///
/// Variants are looked up against `gene_df` starting from the tightest
/// `gaps` value (overlapping) outwards; for cis genes only the nearest one
/// is reported, and `multi_gene = false` also collapses overlapping genes
/// to the single most central hit.
///
/// # Arguments
///
/// * `var_fixed_info` - the `FixedINFO` map from [`load_VCF`], must contain
///   `CHROM` and `POS` columns.
/// * `gene_df` - gene annotations.
/// * `gene_key` - column to use for gene names; only `"gene"` is supported.
/// * `multi_gene` - if true, report every overlapping gene at gap 0.
/// * `gaps` - ascending list of distance thresholds in bp (default
///   `[0, 1000, 10000, 100000]`).
///
/// # Returns
///
/// A pair `(gene_list, flag_list)`. `gene_list[i]` is the matched gene
/// names for variant `i` (possibly empty), and `flag_list[i]` encodes the
/// gap bucket that matched: `0` overlapping, `1` within 1 kb, `2` within
/// 10 kb, `3` within 100 kb, `4` no cis gene.
pub fn snp_gene_match(
    var_fixed_info: &BTreeMap<String, Vec<String>>,
    gene_df: &GeneData,
    gene_key: Option<&str>,
    multi_gene: bool,
    gaps: Option<&[i64]>,
    _verbose: bool,
) -> Option<(Vec<Vec<String>>, Vec<i64>)> {
    let gene_key = gene_key.unwrap_or("gene");
    let gaps: Vec<i64> = gaps
        .map(|x| x.to_vec())
        .unwrap_or_else(|| vec![0, 1000, 10000, 100000]);
    let chroms = var_fixed_info.get("CHROM")?;
    let pos: Vec<i64> = var_fixed_info
        .get("POS")?
        .iter()
        .map(|x| x.parse().ok())
        .collect::<Option<_>>()?;
    if [gene_df.start.len(), gene_df.stop.len(), gene_df.gene.len()]
        .iter()
        .any(|&n| n != gene_df.chrom.len())
    {
        return None;
    }
    if pos.len() != chroms.len() {
        return None;
    }
    if gene_key != "gene" {
        return None;
    }
    let gene_chrom = &gene_df.chrom;
    let gene_start = &gene_df.start;
    let gene_stop = &gene_df.stop;
    let gene_names = &gene_df.gene;
    let mut gene_list = Vec::new();
    let mut flag_list = Vec::new();
    for (i, chrom) in chroms.iter().enumerate() {
        let pos_i = pos[i];
        let gene_use: Vec<usize> = gene_chrom
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| if c == chrom { Some(idx) } else { None })
            .collect();
        let mut idx_chrom = Vec::new();
        let mut flag = gaps.len() as i64;
        for (k, gap) in gaps.iter().enumerate() {
            flag = k as i64;
            let mut candidates = Vec::<(usize, i128)>::new();
            for &gi in &gene_use {
                let dist1 = i128::from(gene_start[gi]) - i128::from(pos_i);
                let dist2 = i128::from(gene_stop[gi]) - i128::from(pos_i);
                let sign = dist1.signum() * dist2.signum();
                let dist = sign * dist1.abs().min(dist2.abs());
                if dist < i128::from(*gap) {
                    candidates.push((gi, dist));
                }
            }
            if !candidates.is_empty() {
                if *gap > 0 || !multi_gene {
                    let nearest = candidates
                        .into_iter()
                        .min_by_key(|(_, dist)| *dist)
                        .map(|(gi, _)| gi)?;
                    idx_chrom = vec![nearest];
                } else {
                    idx_chrom = candidates.into_iter().map(|(gi, _)| gi).collect();
                }
                break;
            }
        }
        if idx_chrom.is_empty() {
            flag = gaps.len() as i64;
        }
        gene_list.push(
            idx_chrom
                .iter()
                .map(|&gi| gene_names[gi].clone())
                .collect::<Vec<_>>(),
        );
        flag_list.push(flag);
    }
    Some((gene_list, flag_list))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_and_partial_genotypes() {
        let codes = [
            "0/0", "0|1", "1/0", "1/1", "./.", ".|.", ".", "0/.", "./1", ".|0", "1|.",
        ];
        let calls = parse_donor_GPb(&[codes.map(String::from).to_vec()], "GT", 0.0).unwrap();
        for (i, index) in [0, 1, 1, 2].into_iter().enumerate() {
            assert_eq!(calls[[0, i, index]], 1.0);
        }
        for i in 4..codes.len() {
            for j in 0..3 {
                assert_eq!(calls[[0, i, j]], 1.0 / 3.0);
            }
        }
    }

    use ndarray::array;

    #[test]
    fn genotype_fields_are_plain_integers() {
        let gt_prob = array![[[0.0, 1.0, 0.0]]];
        let info = GenoINFO_maker(&gt_prob, &array![[2.5]], &array![[3.5]]).unwrap();
        assert_eq!(info["GT"][0][0], "1/0");
        assert_eq!(info["PL"][0][0], "100,0,100");
        assert_eq!(info["AD"][0][0], "2");
        assert_eq!(info["DP"][0][0], "4");
    }

    #[test]
    fn sparse_fields_are_reordered_and_trailing_values_optional() {
        let rows = vec![
            vec!["AD:DP".into(), "2".into(), ".".into()],
            vec!["DP:AD".into(), ".".into(), "9:4".into()],
        ];
        let (info, _) = parse_sample_info(&rows, true, None).unwrap();
        assert_eq!(info.string_vecs["AD"], ["2", "4"]);
        assert_eq!(info.string_vecs["DP"], [".", "9"]);
        let counts = read_sparse_GeneINFO(&info, None, None).unwrap();
        assert_eq!(counts["DP"].to_dense(), array![[0.0, 0.0], [0.0, 9.0]]);
        let (dense, _) = parse_sample_info(&rows, false, None).unwrap();
        assert_eq!(dense.string_matrices["DP"][0], [".", "."]);
        assert!(parse_sample_info(&[vec![]], true, None).is_none());
        assert!(parse_sample_info(&[rows[0].clone(), vec!["AD:DP".into()]], false, None).is_none());
        assert!(read_sparse_GeneINFO(&info, None, Some(&[i64::MIN, 0])).is_none());
        let mut malformed = info;
        malformed.i64_vecs.insert("indptr".into(), vec![0, 4, 2]);
        assert!(read_sparse_GeneINFO(&malformed, None, None).is_none());
    }

    #[test]
    fn checked_text_and_gzip_readers_preserve_format_headers() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("input.vcf");
        let out = dir.path().join("out.vcf.gz");
        let header = "##FORMAT=<ID=GTX,Number=1,Type=String,Description=\"extra\">\r\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts\r\n";
        let record = "1\t1\t.\tA\tC\t.\t.\t.\tGT:DP\t./1";
        std::fs::write(&plain, format!("{header}{record}")).unwrap();
        let load = |p: &std::path::Path| load_VCF(p.to_str().unwrap(), false, true, false, None);
        let mut data = load(&plain).unwrap();
        let write =
            |v: &VcfData| write_VCF(out.to_str().unwrap(), v, Some(&["GT".into(), "DP".into()]));
        write(&data).unwrap();
        let read = load(&out).unwrap();
        let path = out.to_str().unwrap();
        assert!(match_VCF_samples(path, path, "PL", "PL").is_none());
        assert_eq!(read.geno_info, data.geno_info);
        assert!(read.comments.contains(&data.comments[0]));
        let mut saved = std::fs::read(&out).unwrap();
        data.fixed_info.remove("ID");
        assert!(write(&data).is_none());
        assert_eq!(saved, std::fs::read(&out).unwrap());
        saved.pop();
        std::fs::write(&out, saved).unwrap();
        assert!(load(&out).is_none());
        for malformed in [
            format!("{header}1\t1").into_bytes(),
            format!("{header}{record}\textra").into_bytes(),
            vec![0xff],
        ] {
            std::fs::write(&plain, malformed).unwrap();
            assert!(load(&plain).is_none());
        }
    }

    #[test]
    fn invalid_probabilities_and_shapes_return_none() {
        for code in ["1,2,x,0", "NaN,0,1", "1,-1,0"] {
            assert!(parse_GT_code(code, "GP").is_none());
        }
        assert!(parse_GT_code("2/0", "GT").is_none());
        assert!(parse_donor_GPb(&[vec!["0/1".into()]], "GT", f64::NAN).is_none());
        assert!(GenoINFO_maker(
            &array![[[0.0, 0.0, 0.0, 1.0]]],
            &array![[1.]],
            &array![[1.]]
        )
        .is_none());
        let mut genes = GeneData {
            chrom: vec!["1".into()],
            ..Default::default()
        };
        let fixed = BTreeMap::from([
            ("CHROM".into(), vec!["1".into()]),
            ("POS".into(), vec![i64::MAX.to_string()]),
        ]);
        assert!(snp_gene_match(&fixed, &genes, None, false, None, false).is_none());
        genes.start.push(i64::MIN);
        genes.stop.push(0);
        genes.gene.push("X".into());
        assert_eq!(
            snp_gene_match(&fixed, &genes, None, false, None, false)
                .unwrap()
                .1,
            [4]
        );
    }
}
