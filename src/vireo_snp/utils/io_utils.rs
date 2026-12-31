use crate::vireo_snp::utils::count_matrix::read_matrix_market;
pub use crate::vireo_snp::utils::count_matrix::CountMatrix;
use crate::vireo_snp::utils::vcf_utils;
use crate::vireo_snp::utils::vireo_base;
use crate::vireo_snp::utils::vireo_wrap::VireoWrapResult;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Cell-level data parsed from cellSNP/VarTrix output: variants, VCF metadata,
/// sample barcodes, and named count matrices (typically `AD` and `DP`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CellData {
    pub variants: Vec<String>,
    pub fixed_info: BTreeMap<String, Vec<String>>,
    pub contigs: Vec<String>,
    pub comments: Vec<String>,
    pub samples: Vec<String>,
    pub layers: BTreeMap<String, CountMatrix>,
}

/// Match variants between cell VCF and donor VCF information.
///
/// Subsets both `cell_dat` (AD/DP layers, variants, fixed INFO) and
/// `donor_vcf` (variants, fixed INFO, genotype INFO) to the set of variants
/// present in both, preserving the order of `cell_dat.variants`.
pub fn match_donor_VCF(
    mut cell_dat: CellData,
    mut donor_vcf: vcf_utils::VcfData,
) -> Option<(CellData, vcf_utils::VcfData)> {
    let pairs: Vec<(usize, usize)> = vcf_utils::match_SNPs(&cell_dat.variants, &donor_vcf.variants)
        .into_iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|j| (i, j)))
        .collect();
    let idx1: Vec<usize> = pairs.iter().map(|(i, _)| *i).collect();
    let idx2: Vec<usize> = pairs.iter().map(|(_, j)| *j).collect();
    let subset_string_vec = |values: &[String], idx: &[usize]| -> Vec<String> {
        idx.iter().map(|&i| values[i].clone()).collect()
    };
    let cell_variants = cell_dat.variants.clone();
    let donor_variants = donor_vcf.variants.clone();
    cell_dat.variants = subset_string_vec(&cell_variants, &idx1);
    donor_vcf.variants = subset_string_vec(&donor_variants, &idx2);
    for mat in cell_dat.layers.values_mut() {
        *mat = mat.select_rows(&idx1);
    }
    for value in cell_dat.fixed_info.values_mut() {
        *value = subset_string_vec(value, &idx1);
    }
    for value in donor_vcf.fixed_info.values_mut() {
        *value = subset_string_vec(value, &idx2);
    }
    if let Some(geno) = &mut donor_vcf.geno_info {
        for rows in geno.string_matrices.values_mut() {
            *rows = idx2.iter().map(|&i| rows[i].clone()).collect();
        }
        for values in geno.string_vecs.values_mut() {
            *values = idx2.iter().map(|&i| values[i].clone()).collect();
        }
    }
    Some((cell_dat, donor_vcf))
}

/// Read data from a cellSNP output directory.
///
/// # Arguments
/// * `dir_name` - directory containing `cellSNP.base.vcf[.gz]`,
///   `cellSNP.tag.{layer}.mtx`, and `cellSNP.samples.tsv`.
/// * `layers` - layer names to load; defaults to `["AD", "DP"]`.
///
/// # Returns
/// `CellData` with variants, the requested layers, and cell barcodes,
/// or `None` if any expected file is missing or malformed.
pub fn read_cellSNP(dir_name: &str, layers: Option<&[String]>) -> Option<CellData> {
    let layers = layers
        .map(|x| x.to_vec())
        .unwrap_or_else(|| vec!["AD".to_string(), "DP".to_string()]);
    let vcf_path_gz = format!("{dir_name}/cellSNP.base.vcf.gz");
    let vcf_path_plain = format!("{dir_name}/cellSNP.base.vcf");
    let vcf_path = if Path::new(&vcf_path_gz).exists() {
        vcf_path_gz
    } else {
        vcf_path_plain
    };
    let vcf_dat = vcf_utils::load_VCF(&vcf_path, false, false, true, None)?;
    let parsed_layers = std::thread::scope(|scope| {
        let handles: Vec<_> = layers
            .into_iter()
            .map(|layer| {
                scope.spawn(move || {
                    let path = format!("{dir_name}/cellSNP.tag.{layer}.mtx");
                    Some((layer, read_matrix_market(&path)?))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok()?)
            .collect::<Option<Vec<_>>>()
    })?;
    let mut cell_dat = CellData {
        variants: vcf_dat.variants,
        fixed_info: vcf_dat.fixed_info,
        contigs: vcf_dat.contigs,
        comments: vcf_dat.comments,
        ..Default::default()
    };
    for (layer, matrix) in parsed_layers {
        cell_dat.layers.insert(layer, matrix);
    }
    let samples_file = match File::open(format!("{dir_name}/cellSNP.samples.tsv")) {
        Ok(file) => file,
        Err(_) => return None,
    };
    let samples: Vec<String> = BufReader::new(samples_file)
        .lines()
        .map_while(Result::ok)
        .collect();
    cell_dat.samples = samples;
    Some(cell_dat)
}

/// Read data from VarTrix output.
///
/// # Arguments
/// * `alt_mtx` - Matrix Market file for alternative-allele counts.
/// * `ref_mtx` - Matrix Market file for reference-allele counts.
/// * `cell_file` - file with one cell barcode per line.
/// * `vcf_file` - optional VCF used to fetch variants in VarTrix.
///
/// # Returns
/// `CellData` containing `AD`, `DP` (= ref + alt), cells, and optionally
/// variant information. Returns `None` on I/O or parse failure.
pub fn read_vartrix(
    alt_mtx: &str,
    ref_mtx: &str,
    cell_file: &str,
    vcf_file: Option<&str>,
) -> Option<CellData> {
    let mut cell_dat = match vcf_file {
        Some(v) => {
            let vcf_dat = vcf_utils::load_VCF(v, false, false, true, None)?;
            CellData {
                variants: vcf_dat.variants,
                fixed_info: vcf_dat.fixed_info,
                contigs: vcf_dat.contigs,
                comments: vcf_dat.comments,
                ..Default::default()
            }
        }
        None => CellData::default(),
    };
    let ad = read_matrix_market(alt_mtx)?;
    let dp = read_matrix_market(ref_mtx)?.add(&ad)?;
    let samples_file = match File::open(cell_file) {
        Ok(file) => file,
        Err(_) => return None,
    };
    let samples: Vec<String> = BufReader::new(samples_file)
        .lines()
        .map_while(Result::ok)
        .collect();
    cell_dat.layers.insert("AD".to_string(), ad);
    cell_dat.layers.insert("DP".to_string(), dp);
    cell_dat.samples = samples;
    Some(cell_dat)
}

/// Format a number like C's `%.<digits>e`, e.g. `1.00e+00` (Rust gives `1.00e0`).
fn format_exp(value: f64, digits: usize) -> String {
    let text = format!("{value:.digits$e}");
    match text.split_once('e') {
        Some((mantissa, exponent)) => {
            let (sign, exponent) = match exponent.strip_prefix('-') {
                Some(e) => ('-', e),
                None => ('+', exponent),
            };
            format!("{mantissa}e{sign}{exponent:0>2}")
        }
        None => text,
    }
}

/// Create a gzip-compressed text file.
fn create_gz(path: &str) -> std::io::Result<GzEncoder<BufWriter<File>>> {
    let file = BufWriter::new(File::create(path)?);
    Ok(GzEncoder::new(file, Compression::default()))
}

/// Write the results of donor identification into files under `out_dir`.
///
/// Produces `_log.txt`, `summary.tsv`, `donor_ids.tsv`,
/// `prob_singlet.tsv.gz`, `prob_doublet.tsv.gz`, and (when ambient RNA was estimated) `prop_ambient.tsv`.
/// Cells with `prob_max < 0.9` or fewer than 10 variants are labelled
/// `unassigned`; cells with doublet probability `>= 0.9` are labelled `doublet`.
pub fn write_donor_id(
    out_dir: &str,
    donor_names: &[String],
    cell_names: &[String],
    n_vars: &[f64],
    res: &VireoWrapResult,
) -> Option<()> {
    let id_prob = &res.id_prob;
    let doublet_prob = &res.doublet_prob;
    let doublet_llr = &res.doublet_llr;
    let lb_doublet = res.lb_doublet;
    let theta_shapes = res.theta_shapes.to_string();
    let mut doublet_names = Vec::new();
    for i in 0..donor_names.len() {
        for j in (i + 1)..donor_names.len() {
            doublet_names.push(format!("{},{}", donor_names[i], donor_names[j]));
        }
    }
    let mut donor_singlet = Vec::new();
    let mut donor_doublet = Vec::new();
    let mut prob_max = Vec::new();
    let mut prob_doublet_out = Vec::new();
    let mut donor_ids = Vec::new();
    for i in 0..id_prob.nrows() {
        let best_s = vireo_base::argmax(id_prob.row(i).iter().copied());
        let best_d = vireo_base::argmax(doublet_prob.row(i).iter().copied());
        let pmax = id_prob[[i, best_s]];
        let pdbl = if doublet_prob.ncols() > 0 {
            doublet_prob[[i, best_d]]
        } else {
            0.0
        };
        prob_max.push(pmax);
        prob_doublet_out.push(pdbl);
        donor_singlet.push(donor_names[best_s].clone());
        donor_doublet.push(doublet_names.get(best_d).cloned().unwrap_or_default());
        let mut donor_id = donor_names[best_s].clone();
        if pmax < 0.9 {
            donor_id = "unassigned".to_string();
        }
        if pdbl >= 0.9 {
            donor_id = "doublet".to_string();
        }
        if n_vars.get(i).copied().unwrap_or(0.0) < 10.0 {
            donor_id = "unassigned".to_string();
        }
        donor_ids.push(donor_id);
    }
    let mut f = match File::create(format!("{out_dir}/_log.txt")) {
        Ok(f) => f,
        Err(_) => return None,
    };
    if writeln!(f, "logLik: {}", format_exp(lb_doublet, 3)).is_err()
        || writeln!(f, "thetas: \n{}", theta_shapes).is_err()
    {
        return None;
    }
    let mut counts = BTreeMap::<String, usize>::new();
    for id in &donor_ids {
        *counts.entry(id.clone()).or_insert(0) += 1;
    }
    let mut f = match File::create(format!("{out_dir}/summary.tsv")) {
        Ok(f) => f,
        Err(_) => return None,
    };
    if writeln!(f, "Var1\tFreq").is_err() {
        return None;
    }
    for (id, count) in counts {
        if writeln!(f, "{id}\t{count}").is_err() {
            return None;
        }
    }
    let mut f = match File::create(format!("{out_dir}/donor_ids.tsv")) {
        Ok(f) => f,
        Err(_) => return None,
    };
    let header = [
        "cell",
        "donor_id",
        "prob_max",
        "prob_doublet",
        "n_vars",
        "best_singlet",
        "best_doublet",
        "doublet_logLikRatio",
    ];
    if writeln!(f, "{}", header.join("\t")).is_err() {
        return None;
    }
    for i in 0..cell_names.len() {
        if writeln!(
            f,
            "{}\t{}\t{}\t{}\t{:.0}\t{}\t{}\t{:.3}",
            cell_names[i],
            donor_ids[i],
            format_exp(prob_max[i], 2),
            format_exp(prob_doublet_out[i], 2),
            n_vars.get(i).copied().unwrap_or(0.0),
            donor_singlet[i],
            donor_doublet[i],
            doublet_llr.get(i).copied().unwrap_or(0.0)
        )
        .is_err()
        {
            return None;
        }
    }
    let mut f = match create_gz(&format!("{out_dir}/prob_singlet.tsv.gz")) {
        Ok(f) => f,
        Err(_) => return None,
    };
    if writeln!(
        f,
        "{}",
        ["cell"]
            .into_iter()
            .chain(donor_names.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join("\t")
    )
    .is_err()
    {
        return None;
    }
    for i in 0..cell_names.len() {
        let vals: Vec<String> = (0..id_prob.ncols())
            .map(|j| format_exp(id_prob[[i, j]], 2))
            .collect();
        if writeln!(f, "{}\t{}", cell_names[i], vals.join("\t")).is_err() {
            return None;
        }
    }
    f.finish().and_then(|mut w| w.flush()).ok()?;
    let mut f = match create_gz(&format!("{out_dir}/prob_doublet.tsv.gz")) {
        Ok(f) => f,
        Err(_) => return None,
    };
    if writeln!(
        f,
        "{}",
        ["cell"]
            .into_iter()
            .chain(doublet_names.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join("\t")
    )
    .is_err()
    {
        return None;
    }
    for i in 0..cell_names.len() {
        let vals: Vec<String> = (0..doublet_prob.ncols())
            .map(|j| format_exp(doublet_prob[[i, j]], 2))
            .collect();
        if writeln!(f, "{}\t{}", cell_names[i], vals.join("\t")).is_err() {
            return None;
        }
    }
    f.finish().and_then(|mut w| w.flush()).ok()?;
    if let Some(ambient) = &res.ambient_psi {
        let llr: Vec<f64> = res
            .psi_llratio
            .clone()
            .unwrap_or_else(|| vec![0.0; ambient.nrows()]);
        let mut f = match File::create(format!("{out_dir}/prop_ambient.tsv")) {
            Ok(f) => f,
            Err(_) => return None,
        };
        let mut header = vec!["cell".to_string()];
        header.extend(donor_names.iter().cloned());
        header.push("logLik_ratio".to_string());
        if writeln!(f, "{}", header.join("\t")).is_err() {
            return None;
        }
        for i in 0..cell_names.len() {
            let mut vals: Vec<String> = (0..ambient.ncols())
                .map(|j| format!("{:.4e}", ambient[[i, j]]))
                .collect();
            vals.push(format!("{:.2}", llr.get(i).copied().unwrap_or(0.0)));
            if writeln!(f, "{}\t{}", cell_names[i], vals.join("\t")).is_err() {
                return None;
            }
        }
    }
    Some(())
}

/// Generate a per-donor barcode whitelist suitable as input for
/// `umi_tools extract`.
///
/// Reads the `donor_ids.tsv`-style file at `donor_id_file`, skips cells
/// labelled `unassigned` or `doublet`, strips the `-suffix` from each
/// barcode, and writes one file `{out_prefix}_{donor}.txt` per donor.
pub fn make_whitelists(donor_id_file: &str, out_prefix: &str) -> Option<()> {
    let file = match File::open(donor_id_file) {
        Ok(file) => file,
        Err(_) => return None,
    };
    let mut by_donor: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (i, line) in BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .enumerate()
    {
        if i == 0 {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2 || cols[1] == "unassigned" || cols[1] == "doublet" {
            continue;
        }
        by_donor
            .entry(cols[1].to_string())
            .or_default()
            .push(cols[0].to_string());
    }
    for (donor, barcodes) in by_donor {
        let mut out = match File::create(format!("{out_prefix}_{donor}.txt")) {
            Ok(file) => file,
            Err(_) => return None,
        };
        for barcode in barcodes {
            let prefix = barcode.split('-').next().unwrap_or(&barcode);
            if writeln!(out, "{prefix}").is_err() {
                return None;
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::format_exp;

    #[test]
    fn exponents_are_written_as_in_c() {
        assert_eq!(format_exp(1.0, 2), "1.00e+00");
        assert_eq!(format_exp(6.094e-8, 2), "6.09e-08");
        assert_eq!(format_exp(-1.5e120, 3), "-1.500e+120");
        assert_eq!(format_exp(0.0, 2), "0.00e+00");
    }
}
