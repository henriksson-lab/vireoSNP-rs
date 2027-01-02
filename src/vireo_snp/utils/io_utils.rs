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
use std::path::{Path, PathBuf};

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
    if cell_dat
        .layers
        .values()
        .any(|m| m.dim() != (cell_dat.variants.len(), cell_dat.samples.len()))
        || cell_dat
            .fixed_info
            .values()
            .any(|v| v.len() != cell_dat.variants.len())
        || !donor_vcf.valid_shape()
    {
        return None;
    }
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
    cell_dat.variants = subset_string_vec(&cell_dat.variants, &idx1);
    let donor_variants_len = donor_vcf.variants.len();
    donor_vcf.variants = subset_string_vec(&donor_vcf.variants, &idx2);
    for mat in cell_dat.layers.values_mut() {
        *mat = mat.select_rows(&idx1)?;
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
        if let Some(offsets) = geno.i64_vecs.get("indptr") {
            let mut selected = Vec::new();
            let mut new_offsets = vec![0];
            for &row in &idx2 {
                selected.extend(offsets[row] as usize..offsets[row + 1] as usize);
                new_offsets.push(selected.len() as i64);
            }
            for values in geno.string_vecs.values_mut() {
                *values = subset_string_vec(values, &selected);
            }
            let indices = geno.i64_vecs.get_mut("indices")?;
            *indices = selected.iter().map(|&i| indices[i]).collect();
            geno.i64_vecs.insert("indptr".into(), new_offsets);
            geno.i64_vecs.get_mut("shape")?[1] = idx2.len() as i64;
            donor_vcf.n_snp_tagged.fill(selected.len() as i64);
        } else if idx2.len() != donor_variants_len || idx2.iter().enumerate().any(|(i, &j)| i != j)
        {
            // Dense missing values cannot distinguish absent tags from all-missing rows.
            donor_vcf.n_snp_tagged.clear();
        }
    }
    Some((cell_dat, donor_vcf))
}

fn read_samples(path: &str) -> Option<Vec<String>> {
    let names = BufReader::new(File::open(path).ok()?)
        .lines()
        .collect::<std::io::Result<Vec<_>>>()
        .ok()?;
    names.iter().all(|s| valid_field(s)).then_some(names)
}

pub(super) fn valid_field(s: &str) -> bool {
    !s.is_empty() && !s.contains(['\t', '\n', '\r', '\0'])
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
    let vcf_path = if Path::new(&vcf_path_gz).try_exists().ok()? {
        vcf_path_gz
    } else {
        vcf_path_plain
    };
    let vcf_dat = vcf_utils::load_VCF(&vcf_path, false, false, true, None)?;
    let samples = read_samples(&format!("{dir_name}/cellSNP.samples.tsv"))?;
    let expected = (Some(vcf_dat.variants.len()), samples.len());
    let mut parsed_layers = BTreeMap::new();
    let load = |layer: &str| {
        if layer.is_empty() || layer.contains(['/', '\\']) {
            return None;
        }
        read_matrix_market(&format!("{dir_name}/cellSNP.tag.{layer}.mtx"), expected)
    };
    // Read the usual pair concurrently without starting a thread for every
    // user-specified layer. Fall back to the caller if a worker cannot start.
    for pair in layers.chunks(2) {
        let first = &pair[0];
        let (one, two) = std::thread::scope(|scope| {
            let worker = pair.get(1).and_then(|second| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || load(second))
                    .ok()
            });
            let one = load(first);
            let two = match worker {
                Some(handle) => handle.join().ok().flatten(),
                None => pair.get(1).and_then(|second| load(second)),
            };
            (one, two)
        });
        parsed_layers.insert(first.clone(), one?);
        if let Some(second) = pair.get(1) {
            parsed_layers.insert(second.clone(), two?);
        }
    }
    Some(CellData {
        variants: vcf_dat.variants,
        fixed_info: vcf_dat.fixed_info,
        contigs: vcf_dat.contigs,
        comments: vcf_dat.comments,
        samples,
        layers: parsed_layers,
    })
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
    let samples = read_samples(cell_file)?;
    let ad = read_matrix_market(
        alt_mtx,
        (vcf_file.map(|_| cell_dat.variants.len()), samples.len()),
    )?;
    let dp = read_matrix_market(ref_mtx, (Some(ad.nrows()), samples.len()))?.add(&ad)?;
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

/// Keep existing data intact until the complete output has been written.
pub(super) struct Output {
    pub(super) file: tempfile::NamedTempFile,
    path: PathBuf,
}

impl Output {
    pub(super) fn new(path: impl AsRef<Path>) -> Option<Self> {
        let path = path.as_ref();
        match path.symlink_metadata() {
            Ok(m) if m.is_file() => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            _ => return None,
        }
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        Some(Self {
            file: tempfile::NamedTempFile::new_in(dir).ok()?,
            path: path.to_owned(),
        })
    }

    pub(super) fn finish(self) -> Option<()> {
        self.file.as_file().sync_all().ok()?;
        self.file.persist(self.path).ok()?;
        Some(())
    }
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
    let n = cell_names.len();
    let d = donor_names.len();
    let pairs = d.checked_mul(d.checked_sub(1)?)? / 2;
    if out_dir.is_empty()
        || id_prob.dim() != (n, d)
        || doublet_prob.dim() != (n, pairs)
        || doublet_llr.len() != n
        || n_vars.len() != n
        || !cell_names.iter().chain(donor_names).all(|s| valid_field(s))
        || !id_prob
            .iter()
            .chain(doublet_prob)
            .all(|p| p.is_finite() && *p >= 0.0)
        || !n_vars.iter().all(|v| v.is_finite() && *v >= 0.0)
        || res.ambient_psi.as_ref().is_some_and(|p| {
            p.dim() != (n, d) || res.psi_llratio.as_ref().is_none_or(|v| v.len() != n)
        })
    {
        return None;
    }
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
        let pmax = id_prob[[i, best_s]];
        let (pdbl, pair) = if doublet_names.is_empty() {
            (0.0, "NA")
        } else {
            let best_d = vireo_base::argmax(doublet_prob.row(i).iter().copied());
            (doublet_prob[[i, best_d]], doublet_names[best_d].as_str())
        };
        prob_max.push(pmax);
        prob_doublet_out.push(pdbl);
        donor_singlet.push(donor_names[best_s].clone());
        donor_doublet.push(pair.to_owned());
        let mut donor_id = donor_names[best_s].clone();
        if pmax < 0.9 {
            donor_id = "unassigned".to_string();
        }
        if pdbl >= 0.9 {
            donor_id = "doublet".to_string();
        }
        if n_vars[i] < 10.0 {
            donor_id = "unassigned".to_string();
        }
        donor_ids.push(donor_id);
    }
    let mut outputs = Vec::new();
    let mut stage = |name: &str| {
        let output = Output::new(Path::new(out_dir).join(name))?;
        let file = output.file.reopen().ok()?;
        outputs.push(output);
        Some(file)
    };
    let mut f = stage("_log.txt")?;
    if writeln!(f, "logLik: {}", format_exp(lb_doublet, 3)).is_err()
        || writeln!(f, "thetas: \n{}", theta_shapes).is_err()
    {
        return None;
    }
    let mut counts = BTreeMap::<String, usize>::new();
    for id in &donor_ids {
        *counts.entry(id.clone()).or_insert(0) += 1;
    }
    let mut f = stage("summary.tsv")?;
    if writeln!(f, "Var1\tFreq").is_err() {
        return None;
    }
    for (id, count) in counts {
        if writeln!(f, "{id}\t{count}").is_err() {
            return None;
        }
    }
    let mut f = stage("donor_ids.tsv")?;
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
            n_vars[i],
            donor_singlet[i],
            donor_doublet[i],
            doublet_llr[i]
        )
        .is_err()
        {
            return None;
        }
    }
    let mut f = GzEncoder::new(
        BufWriter::new(stage("prob_singlet.tsv.gz")?),
        Compression::default(),
    );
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
    let mut f = GzEncoder::new(
        BufWriter::new(stage("prob_doublet.tsv.gz")?),
        Compression::default(),
    );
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
        writeln!(
            f,
            "{}",
            std::iter::once(cell_names[i].as_str())
                .chain(vals.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join("\t")
        )
        .ok()?;
    }
    f.finish().and_then(|mut w| w.flush()).ok()?;
    if let Some(ambient) = &res.ambient_psi {
        let llr = res.psi_llratio.as_ref()?;
        let mut f = stage("prop_ambient.tsv")?;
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
            vals.push(format!("{:.2}", llr[i]));
            if writeln!(f, "{}\t{}", cell_names[i], vals.join("\t")).is_err() {
                return None;
            }
        }
    }
    outputs.into_iter().try_for_each(Output::finish)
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
    let mut lines = BufReader::new(file).lines();
    let header = lines.next()?.ok()?;
    if header.split('\t').take(2).ne(["cell", "donor_id"]) {
        return None;
    }
    for line in lines {
        let line = line.ok()?;
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 2
            || cols[0].is_empty()
            || cols[1].is_empty()
            || cols[1].contains(['/', '\\'])
        {
            return None;
        }
        if cols[1] == "unassigned" || cols[1] == "doublet" {
            continue;
        }
        by_donor
            .entry(cols[1].to_string())
            .or_default()
            .push(cols[0].to_string());
    }
    for (donor, barcodes) in by_donor {
        let name = format!("{out_prefix}_{donor}.txt");
        if Path::new(&name).try_exists().ok()?
            && same_file::is_same_file(&name, donor_id_file).ok()?
        {
            return None;
        }
        let mut out = Output::new(name)?;
        for barcode in barcodes {
            let prefix = barcode.split('-').next().unwrap_or(&barcode);
            if writeln!(out.file, "{prefix}").is_err() {
                return None;
            }
        }
        out.finish()?;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn one_donor_has_no_doublet() {
        let dir = tempfile::tempdir().unwrap();
        let res = VireoWrapResult {
            id_prob: ndarray::array![[1.0]],
            doublet_prob: ndarray::Array2::zeros((1, 0)),
            doublet_llr: vec![0.0],
            ..Default::default()
        };
        write_donor_id(
            dir.path().to_str().unwrap(),
            &["A".into()],
            &["c".into()],
            &[20.0],
            &res,
        )
        .unwrap();
        let table = std::fs::read_to_string(dir.path().join("donor_ids.tsv")).unwrap();
        assert_eq!(
            table.lines().nth(1),
            Some("c\tA\t1.00e+00\t0.00e+00\t20\tA\tNA\t0.000")
        );
        let mut contents = String::new();
        flate2::read::GzDecoder::new(File::open(dir.path().join("prob_doublet.tsv.gz")).unwrap())
            .read_to_string(&mut contents)
            .unwrap();
        assert_eq!(contents, "cell\nc\n");
    }

    #[test]
    fn exponents_are_written_as_in_c() {
        assert_eq!(format_exp(1.0, 2), "1.00e+00");
        assert_eq!(format_exp(6.094e-8, 2), "6.09e-08");
        assert_eq!(format_exp(-1.5e120, 3), "-1.500e+120");
        assert_eq!(format_exp(0.0, 2), "0.00e+00");
    }

    #[test]
    fn whitelist_rejects_bad_headers_and_aliases() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_A.txt");
        let input = path.to_str().unwrap();
        let prefix = dir.path().join("test");
        let prefix = prefix.to_str().unwrap();
        std::fs::write(&path, "bad header").unwrap();
        assert!(make_whitelists(input, prefix).is_none());
        let data = "cell\tdonor_id\nc-1\tA\n";
        std::fs::write(&path, data).unwrap();
        assert!(make_whitelists(input, prefix).is_none());
        assert_eq!(std::fs::read_to_string(path).unwrap(), data);
    }

    #[test]
    fn sparse_subset_rebases_indices_and_offsets() {
        let cells = CellData {
            variants: vec!["b".into()],
            ..Default::default()
        };
        let rows = vec![
            vec!["AD".into(), "1".into(), ".".into()],
            vec!["AD".into(), ".".into(), "4".into()],
        ];
        let (info, counts) = vcf_utils::parse_sample_info(&rows, true, None).unwrap();
        let donor = vcf_utils::VcfData {
            samples: vec!["x".into(), "y".into()],
            variants: vec!["a".into(), "b".into()],
            geno_info: Some(info),
            n_snp_tagged: counts,
            ..Default::default()
        };
        let (_, mut subset) = match_donor_VCF(cells.clone(), donor).unwrap();
        let g = subset.geno_info.as_ref().unwrap();
        assert_eq!(g.i64_vecs["indptr"], [0, 1]);
        assert_eq!(g.i64_vecs["indices"], [1]);
        assert_eq!(g.string_vecs["AD"], ["4"]);
        subset.samples.clear();
        assert!(match_donor_VCF(cells, subset).is_none());
    }

    #[test]
    fn invalid_results_and_failing_output_keep_the_old_file() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("_log.txt");
        std::fs::write(&log, b"old").unwrap();
        let write = |r: &VireoWrapResult| {
            write_donor_id(
                dir.path().to_str().unwrap(),
                &["A".into()],
                &["c".into()],
                &[20.0],
                r,
            )
        };
        assert!(write(&VireoWrapResult::default()).is_none());
        let mut res = VireoWrapResult {
            id_prob: ndarray::array![[1.0]],
            doublet_prob: ndarray::Array2::zeros((1, 0)),
            doublet_llr: vec![0.0],
            ..Default::default()
        };
        res.ambient_psi = Some(ndarray::Array2::zeros((0, 0)));
        assert!(write(&res).is_none());
        res.ambient_psi = None;
        std::fs::create_dir(dir.path().join("summary.tsv")).unwrap();
        assert!(write(&res).is_none());
        assert_eq!(std::fs::read(log).unwrap(), b"old");
    }
}
