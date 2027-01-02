//! Synthetic mixture of BAM files from multiple samples.
//!
//! Ported from the original Python implementation by Yuanhua Huang (2019-06-15).

#[cfg(feature = "cli")]
use crate::cli_args;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::BTreeSet;
#[cfg(feature = "cli")]
use std::fs;
use std::io::Write;
use std::path::Path;

/// Identity callback used as a placeholder progress reporter.
///
/// Mirrors the Python `show_progress` helper that is passed as a callback to
/// `multiprocessing.Pool.apply_async`; it simply returns its argument unchanged.
pub fn show_progress<T>(rv: T) -> T {
    rv
}

/// Generate cell barcodes by down-sampling each input sample.
///
/// Each per-sample list is shuffled and truncated to `n_cell_each` entries.
/// The first sample is further truncated to `minor_sample * n_cell_each` cells.
/// Returns `None` if any sample has fewer than `n_cell_each` barcodes.
pub fn sample_barcodes(
    mut barcodes: Vec<Vec<String>>,
    n_cell_each: usize,
    minor_sample: f64,
    seed: Option<u64>,
) -> Option<Vec<Vec<String>>> {
    if !(0.0..=1.0).contains(&minor_sample) {
        return None;
    }
    let seed = seed.unwrap_or(0);
    let mut rng = StdRng::seed_from_u64(seed);
    for sample in &mut barcodes {
        if sample.len() < n_cell_each {
            return None;
        }
        sample.shuffle(&mut rng);
        sample.truncate(n_cell_each);
    }
    if let Some(first) = barcodes.first_mut() {
        first.truncate((minor_sample * n_cell_each as f64).round_ties_even() as usize);
    }
    Some(barcodes)
}

/// Update cell barcodes with a sample id and inject synthetic doublets.
///
/// `barcodes` is a list of samples, each holding the barcodes for that sample.
/// When `sample_suffix` is true, the last character of every barcode is replaced
/// with the 1-based sample index. Doublets are then created at the given
/// `doublet_rate` (defaulting to `n_cells / 100_000`), tagging each pairing with
/// `S` (same sample) or `D` (different samples). Writes `barcodes_pool.tsv` and
/// `cell_info.tsv` into `out_dir`. Returns `None` on invalid rate or I/O error.
pub fn pool_barcodes(
    barcodes: &[Vec<String>],
    out_dir: &str,
    doublet_rate: Option<f64>,
    sample_suffix: bool,
    seed: Option<u64>,
) -> Option<Vec<Vec<String>>> {
    let seed = seed.unwrap_or(0);
    if out_dir.is_empty()
        || barcodes
            .iter()
            .flatten()
            .any(|b| b.is_empty() || b.contains(['\t', '\n', '\r']))
    {
        return None;
    }
    let mut barcodes_out = if sample_suffix {
        barcodes
            .iter()
            .enumerate()
            .map(|(ss, sample)| {
                sample
                    .iter()
                    .map(|x| {
                        let mut prefix = x.clone();
                        prefix.pop();
                        format!("{prefix}{}", ss + 1)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    } else {
        barcodes.to_vec()
    };
    let mut flat: Vec<String> = barcodes_out.iter().flatten().cloned().collect();
    let n_cells = flat.len();
    let doublet_rate = doublet_rate.unwrap_or(n_cells as f64 / 100000.0);
    if !(0.0..=1.0).contains(&doublet_rate) {
        return None;
    }
    let n_doublets = if doublet_rate == 0.0 {
        0
    } else {
        (n_cells as f64 / (1.0 + 1.0 / doublet_rate)).round_ties_even() as usize
    };
    // A pairing uses two distinct entries, even if the requested fraction rounds up.
    let n_doublets = n_doublets.min(n_cells / 2);
    let mut end = 0;
    let sample_ends: Vec<_> = barcodes
        .iter()
        .map(|sample| {
            end += sample.len();
            end
        })
        .collect();
    let sample_of = |index: usize| sample_ends.partition_point(|&last| last <= index);
    let mut perm_idx: Vec<usize> = (0..n_cells).collect();
    perm_idx.shuffle(&mut StdRng::seed_from_u64(seed));
    for ii in 0..n_doublets {
        let a = perm_idx[ii];
        let b = perm_idx[ii + n_doublets];
        let same_sample = sample_of(a) == sample_of(b);
        let barcode = format!("{}{}", flat[a], if same_sample { "S" } else { "D" });
        flat[a] = barcode.clone();
        flat[b] = barcode;
    }
    let mut start = 0;
    for sample in &mut barcodes_out {
        let n = sample.len();
        *sample = flat[start..start + n].to_vec();
        start += n;
    }
    let unique: BTreeSet<String> = flat.into_iter().collect();
    let paths = output_paths(out_dir);
    crate::vireo_snp::vireo::check_output_paths(&[], &paths).ok()?;
    let mut pooled = tempfile::NamedTempFile::new_in(out_dir).ok()?;
    for barcode in unique {
        writeln!(pooled, "{barcode}").ok()?;
    }
    let mut info = tempfile::NamedTempFile::new_in(out_dir).ok()?;
    writeln!(info, "CB_pool\tCB_origin\tSample_id").ok()?;
    for (ss, sample) in barcodes_out.iter().enumerate() {
        for (ii, cb_pool) in sample.iter().enumerate() {
            writeln!(info, "{}\t{}\t{}", cb_pool, barcodes[ss][ii], ss + 1).ok()?;
        }
    }
    pooled.flush().ok()?;
    info.flush().ok()?;
    pooled.persist(&paths[0]).ok()?;
    info.persist(&paths[1]).ok()?;
    Some(barcodes_out)
}

fn output_paths(dir: &str) -> [std::path::PathBuf; 2] {
    ["barcodes_pool.tsv", "cell_info.tsv"].map(|name| Path::new(dir).join(name))
}

/// Fetch reads overlapping the given chromosomal positions from each input BAM,
/// rewrite their cell-barcode tags using the input/output mapping, and write
/// the deduplicated reads to `outbam`.
///
/// Placeholder stub for the Python `fetch_reads`; BAM I/O is not yet wired up
/// in the Rust port, so this currently returns `None`.
pub fn fetch_reads(
    _samfile_list: &[String],
    _chroms: &[String],
    _positions: &[i64],
    _outbam: &str,
    _barcodes_in: &[Vec<String>],
    _barcodes_out: Option<&[Vec<String>]>,
    _cell_tag: &str,
    _test_val: i64,
) -> Option<()> {
    None
}

/// Merge multiple BAMs into a single output, rewriting the cell-barcode tag of
/// every read using the per-sample `barcodes_in` -> `barcodes_out` mapping and
/// dropping duplicate read names.
///
/// Placeholder stub for the Python `merge_bams`; BAM I/O is not yet wired up in
/// the Rust port, so this currently returns `None`.
pub fn merge_bams(
    _samfile_list: &[String],
    _outbam: &str,
    _barcodes_in: &[Vec<String>],
    _barcodes_out: Option<&[Vec<String>]>,
    _cell_tag: &str,
) -> Option<()> {
    None
}

/// Command-line logic of the synthetic-pool tool.
///
/// Loads the barcodes of every sample, optionally down-samples them, and pools
/// them into `barcodes_pool.tsv` and `cell_info.tsv`. Unlike the original it
/// does not write the pooled BAM file, and says so. Returns a message for the
/// user on any argument, input or output error.
#[cfg(feature = "cli")]
pub fn run_cli(args: &[String]) -> Result<(), String> {
    let args = &cli_args::split_equals(args)?[..];
    let mut sam_files = None;
    let mut barcodes_files = None;
    let mut region_file = None;
    let mut noregion_file = false;
    let mut doublet_rate = None;
    let mut out_dir = None;
    let mut n_cell = None;
    let mut minor_sample = 1.0;
    let mut random_seed = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--samFiles" | "-s" => sam_files = Some(cli_args::value(args, &mut i)?),
            "--barcodeFiles" | "-b" => barcodes_files = Some(cli_args::value(args, &mut i)?),
            "--regionFile" | "-r" => region_file = Some(cli_args::value(args, &mut i)?),
            "--noregionFile" => noregion_file = true,
            "--doubletRate" | "-d" => doublet_rate = Some(cli_args::parsed(args, &mut i)?),
            "--outDir" | "-o" => out_dir = Some(cli_args::value(args, &mut i)?),
            "--nCELL" => n_cell = Some(cli_args::parsed::<usize>(args, &mut i)?),
            "--minorSAMPLE" => minor_sample = cli_args::parsed(args, &mut i)?,
            "--randomSEED" => random_seed = Some(cli_args::parsed::<u64>(args, &mut i)?),
            // These only affect how the BAM file is made.
            "--nproc" | "-p" => {
                if cli_args::parsed::<usize>(args, &mut i)? == 0 {
                    return Err("--nproc must be positive".into());
                }
            }
            "--test" => {
                cli_args::parsed::<i64>(args, &mut i)?;
            }
            "--shuffle" => {}
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    if !(0.0..=1.0).contains(&minor_sample)
        || doublet_rate.is_some_and(|rate| !(0.0..=1.0).contains(&rate))
    {
        return Err("rates and ratios must be between 0 and 1".into());
    }
    if n_cell == Some(0) {
        return Err("--nCELL must be positive".into());
    }
    if noregion_file && region_file.is_some() {
        return Err("--regionFile (-r) and --noregionFile are mutually exclusive".to_string());
    }
    let out_dir = out_dir.ok_or("need --outDir for output files")?;
    let sam_files = sam_files.ok_or("need --samFiles")?;
    let barcodes_files = barcodes_files.ok_or("need --barcodeFiles")?;
    if sam_files.split(',').count() != barcodes_files.split(',').count() {
        return Err("the numbers of barcode files and sam files differ".to_string());
    }
    let inputs: Vec<_> = sam_files
        .split(',')
        .chain(barcodes_files.split(','))
        .chain(region_file.as_deref())
        .map(std::path::PathBuf::from)
        .collect();
    if inputs.iter().any(|path| path.as_os_str().is_empty()) {
        return Err("empty file name".into());
    }
    let mut barcodes_in = Vec::new();
    for path in barcodes_files.split(',') {
        let text = fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        barcodes_in.push(
            text.lines()
                .map(|line| line.trim_end().to_string())
                .collect::<Vec<_>>(),
        );
    }
    if let Some(n_cell) = n_cell {
        barcodes_in = sample_barcodes(barcodes_in, n_cell, minor_sample, random_seed)
            .ok_or_else(|| format!("a sample has fewer than {n_cell} barcodes"))?;
    }
    fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {out_dir}: {e}"))?;
    crate::vireo_snp::vireo::check_output_paths(&inputs, &output_paths(&out_dir))
        .map_err(|e| e.to_string())?;
    pool_barcodes(&barcodes_in, &out_dir, doublet_rate, true, random_seed).ok_or_else(|| {
        format!("failed to pool the barcodes into {out_dir} (the doublet rate must be 0 to 1)")
    })?;
    cli_args::warning(
        "this version does not write pooled.sorted.bam, \
         only barcodes_pool.tsv and cell_info.tsv.",
    );
    Ok(())
}

#[cfg(feature = "cli")]
const USAGE: &str = "\
Usage: synth_pool [options]

Pools cell barcodes of several samples, with synthetic doublets. Writes
barcodes_pool.tsv and cell_info.tsv; unlike the original, no pooled BAM file.

  -s, --samFiles LIST      input BAM or SAM files, comma separated
  -b, --barcodeFiles LIST  input barcode files, comma separated
  -o, --outDir DIR         directory for output files
  -d, --doubletRate RATE   doublet rate [default: n/100000]
      --nCELL N            number of cells in each sample
      --minorSAMPLE RATIO  ratio size of minor sample [default: 1.0]
      --randomSEED N       random seed
  -h, --help               show this help

Accepted, but only relevant for the BAM file:
  -r, --regionFile, --noregionFile, -p, --nproc, --shuffle, --test";

/// Command-line entry point of `synth_pool`. Ends the process with a non-zero
/// status when no arguments were given or the run fails.
#[cfg(feature = "cli")]
pub fn main() {
    cli_args::run_program("synth_pool", USAGE, run_cli);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pairs_respect_input_groups_and_character_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_str().unwrap();
        let samples = vec![vec!["aé".into()], vec!["bα".into()]];
        let result = pool_barcodes(&samples, path, Some(1.0), true, Some(42)).unwrap();
        assert_eq!(result[0], result[1]);
        assert!(result[0][0].ends_with('D'));
        let samples = vec![vec!["a".into(), "b".into(), "c".into()]];
        let result = pool_barcodes(&samples, path, Some(1.0), false, None).unwrap();
        assert_eq!(result[0].iter().filter(|v| v.ends_with('S')).count(), 2);
    }
    #[test]
    fn sampling_checks_ratios_and_rounds_ties_even() {
        let samples = vec![vec!["X".to_owned(); 5]];
        assert!(sample_barcodes(samples.clone(), 5, f64::NAN, None).is_none());
        assert_eq!(sample_barcodes(samples, 5, 0.5, None).unwrap()[0].len(), 2);
    }
}
