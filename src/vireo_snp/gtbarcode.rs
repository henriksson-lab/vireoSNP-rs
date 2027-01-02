//! Generator of genotype barcodes for discriminatory variants.
//!
//! Rust port of vireoSNP's `GTbarcode` command-line entry point: loads donor
//! genotypes from a VCF, filters low-quality variants, selects a minimal set
//! of variants that discriminate the donors, and writes a TSV barcode table
//! (optionally accompanied by a plot).

#[cfg(feature = "cli")]
use crate::cli_args;
#[cfg(feature = "cli")]
use crate::vireo_snp::plot::base_plot;
#[cfg(feature = "cli")]
use crate::vireo_snp::utils::variant_select;
#[cfg(feature = "cli")]
use crate::vireo_snp::utils::vcf_utils;
#[cfg(feature = "cli")]
use crate::vireo_snp::utils::vireo_base;
#[cfg(feature = "cli")]
use ndarray::Array2;
#[cfg(feature = "cli")]
use std::fs;
#[cfg(feature = "cli")]
use std::io::Write;
#[cfg(feature = "cli")]
use std::path::Path;

/// CLI entry point for the `GTbarcode` tool.
///
/// Parses command-line arguments, loads a donor VCF, filters variants by
/// coverage (`DP > 20`) and noise (`OTH/DP < 0.05`) — optionally excluding
/// homozygous-alt sites — then picks a discriminating variant set via
/// [`variant_select`](crate::vireo_snp::utils::variant_select::variant_select)
/// and writes the resulting barcode table (and an optional plot) to disk.
///
/// Returns a message for the user on any argument, input or output error.
#[cfg(feature = "cli")]
pub fn run_cli(args: &[String]) -> Result<(), String> {
    let args = &cli_args::split_equals(args)?[..];
    let mut vcf_file = None;
    let mut out_file = None;
    let mut geno_tag = "GT".to_string();
    let mut no_homo_alt = false;
    let mut no_plot = false;
    let mut fig_size: (f64, f64) = (4.0, 2.0);
    let mut fig_format = base_plot::default_plot_format().to_string();
    let mut rand_seed = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vcfFile" | "-i" => vcf_file = Some(cli_args::value(args, &mut i)?),
            "--outFile" | "-o" => out_file = Some(cli_args::value(args, &mut i)?),
            "--genoTag" | "-t" => geno_tag = cli_args::value(args, &mut i)?,
            "--noHomoAlt" => no_homo_alt = true,
            "--noPlot" => no_plot = true,
            "--figSize" => {
                let text = cli_args::value(args, &mut i)?;
                fig_size = text
                    .split_once(',')
                    .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
                    .ok_or_else(|| format!("invalid value {text} for option --figSize"))?;
            }
            "--figFormat" => fig_format = cli_args::value(args, &mut i)?,
            "--randSeed" => rand_seed = Some(cli_args::parsed::<u64>(args, &mut i)?),
            other => return Err(format!("unknown option {other}")),
        }
        i += 1;
    }
    if ![fig_size.0, fig_size.1]
        .iter()
        .all(|n| n.is_finite() && *n > 0.0)
    {
        return Err("--figSize requires two positive finite numbers".into());
    }
    let plot = cfg!(feature = "plotting") && !no_plot;
    if plot
        && !fig_format.eq_ignore_ascii_case("svg")
        && !(cfg!(feature = "plotting-pdf") && fig_format.eq_ignore_ascii_case("pdf"))
    {
        return Err(format!("unsupported figure format {fig_format}"));
    }
    let vcf_file = vcf_file.ok_or("need genotype data in vcf file (--vcfFile)")?;
    let out_file = out_file.unwrap_or_else(|| {
        let parent = Path::new(&vcf_file)
            .parent()
            .unwrap_or_else(|| Path::new("."));
        parent.join("GTbarcode.tsv").to_string_lossy().into_owned()
    });
    let donor_vcf = vcf_utils::load_VCF(&vcf_file, true, true, false, None)
        .ok_or_else(|| format!("failed to read VCF {vcf_file}"))?;
    let geno = donor_vcf
        .geno_info
        .as_ref()
        .and_then(|m| m.string_matrices.get(&geno_tag))
        .ok_or_else(|| format!("no {geno_tag} tag in {vcf_file}; try another --genoTag"))?;
    let donor_gpb = vcf_utils::parse_donor_GPb(geno, &geno_tag, 0.0)
        .ok_or_else(|| format!("failed to parse genotype tag {geno_tag} in {vcf_file}"))?;
    let var_ids = donor_vcf.variants.clone();
    let sample_ids = donor_vcf.samples.clone();
    let info = donor_vcf
        .fixed_info
        .get("INFO")
        .cloned()
        .unwrap_or_else(|| vec![String::new(); var_ids.len()]);
    if sample_ids.is_empty()
        || info.len() != var_ids.len()
        || donor_gpb.shape()[0] != var_ids.len()
        || donor_gpb.shape()[1] != sample_ids.len()
        || donor_gpb.shape()[2] == 0
    {
        return Err(format!("inconsistent table dimensions in {vcf_file}"));
    }
    let mut gt_vals = Array2::<f64>::zeros((donor_gpb.shape()[0], donor_gpb.shape()[1]));
    for v in 0..donor_gpb.shape()[0] {
        for d in 0..donor_gpb.shape()[1] {
            let best = vireo_base::argmax((0..donor_gpb.shape()[2]).map(|g| donor_gpb[[v, d, g]]));
            gt_vals[[v, d]] = best as f64;
        }
    }
    let mut keep = Vec::new();
    let mut dp_values = Vec::new();
    for (idx, text) in info.iter().enumerate() {
        let count = |v: &str| {
            if v == "." {
                return Ok(0.0);
            }
            v.parse::<f64>()
                .ok()
                .filter(|n| n.is_finite() && *n >= 0.0)
                .ok_or_else(|| format!("invalid count {v} in {vcf_file} at variant {}", idx + 1))
        };
        let mut dp = 0.0;
        let mut oth = 0.0;
        for field in text.split(';') {
            if let Some(v) = field.strip_prefix("DP=") {
                dp = count(v)?;
            } else if let Some(v) = field.strip_prefix("OTH=") {
                oth = count(v)?;
            }
        }
        let max_gt = gt_vals
            .row(idx)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if dp > 20.0 && oth / dp < 0.05 && (!no_homo_alt || max_gt < 2.0) {
            keep.push(idx);
            dp_values.push(dp);
        }
    }
    let mut gt_use = Array2::<f64>::zeros((keep.len(), gt_vals.ncols()));
    let mut var_use = Vec::new();
    for (new_i, &old_i) in keep.iter().enumerate() {
        gt_use.row_mut(new_i).assign(&gt_vals.row(old_i));
        var_use.push(var_ids[old_i].clone());
    }
    if keep.is_empty() {
        return Err("no variants left after filtering (DP > 20, OTH/DP < 0.05)".to_string());
    }
    let seed = rand_seed.unwrap_or(0);
    let (entropy, barcode_set, variant_set) =
        variant_select::variant_select(&gt_use, Some(&dp_values), seed)
            .ok_or("failed to select variants")?;
    if entropy < (sample_ids.len() as f64).log2() - 1e-9 {
        cli_args::warning("the variants can't distinguish all samples.");
    }
    let write_error = |e: std::io::Error| format!("cannot write {out_file}: {e}");
    let dst = Path::new(&out_file);
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(write_error)?;
    let plot = plot && !variant_set.is_empty();
    let mut outputs = vec![dst.to_owned()];
    if plot {
        outputs.push(dst.with_extension(&fig_format));
    }
    crate::vireo_snp::vireo::check_output_paths(&[vcf_file.into()], &outputs)
        .map_err(write_error)?;
    let mut f = tempfile::NamedTempFile::new_in(parent).map_err(write_error)?;
    let mut header = vec!["variants".to_string()];
    header.extend(sample_ids.iter().cloned());
    writeln!(f, "{}", header.join("\t")).map_err(write_error)?;
    for &i in &variant_set {
        let values: Vec<String> = gt_use.row(i).iter().map(|v| format!("{v:.0}")).collect();
        writeln!(f, "{}\t{}", var_use[i], values.join("\t")).map_err(write_error)?;
    }
    f.flush().map_err(write_error)?;
    if plot {
        let selected_vars: Vec<String> = variant_set.iter().map(|&i| var_use[i].clone()).collect();
        base_plot::save_minicode_plot(
            &out_file,
            &barcode_set,
            Some(&selected_vars),
            Some(&sample_ids),
            fig_size,
            &fig_format,
        )
        .ok_or_else(|| format!("failed to plot the barcode as {fig_format}"))?;
    }
    f.persist(dst).map_err(|e| write_error(e.error))?;
    Ok(())
}

#[cfg(feature = "cli")]
const USAGE: &str = "\
Usage: GTbarcode [options]

  -i, --vcfFile FILE    VCF file with the genotypes of the samples
  -o, --outFile FILE    output file [default: $vcfFile/GTbarcode.tsv]
  -t, --genoTag TAG     donor genotype tag: GT, GP or PL [default: GT]
      --noHomoAlt       filter out variants with homozygous ALT
      --noPlot          do not plot the barcode
      --figSize W,H     size of the figure [default: 4,2]
      --figFormat FMT   format of the figure: svg, or pdf if built with plotting-pdf
      --randSeed N      seed for picking among equally good variants
  -h, --help            show this help";

/// Command-line entry point of `GTbarcode`. Ends the process with a non-zero
/// status when no arguments were given or the run fails.
#[cfg(feature = "cli")]
pub fn main() {
    cli_args::run_program("GTbarcode", USAGE, run_cli);
}

#[cfg(all(test, feature = "cli"))]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_figure_sizes_and_incomplete_options() {
        for value in ["NaN,1", "1,0", "3,2,1", "3,inf"] {
            assert!(run_cli(&[format!("--figSize={value}")])
                .unwrap_err()
                .contains("--figSize"));
        }
        assert!(run_cli(&["-i".into(), "-o".into()])
            .unwrap_err()
            .contains("missing value"));
    }
}
