# vireosnp-rs

Rust translation of [vireoSNP 0.5.9](https://github.com/single-cell-genetics/vireo/tree/fca4f2c0c724e1964e7fbaad118ebd49319fbbc7), including upstream changes through `fca4f2c`.

* 2027-01-02 — 0.2.0 supports single donors, shared priors and partially missing genotype calls. Checked sparse access, input parsing and output handling. See [changes](CHANGELOG.md), [upstream issues](UPSTREAM_BUGS.md) and [differences](DEVIATIONS.md).
* 2026-08-01: CI added; fixed hdf5 dep
* 2026-05-10: Possibly working, near 4x faster primarily due to differences in VCF parsing. May add support for more compact file formats in the future. Be vigilant to early translation errors

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Usage

### Library

Add the crate with default features disabled:

```toml
[dependencies]
vireosnp-rs = { git = "https://github.com/henriksson-lab/vireoSNP-rs.git", default-features = false }
```

The high-level API covers the main Vireo workflow:

```rust
use vireosnp_rs::{fit, Result};

fn main() -> Result<()> {
    let result = fit("cellSnp2bOutput")
        .with_donors("donors.cellSNP.vcf.gz")
        .genotype_tag("GT")
        .seed(1)
        .run()?;

    println!("{} cells assigned", result.cell_names.len());
    Ok(())
}
```

To infer donors without a donor VCF:

```rust
use vireosnp_rs::{fit, Result};

fn main() -> Result<()> {
    let result = fit("cellSnp2bOutput")
        .infer_donors(4)
        .doublets(true)
        .run()?;

    result.write_outputs("vireo_out")?;
    Ok(())
}
```

The Rust library name is `vireosnp_rs`, matching the package name `vireosnp-rs`.

Lower-level translated functions remain available under `vireosnp_rs::vireo_snp::utils` for audit-oriented or custom workflows. The main one is `vireo_wrap`, which is the translated fitting engine called by the high-level API and the `vireoSNP` command.

```rust
use ndarray::array;
use vireosnp_rs::{vireo_snp::utils::{count_matrix::CountMatrix, vireo_wrap}, Result, VireoError};

fn main() -> Result<()> {
    // Rows are variants, columns are cells.
    let ad = CountMatrix::from(&array![[0., 4., 1.], [3., 0., 3.]]);
    let dp = CountMatrix::from(&array![[5., 4., 5.], [3., 5., 4.]]);
    let result = vireo_wrap::vireo_wrap(
        &ad, &dp, None, Some(2), true, // two donors, learn genotypes
        3, Some(1), true,             // three starts, seed, check doublets
        20, 3, 0, Some("distance"),   // initial iterations, theta delay, extra donors, selection
        false, 1, false, false, 3,    // ambient, workers, ASE, fixed beta sum, genotype states
    ).ok_or(VireoError::ModelFitFailed)?;

    println!("assignment matrix: {:?}", result.id_prob.dim());
    Ok(())
}
```

When upgrading from 0.1, pass sparse `CountMatrix` values to the fitting functions.
Handle the `Option` returned by `row` and `select_rows`. Input depths must be finite
and satisfy `0 <= AD <= DP`. A single donor produces zero doublet columns.
Output files are staged and replaced individually. A later write failure can
leave a partially updated directory.

### Plotting

Default builds write vireo plot artifacts as SVG files. SVG plotting is intended
to be portable across Linux, macOS, and Windows without native graphics
libraries.

PDF plotting is available behind the optional `plotting-pdf` feature:

```sh
cargo build --features plotting-pdf
```

Enabling `plotting-pdf` pulls in Cairo-based dependencies and may require native
system packages such as `pkg-config`, Cairo development headers, and font
configuration libraries. This feature is therefore less portable, especially in
CI and on Windows.

The same high-level API is available as a runnable example:

```sh
cargo run --example high_level -- cellSnp2bOutput donors.cellSNP.vcf.gz vireo_out
```

### CLI

The command-line entry points are optional and are disabled by default. Install them with the `cli` feature:

```sh
cargo install --git https://github.com/henriksson-lab/vireoSNP-rs.git --features cli
```

Then run the translated entry points:

```sh
vireoSNP \
  --cellData cellSnp2bOutput \
  --donorFile donors.cellSNP.vcf.gz \
  --outDir vireo_out

GTbarcode \
  --vcfFile donors.cellSNP.vcf.gz \
  --outFile GTbarcode.tsv

synth_pool \
  --samFiles sample1.bam,sample2.bam \
  --barcodeFiles sample1.barcodes.tsv,sample2.barcodes.tsv \
  --noregionFile \
  --outDir pooled
```

`synth_pool` writes pooled barcode tables only. BAM rewriting and merging are unsupported.

## Testing

The integration tests use the original project's fixtures. On a fresh checkout run

```sh
git clone https://github.com/single-cell-genetics/vireo.git vireo
git -C vireo checkout fca4f2c0c724e1964e7fbaad118ebd49319fbbc7
python3 -m pip install numpy==2.4.2 scipy==1.15.2
VIREO_REQUIRE_PYTHON=1 cargo test --features cli
```

The environment variable makes missing or failing Python comparisons fatal.
Without it, the four Python probes can skip when dependencies are unavailable.

## Benchmarks

### 2027-01-02 • Public GSE96583 rerun

The benchmark uses Kang et al. GSE96583/SRP102802, a public mixed-donor 10x PBMC demuxlet study. `SRR5398235` chr22 alignments were streamed
from SRA with `sam-dump`; the SRA SAM records already include `CB` cell barcode
and `UB` UMI tags. A covered-position 1000 Genomes phase 3 chr22 VCF was used as
the candidate SNP list, and cellsnp-lite generated a standard cellSNP directory
at `.tmp/vireo_gse96583/SRR5398235/cellsnp_chr22_covered50k`.

Prepared input shape: 3,838 variants x 12,856 cells, with 21,672 DP matrix
entries and 442 AD matrix entries.

```sh
RUN=SRR5398235 REGION=22 \
  ROOT=/data/henriksson/github/pres/pres_rustification/.tmp/vireo_gse96583 \
  /data/henriksson/github/pres/pres_rustification/tools/prepare_gse96583_vireo_cellsnp.sh

cargo build --release --example speed_rust
export CELL_SNP_DIR=/data/henriksson/github/pres/pres_rustification/.tmp/vireo_gse96583/SRR5398235/cellsnp_chr22_covered50k
BENCH_REPEATS=1 /usr/bin/time -v python3 benches/speed_python.py
python3 /data/henriksson/github/pres/pres_rustification/tools/run_vireo_cellsnp_benchmark.py \
  --vireo-repo "$PWD" --cell-snp-dir "$CELL_SNP_DIR" \
  --out-dir "$(mktemp -d)" --repeats 1
```

One process per implementation on Linux, Rust 0.2.0 release and Python 3.12
with NumPy 2.4.2 and SciPy 1.15.2. Paths to the external preparation and
comparison scripts above refer to the benchmark host.

| Implementation | Status | Wall time | Peak RSS (KiB) |
|---|---|---:|---:|
| Rust | completed | 0.51 s | 29,440 |
| Upstream Python, unchanged | SciPy binom TypeError | 1.81 s to failure | 380,932 |
| Python with compatibility patch | completed | 1.79 s | 381,604 |

The compatibility harness converts small slices to dense integers and uses
log gamma differences for the binomial coefficient. Rust completed the same
task list in 29% of its wall time and used 7.7% of its peak RSS.

This measures startup and file handling heavily. With no per-cell VCF in the
prepared directory, both programs load the upstream cells.cellSNP.vcf.gz
fixture for the VCF task. That step took 0.47 s in Rust and 0.85 s in Python.
The 80 × 60 and 50 × 24 fitting slices have zero covered entries. These
numbers do not establish a speedup for fitting a full dataset.

## Citation

Please cite the original software:

> Yuanhua Huang, Davis J. McCarthy, and Oliver Stegle. Vireo: Bayesian demultiplexing of pooled single-cell RNA-seq data without genotype reference. Genome Biology 20, 273 (2019). <https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1865-2>

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029


## License

Apache-2.0
