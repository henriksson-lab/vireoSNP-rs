# vireosnp-rs

Faithful Rust translation of `vireoSNP`, commit  `e3654633f7663732572c03c5dcf9fb00ec43b653`

* 2026-08-01: CI added; fixed hdf5 dep
* 2026-05-10: Possibly working, near 4x faster primarily due to differences in VCF parsing. May add support for more compact file formats in the future. Be vigilant to early translation errors


## This is an LLM-mediated faithful (hopefully) translation, not the original code! 

Most users should probably first see if the existing original code works for them, unless they have reason otherwise. The original source
may have newer features and it has had more love in terms of fixing bugs. In fact, we aim to replicate bugs if they are present, for the
sake of reproducibility! (but then we might have added a few more in the process)

There are however cases when you might prefer this Rust version. We generally agree with [this manifesto](https://rewrites.bio/) but more specifically:
* We have had many issues with ensuring that our software works using existing containers (Docker, PodMan, Singularity). One size does not fit all and it eats our resources trying to keep up with every way of delivering software
* Common package managers do not work well. It was great when we had a few Linux distributions with stable procedures, but now there are just too many ecosystems (Homebrew, Conda). Conda has an NP-complete resolver which does not scale. Homebrew is only so-stable. And our dependencies in Python still break. These can no longer be considered professional serious options. Meanwhile, Cargo enables multiple versions of packages to be available, even within the same program(!)
* The future is the web. We deploy software in the web browser, and until now that has meant Javascript. This is a language where even the == operator is broken. Typescript is one step up, but a game changer is the ability to compile Rust code into webassembly, enabling performance and sharing of code with the backend. Translating code to Rust enables new ways of deployment and running code in the browser has especial benefits for science - researchers do not have deep pockets to run servers, so pushing compute to the user enables deployment that otherwise would be impossible
* Old CLI-based utilities are bad for the environment(!). A large amount of compute resources are spent creating and communicating via small files, which we can bypass by using code as libraries. Even better, we can avoid frequent reloading of databases by hoisting this stage, with up to 100x speedups in some cases. Less compute means faster compute and less electricity wasted
* LLM-mediated translations may actually be safer to use than the original code. This article shows that [running the same code on different operating systems can give somewhat different answers](https://doi.org/10.1038/nbt.3820). This is a gap that Rust+Cargo can reduce. Typesafe interfaces also reduce coding mistakes and error handling, as opposed to typical command-line scripting

But:

* **This approach should still be considered experimental**. The LLM technology is immature and has sharp corners. But there are opportunities to reap, and the genie is not going back into the bottle. This translation is as much aimed to learn how to improve the technology and get feedback on the results.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug reports to the original developers**. Use our Github issues page instead.
* **Do not trust the benchmarks on this page**. They are used to help evaluate the translation. If you want improved performance, you generally have to use this code as a library, and use the additional tricks it offers. We generally accept performance losses in order to reduce our dependency issues
* **Check the original Github pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information
* **If you are the author of the original code and wish to move to Rust, you can obtain ownership of this repository and crate**. Until then, our commitment is to offer an as-faithful-as-possible translation of a snapshot of your code. If we find serious bugs, we will report them to you. Otherwise we will just replicate them, to ensure comparability across studies that claim to use package XYZ v.666. Think of this like a fancy Ubuntu .deb-package of your software - that is how we treat it
* **Seeded random initialization is deterministic in Rust, but reproducing NumPy's legacy RNG stream exactly is out of scope.** Seeded Python and Rust runs should not be expected to produce byte-identical random initializations.

This blurb might be out of date. Go to [this page](https://github.com/henriksson-lab/rustification) for the latest information and further information about how we approach translation

## Usage

### Library

Add the crate with default features disabled:

```toml
[dependencies]
vireosnp-rs = { version = "0.1", default-features = false }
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
use ndarray::Array2;
use vireosnp_rs::{vireo_snp::utils::vireo_wrap, Result};

fn main() -> Result<()> {
    // AD and DP are variant-by-cell matrices.
    let ad = Array2::<f64>::zeros((100, 20));
    let dp = Array2::<f64>::zeros((100, 20));

    let result = vireo_wrap::vireo_wrap(
        &ad,
        &dp,
        None,             // optional GT prior: variants x donors x genotypes
        Some(4),          // number of donors when no GT prior is supplied
        true,             // learn GT
        20,               // max EM iterations
        Some(1),          // random seed
        true,             // check doublets
        20,               // doublet iterations
        3,                // genotype states
        0,                // extra donors
        Some("distance"), // initial donor selection
        false,            // no GT mode
        4,                // nproc; requires the optional parallel feature for Rayon use
        false,            // output donor-specific AD/DP
        false,            // check ambient RNA
        3,                // number of initial models
    )?;

    println!("assignment matrix: {:?}", result.id_prob.dim());
    Ok(())
}
```

Use `vireo_wrap` directly when AD/DP matrices are already in memory. Use `fit(...)` or the CLI when reading cellSNP or vartrix output and writing the usual Vireo output files.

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
cargo install vireosnp-rs --features cli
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

`vireo_wrap` is not a separate command-line program. It is the library routine used by `vireoSNP` after input parsing. The current package mirrors the upstream entry points as separate binaries (`vireoSNP`, `GTbarcode`, and `synth_pool`); a single Rust binary with subcommands would also make sense, but would be a separate CLI design from the upstream-compatible names. The translated `synth_pool` command keeps the barcode-pooling workflow surface; upstream BAM rewriting/output is intentionally out of scope for this Rust translation.

## Benchmarks

Original benchmark baseline: upstream `vireoSNP` at commit
`e3654633f7663732572c03c5dcf9fb00ec43b653`, run through the included Python
benchmark script.

### 2026-07-14 Public GSE96583 Rerun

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

python3 /data/henriksson/github/pres/pres_rustification/tools/run_vireo_cellsnp_benchmark.py \
  --cell-snp-dir /data/henriksson/github/pres/pres_rustification/.tmp/vireo_gse96583/SRR5398235/cellsnp_chr22_covered50k \
  --out-dir /data/henriksson/github/pres/pres_rustification/.tmp/vireo_gse96583/SRR5398235/bench_compat \
  --repeats 1
```

Unmodified upstream Python currently fails on this input with SciPy's `binom`
dtype handling for sparse/dtyped AD/DP slices. The paired Python baseline below
uses the same original vireo functions with a benchmark-local compatibility
patch for `get_binom_coeff`/dense AD-DP slices so current SciPy can run.

| Implementation | Status | Wall time | Max RSS | Notes |
|---|---|---:|---:|---|
| Rust | completed | 0.91 s | 255,468 KB | `BENCH_REPEATS=1` |
| original Python | failed | 2.14 s | 381,204 KB | unmodified script, SciPy `binom` dtype error |
| original Python compatibility baseline | completed | 1.96 s | 381,700 KB | original vireo functions with benchmark-local dtype patch |

Roll-up against the Python compatibility baseline: 2.15x original/Rust wall-time
speedup and 0.67x Rust/Python peak RSS ratio.


## Citation

Please cite the original software:

> Yuanhua Huang, Davis J. McCarthy, and Oliver Stegle. Vireo: Bayesian demultiplexing of pooled single-cell RNA-seq data without genotype reference. Genome Biology 20, 273 (2019). <https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1865-2>

If you use our translation, we recommend that you also cite the precise version you use. If you link to [crates.io](http://crates.io), you can cite the version number;
but if you link to our Git repository, for reproducibility, it is better that you provide the URL to the repository and the git hash (Github lists it high up on the page as 7 letters, under the Code button, e.g. '21751cd')

In addition, we appreciate if you cite the paper below describing the translation approach. If for some reason you struggle with journal citation limits, please prioritizing citing the original software over our translation paper.

> Johan Henriksson. Static analysis-guided agentic AI translation enables Rust as a full stack bioinformatics language. arXiv:2608.13029, 2026. https://doi.org/10.48550/arXiv.2608.13029


## License

Apache-2.0
