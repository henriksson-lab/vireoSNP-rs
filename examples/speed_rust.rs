use std::env;
use std::io::Write;
use std::path::Path;
use std::time::Instant;
use vireosnp_rs::vireo_snp::utils::count_matrix::CountMatrix;
use vireosnp_rs::vireo_snp::utils::vireo_model::Vireo;
use vireosnp_rs::vireo_snp::utils::{io_utils, vcf_utils, vireo_wrap};

/// The first variants and cells of a matrix.
fn corner(counts: &CountMatrix, n_var: usize, n_cell: usize) -> CountMatrix {
    let rows: Vec<usize> = (0..n_var).collect();
    counts
        .select_rows(&rows)
        .unwrap()
        .select_columns(0..n_cell)
        .unwrap()
}

fn main() {
    let cell_snp_dir =
        env::var("CELL_SNP_DIR").unwrap_or_else(|_| "vireo/data/cellSNP_mat".to_string());
    let cells_vcf = if Path::new(&format!("{cell_snp_dir}/cellSNP.cells.vcf.gz")).exists() {
        format!("{cell_snp_dir}/cellSNP.cells.vcf.gz")
    } else if Path::new(&format!("{cell_snp_dir}/cellSNP.cells.vcf")).exists() {
        format!("{cell_snp_dir}/cellSNP.cells.vcf")
    } else {
        "vireo/data/cells.cellSNP.vcf.gz".to_string()
    };
    let repeats: usize = env::var("BENCH_REPEATS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(10)
        .max(1);
    let fit_repeats = repeats.clamp(1, 5);
    let mut stdout = std::io::stdout();

    let mut samples = Vec::new();
    for _ in 0..repeats {
        let t0 = Instant::now();
        let _ = vcf_utils::load_VCF(&cells_vcf, false, true, true, None).unwrap();
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    println!("rust\tload_cells_vcf\t{:.9}", samples[samples.len() / 2]);
    stdout.flush().unwrap();

    let mut samples = Vec::new();
    for _ in 0..repeats {
        let t0 = Instant::now();
        let _ = io_utils::read_cellSNP(&cell_snp_dir, Some(&["AD".to_string(), "DP".to_string()]))
            .unwrap();
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    println!("rust\tread_cellsnp\t{:.9}", samples[samples.len() / 2]);
    stdout.flush().unwrap();

    let mut samples = Vec::new();
    for _ in 0..repeats {
        let cell_dat =
            io_utils::read_cellSNP(&cell_snp_dir, Some(&["AD".to_string(), "DP".to_string()]))
                .unwrap();
        let donor_vcf = vcf_utils::load_VCF(
            "vireo/data/donors.two.cellSNP.vcf.gz",
            false,
            true,
            false,
            Some(&["GT".to_string(), "PL".to_string()]),
        )
        .unwrap();
        let t0 = Instant::now();
        let _ = io_utils::match_donor_VCF(cell_dat, donor_vcf).unwrap();
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    println!("rust\tmatch_donor_vcf\t{:.9}", samples[samples.len() / 2]);
    stdout.flush().unwrap();

    let dat =
        io_utils::read_cellSNP(&cell_snp_dir, Some(&["AD".to_string(), "DP".to_string()])).unwrap();
    let n_var80 = 80.min(dat.variants.len());
    let n_cell60 = 60.min(dat.samples.len());
    let ad80 = corner(dat.layers.get("AD").unwrap(), n_var80, n_cell60);
    let dp80 = corner(dat.layers.get("DP").unwrap(), n_var80, n_cell60);
    let mut samples = Vec::new();
    for _ in 0..fit_repeats {
        let mut model = Vireo::default();
        model
            .__init__(
                n_cell60, n_var80, 2, 3, true, true, false, false, None, None, None, None,
            )
            .unwrap();
        let t0 = Instant::now();
        model
            .fit(&ad80, &dp80, 4, 1, Some(1e-2), 1, false, None, 1)
            .unwrap();
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    println!("rust\tvireo_fit_slice\t{:.9}", samples[samples.len() / 2]);
    stdout.flush().unwrap();

    let n_var50 = 50.min(dat.variants.len());
    let n_cell24 = 24.min(dat.samples.len());
    let ad50 = corner(dat.layers.get("AD").unwrap(), n_var50, n_cell24);
    let dp50 = corner(dat.layers.get("DP").unwrap(), n_var50, n_cell24);
    let mut samples = Vec::new();
    for _ in 0..fit_repeats {
        let t0 = Instant::now();
        let _ = vireo_wrap::vireo_wrap(
            &ad50,
            &dp50,
            None,
            Some(2),
            true,
            1,
            Some(0),
            false,
            3,
            1,
            0,
            Some("distance"),
            false,
            1,
            false,
            false,
            3,
        )
        .unwrap();
        samples.push(t0.elapsed().as_secs_f64());
    }
    samples.sort_by(f64::total_cmp);
    println!("rust\tvireo_wrap_slice\t{:.9}", samples[samples.len() / 2]);
    stdout.flush().unwrap();
}
