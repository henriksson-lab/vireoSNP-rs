//! Doublet prediction routines for the Vireo SNP model.

use crate::vireo_snp::utils::count_matrix::{AlleleCounts, CountMatrix};
use crate::vireo_snp::utils::variant_select;
use crate::vireo_snp::utils::vireo_base;
use ndarray::{Array1, Array2, Array3, Axis};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use statrs::function::gamma::digamma;

fn pairs(n: usize) -> Option<usize> {
    Some(n.checked_mul(n.checked_sub(1)?)? / 2)
}

fn check_inputs(
    gt: &Array3<f64>,
    mu: &Array2<f64>,
    ad: &CountMatrix,
    dp: &CountMatrix,
) -> Option<()> {
    let (v, d, g) = gt.dim();
    if ad.dim() != dp.dim()
        || ad.nrows() != v
        || gt.is_empty()
        || mu.ncols() != g
        || (mu.nrows() != 1 && mu.nrows() != v)
        || !mu.iter().all(|&x| x > 0. && x < 1.)
        || !gt.iter().all(|x| (0.0..=1.0).contains(x))
    {
        return None;
    }
    vireo_base::check_shape(&[ad.ncols(), d])
}

/// Predict doublets given a fitted Vireo model.
///
/// # Arguments
/// * `gt_prob` - Genotype probabilities of shape `(n_var, n_donor, n_gt)`.
/// * `beta_mu`, `beta_sum` - Beta-distribution parameters for theta.
/// * `id_prior` - Optional per-cell prior over singlet assignments
///   `(n_cell, n_donor)`; defaults to a uniform prior.
/// * `ad` - Alternative-allele counts `(n_var, n_cell)`.
/// * `dp` - Total depth counts (alt + ref) `(n_var, n_cell)`.
/// * `_update_gt`, `_update_id` - Unused: this function has no model to
///   update. [`vireo_wrap`](super::vireo_wrap::vireo_wrap) does it instead.
/// * `doublet_rate_prior` - Prior probability that a cell is a doublet;
///   defaults to `min(0.5, n_cell / 100000)`.
///
/// # Returns
/// `Some((prob_doublet, prob_singlet, log_lik_ratio))` where `prob_doublet`
/// has shape `(n_cell, n_donor * (n_donor - 1) / 2)`, `prob_singlet` has
/// shape `(n_cell, n_donor)`, and `log_lik_ratio` contains per-cell
/// doublet-vs-singlet log-likelihood ratios. Returns `None` on shape
/// mismatch or downstream failure.
pub fn predict_doublet(
    gt_prob: &Array3<f64>,
    beta_mu: &Array2<f64>,
    beta_sum: &Array2<f64>,
    id_prior: Option<&Array2<f64>>,
    ad: &CountMatrix,
    dp: &CountMatrix,
    _update_gt: bool,
    _update_id: bool,
    doublet_rate_prior: Option<f64>,
) -> Option<(Array2<f64>, Array2<f64>, Vec<f64>)> {
    check_inputs(gt_prob, beta_mu, ad, dp)?;
    vireo_base::validate_beta(beta_mu, beta_sum)?;
    let counts = AlleleCounts::new(ad, dp)?;
    let n_donor = gt_prob.shape()[1];
    let doublet_rate_prior = doublet_rate_prior.unwrap_or(0.5f64.min(ad.ncols() as f64 / 100000.));
    if !(0.0..=1.0).contains(&doublet_rate_prior) {
        return None;
    }
    let id_prior = match id_prior {
        Some(x) => {
            if x.ncols() != n_donor || !x.iter().all(|&v| v >= 0.) {
                return None;
            }
            vireo_base::normalize(&x.broadcast((ad.ncols(), n_donor))?, Some(1))?
        }
        None => Array2::from_elem(
            (ad.ncols(), gt_prob.shape()[1]),
            1.0 / gt_prob.shape()[1] as f64,
        ),
    };
    if n_donor == 1 {
        return Some((
            Array2::zeros((ad.ncols(), 0)),
            id_prior,
            vec![0.; ad.ncols()],
        ));
    }
    let gt_both = add_doublet_GT(gt_prob)?;
    let (beta_mu_both, beta_sum_both) = add_doublet_theta(beta_mu, beta_sum)?;
    vireo_base::check_shape(&[ad.ncols(), gt_both.shape()[1]])?;
    let n_doublet_pair = gt_both.shape()[1] - n_donor;

    let mut id_prior_both = Array2::<f64>::zeros((ad.ncols(), gt_both.shape()[1]));
    for i in 0..ad.ncols() {
        for d in 0..n_donor {
            id_prior_both[[i, d]] = id_prior[[i, d]] * (1.0 - doublet_rate_prior);
        }
        for d in 0..n_doublet_pair {
            id_prior_both[[i, n_donor + d]] = doublet_rate_prior / n_doublet_pair as f64;
        }
    }
    let theta_s1 = &beta_sum_both * &beta_mu_both;
    let theta_s2 = &beta_sum_both * &beta_mu_both.mapv(|v| 1.0 - v);
    let log_lik_id = counts.cell_log_lik(
        &gt_both,
        &theta_s1.mapv(digamma),
        &theta_s2.mapv(digamma),
        &beta_sum_both.mapv(digamma),
    )?;
    let mut log_lik_ratio = Vec::with_capacity(ad.ncols());
    for i in 0..ad.ncols() {
        let singlet = (0..n_donor)
            .map(|d| log_lik_id[[i, d]])
            .fold(f64::NEG_INFINITY, f64::max);
        let doublet = (n_donor..gt_both.shape()[1])
            .map(|d| log_lik_id[[i, d]])
            .fold(f64::NEG_INFINITY, f64::max);
        log_lik_ratio.push(doublet - singlet);
    }
    let log_lik_id_prior = &log_lik_id + &id_prior_both.mapv(f64::ln);
    let id_prob_exp = vireo_base::loglik_amplify(&log_lik_id_prior, None)?.mapv(f64::exp);
    let id_prob_both = vireo_base::normalize(&id_prob_exp, None)?;
    let mut prob_singlet = Array2::<f64>::zeros((ad.ncols(), n_donor));
    let mut prob_doublet = Array2::<f64>::zeros((ad.ncols(), n_doublet_pair));
    for i in 0..ad.ncols() {
        for d in 0..n_donor {
            prob_singlet[[i, d]] = id_prob_both[[i, d]];
        }
        for d in 0..n_doublet_pair {
            prob_doublet[[i, d]] = id_prob_both[[i, n_donor + d]];
        }
    }
    Some((prob_doublet, prob_singlet, log_lik_ratio))
}

/// Compute beta parameters for doublet genotypes (e.g. `GT=0&1`, `GT=0&2`,
/// `GT=1&2`) by averaging the corresponding `beta_mu` values and taking the
/// geometric mean of the `beta_sum` values.
///
/// Returns the original columns followed by one column per donor pair, or
/// `None` if the two input matrices have mismatched shapes.
pub fn add_doublet_theta(
    beta_mu: &Array2<f64>,
    beta_sum: &Array2<f64>,
) -> Option<(Array2<f64>, Array2<f64>)> {
    if beta_mu.raw_dim() != beta_sum.raw_dim() {
        return None;
    }
    vireo_base::validate_beta(beta_mu, beta_sum)?;
    let n_pair = pairs(beta_mu.ncols())?;
    vireo_base::check_shape(&[beta_mu.nrows(), beta_mu.ncols().checked_add(n_pair)?])?;
    let mut mu_out = Array2::<f64>::zeros((beta_mu.nrows(), beta_mu.ncols() + n_pair));
    let mut sum_out = Array2::<f64>::zeros((beta_sum.nrows(), beta_sum.ncols() + n_pair));
    for i in 0..beta_mu.nrows() {
        for j in 0..beta_mu.ncols() {
            mu_out[[i, j]] = beta_mu[[i, j]];
            sum_out[[i, j]] = beta_sum[[i, j]];
        }
    }
    let mut idx = beta_mu.ncols();
    for a in 0..beta_mu.ncols() {
        for b in (a + 1)..beta_mu.ncols() {
            for i in 0..beta_mu.nrows() {
                mu_out[[i, idx]] = (beta_mu[[i, a]] + beta_mu[[i, b]]) / 2.0;
                sum_out[[i, idx]] = beta_sum[[i, a]].sqrt() * beta_sum[[i, b]].sqrt();
            }
            idx += 1;
        }
    }
    Some((mu_out, sum_out))
}

/// Augment a genotype-probability tensor with doublet genotypes by
/// summarising pair probabilities.
///
/// For each pair of donors the function adds entries for combined
/// genotypes (e.g. five categories `0, 1, 2, 1.5, 2.5` when the original
/// genotype space is `{0, 1, 2}`). The returned tensor has shape
/// `(n_var, n_sample + n_sample_pair, n_gt + n_gt_pair)`.
pub fn add_doublet_GT(gt_prob: &Array3<f64>) -> Option<Array3<f64>> {
    let n_var = gt_prob.shape()[0];
    let n_sample = gt_prob.shape()[1];
    let n_gt = gt_prob.shape()[2];
    let n_gt_pair = pairs(n_gt)?;
    let n_sample_pair = pairs(n_sample)?;
    vireo_base::check_shape(&[
        n_var,
        n_sample.checked_add(n_sample_pair)?,
        n_gt.checked_add(n_gt_pair)?,
    ])?;
    if !gt_prob.iter().all(|v| (0.0..=1.0).contains(v)) {
        return None;
    }
    let mut gt_prob2 = Array3::<f64>::zeros((n_var, n_sample_pair, n_gt + n_gt_pair));
    let mut sample_pairs = Vec::new();
    for a in 0..n_sample {
        for b in (a + 1)..n_sample {
            sample_pairs.push((a, b));
        }
    }
    let mut gt_pairs = Vec::new();
    for a in 0..n_gt {
        for b in (a + 1)..n_gt {
            gt_pairs.push((a, b));
        }
    }
    for (sp, &(s1, s2)) in sample_pairs.iter().enumerate() {
        for v in 0..n_var {
            for g in 0..n_gt {
                gt_prob2[[v, sp, g]] = gt_prob[[v, s1, g]] * gt_prob[[v, s2, g]];
            }
            for (gp, &(g1, g2)) in gt_pairs.iter().enumerate() {
                gt_prob2[[v, sp, n_gt + gp]] = gt_prob[[v, s1, g1]] * gt_prob[[v, s2, g2]]
                    + gt_prob[[v, s1, g2]] * gt_prob[[v, s2, g1]];
            }
        }
    }
    let gt_prob2 = vireo_base::normalize(&gt_prob2, Some(2))?;
    let mut out = Array3::<f64>::zeros((n_var, n_sample + n_sample_pair, n_gt + n_gt_pair));
    for v in 0..n_var {
        for s in 0..n_sample {
            for g in 0..n_gt {
                out[[v, s, g]] = gt_prob[[v, s, g]];
            }
        }
        for sp in 0..n_sample_pair {
            for g in 0..(n_gt + n_gt_pair) {
                out[[v, n_sample + sp, g]] = gt_prob2[[v, sp, g]];
            }
        }
    }
    Some(out)
}

/// Estimate ambient RNA abundance for a single cell using an EM
/// algorithm.
///
/// Returns `(psi, var_crbound, log_lik_ratio)` where `psi` is the donor
/// mixture estimate, `var_crbound` is the Cramér-Rao lower bound on its
/// variance (or `NaN`s when `hessian` is false), and `log_lik_ratio` is
/// the log-likelihood ratio against the best single-donor null model.
/// With no observations, returns uniform weights, infinite variances
/// (if requested), and zero log-likelihood ratio.
pub fn _fit_EM_ambient(
    ad: &Array1<f64>,
    dp: &Array1<f64>,
    theta_mat: &Array2<f64>,
    n_donor: Option<usize>,
    max_iter: Option<usize>,
    min_iter: Option<usize>,
    epsilon_conv: Option<f64>,
    hessian: bool,
    _verbose: bool,
) -> Option<(Array1<f64>, Vec<f64>, f64)> {
    if ad.len() != dp.len() || ad.len() != theta_mat.nrows() {
        return None;
    }
    vireo_base::check_shape(&[theta_mat.ncols()])?;
    let n_donor = n_donor.unwrap_or(theta_mat.ncols());
    let max_iter = max_iter.unwrap_or(200);
    let min_iter = min_iter.unwrap_or(20);
    let epsilon_conv = epsilon_conv.unwrap_or(1e-3);
    if max_iter == 0
        || !epsilon_conv.is_finite()
        || epsilon_conv < 0.
        || n_donor == 0
        || n_donor > theta_mat.ncols()
        || !theta_mat.iter().all(|&x| x > 0. && x < 1.)
        || !ad
            .iter()
            .zip(dp)
            .all(|(&a, &d)| a >= 0. && a <= d && d.is_finite())
    {
        return None;
    }
    if !dp.iter().any(|&v| v > 0.) {
        let n = theta_mat.ncols();
        return Some((
            Array1::from_elem(n, 1. / n as f64),
            vec![if hessian { f64::INFINITY } else { f64::NAN }; n],
            0.,
        ));
    }
    let bd = dp - ad;
    let mut rng = StdRng::seed_from_u64(0);
    let mut psi = Array1::<f64>::zeros(theta_mat.ncols());
    for v in psi.iter_mut() {
        *v = -rng.gen::<f64>().ln();
    }
    psi /= psi.sum();
    let mut last = f64::NEG_INFINITY;
    for it in 0..max_iter {
        let mut mask_idx = Vec::new();
        if it >= min_iter.saturating_sub(3) && theta_mat.ncols() > n_donor {
            let mut order: Vec<usize> = (0..psi.len()).collect();
            order.sort_by(|&a, &b| psi[a].total_cmp(&psi[b]));
            mask_idx.extend_from_slice(&order[..theta_mat.ncols() - n_donor]);
        }
        let mut z1 = theta_mat.clone();
        let mut z0 = theta_mat.mapv(|v| 1.0 - v);
        for v in 0..theta_mat.nrows() {
            let mut s1 = 0.0;
            let mut s0 = 0.0;
            for d in 0..theta_mat.ncols() {
                if mask_idx.contains(&d) {
                    z1[[v, d]] = 0.0;
                    z0[[v, d]] = 0.0;
                } else {
                    z1[[v, d]] *= psi[d];
                    z0[[v, d]] *= psi[d];
                    s1 += z1[[v, d]];
                    s0 += z0[[v, d]];
                }
            }
            for d in 0..theta_mat.ncols() {
                z1[[v, d]] /= s1;
                z0[[v, d]] /= s0;
            }
        }
        let mut psi_raw = Array1::<f64>::zeros(psi.len());
        for d in 0..psi.len() {
            for v in 0..ad.len() {
                psi_raw[d] += ad[v] * z1[[v, d]] + bd[v] * z0[[v, d]];
            }
        }
        psi = &psi_raw / psi_raw.sum();
        let theta_vct = theta_mat.dot(&psi);
        let current: f64 = (0..ad.len())
            .map(|v| ad[v] * theta_vct[v].ln() + bd[v] * (1.0 - theta_vct[v]).ln())
            .sum();
        if !current.is_finite() {
            return None;
        }
        let delta = current - last;
        last = current;
        if it > min_iter && delta >= 0. && delta < epsilon_conv {
            break;
        }
    }
    let var_crbound = if !hessian {
        vec![f64::NAN; psi.len()]
    } else {
        let theta_vct = theta_mat.dot(&psi);
        let mut fisher = Array1::<f64>::zeros(psi.len());
        for d in 0..psi.len() {
            for v in 0..ad.len() {
                fisher[d] += (theta_mat[[v, d]] / theta_vct[v]).powi(2) * ad[v]
                    + (theta_mat[[v, d]] / (1.0 - theta_vct[v])).powi(2) * bd[v];
            }
        }
        fisher.iter().map(|v| 1.0 / v).collect()
    };
    let best_null = theta_mat
        .columns()
        .into_iter()
        .map(|col| {
            (0..ad.len())
                .map(|v| ad[v] * col[v].ln() + bd[v] * (1. - col[v]).ln())
                .sum::<f64>()
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let log_lik_ratio = last - best_null;
    Some((psi, var_crbound, log_lik_ratio))
}

/// Predict the fraction of ambient-RNA contamination per cell.
///
/// Selects donor-informative variants using
/// [`variant_select::variant_ELBO_gain`] (threshold defaulting to
/// `sqrt(n_cell) / 3`) and then fits [`_fit_EM_ambient`] for each cell,
/// optionally in parallel when the `parallel` feature is enabled and
/// `nproc > 1`.
///
/// Returns `(psi_mat, psi_var, psi_loglik)` stacked over cells. Still
/// under development in the upstream Python implementation.
pub fn predit_ambient(
    gt_prob: &Array3<f64>,
    beta_mu: &Array2<f64>,
    id_prob: &Array2<f64>,
    ad: &CountMatrix,
    dp: &CountMatrix,
    nproc: usize,
    min_elbo_gain: Option<f64>,
) -> Option<(Array2<f64>, Array2<f64>, Vec<f64>)> {
    check_inputs(gt_prob, beta_mu, ad, dp)?;
    if id_prob.dim() != (ad.ncols(), gt_prob.shape()[1])
        || min_elbo_gain.is_some_and(|x| x.is_nan())
    {
        return None;
    }
    let mut theta_mat = Array2::<f64>::zeros((gt_prob.shape()[0], gt_prob.shape()[1]));
    for v in 0..gt_prob.shape()[0] {
        for d in 0..gt_prob.shape()[1] {
            for g in 0..gt_prob.shape()[2] {
                theta_mat[[v, d]] +=
                    gt_prob[[v, d, g]] * beta_mu[[if beta_mu.nrows() == 1 { 0 } else { v }, g]];
            }
        }
    }
    let min_elbo_gain = min_elbo_gain.unwrap_or((ad.ncols() as f64).sqrt() / 3.0);
    let elbo_gain = variant_select::variant_ELBO_gain(id_prob, ad, dp, 0.5)?;
    let snp_idx: Vec<usize> = elbo_gain
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v >= min_elbo_gain { Some(i) } else { None })
        .collect();
    let theta_use = theta_mat.select(Axis(0), &snp_idx);
    // One row per cell. Only the counts of the cell being fitted are expanded.
    let ad_cells = ad.select_rows(&snp_idx)?.transpose();
    let dp_cells = dp.select_rows(&snp_idx)?.transpose();
    let expand = |cells: &CountMatrix, cell: usize| {
        let mut full = Array1::<f64>::zeros(snp_idx.len());
        for (snp, count) in cells.row(cell)? {
            full[snp] = count;
        }
        Some(full)
    };
    let fit_cell = |cell: usize| {
        let (ad, dp) = (expand(&ad_cells, cell)?, expand(&dp_cells, cell)?);
        _fit_EM_ambient(&ad, &dp, &theta_use, None, None, None, None, true, false)
    };
    let n_cell = ad.ncols();
    let per_cell = vireo_base::map_jobs(n_cell, nproc, fit_cell)?;
    let mut psi_mat = Array2::<f64>::zeros((n_cell, theta_use.ncols()));
    let mut psi_var = Array2::<f64>::zeros((n_cell, theta_use.ncols()));
    let mut psi_loglik = Vec::with_capacity(n_cell);
    for (cell, (psi, var, llr)) in per_cell.into_iter().enumerate() {
        if psi.len() != theta_use.ncols() || var.len() != theta_use.ncols() {
            return None;
        }
        for (d, v) in psi.iter().enumerate() {
            psi_mat[[cell, d]] = *v;
        }
        for (d, v) in var.iter().enumerate() {
            psi_var[[cell, d]] = *v;
        }
        psi_loglik.push(llr);
    }
    Some((psi_mat, psi_var, psi_loglik))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn ambient_uses_the_best_single_donor_and_last_iteration() {
        let ad = array![5.];
        let dp = array![10.];
        let theta = array![[0.01, 0.5, 0.99]];
        let (psi, _, llr) =
            _fit_EM_ambient(&ad, &dp, &theta, None, Some(1), None, None, true, false).unwrap();
        let p = theta.dot(&psi)[0];
        let expected = 5. * (4. * p * (1. - p)).ln();
        assert!((llr - expected).abs() < 1e-12);
    }

    #[test]
    fn no_ambient_observations_and_invalid_shapes() {
        let zero = array![0.];
        let theta = array![[0.1, 0.9]];
        let (psi, var, llr) =
            _fit_EM_ambient(&zero, &zero, &theta, None, None, None, None, true, false).unwrap();
        assert_eq!(psi, array![0.5, 0.5]);
        assert_eq!(var, [f64::INFINITY; 2]);
        assert_eq!(llr, 0.);
        assert!(
            _fit_EM_ambient(&zero, &zero, &theta, None, Some(0), None, None, true, false).is_none()
        );
        assert!(add_doublet_GT(&Array3::zeros((1, 2, 0))).is_none());
        let counts = CountMatrix::from(&array![[1.]]);
        assert!(predict_doublet(
            &Array3::from_elem((1, 2, 2), 0.5),
            &theta,
            &Array2::ones((1, 2)),
            Some(&Array2::zeros((0, 2))),
            &counts,
            &counts,
            true,
            true,
            None
        )
        .is_none());
    }
}
