//! Vireo model: Variational Inference for reconstruction of ensemble origin.
//!
//! The prior can be set via [`Vireo::set_prior`] before fitting the model.

use crate::vireo_snp::utils::count_matrix::{AlleleCounts, CountMatrix};
use crate::vireo_snp::utils::vireo_base;
use ndarray::{Array2, Array3, Axis};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use statrs::function::gamma::digamma;

/// Vireo model state: variational inference for reconstructing donor-of-origin
/// assignments from single-cell allele count data.
///
/// Key fields:
/// - `beta_mu`, `beta_sum`: Beta mean and concentration parameters of theta's posterior,
///   shape `(1, n_gt)` or `(n_var, n_gt)` depending on ASE mode.
/// - `id_prob`: Posterior cell assignment probability to each donor, shape `(n_cell, n_donor)`.
/// - `gt_prob`: Posterior genotype probability per variant per donor,
///   shape `(n_var, n_donor, n_gt)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vireo {
    pub ase_mode: bool,
    pub elbo_: Vec<f64>,
    pub gt_prior: Array3<f64>,
    pub gt_prob: Array3<f64>,
    pub id_prior: Array2<f64>,
    pub id_prob: Array2<f64>,
    pub beta_mu: Array2<f64>,
    pub beta_sum: Array2<f64>,
    pub fix_beta_sum: bool,
    pub learn_gt: bool,
    pub learn_theta: bool,
    pub n_gt: usize,
    pub n_cell: usize,
    pub n_donor: usize,
    pub n_var: usize,
    pub rng_seed: u64,
    pub theta_s1_prior: Array2<f64>,
    pub theta_s2_prior: Array2<f64>,
}

impl Vireo {
    fn dimensions(&self) -> Option<()> {
        let (v, d, g, c) = (self.n_var, self.n_donor, self.n_gt, self.n_cell);
        vireo_base::check_shape(&[v, d, g])?;
        vireo_base::check_shape(&[c, d])?;
        vireo_base::check_shape(&[v, g, 2])
    }

    fn theta_shape(&self) -> (usize, usize) {
        (if self.ase_mode { self.n_var } else { 1 }, self.n_gt)
    }

    fn validate(&self) -> Option<()> {
        self.dimensions()?;
        if self.id_prob.dim() != (self.n_cell, self.n_donor)
            || self.gt_prob.dim() != (self.n_var, self.n_donor, self.n_gt)
            || self.theta_s1_prior.dim() != self.theta_shape()
            || self.theta_s2_prior.dim() != self.theta_shape()
            || self.beta_mu.dim() != self.theta_shape()
            || self.beta_sum.dim() != self.theta_shape()
        {
            return None;
        }
        if self.gt_prior.shape()[2] != self.n_gt || self.id_prior.ncols() != self.n_donor {
            return None;
        }
        self.gt_prior.broadcast(self.gt_prob.raw_dim())?;
        self.id_prior.broadcast(self.id_prob.raw_dim())?;
        Some(())
    }

    fn validate_counts(&self, counts: &AlleleCounts) -> Option<()> {
        self.validate()?;
        (self.n_cell == counts.n_cell() && self.n_var == counts.n_var()).then_some(())
    }

    /// Initialise a Vireo model instance.
    ///
    /// Multiple initializations are highly recommended to avoid local optima.
    ///
    /// # Arguments
    /// * `n_cell` - Number of cells.
    /// * `n_var` - Number of variants.
    /// * `n_donor` - Number of donors.
    /// * `n_gt` - Number of genotype categories.
    /// * `learn_gt` - Whether to update `gt_prob`; otherwise the initial value is used.
    /// * `learn_theta` - Whether to update theta's posterior parameters.
    /// * `ase_mode` - Whether to set the allelic ratio `theta` to be variant specific.
    /// * `fix_beta_sum` - Whether to fix the concentration parameter of theta's posterior.
    /// * `beta_mu_init` - Optional initial value of `beta_mu`.
    /// * `beta_sum_init` - Optional initial value of `beta_sum`.
    /// * `id_prob_init` - Optional initial value of `id_prob`.
    /// * `gt_prob_init` - Optional initial value of `gt_prob`.
    pub fn __init__(
        &mut self,
        n_cell: usize,
        n_var: usize,
        n_donor: usize,
        n_gt: usize,
        learn_gt: bool,
        learn_theta: bool,
        ase_mode: bool,
        fix_beta_sum: bool,
        beta_mu_init: Option<Array2<f64>>,
        beta_sum_init: Option<Array2<f64>>,
        id_prob_init: Option<Array2<f64>>,
        gt_prob_init: Option<Array3<f64>>,
    ) -> Option<()> {
        self.n_gt = n_gt;
        self.n_var = n_var;
        self.n_cell = n_cell;
        self.n_donor = n_donor;
        self.learn_gt = learn_gt;
        self.learn_theta = learn_theta;
        self.ase_mode = ase_mode;
        self.fix_beta_sum = fix_beta_sum;
        self.elbo_.clear();
        self.set_initial(beta_mu_init, beta_sum_init, id_prob_init, gt_prob_init)?;
        self.set_prior(None, None, None, None, None)
    }

    /// Builder-style setter for the RNG seed used during random initialisation.
    pub fn with_rng_seed(mut self, seed: u64) -> Self {
        self.rng_seed = seed;
        self
    }

    /// Set the RNG seed used during random initialisation.
    pub fn set_rng_seed(&mut self, seed: u64) {
        self.rng_seed = seed;
    }

    /// Set initial values for `beta_mu`, `beta_sum`, `id_prob`, and `gt_prob`.
    ///
    /// When an initialisation argument is `None`, a default is used:
    /// `beta_mu` is set to a linear ramp from 0.01 to 0.99 across genotype categories,
    /// `beta_sum` is filled with 50, while `id_prob` and `gt_prob` are drawn from
    /// the seeded RNG and row-normalised.
    pub fn set_initial(
        &mut self,
        beta_mu_init: Option<Array2<f64>>,
        beta_sum_init: Option<Array2<f64>>,
        id_prob_init: Option<Array2<f64>>,
        gt_prob_init: Option<Array3<f64>>,
    ) -> Option<()> {
        self.dimensions()?;
        let n_gt = self.n_gt;
        let n_var = self.n_var;
        let n_cell = self.n_cell;
        let n_donor = self.n_donor;
        let theta_len = if self.ase_mode { n_var } else { 1 };
        self.beta_mu = match beta_mu_init {
            None => {
                let mut mu = Array2::<f64>::zeros((theta_len, n_gt));
                for i in 0..theta_len {
                    for g in 0..n_gt {
                        mu[[i, g]] = if n_gt == 1 {
                            0.01
                        } else {
                            0.01 + (0.99 - 0.01) * g as f64 / (n_gt - 1) as f64
                        };
                    }
                }
                mu
            }
            Some(value) => value.broadcast(self.theta_shape())?.to_owned(),
        };
        self.beta_sum = match beta_sum_init {
            None => Array2::from_elem((theta_len, n_gt), 50.0),
            Some(value) => value.broadcast(self.theta_shape())?.to_owned(),
        };
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)?;
        let mut rng = StdRng::seed_from_u64(self.rng_seed);
        self.id_prob = match id_prob_init {
            None => {
                let mut id = Array2::<f64>::zeros((n_cell, n_donor));
                for v in id.iter_mut() {
                    *v = rng.gen::<f64>();
                }
                vireo_base::normalize(&id, Some(1))?
            }
            Some(x) => {
                let x = x.broadcast((self.n_cell, self.n_donor))?;
                vireo_base::normalize_weights(&x)?
            }
        };
        self.gt_prob = match gt_prob_init {
            None => {
                let mut gt = Array3::<f64>::zeros((n_var, n_donor, n_gt));
                for v in gt.iter_mut() {
                    *v = rng.gen::<f64>();
                }
                vireo_base::normalize(&gt, Some(2))?
            }
            Some(x) => {
                let x = x.broadcast((self.n_var, self.n_donor, self.n_gt))?;
                vireo_base::normalize_weights(&x)?
            }
        };
        Some(())
    }

    /// Set priors for key variables: theta, `gt_prob`, and `id_prob`.
    ///
    /// A single genotype prior row broadcasts across variants and a single
    /// assignment prior row across cells. Category counts must match.
    /// `min_gp` (default `0.00001`) clamps the minimum (and `1 - min_gp` the maximum)
    /// genotype probability in the genotype prior.
    pub fn set_prior(
        &mut self,
        gt_prior: Option<Array3<f64>>,
        id_prior: Option<Array2<f64>>,
        beta_mu_prior: Option<Array2<f64>>,
        beta_sum_prior: Option<Array2<f64>>,
        min_gp: Option<f64>,
    ) -> Option<()> {
        self.dimensions()?;
        if self.gt_prob.dim() != (self.n_var, self.n_donor, self.n_gt)
            || self.id_prob.dim() != (self.n_cell, self.n_donor)
        {
            return None;
        }
        let min_gp = min_gp.unwrap_or(0.00001);
        if !(0.0..=0.5).contains(&min_gp) || self.beta_mu.dim() != self.theta_shape() {
            return None;
        }
        if let Some(gt) = &gt_prior {
            gt.broadcast(self.gt_prob.raw_dim())?;
            if gt.shape()[2] != self.n_gt || !gt.iter().all(|v| v.is_finite() && *v >= 0.) {
                return None;
            }
        }
        if let Some(id) = &id_prior {
            if id.ncols() != self.n_donor {
                return None;
            }
            id.broadcast(self.id_prob.raw_dim())?;
        }
        let beta_mu_prior = match beta_mu_prior {
            Some(x) => x,
            None => {
                let mut mu = Array2::<f64>::zeros((1, self.beta_mu.ncols()));
                for g in 0..self.beta_mu.ncols() {
                    mu[[0, g]] = if self.beta_mu.ncols() == 1 {
                        0.01
                    } else {
                        0.01 + (0.99 - 0.01) * g as f64 / (self.beta_mu.ncols() - 1) as f64
                    };
                }
                mu
            }
        };
        let beta_sum_prior = match beta_sum_prior {
            Some(x) => x,
            None => Array2::from_elem(beta_mu_prior.raw_dim(), 50.0),
        };
        // One row serves all variants. In ASE mode each has a posterior of its own.
        let theta_shape = self.beta_mu.raw_dim();
        let beta_mu_prior = beta_mu_prior.broadcast(theta_shape)?.to_owned();
        let beta_sum_prior = beta_sum_prior.broadcast(theta_shape)?.to_owned();
        vireo_base::validate_beta(&beta_mu_prior, &beta_sum_prior)?;
        self.theta_s1_prior = &beta_mu_prior * &beta_sum_prior;
        self.theta_s2_prior = (&beta_mu_prior * -1.0 + 1.0) * &beta_sum_prior;
        self.id_prior = match id_prior {
            Some(x) => vireo_base::normalize_weights(&x)?,
            None => Array2::from_elem(
                (self.id_prob.shape()[0], self.id_prob.shape()[1]),
                1.0 / self.id_prob.shape()[1] as f64,
            ),
        };

        self.gt_prior = match gt_prior {
            Some(mut x) => {
                x.mapv_inplace(|v| v.max(min_gp).min(1.0 - min_gp));
                vireo_base::normalize(&x, Some(2))?
            }
            None => {
                let n_gt = self.gt_prob.shape()[2];
                Array3::from_elem(
                    (self.gt_prob.shape()[0], self.gt_prob.shape()[1], n_gt),
                    1.0 / n_gt as f64,
                )
            }
        };
        Some(())
    }

    /// Beta concentration1 parameter for theta's posterior (`beta_mu * beta_sum`).
    pub fn theta_s1(&self) -> Option<Array2<f64>> {
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)?;
        Some(&self.beta_mu * &self.beta_sum)
    }

    /// Beta concentration2 parameter for theta's posterior (`(1 - beta_mu) * beta_sum`).
    pub fn theta_s2(&self) -> Option<Array2<f64>> {
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)?;
        Some((&self.beta_mu * -1.0 + 1.0) * &self.beta_sum)
    }

    /// Digamma of the Beta concentration1 parameter, with an extra axis inserted at position 1.
    pub fn digamma1_(&self) -> Option<Array3<f64>> {
        self.theta_s1()
            .map(|x| x.mapv(digamma).insert_axis(Axis(1)))
    }

    /// Digamma of the Beta concentration2 parameter, with an extra axis inserted at position 1.
    pub fn digamma2_(&self) -> Option<Array3<f64>> {
        self.theta_s2()
            .map(|x| x.mapv(digamma).insert_axis(Axis(1)))
    }

    /// Digamma of the Beta concentration sum (`theta_s1 + theta_s2`), with an extra axis at position 1.
    pub fn digammas_(&self) -> Option<Array3<f64>> {
        match (self.theta_s1(), self.theta_s2()) {
            (Some(a), Some(b)) => Some((&a + &b).mapv(digamma).insert_axis(Axis(1))),
            _ => None,
        }
    }

    /// Coordinate-ascent update for theta's posterior parameters (`beta_mu`, `beta_sum`).
    ///
    /// `ad` carries alternative-allele counts and `dp` total depths; they must share shape.
    pub fn update_theta_size(&mut self, ad: &CountMatrix, dp: &CountMatrix) -> Option<()> {
        self.update_theta_size_counts(&AlleleCounts::new(ad, dp)?)
    }

    fn update_theta_size_counts(&mut self, counts: &AlleleCounts) -> Option<()> {
        self.validate_counts(counts)?;
        let gt_prob = &self.gt_prob;
        let (s1_gt, ss_gt) = counts.dot_id_prob(&self.id_prob)?;
        let s2_gt = &ss_gt - &s1_gt;
        let mut theta_s1 = self.theta_s1_prior.clone();
        let mut theta_s2 = self.theta_s2_prior.clone();
        let ase = self.ase_mode;
        for g in 0..gt_prob.shape()[2] {
            if ase {
                for v in 0..gt_prob.shape()[0] {
                    let mut a = 0.0;
                    let mut b = 0.0;
                    for d in 0..gt_prob.shape()[1] {
                        a += s1_gt[[v, d]] * gt_prob[[v, d, g]];
                        b += s2_gt[[v, d]] * gt_prob[[v, d, g]];
                    }
                    theta_s1[[v, g]] += a;
                    theta_s2[[v, g]] += b;
                }
            } else {
                let mut a = 0.0;
                let mut b = 0.0;
                for v in 0..gt_prob.shape()[0] {
                    for d in 0..gt_prob.shape()[1] {
                        a += s1_gt[[v, d]] * gt_prob[[v, d, g]];
                        b += s2_gt[[v, d]] * gt_prob[[v, d, g]];
                    }
                }
                theta_s1[[0, g]] += a;
                theta_s2[[0, g]] += b;
            }
        }
        self.beta_mu = &theta_s1 / (&theta_s1 + &theta_s2);
        if !self.fix_beta_sum {
            self.beta_sum = theta_s1 + theta_s2;
        }
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)
    }

    /// Coordinate-ascent update for the cell-to-donor assignment probability `id_prob`.
    ///
    /// Returns the per-cell, per-donor log-likelihood matrix used in the update.
    pub fn update_ID_prob(&mut self, ad: &CountMatrix, dp: &CountMatrix) -> Option<Array2<f64>> {
        self.update_ID_prob_counts(&AlleleCounts::new(ad, dp)?)
    }

    fn update_ID_prob_counts(&mut self, counts: &AlleleCounts) -> Option<Array2<f64>> {
        self.validate_counts(counts)?;
        let theta_s1 = self.theta_s1()?;
        let theta_s2 = self.theta_s2()?;
        let log_lik = counts.cell_log_lik(
            &self.gt_prob,
            &theta_s1.mapv(digamma),
            &theta_s2.mapv(digamma),
            &(&theta_s1 + &theta_s2).mapv(digamma),
        )?;
        let log_lik_prior = &log_lik + &self.id_prior.mapv(f64::ln);
        let amplified = vireo_base::loglik_amplify(&log_lik_prior, None)?;
        self.id_prob = vireo_base::normalize(&amplified.mapv(f64::exp), None)?;
        Some(log_lik)
    }

    /// Coordinate-ascent update for the per-variant per-donor genotype probability `gt_prob`.
    pub fn update_GT_prob(&mut self, ad: &CountMatrix, dp: &CountMatrix) -> Option<()> {
        self.update_GT_prob_counts(&AlleleCounts::new(ad, dp)?)
    }

    fn update_GT_prob_counts(&mut self, counts: &AlleleCounts) -> Option<()> {
        self.validate_counts(counts)?;
        let gt_prior = &self.gt_prior;
        let (s1_gt, ss_gt) = counts.dot_id_prob(&self.id_prob)?;
        let s2_gt = &ss_gt - &s1_gt;
        let d1 = self.digamma1_()?;
        let d2 = self.digamma2_()?;
        let ds = self.digammas_()?;
        let mut log_lik = Array3::<f64>::zeros(self.gt_prob.raw_dim());
        for v in 0..self.gt_prob.shape()[0] {
            let theta_row = if d1.shape()[0] == 1 { 0 } else { v };
            for d in 0..self.gt_prob.shape()[1] {
                for g in 0..self.gt_prob.shape()[2] {
                    log_lik[[v, d, g]] = s1_gt[[v, d]] * d1[[theta_row, 0, g]]
                        + s2_gt[[v, d]] * d2[[theta_row, 0, g]]
                        - ss_gt[[v, d]] * ds[[theta_row, 0, g]];
                }
            }
        }
        let log_lik_prior = &log_lik + &gt_prior.mapv(f64::ln);
        let amplified = vireo_base::loglik_amplify(&log_lik_prior, None)?;
        self.gt_prob = vireo_base::normalize(&amplified.mapv(f64::exp), None)?;
        Some(())
    }

    /// Compute the variational evidence lower bound (ELBO) with the current parameters.
    ///
    /// `log_lik_id` is the per-cell, per-donor log-likelihood matrix produced by
    /// [`Vireo::update_ID_prob`].
    pub fn get_ELBO(&self, log_lik_id: &Array2<f64>) -> Option<f64> {
        self.validate()?;
        if log_lik_id.dim() != self.id_prob.dim() {
            return None;
        }
        let lb_p = (log_lik_id * &self.id_prob).sum();
        let kl_id = vireo_base::categorical_kl(
            self.id_prob.iter(),
            self.id_prior.broadcast(self.id_prob.raw_dim())?.iter(),
        )?;
        let kl_gt = vireo_base::categorical_kl(
            self.gt_prob.iter(),
            self.gt_prior.broadcast(self.gt_prob.raw_dim())?.iter(),
        )?;
        let theta_s1 = self.theta_s1()?;
        let theta_s2 = self.theta_s2()?;
        let mut x = Array2::<f64>::zeros((theta_s1.len(), 2));
        let mut xp = Array2::<f64>::zeros((theta_s1.len(), 2));
        for (i, (((a, b), pa), pb)) in theta_s1
            .iter()
            .zip(theta_s2.iter())
            .zip(self.theta_s1_prior.iter())
            .zip(self.theta_s2_prior.iter())
            .enumerate()
        {
            x[[i, 0]] = *a;
            x[[i, 1]] = *b;
            xp[[i, 0]] = *pa;
            xp[[i, 1]] = *pb;
        }
        let kl_theta = vireo_base::beta_entropy(&x, Some(&xp), None)?.sum();
        let bound = lb_p - kl_id - kl_gt - kl_theta;
        bound.is_finite().then_some(bound)
    }

    /// Run coordinate-ascent variational Bayes for at most `max_iter` iterations.
    ///
    /// Stops early once the ELBO change between successive iterations falls below
    /// `epsilon_conv` (after at least `min_iter` iterations). `delay_fit_theta`
    /// suppresses theta updates for the first N iterations. Returns the ELBO trace
    /// (one entry per iteration actually run).
    fn _fit_VB(
        &mut self,
        counts: &AlleleCounts,
        max_iter: usize,
        min_iter: usize,
        epsilon_conv: f64,
        delay_fit_theta: usize,
        _verbose: bool,
    ) -> Option<Vec<f64>> {
        if max_iter == 0 || !epsilon_conv.is_finite() || epsilon_conv < 0. {
            return None;
        }
        let mut elbo = Vec::new();
        for it in 0..max_iter {
            if self.learn_theta && it >= delay_fit_theta {
                self.update_theta_size_counts(counts)?;
            }
            if self.learn_gt {
                self.update_GT_prob_counts(counts)?;
            }
            let log_lik_id = self.update_ID_prob_counts(counts)?;
            elbo.push(self.get_ELBO(&log_lik_id)?);
            if it > min_iter
                && elbo[it] >= elbo[it - 1] - 1e-6
                && elbo[it] - elbo[it - 1] < epsilon_conv
            {
                break;
            }
        }
        Some(elbo)
    }

    /// Fit the Vireo model with coordinate ascent and append the resulting ELBO
    /// trace (corrected with the binomial coefficient term) to `self.elbo_`.
    ///
    /// # Arguments
    /// * `ad` - Count matrix for the alternative allele (`n_var` x `n_cell`).
    /// * `dp` - Count matrix for total depths (alternative + reference).
    /// * `max_iter` - Maximum number of variational iterations.
    /// * `min_iter` - Minimum number of iterations before convergence checks fire.
    /// * `epsilon_conv` - Convergence threshold on the ELBO increment (default `1e-2`).
    /// * `delay_fit_theta` - Number of steps to delay updating theta. Useful when there
    ///   is a strong prior on the allelic ratio.
    /// * `verbose` - Whether to print log information.
    pub fn fit(
        &mut self,
        ad: &CountMatrix,
        dp: &CountMatrix,
        max_iter: usize,
        min_iter: usize,
        epsilon_conv: Option<f64>,
        delay_fit_theta: usize,
        verbose: bool,
        _n_inits: Option<usize>,
        _nproc: usize,
    ) -> Option<()> {
        self.fit_counts(
            &AlleleCounts::new(ad, dp)?,
            max_iter,
            min_iter,
            epsilon_conv,
            delay_fit_theta,
            verbose,
        )
    }

    /// Like [`Vireo::fit`], for counts that are joined already.
    pub(crate) fn fit_counts(
        &mut self,
        counts: &AlleleCounts,
        max_iter: usize,
        min_iter: usize,
        epsilon_conv: Option<f64>,
        delay_fit_theta: usize,
        verbose: bool,
    ) -> Option<()> {
        let epsilon_conv = epsilon_conv.unwrap_or(1e-2);
        let mut elbo = self._fit_VB(
            counts,
            max_iter,
            min_iter,
            epsilon_conv,
            delay_fit_theta,
            verbose,
        )?;
        let binom_coeff = vireo_base::log_binom_coeffs(counts, 700.0).sum::<f64>();
        for v in &mut elbo {
            *v += binom_coeff;
        }
        self.elbo_.extend(elbo);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn model(learn: bool) -> Vireo {
        let mut m = Vireo::default();
        m.__init__(
            3, 2, 2, 3, learn, learn, true, false, None, None, None, None,
        )
        .unwrap();
        m
    }

    fn counts() -> (CountMatrix, CountMatrix) {
        (
            (&array![[1., 0., 0.], [0., 3., 1.]]).into(),
            (&array![[1., 2., 0.], [0., 4., 1.]]).into(),
        )
    }

    #[test]
    fn shared_prior_matches_expanded_for_sparse_posteriors_and_bound() {
        let prior = array![[[0.5, 0.3, 0.2], [0.1, 0.3, 0.6]]];
        let (ad, dp) = counts();
        let mut shared = model(true);
        let mut full = shared.clone();
        shared
            .set_prior(Some(prior.clone()), None, None, None, None)
            .unwrap();
        full.set_prior(
            Some(prior.broadcast((2, 2, 3)).unwrap().to_owned()),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        for m in [&mut shared, &mut full] {
            m.fit(&ad, &dp, 6, 6, None, 0, false, None, 1).unwrap();
            assert_eq!(m.elbo_.len(), 6);
            assert_eq!(m.gt_prob.dim(), (2, 2, 3));
        }
        assert_eq!(shared.gt_prior.dim(), (1, 2, 3));
        assert_eq!(shared.gt_prob, full.gt_prob);
        assert_eq!(shared.id_prob, full.id_prob);
        assert_eq!(shared.elbo_, full.elbo_);
    }

    #[test]
    fn last_bound_kept_at_limit_and_convergence() {
        let (ad, dp) = counts();
        for (limit, expected) in [(1, 1), (8, 2)] {
            let mut m = model(false);
            m.fit(&ad, &dp, limit, 0, None, 0, false, None, 1).unwrap();
            assert_eq!(m.elbo_.len(), expected);
            let log_lik = m.update_ID_prob(&ad, &dp).unwrap();
            let final_bound = m.get_ELBO(&log_lik).unwrap() + 4f64.ln();
            assert!((m.elbo_[expected - 1] - final_bound).abs() < 1e-6);
        }
    }

    #[test]
    fn invalid_dimensions_and_zero_iterations_return_none() {
        let (ad, dp) = counts();
        let mut m = model(true);
        assert!(m.fit(&ad, &dp, 0, 0, None, 0, false, None, 1).is_none());
        assert!(m
            .set_prior(Some(Array3::ones((4, 2, 3))), None, None, None, None)
            .is_none());
        m.n_var = 3;
        assert!(m.update_theta_size(&ad, &dp).is_none());
        assert!(m.update_GT_prob(&ad, &dp).is_none());
    }
}
