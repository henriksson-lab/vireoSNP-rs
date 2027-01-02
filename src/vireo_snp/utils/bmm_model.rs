use crate::vireo_snp::utils::count_matrix::{AlleleCounts, CountMatrix};
use crate::vireo_snp::utils::vireo_base;
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use statrs::function::gamma::digamma;

/// Snapshot of the best initialization tried during [`BinomMixtureVB::fit`]:
/// `(id_prob, beta_mu, beta_sum, elbo, elbo_iters)`.
type BestBinomMixture = (Array2<f64>, Array2<f64>, Array2<f64>, f64, Vec<f64>);

/// Binomial mixture model fitted with variational Bayes inference.
///
/// Priors can be set via [`BinomMixtureVB::set_prior`] before fitting.
///
/// Key fields:
/// - `beta_mu` (`n_var` x `n_donor`): beta mean parameter of theta's posterior.
/// - `beta_sum` (`n_var` x `n_donor`): beta concentration parameter of theta's
///   posterior.
/// - `id_prob` (`n_cell` x `n_donor`): posterior cell assignment probability
///   to each donor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BinomMixtureVB {
    pub elbo_inits: Vec<f64>,
    pub elbo_iters: Vec<f64>,
    pub id_prior: Array2<f64>,
    pub id_prob: Array2<f64>,
    pub id_prob_init: Option<Array2<f64>>,
    pub beta_mu: Array2<f64>,
    pub beta_mu_init: Option<Array2<f64>>,
    pub beta_sum: Array2<f64>,
    pub beta_sum_init: Option<Array2<f64>>,
    pub fix_beta_sum: bool,
    pub n_cell: usize,
    pub n_donor: usize,
    pub n_var: usize,
    pub rng_seed: u64,
    pub theta_s1_prior: Array2<f64>,
    pub theta_s2_prior: Array2<f64>,
}

impl BinomMixtureVB {
    fn dimensions(&self) -> Option<()> {
        vireo_base::check_shape(&[self.n_var, self.n_donor, 2])?;
        vireo_base::check_shape(&[self.n_cell, self.n_donor])
    }

    fn validate(&self) -> Option<()> {
        self.dimensions()?;
        let theta = (self.n_var, self.n_donor);
        let id = (self.n_cell, self.n_donor);
        (self.id_prob.dim() == id
            && self.id_prior.dim() == id
            && self.theta_s1_prior.dim() == theta
            && self.theta_s2_prior.dim() == theta
            && self.beta_mu.dim() == theta
            && self.beta_sum.dim() == theta)
            .then_some(())
    }

    /// Initialise the Vireo model.
    ///
    /// Multiple initializations are highly recommended to avoid local optima.
    ///
    /// # Arguments
    ///
    /// * `n_cell` - Number of cells.
    /// * `n_var` - Number of variants.
    /// * `n_donor` - Number of donors.
    /// * `fix_beta_sum` - Whether to fix the concentration parameter of
    ///   theta's posterior.
    /// * `beta_mu_init` - Optional initial value of `beta_mu`, the mean
    ///   parameter of theta (`n_var` x `n_donor`).
    /// * `beta_sum_init` - Optional initial value of `beta_sum`, the
    ///   concentration parameter of theta (`n_var` x `n_donor`).
    /// * `id_prob_init` - Optional initial value of `id_prob`, the cell
    ///   assignment probability to each donor (`n_cell` x `n_donor`).
    pub fn __init__(
        &mut self,
        n_cell: usize,
        n_var: usize,
        n_donor: usize,
        fix_beta_sum: bool,
        beta_mu_init: Option<Array2<f64>>,
        beta_sum_init: Option<Array2<f64>>,
        id_prob_init: Option<Array2<f64>>,
    ) -> Option<()> {
        self.n_var = n_var;
        self.n_cell = n_cell;
        self.n_donor = n_donor;
        self.fix_beta_sum = fix_beta_sum;
        self.id_prob_init = id_prob_init.clone();
        self.beta_mu_init = beta_mu_init.clone();
        self.beta_sum_init = beta_sum_init.clone();
        self.set_prior(None, None, None)?;
        self.set_initial(beta_mu_init, beta_sum_init, id_prob_init)
    }

    /// (Re-)initialise the key variational parameters.
    ///
    /// Any of `beta_mu`, `beta_sum`, or `id_prob` left as `None` is set to a
    /// default: `beta_mu` to 0.5, `beta_sum` to 30.0, and `id_prob` to a
    /// row-normalized random matrix seeded from `self.rng_seed`. The recorded
    /// per-iteration ELBO history is cleared.
    pub fn set_initial(
        &mut self,
        beta_mu_init: Option<Array2<f64>>,
        beta_sum_init: Option<Array2<f64>>,
        id_prob_init: Option<Array2<f64>>,
    ) -> Option<()> {
        self.dimensions()?;
        let n_var = self.n_var;
        let n_cell = self.n_cell;
        let n_donor = self.n_donor;
        self.beta_mu = match beta_mu_init {
            None => Array2::from_elem((n_var, n_donor), 0.5),
            Some(value) => value.broadcast((n_var, n_donor))?.to_owned(),
        };
        self.beta_sum = match beta_sum_init {
            None => Array2::from_elem((self.beta_mu.shape()[0], self.beta_mu.shape()[1]), 30.0),
            Some(value) => value.broadcast((n_var, n_donor))?.to_owned(),
        };
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)?;
        self.id_prob = match id_prob_init {
            None => {
                let mut rng = StdRng::seed_from_u64(self.rng_seed);
                let mut id = Array2::<f64>::zeros((n_cell, n_donor));
                for v in id.iter_mut() {
                    *v = rng.gen::<f64>();
                }
                vireo_base::normalize(&id, Some(1))?
            }
            Some(x) => vireo_base::normalize_weights(&x.broadcast((n_cell, n_donor))?)?,
        };
        self.elbo_iters.clear();
        Some(())
    }

    /// Set priors for the key variables theta and `id_prob`.
    ///
    /// The priors share the shape of the variables they constrain. Defaults
    /// used when an argument is `None`: `beta_mu_prior` = 0.5,
    /// `beta_sum_prior` = 2.0, and `id_prior` = a row-normalized matrix of
    /// ones.
    pub fn set_prior(
        &mut self,
        id_prior: Option<Array2<f64>>,
        beta_mu_prior: Option<Array2<f64>>,
        beta_sum_prior: Option<Array2<f64>>,
    ) -> Option<()> {
        self.dimensions()?;
        let n_var = self.n_var;
        let n_cell = self.n_cell;
        let n_donor = self.n_donor;
        let beta_mu_prior = match beta_mu_prior {
            Some(x) => x.broadcast((n_var, n_donor))?.to_owned(),
            None => Array2::from_elem((n_var, n_donor), 0.5),
        };
        let beta_sum_prior = match beta_sum_prior {
            Some(x) => x.broadcast((n_var, n_donor))?.to_owned(),
            None => Array2::from_elem(beta_mu_prior.raw_dim(), 2.0),
        };
        vireo_base::validate_beta(&beta_mu_prior, &beta_sum_prior)?;
        self.theta_s1_prior = &beta_mu_prior * &beta_sum_prior;
        self.theta_s2_prior = (&beta_mu_prior * -1.0 + 1.0) * &beta_sum_prior;
        self.id_prior = match id_prior {
            Some(x) => vireo_base::normalize_weights(&x.broadcast((n_cell, n_donor))?)?,
            None => vireo_base::normalize(&Array2::ones((n_cell, n_donor)), Some(1))?,
        };
        Some(())
    }

    /// First beta concentration parameter of the theta posterior
    /// (`beta_mu * beta_sum`).
    pub fn theta_s1(&self) -> Option<Array2<f64>> {
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)?;
        Some(&self.beta_mu * &self.beta_sum)
    }

    /// Second beta concentration parameter of the theta posterior
    /// (`(1 - beta_mu) * beta_sum`).
    pub fn theta_s2(&self) -> Option<Array2<f64>> {
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)?;
        Some((&self.beta_mu * -1.0 + 1.0) * &self.beta_sum)
    }

    /// Compute the expectation of the log-likelihood
    /// `E_theta[P(AD | DP, theta, Z)]` as an `n_cell` x `n_donor` matrix.
    ///
    /// Returns `None` if `ad` and `dp` do not have matching shapes.
    pub fn get_E_logLik(&self, ad: &CountMatrix, dp: &CountMatrix) -> Option<Array2<f64>> {
        self.get_E_logLik_counts(&AlleleCounts::new(ad, dp)?)
    }

    fn get_E_logLik_counts(&self, counts: &AlleleCounts) -> Option<Array2<f64>> {
        self.validate()?;
        if counts.n_var() != self.n_var || counts.n_cell() != self.n_cell {
            return None;
        }
        let theta_s1 = self.theta_s1()?;
        let theta_s2 = self.theta_s2()?;
        let dig1 = theta_s1.mapv(digamma);
        let dig2 = theta_s2.mapv(digamma);
        let digsum = (&theta_s1 + &theta_s2).mapv(digamma);
        counts.cell_sums(&(dig1 - &digsum), &(dig2 - &digsum))
    }

    /// Coordinate-ascent update of the theta posterior parameters.
    ///
    /// Updates `beta_mu` in place, and `beta_sum` as well unless
    /// `fix_beta_sum` is set. Returns `None` when `ad` and `dp` have
    /// mismatched shapes.
    pub fn update_theta_size(&mut self, ad: &CountMatrix, dp: &CountMatrix) -> Option<()> {
        self.update_theta_size_counts(&AlleleCounts::new(ad, dp)?)
    }

    fn update_theta_size_counts(&mut self, counts: &AlleleCounts) -> Option<()> {
        self.validate()?;
        if counts.n_var() != self.n_var || counts.n_cell() != self.n_cell {
            return None;
        }
        let (ad_sum, dp_sum) = counts.dot_id_prob(&self.id_prob)?;
        let theta_s2 = dp_sum - &ad_sum + &self.theta_s2_prior;
        let theta_s1 = ad_sum + &self.theta_s1_prior;
        self.beta_mu = &theta_s1 / (&theta_s1 + &theta_s2);
        if !self.fix_beta_sum {
            self.beta_sum = theta_s1 + theta_s2;
        }
        vireo_base::validate_beta(&self.beta_mu, &self.beta_sum)
    }

    /// Coordinate-ascent update of the cell-to-donor assignment probability
    /// `id_prob` from a precomputed expected log-likelihood matrix.
    pub fn update_ID_prob(&mut self, log_lik: &Array2<f64>) -> Option<()> {
        self.validate()?;
        if log_lik.dim() != self.id_prob.dim() {
            return None;
        }
        let log_lik_prior = log_lik + &self.id_prior.mapv(f64::ln);
        let amplified = vireo_base::loglik_amplify(&log_lik_prior, Some(1))?;
        self.id_prob = vireo_base::normalize(&amplified.mapv(f64::exp), Some(1))?;
        Some(())
    }

    /// Compute the variational evidence lower bound for the current
    /// parameters.
    ///
    /// # Arguments
    ///
    /// * `log_lik` - `n_cell` x `n_donor` matrix, the expected log-likelihood
    ///   produced by [`BinomMixtureVB::get_E_logLik`].
    pub fn get_ELBO(&self, log_lik: &Array2<f64>) -> Option<f64> {
        self.validate()?;
        if log_lik.dim() != self.id_prob.dim() {
            return None;
        }
        let lb_p = (log_lik * &self.id_prob).sum();
        let kl_id = vireo_base::categorical_kl(
            self.id_prob.iter(),
            self.id_prior.broadcast(self.id_prob.raw_dim())?.iter(),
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
        let bound = lb_p - kl_id - kl_theta;
        bound.is_finite().then_some(bound)
    }

    /// Fit the Vireo model with coordinate-ascent variational inference.
    ///
    /// Iterates the theta-size, ID-probability and ELBO updates up to
    /// `max_iter` times, exiting early after `min_iter` iterations once the
    /// ELBO improvement falls below `epsilon_conv`. The per-iteration ELBO
    /// values are appended to `self.elbo_iters`.
    fn _fit_BV(
        &mut self,
        counts: &AlleleCounts,
        max_iter: usize,
        min_iter: usize,
        epsilon_conv: f64,
        _verbose: bool,
    ) -> Option<()> {
        let mut elbo = Vec::new();
        for it in 0..max_iter {
            self.update_theta_size_counts(counts)?;
            let log_lik_id = self.get_E_logLik_counts(counts)?;
            self.update_ID_prob(&log_lik_id)?;
            elbo.push(self.get_ELBO(&log_lik_id)?);
            if it > min_iter
                && elbo[it] - elbo[it - 1] >= -1e-6
                && elbo[it] - elbo[it - 1] < epsilon_conv
            {
                break;
            }
        }
        self.elbo_iters.extend(elbo);
        Some(())
    }

    /// Fit the variational Bayes model with multiple random initializations.
    ///
    /// Runs `n_init` short fits (up to `max_iter_pre` iterations each, or 100
    /// when `None`), keeps the parameters of the best initialization by ELBO,
    /// then runs a final fit for up to `max_iter` iterations. The binomial
    /// coefficient constant is added to the ELBO trajectories at the end.
    ///
    /// # Arguments
    ///
    /// * `ad_arr` - Count matrix for the alternative allele (`n_var` x
    ///   `n_cell`).
    /// * `dp_arr` - Count matrix for depth (alt + ref alleles), same shape
    ///   as `ad_arr`.
    /// * `n_init` - Number of random initializations to try.
    /// * `max_iter` - Maximum iterations for the final fit.
    /// * `max_iter_pre` - Maximum iterations for each preliminary fit.
    /// * `random_seed` - Base seed; the i-th initialization uses
    ///   `random_seed + i`.
    pub fn fit(
        &mut self,
        ad_arr: &CountMatrix,
        dp_arr: &CountMatrix,
        n_init: usize,
        max_iter: usize,
        max_iter_pre: Option<usize>,
        random_seed: u64,
    ) -> Option<()> {
        let max_iter_pre_use = max_iter_pre.unwrap_or(100);
        if max_iter_pre_use == 0 || max_iter == 0 {
            return None;
        }
        vireo_base::check_shape(&[n_init])?;
        let counts = AlleleCounts::new(ad_arr, dp_arr)?;
        let binom_coeff = vireo_base::log_binom_coeffs(&counts, 700.0).sum::<f64>();
        let mut elbo_inits = Vec::new();
        let mut best: Option<BestBinomMixture> = None;
        for i in 0..n_init {
            self.rng_seed = random_seed.wrapping_add(i as u64);
            let beta_mu_init = self.beta_mu_init.clone();
            let beta_sum_init = self.beta_sum_init.clone();
            let id_prob_init = self.id_prob_init.clone();
            self.set_initial(beta_mu_init, beta_sum_init, id_prob_init)?;
            self._fit_BV(&counts, max_iter_pre_use, 20, 1e-2, true)?;
            let last_elbo = *self.elbo_iters.last().unwrap_or(&f64::NEG_INFINITY);
            elbo_inits.push(last_elbo);
            if i == 0
                || last_elbo
                    > best
                        .as_ref()
                        .map(|(_, _, _, e, _)| *e)
                        .unwrap_or(f64::NEG_INFINITY)
            {
                best = Some((
                    self.id_prob.clone(),
                    self.beta_mu.clone(),
                    self.beta_sum.clone(),
                    last_elbo,
                    self.elbo_iters.clone(),
                ));
            }
        }
        if let Some((id, mu, sum, _, elbo_iters)) = best {
            self.set_initial(Some(mu), Some(sum), Some(id))?;
            self.elbo_iters = elbo_iters;
        }
        self._fit_BV(&counts, max_iter, 20, 1e-2, true)?;
        for v in &mut self.elbo_iters {
            *v += binom_coeff;
        }
        self.elbo_inits = elbo_inits.into_iter().map(|v| v + binom_coeff).collect();
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixture_rejects_mismatches_and_keeps_each_bound() {
        let mut m = BinomMixtureVB::default();
        m.__init__(2, 3, 2, false, None, None, None).unwrap();
        let ad = CountMatrix::from(&Array2::ones((3, 2)));
        assert!(m.fit(&ad, &ad, 1, 1, Some(0), 0).is_none());
        assert!(m.fit(&ad, &ad, 1, 0, Some(1), 0).is_none());
        assert!(m.update_ID_prob(&Array2::zeros((3, 2))).is_none());
        m.fit(&ad, &ad, 1, 1, Some(1), 0).unwrap();
        assert_eq!(m.elbo_iters.len(), 2);
        m.theta_s1_prior = Array2::zeros((4, 2));
        assert!(m.update_theta_size(&ad, &ad).is_none());
    }
}
