//! Non-zero read counts, used inside the model updates.
//!
//! Single-cell counts are almost all zero, so the model multiplies only the
//! covered (variant, cell) pairs, as the Python original does with SciPy's
//! sparse matrices.

use ndarray::{Array2, Array3, Zip};

/// One covered (variant, cell) pair.
#[derive(Clone, Copy)]
struct Entry {
    cell: usize,
    ad: f64,
    dp: f64,
}

/// The covered pairs of the AD and DP matrices, stored variant by variant.
pub(crate) struct SparseCounts {
    n_cell: usize,
    /// `entries[starts[v]..starts[v + 1]]` belong to variant `v`.
    starts: Vec<usize>,
    entries: Vec<Entry>,
}

impl SparseCounts {
    /// Collect the non-zero counts, or `None` if the shapes differ.
    pub(crate) fn new(ad: &Array2<f64>, dp: &Array2<f64>) -> Option<Self> {
        if ad.raw_dim() != dp.raw_dim() {
            return None;
        }
        let mut starts = vec![0];
        let mut entries = Vec::new();
        for (ad_row, dp_row) in ad.outer_iter().zip(dp.outer_iter()) {
            for (cell, (&ad, &dp)) in ad_row.iter().zip(dp_row.iter()).enumerate() {
                if ad != 0.0 || dp != 0.0 {
                    entries.push(Entry { cell, ad, dp });
                }
            }
            starts.push(entries.len());
        }
        Some(Self {
            n_cell: ad.ncols(),
            starts,
            entries,
        })
    }

    fn n_var(&self) -> usize {
        self.starts.len() - 1
    }

    /// `(AD @ id_prob, DP @ id_prob)`, each of shape `(n_var, n_donor)`.
    pub(crate) fn dot_id_prob(&self, id_prob: &Array2<f64>) -> Option<(Array2<f64>, Array2<f64>)> {
        if id_prob.nrows() != self.n_cell {
            return None;
        }
        let mut ad_sum = Array2::<f64>::zeros((self.n_var(), id_prob.ncols()));
        let mut dp_sum = ad_sum.clone();
        for v in 0..self.n_var() {
            let mut ad_row = ad_sum.row_mut(v);
            let mut dp_row = dp_sum.row_mut(v);
            for e in &self.entries[self.starts[v]..self.starts[v + 1]] {
                Zip::from(&mut ad_row)
                    .and(&mut dp_row)
                    .and(id_prob.row(e.cell))
                    .for_each(|a, d, &p| {
                        *a += e.ad * p;
                        *d += e.dp * p;
                    });
            }
        }
        Some((ad_sum, dp_sum))
    }

    /// Log-likelihood of every cell for every donor, shape `(n_cell, n_donor)`.
    ///
    /// The digamma tables have shape `(1 or n_var, n_gt)`.
    pub(crate) fn cell_log_lik(
        &self,
        gt_prob: &Array3<f64>,
        digamma1: &Array2<f64>,
        digamma2: &Array2<f64>,
        digammas: &Array2<f64>,
    ) -> Option<Array2<f64>> {
        let (n_var, n_donor, n_gt) = gt_prob.dim();
        if n_var != self.n_var() {
            return None;
        }
        let mut log_lik = Array2::<f64>::zeros((self.n_cell, n_donor));
        // Weight of one alternative and of one reference read, per donor.
        let mut alt = vec![0.0; n_donor];
        let mut reference = vec![0.0; n_donor];
        for v in 0..n_var {
            let t = if digamma1.nrows() == 1 { 0 } else { v };
            for d in 0..n_donor {
                alt[d] = 0.0;
                reference[d] = 0.0;
                for g in 0..n_gt {
                    let p = gt_prob[[v, d, g]];
                    alt[d] += p * (digamma1[[t, g]] - digammas[[t, g]]);
                    reference[d] += p * (digamma2[[t, g]] - digammas[[t, g]]);
                }
            }
            for e in &self.entries[self.starts[v]..self.starts[v + 1]] {
                let bd = e.dp - e.ad;
                for (d, out) in log_lik.row_mut(e.cell).iter_mut().enumerate() {
                    *out += e.ad * alt[d] + bd * reference[d];
                }
            }
        }
        Some(log_lik)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn products_equal_the_full_matrix_products() {
        let ad = array![[0.0, 2.0, 0.0], [1.0, 0.0, 0.0]];
        let dp = array![[0.0, 3.0, 1.0], [1.0, 0.0, 0.0]];
        let id = array![[0.2, 0.8], [0.6, 0.4], [0.5, 0.5]];
        let counts = SparseCounts::new(&ad, &dp).unwrap();
        let (a, d) = counts.dot_id_prob(&id).unwrap();
        assert!((a - ad.dot(&id)).iter().all(|x| x.abs() < 1e-12));
        assert!((d - dp.dot(&id)).iter().all(|x| x.abs() < 1e-12));

        let gt = Array3::from_shape_fn((2, 2, 2), |(v, d, g)| 0.1 * (1 + v + 2 * d + 3 * g) as f64);
        let (d1, d2, ds) = (array![[1.0, 2.0]], array![[3.0, 5.0]], array![[7.0, 11.0]]);
        let mut want = Array2::<f64>::zeros((3, 2));
        for g in 0..2 {
            let p = gt.index_axis(ndarray::Axis(2), g).to_owned();
            want = want + ad.t().dot(&p) * d1[[0, g]] + (&dp - &ad).t().dot(&p) * d2[[0, g]]
                - dp.t().dot(&p) * ds[[0, g]];
        }
        let got = counts.cell_log_lik(&gt, &d1, &d2, &ds).unwrap();
        assert!((got - want).iter().all(|x| x.abs() < 1e-12));
        assert!(SparseCounts::new(&ad, &array![[1.0]]).is_none());
    }
}
