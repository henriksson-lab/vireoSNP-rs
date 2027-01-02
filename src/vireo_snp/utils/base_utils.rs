use ndarray::Array2;
use std::collections::BTreeSet;

/// Build a confusion matrix between two parallel id annotations.
///
/// Returns `None` if `ids1` and `ids2` have different lengths.
///
/// # Returns
///
/// `(confuse_mat, ids1_uniq, ids2_uniq)` where `confuse_mat[i, j]` is the
/// number of samples whose first annotation equals `ids1_uniq[i]` and whose
/// second annotation equals `ids2_uniq[j]`. The unique id vectors are sorted.
pub fn get_confusion(
    ids1: &[String],
    ids2: &[String],
) -> Option<(Array2<f64>, Vec<String>, Vec<String>)> {
    if ids1.len() != ids2.len() {
        return None;
    }
    let ids1_uniq: Vec<String> = ids1
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let ids2_uniq: Vec<String> = ids2
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut confuse_mat = Array2::<f64>::zeros((ids1_uniq.len(), ids2_uniq.len()));
    for (a, b) in ids1.iter().zip(ids2) {
        let i = ids1_uniq.binary_search(a).ok()?;
        let j = ids2_uniq.binary_search(b).ok()?;
        confuse_mat[[i, j]] += 1.;
    }
    Some((confuse_mat, ids1_uniq, ids2_uniq))
}
