//! Sparse read-count matrices.
//!
//! Single-cell counts are almost all zero, so only the other entries are
//! stored, as the Python original does with SciPy's sparse matrices.

use memchr::memchr;
use ndarray::{Array2, Array3, ArrayBase, Data, Ix2, Zip};

use std::ops::Range;

/// A count matrix with one row per variant and one column per cell, of which
/// only the non-zero entries are stored.
///
/// ```
/// use ndarray::array;
/// use vireosnp_rs::vireo_snp::utils::count_matrix::CountMatrix;
///
/// // From (row, column, count) entries, or from a full matrix.
/// let a = CountMatrix::from_entries(2, 3, vec![(0, 1, 2.0), (1, 0, 1.0)]).unwrap();
/// let b = CountMatrix::from(&array![[0.0, 2.0, 0.0], [1.0, 0.0, 0.0]]);
/// assert_eq!(a, b);
/// assert_eq!(a.nnz(), 2);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CountMatrix {
    ncols: usize,
    /// `starts[r]..starts[r + 1]` are the entries of row `r`.
    starts: Vec<usize>,
    /// The column of each entry, increasing within a row.
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl Default for CountMatrix {
    fn default() -> Self {
        Self {
            ncols: 0,
            starts: vec![0],
            columns: Vec::new(),
            values: Vec::new(),
        }
    }
}

fn dense_shape(rows: usize, cols: usize) -> Option<()> {
    (rows.checked_mul(cols)? <= isize::MAX as usize / size_of::<f64>()).then_some(())
}

impl CountMatrix {
    /// Build a matrix from `(row, column, count)` entries in any order.
    ///
    /// Counts of the same place are added up. Returns `None` if an entry is
    /// outside the matrix, the dimensions do not fit the index type, or a
    /// count or combined count is negative or non-finite.
    pub fn from_entries(
        nrows: usize,
        ncols: usize,
        mut entries: Vec<(u32, u32, f64)>,
    ) -> Option<Self> {
        let inside = |&(r, c, _): &(u32, u32, f64)| (r as usize) < nrows && (c as usize) < ncols;
        if nrows > u32::MAX as usize
            || ncols > u32::MAX as usize
            || !entries.iter().all(inside)
            || entries.iter().any(|e| !e.2.is_finite() || e.2 < 0.0)
        {
            return None;
        }
        let place = |&(r, c, _): &(u32, u32, f64)| (r, c);
        if !entries.is_sorted_by_key(place) {
            entries.sort_by_key(place);
        }
        entries.dedup_by(|next, kept| {
            let same = place(next) == place(kept);
            if same {
                kept.2 += next.2;
            }
            same
        });
        if entries.iter().any(|e| !e.2.is_finite()) {
            return None;
        }
        entries.retain(|e| e.2 != 0.0);
        let mut starts = Vec::new();
        starts.try_reserve_exact(nrows.checked_add(1)?).ok()?;
        starts.resize(nrows + 1, 0);
        for e in &entries {
            starts[e.0 as usize + 1] += 1;
        }
        for r in 0..nrows {
            starts[r + 1] += starts[r];
        }
        Some(Self {
            ncols,
            starts,
            columns: entries.iter().map(|e| e.1).collect(),
            values: entries.iter().map(|e| e.2).collect(),
        })
    }

    pub fn nrows(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// `(rows, columns)`, that is `(variants, cells)`.
    pub fn dim(&self) -> (usize, usize) {
        (self.nrows(), self.ncols)
    }

    /// The number of stored entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// The `(column, count)` entries of a row, by increasing column.
    /// Returns `None` if the row is outside the matrix.
    pub fn row(&self, row: usize) -> Option<impl Iterator<Item = (usize, f64)> + '_> {
        (row < self.nrows()).then(|| self.entries_in_row(row))
    }

    fn entries_in_row(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.starts[row]..self.starts[row + 1];
        self.columns[range.clone()]
            .iter()
            .zip(&self.values[range])
            .map(|(&c, &v)| (c as usize, v))
    }

    /// The sum of each row.
    pub fn row_sums(&self) -> Vec<f64> {
        (0..self.nrows())
            .map(|r| self.entries_in_row(r).map(|(_, v)| v).sum())
            .collect()
    }

    /// The number of entries in each column: the variants covered in each cell.
    pub fn column_nnz(&self) -> Vec<usize> {
        let mut out = vec![0; self.ncols];
        for &c in &self.columns {
            out[c as usize] += 1;
        }
        out
    }

    /// The given rows, in the given order.
    ///
    /// Returns `None` for an invalid index or too many rows.
    pub fn select_rows(&self, rows: &[usize]) -> Option<Self> {
        if rows.len() > u32::MAX as usize {
            return None;
        }
        let mut out = Self {
            ncols: self.ncols,
            starts: vec![0],
            ..Default::default()
        };
        for &r in rows {
            if r >= self.nrows() {
                return None;
            }
            let range = self.starts[r]..self.starts[r + 1];
            out.columns.extend_from_slice(&self.columns[range.clone()]);
            out.values.extend_from_slice(&self.values[range]);
            out.starts.push(out.values.len());
        }
        Some(out)
    }

    /// The columns of `range`, or `None` if they do not all exist.
    pub fn select_columns(&self, range: Range<usize>) -> Option<Self> {
        if range.start > range.end || range.end > self.ncols {
            return None;
        }
        let mut out = Self {
            ncols: range.len(),
            starts: vec![0],
            ..Default::default()
        };
        for r in 0..self.nrows() {
            for (c, v) in self.entries_in_row(r).filter(|(c, _)| range.contains(c)) {
                out.columns.push((c - range.start) as u32);
                out.values.push(v);
            }
            out.starts.push(out.values.len());
        }
        Some(out)
    }

    /// Exchange rows and columns.
    pub fn transpose(&self) -> Self {
        let mut starts = vec![0; self.ncols + 1];
        for &c in &self.columns {
            starts[c as usize + 1] += 1;
        }
        for c in 0..self.ncols {
            starts[c + 1] += starts[c];
        }
        let mut next = starts.clone();
        let mut columns = vec![0; self.nnz()];
        let mut values = vec![0.0; self.nnz()];
        for r in 0..self.nrows() {
            for (c, v) in self.entries_in_row(r) {
                columns[next[c]] = r as u32;
                values[next[c]] = v;
                next[c] += 1;
            }
        }
        Self {
            ncols: self.nrows(),
            starts,
            columns,
            values,
        }
    }

    /// The sum of two matrices, or `None` if the shapes differ.
    pub fn add(&self, other: &Self) -> Option<Self> {
        let joined = AlleleCounts::join(self, other)?;
        if joined.entries.iter().any(|e| {
            !e.ad.is_finite()
                || e.ad < 0.
                || !e.dp.is_finite()
                || e.dp < 0.
                || !(e.ad + e.dp).is_finite()
        }) {
            return None;
        }
        Some(Self {
            ncols: self.ncols,
            starts: joined.starts,
            columns: joined.entries.iter().map(|e| e.cell).collect(),
            values: joined.entries.iter().map(|e| e.ad + e.dp).collect(),
        })
    }

    /// The matrix product with a full matrix, or `None` if the shapes do not fit.
    pub fn dot(&self, other: &Array2<f64>) -> Option<Array2<f64>> {
        if self.ncols != other.nrows() {
            return None;
        }
        dense_shape(self.nrows(), other.ncols())?;
        let mut out = Array2::<f64>::zeros((self.nrows(), other.ncols()));
        for (r, mut out) in out.outer_iter_mut().enumerate() {
            for (c, v) in self.entries_in_row(r) {
                out.scaled_add(v, &other.row(c));
            }
        }
        Some(out)
    }

    /// The full matrix, with the zeros. This can take a lot of memory.
    pub fn to_dense(&self) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros(self.dim());
        for r in 0..self.nrows() {
            for (c, v) in self.entries_in_row(r) {
                out[[r, c]] = v;
            }
        }
        out
    }
}

impl<S: Data<Elem = f64>> From<&ArrayBase<S, Ix2>> for CountMatrix {
    fn from(full: &ArrayBase<S, Ix2>) -> Self {
        let mut out = Self {
            ncols: full.ncols(),
            starts: vec![0],
            ..Default::default()
        };
        for row in full.outer_iter() {
            for (c, &v) in row.iter().enumerate().filter(|(_, &v)| v != 0.0) {
                out.columns.push(c as u32);
                out.values.push(v);
            }
            out.starts.push(out.values.len());
        }
        out
    }
}

/// Read a Matrix Market coordinate file, or return `None` if it is missing or
/// malformed.
pub(crate) fn read_matrix_market(
    path: &str,
    expected: (Option<usize>, usize),
) -> Option<CountMatrix> {
    let text = std::fs::read(path).ok()?;
    parse_matrix_market(&text, expected)
}

fn parse_matrix_market(text: &[u8], expected: (Option<usize>, usize)) -> Option<CountMatrix> {
    let mut rest = text;
    // The first line that is not a comment has the shape and number of entries.
    let (nrows, ncols, nnz) = loop {
        let (line, after) = split_line(rest);
        if after.is_empty() && line.is_empty() {
            return None;
        }
        rest = after;
        let line = line.trim_ascii();
        if !line.is_empty() && line[0] != b'%' {
            let mut fields = std::str::from_utf8(line).ok()?.split_ascii_whitespace();
            let mut next = || fields.next()?.parse::<usize>().ok();
            let dimensions = (next()?, next()?, next()?);
            if fields.next().is_some() {
                return None;
            }
            break dimensions;
        }
        if line.starts_with(b"%%") {
            let mut fields = std::str::from_utf8(line).ok()?.split_ascii_whitespace();
            for key in ["%%MatrixMarket", "matrix", "coordinate"] {
                if !fields.next()?.eq_ignore_ascii_case(key) {
                    return None;
                }
            }
            if !matches!(
                fields.next()?.to_ascii_lowercase().as_str(),
                "integer" | "real"
            ) || !fields.next()?.eq_ignore_ascii_case("general")
                || fields.next().is_some()
            {
                return None;
            }
        }
    };
    if expected.0.is_some_and(|n| n != nrows)
        || ncols != expected.1
        || nrows > u32::MAX as usize
        || ncols > u32::MAX as usize
    {
        return None;
    }
    // Without a companion VCF, bound the row-pointer allocation for tiny files
    // whose dimensions cannot be checked against variant metadata.
    if expected.0.is_none() && nrows > text.len().max(1 << 24) {
        return None;
    }
    // Cut the entries into one part per thread, at line ends.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    let threads = threads.min(rest.len() / (1 << 16) + 1);
    let mut parts = Vec::with_capacity(threads);
    for left in (1..=threads).rev() {
        let cut = rest.len() / left;
        let end = memchr(b'\n', &rest[cut..]).map_or(rest.len(), |i| cut + i + 1);
        let (part, after) = rest.split_at(end);
        parts.push(part);
        rest = after;
    }
    let parsed: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = parts
            .into_iter()
            .map(|part| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || parse_entries(part))
                    .ok()
            })
            .collect::<Option<_>>()?;
        handles
            .into_iter()
            .map(|h| h.join().ok()?)
            .collect::<Option<_>>()
    })?;
    if parsed.iter().map(Vec::len).sum::<usize>() != nnz {
        return None;
    }
    let mut entries = Vec::with_capacity(nnz);
    for part in parsed {
        entries.extend(part);
    }
    CountMatrix::from_entries(nrows, ncols, entries)
}

fn split_line(text: &[u8]) -> (&[u8], &[u8]) {
    match memchr(b'\n', text) {
        Some(end) => (&text[..end], &text[end + 1..]),
        None => (text, &[]),
    }
}

/// Parse lines of row, column (both counted from 1) and count.
fn parse_entries(mut text: &[u8]) -> Option<Vec<(u32, u32, f64)>> {
    let mut entries = Vec::with_capacity(text.len() / 12);
    loop {
        text = text.trim_ascii_start();
        if text.is_empty() {
            return Some(entries);
        }
        let (mut line, after) = split_line(text);
        text = after;
        if line.starts_with(b"%") {
            continue;
        }
        let row = take_field(&mut line)?;
        let column = take_field(&mut line)?;
        let count = take_field(&mut line)?;
        if !line.trim_ascii().is_empty() {
            return None;
        }
        let count = match parse_digits(count) {
            Some(count) => count as f64,
            None => std::str::from_utf8(count).ok()?.parse().ok()?,
        };
        entries.push((
            parse_digits(row)?.checked_sub(1)?,
            parse_digits(column)?.checked_sub(1)?,
            count,
        ));
    }
}

/// Take the next field of the same line.
fn take_field<'a>(text: &mut &'a [u8]) -> Option<&'a [u8]> {
    let skip = text.iter().position(|&c| c != b' ' && c != b'\t')?;
    let field = &text[skip..];
    let end = field
        .iter()
        .position(u8::is_ascii_whitespace)
        .unwrap_or(field.len());
    *text = &field[end..];
    (end > 0).then(|| &field[..end])
}

fn parse_digits(field: &[u8]) -> Option<u32> {
    field.iter().try_fold(0u32, |n, c| {
        let digit = c.is_ascii_digit().then(|| u32::from(c - b'0'))?;
        n.checked_mul(10)?.checked_add(digit)
    })
}

/// One covered (variant, cell) pair.
#[derive(Clone, Copy)]
struct Entry {
    cell: u32,
    ad: f64,
    dp: f64,
}

/// The AD and DP matrices joined, for the model updates.
pub(crate) struct AlleleCounts {
    n_cell: usize,
    /// `starts[v]..starts[v + 1]` are the entries of variant `v`.
    starts: Vec<usize>,
    entries: Vec<Entry>,
}

impl AlleleCounts {
    /// Join the counts, or return `None` if the shapes differ.
    pub(crate) fn new(ad: &CountMatrix, dp: &CountMatrix) -> Option<Self> {
        let joined = Self::join(ad, dp)?;
        if joined
            .entries
            .iter()
            .any(|e| e.ad < 0. || e.ad > e.dp || !e.dp.is_finite() || !e.ad.is_finite())
        {
            return None;
        }
        Some(joined)
    }

    fn join(ad: &CountMatrix, dp: &CountMatrix) -> Option<Self> {
        if ad.dim() != dp.dim() {
            return None;
        }
        let mut starts = vec![0];
        let mut entries = Vec::with_capacity(dp.nnz());
        for v in 0..dp.nrows() {
            let mut ad_row = ad.entries_in_row(v).peekable();
            for (cell, dp) in dp.entries_in_row(v) {
                // Alternative reads without depth do not happen in valid data.
                while let Some((c, ad)) = ad_row.next_if(|&(c, _)| c < cell) {
                    entries.push(Entry {
                        cell: c as u32,
                        ad,
                        dp: 0.0,
                    });
                }
                let ad = ad_row.next_if(|&(c, _)| c == cell).map_or(0.0, |(_, n)| n);
                entries.push(Entry {
                    cell: cell as u32,
                    ad,
                    dp,
                });
            }
            entries.extend(ad_row.map(|(c, ad)| Entry {
                cell: c as u32,
                ad,
                dp: 0.0,
            }));
            starts.push(entries.len());
        }
        Some(Self {
            n_cell: dp.ncols(),
            starts,
            entries,
        })
    }

    pub(crate) fn n_var(&self) -> usize {
        self.starts.len() - 1
    }

    pub(crate) fn n_cell(&self) -> usize {
        self.n_cell
    }

    /// The `(AD, DP)` counts of all covered pairs, variant by variant.
    pub(crate) fn pairs(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.entries.iter().map(|e| (e.ad, e.dp))
    }

    /// `(AD @ id_prob, DP @ id_prob)`, each of shape `(n_var, n_donor)`.
    pub(crate) fn dot_id_prob(&self, id_prob: &Array2<f64>) -> Option<(Array2<f64>, Array2<f64>)> {
        if id_prob.nrows() != self.n_cell {
            return None;
        }
        dense_shape(self.n_var(), id_prob.ncols())?;
        let mut ad_sum = Array2::<f64>::zeros((self.n_var(), id_prob.ncols()));
        let mut dp_sum = ad_sum.clone();
        for v in 0..self.n_var() {
            let mut ad_row = ad_sum.row_mut(v);
            let mut dp_row = dp_sum.row_mut(v);
            for e in &self.entries[self.starts[v]..self.starts[v + 1]] {
                Zip::from(&mut ad_row)
                    .and(&mut dp_row)
                    .and(id_prob.row(e.cell as usize))
                    .for_each(|a, d, &p| {
                        *a += e.ad * p;
                        *d += e.dp * p;
                    });
            }
        }
        Some((ad_sum, dp_sum))
    }

    /// `AD.T @ alt + (DP - AD).T @ reference`, of shape `(n_cell, n_donor)`.
    ///
    /// `alt` and `reference`, of shape `(n_var, n_donor)`, are the
    /// log-likelihood of one read of that allele.
    pub(crate) fn cell_sums(
        &self,
        alt: &Array2<f64>,
        reference: &Array2<f64>,
    ) -> Option<Array2<f64>> {
        if alt.nrows() != self.n_var() || alt.raw_dim() != reference.raw_dim() {
            return None;
        }
        dense_shape(self.n_cell, alt.ncols())?;
        let mut sums = Array2::<f64>::zeros((self.n_cell, alt.ncols()));
        for v in 0..self.n_var() {
            for e in &self.entries[self.starts[v]..self.starts[v + 1]] {
                let bd = e.dp - e.ad;
                Zip::from(sums.row_mut(e.cell as usize))
                    .and(alt.row(v))
                    .and(reference.row(v))
                    .for_each(|sum, &a, &r| *sum += e.ad * a + bd * r);
            }
        }
        Some(sums)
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
        if n_var != self.n_var()
            || n_gt == 0
            || digamma1.ncols() != n_gt
            || (digamma1.nrows() != 1 && digamma1.nrows() != n_var)
            || digamma2.dim() != digamma1.dim()
            || digammas.dim() != digamma1.dim()
        {
            return None;
        }
        dense_shape(n_var, n_donor)?;
        let mut alt = Array2::<f64>::zeros((n_var, n_donor));
        let mut reference = alt.clone();
        for v in 0..n_var {
            let t = if digamma1.nrows() == 1 { 0 } else { v };
            for d in 0..n_donor {
                for g in 0..n_gt {
                    let p = gt_prob[[v, d, g]];
                    alt[[v, d]] += p * (digamma1[[t, g]] - digammas[[t, g]]);
                    reference[[v, d]] += p * (digamma2[[t, g]] - digammas[[t, g]]);
                }
            }
        }
        self.cell_sums(&alt, &reference)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Axis, Slice};

    #[test]
    fn invalid_counts_and_indices_are_rejected() {
        let zero = CountMatrix::from_entries(1, 1, vec![]).unwrap();
        let one = CountMatrix::from(&array![[1.]]);
        assert!(zero.row(usize::MAX).is_none());
        assert!(zero.select_rows(&[1]).is_none());
        assert!(AlleleCounts::new(&one, &zero).is_none());
        assert_eq!(one.add(&zero), Some(one));
        assert!(CountMatrix::from_entries(1, 1, vec![(0, 0, f64::MAX); 2]).is_none());
        assert!(CountMatrix::from_entries(usize::MAX, 0, vec![]).is_none());
        assert_eq!(
            CountMatrix::default(),
            CountMatrix::from_entries(0, 0, vec![]).unwrap()
        );
    }

    #[test]
    fn products_equal_the_full_matrix_products() {
        let ad = array![[0.0, 2.0, 0.0], [1.0, 0.0, 0.0]];
        let dp = array![[0.0, 3.0, 1.0], [1.0, 0.0, 0.0]];
        let id = array![[0.2, 0.8], [0.6, 0.4], [0.5, 0.5]];
        let close = |a: Array2<f64>, b: Array2<f64>| (a - b).iter().all(|x| x.abs() < 1e-12);
        assert!(close(CountMatrix::from(&dp).dot(&id).unwrap(), dp.dot(&id)));
        let counts = AlleleCounts::new(&(&ad).into(), &(&dp).into()).unwrap();
        let (a, d) = counts.dot_id_prob(&id).unwrap();
        assert!(close(a, ad.dot(&id)));
        assert!(close(d, dp.dot(&id)));

        let gt = Array3::from_shape_fn((2, 2, 2), |(v, d, g)| 0.1 * (1 + v + 2 * d + 3 * g) as f64);
        let (d1, d2, ds) = (array![[1.0, 2.0]], array![[3.0, 5.0]], array![[7.0, 11.0]]);
        let mut want = Array2::<f64>::zeros((3, 2));
        for g in 0..2 {
            let p = gt.index_axis(Axis(2), g).to_owned();
            want = want + ad.t().dot(&p) * d1[[0, g]] + (&dp - &ad).t().dot(&p) * d2[[0, g]]
                - dp.t().dot(&p) * ds[[0, g]];
        }
        assert!(close(
            counts.cell_log_lik(&gt, &d1, &d2, &ds).unwrap(),
            want
        ));
        assert!(AlleleCounts::new(&(&ad).into(), &(&array![[1.0]]).into()).is_none());
    }

    #[test]
    fn subsets_and_transpose_equal_the_full_matrix_ones() {
        let full = array![[0.0, 2.0, 0.0, 4.0], [1.0, 0.0, 0.0, 0.0], [0.0; 4]];
        let counts = CountMatrix::from(&full);
        assert_eq!(counts.to_dense(), full);
        assert_eq!(counts.transpose().to_dense(), full.t());
        let rows = counts.select_rows(&[2, 0]).unwrap().to_dense();
        assert_eq!(rows, full.select(Axis(0), &[2, 0]));
        let columns = counts.select_columns(1..4).unwrap().to_dense();
        assert_eq!(columns, full.slice_axis(Axis(1), Slice::from(1..4)));
        assert!(counts.select_columns(2..5).is_none());
        let doubled = counts.add(&counts).unwrap().to_dense();
        assert_eq!(doubled, &full * 2.0);
        assert_eq!(counts.row_sums(), [6.0, 1.0, 0.0]);
        assert_eq!(counts.column_nnz(), [1, 1, 0, 1]);
    }

    #[test]
    fn reads_matrix_market() {
        let text = b"%%MatrixMarket matrix coordinate real general\n%\n2 3 4\n2 1 1.5\n1\t2\t2\r\n1 2 1\n\n1 1 0\n";
        let want = CountMatrix::from(&array![[0.0, 3.0, 0.0], [1.5, 0.0, 0.0]]);
        assert_eq!(parse_matrix_market(text, (Some(2), 3)), Some(want));
        for bad in [
            "",
            "% only a comment",
            "2 3\n",
            "2 3 1\n3 1 1\n",
            "2 3 1\n0 1 1\n",
            "2 3 1\n1 1\n",
            "2 3 1\n1 1 x\n",
            "2 3 2\n1 1 1\n",
            "2 3 2\n1 1 1 2 2 2\n",
            "2 3 1\n1 1 NaN\n",
            "2 3 1\n1 1 -1\n",
            "2 3 1 extra\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n2 3 0\n",
            "4294967295 3 0\n",
            "2 4 0\n",
        ] {
            assert_eq!(
                parse_matrix_market(bad.as_bytes(), (Some(2), 3)),
                None,
                "{bad:?}"
            );
        }
    }

    #[test]
    fn a_large_file_is_read_in_parts() {
        let entries: Vec<_> = (0..50_000u32)
            .map(|i| (i, i % 7, f64::from(i % 9 + 1)))
            .collect();
        let mut text = String::from("50000 7 50000\n");
        for (r, c, n) in &entries {
            text += &format!("{} {} {n}\n", r + 1, c + 1);
        }
        let want = CountMatrix::from_entries(50_000, 7, entries);
        assert_eq!(parse_matrix_market(text.as_bytes(), (None, 7)), want);
    }
}
