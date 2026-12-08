//! Matched one-layer CNN with independent filter, output and input precision.
//! Even the discrete control uses f64 arithmetic here so representation constraints
//! can be switched without changing the estimator or the data order.
use super::{image, readout::solve, H};
use crate::{kernels::Rng, Result};

const K: usize = 36;
const C: usize = 10;
const F: usize = 10;
const B: usize = F + K * C;
const N: usize = H * B;
type Score = [f64; C];
type Map = [f64; K];

#[derive(Clone, Copy, PartialEq)]
enum Domain {
    Ternary,
    Real,
}
impl Domain {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "real" => Ok(Self::Real),
            "ternary" => Ok(Self::Ternary),
            _ => Err("expected real or ternary"),
        }
    }
    fn init(self, r: &mut Rng) -> f64 {
        match self {
            Self::Real => (2. * r.unit() - 1.) * std::f64::consts::SQRT_2,
            Self::Ternary => r.trit() as f64,
        }
    }
    fn propose(self, x: f64, step: f64) -> [f64; 2] {
        match self {
            Self::Real => [x - step, x + step],
            Self::Ternary if x < 0. => [0., 1.],
            Self::Ternary if x > 0. => [-1., 0.],
            Self::Ternary => [-1., 1.],
        }
    }
    fn optimal(self, old: f64, dot: f64, e: f64, penalty: f64) -> f64 {
        match self {
            Self::Real if penalty == 0. => old + dot / e,
            Self::Real => (old * e + dot) / (e + penalty),
            Self::Ternary => {
                let b = dot + old * e;
                let cost = |t: f64| (e + penalty) * t * t - 2. * t * b;
                let mut best = old;
                for t in [0., -1., 1.] {
                    if cost(t) < cost(best) {
                        best = t
                    }
                }
                best
            }
        }
    }
}

enum Inputs {
    Binary(Vec<[u16; 144]>),
    Gray(Vec<[f64; 196]>),
}
/// Raw 28x28 images. Both encodings pool the same non-overlapping 2x2 regions.
pub struct GrayImages {
    inputs: Inputs,
    labels: Vec<u8>,
}
impl GrayImages {
    pub fn new(pixels: &[u8], labels: &[u8], binary: bool) -> Result<Self> {
        if labels.is_empty()
            || labels.iter().any(|&y| y >= 10)
            || labels.len().checked_mul(784) != Some(pixels.len())
        {
            return Err("expected nonempty 28x28 images and class bytes 0..9");
        }
        let raw = pixels.as_chunks::<784>().0;
        let inputs = if binary {
            Inputs::Binary(
                raw.iter()
                    .map(|x| {
                        let row = image(x, 0, 28, 1);
                        std::array::from_fn(|i| row.p[i] as u16)
                    })
                    .collect(),
            )
        } else {
            Inputs::Gray(
                raw.iter()
                    .map(|x| {
                        std::array::from_fn(|i| {
                            let p = (i / 14) * 56 + (i % 14) * 2;
                            let s =
                                x[p] as u16 + x[p + 1] as u16 + x[p + 28] as u16 + x[p + 29] as u16;
                            s as f64 / 510. - 1.
                        })
                    })
                    .collect(),
            )
        };
        Ok(Self {
            inputs,
            labels: labels.to_vec(),
        })
    }
    pub fn len(&self) -> usize {
        self.labels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
    fn maps(&self, ids: &[usize], w: &[f64]) -> Vec<Map> {
        let base = w[9] - w[..9].iter().sum::<f64>();
        let blank = base.max(0.);
        let mut maps = Vec::with_capacity(ids.len());
        match &self.inputs {
            Inputs::Binary(rows) => {
                let mut table = [0.; 512];
                table[0] = base;
                for i in 1..512usize {
                    table[i] = table[i & (i - 1)] + 2. * w[i.trailing_zeros() as usize];
                }
                for &id in ids {
                    let patches = &rows[id];
                    maps.push(std::array::from_fn(|i| {
                        let [a, b, c, d] = patches.as_chunks::<4>().0[i];
                        let v = table[a as usize]
                            .max(table[b as usize])
                            .max(table[c as usize])
                            .max(table[d as usize]);
                        (v.max(0.) - blank).clamp(-12., 12.)
                    }));
                }
            }
            Inputs::Gray(rows) => {
                let w: &[f64; 10] = w[..10].try_into().unwrap();
                for &id in ids {
                    let x = &rows[id];
                    let conv = |p: usize| {
                        w[9] + x[p] * w[0]
                            + x[p + 1] * w[1]
                            + x[p + 2] * w[2]
                            + x[p + 14] * w[3]
                            + x[p + 15] * w[4]
                            + x[p + 16] * w[5]
                            + x[p + 28] * w[6]
                            + x[p + 29] * w[7]
                            + x[p + 30] * w[8]
                    };
                    maps.push(std::array::from_fn(|i| {
                        let p = 28 * (i / 6) + 2 * (i % 6);
                        let v = conv(p).max(conv(p + 1)).max(conv(p + 14)).max(conv(p + 15));
                        (v.max(0.) - blank).clamp(-12., 12.)
                    }));
                }
            }
        }
        maps
    }
}

fn target(y: u8) -> Score {
    let mut z = [-8.; C];
    z[y as usize] = 72.;
    z
}
fn predict(x: &[Map], w: &[f64]) -> Vec<Score> {
    let head = w[F..].as_chunks::<C>().0;
    x.iter()
        .map(|feat| {
            let mut z = [0.; C];
            for (&v, row) in feat.iter().zip(head) {
                if v != 0. {
                    for c in 0..C {
                        z[c] += v * row[c]
                    }
                }
            }
            z
        })
        .collect()
}
fn loss(a: &[Score], b: &[Score]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (0..C).map(|j| (a[j] - b[j]).powi(2)).sum::<f64>())
        .sum()
}
fn fit(x: &[Map], w: &mut [f64], y: &[Score], domain: Domain, penalty: f64) {
    let f = &x[..y.len()];
    let mut r = predict(f, w);
    for (v, t) in r.iter_mut().zip(y) {
        for c in 0..C {
            v[c] = t[c] - v[c]
        }
    }
    for (k, row) in w[F..].as_chunks_mut::<C>().0.iter_mut().enumerate() {
        let mut e = 0.;
        let mut dot = [0.; C];
        for (a, res) in f.iter().zip(&r) {
            let v = a[k];
            if v == 0. {
                continue;
            }
            e += v * v;
            for c in 0..C {
                dot[c] += v * res[c]
            }
        }
        if e + penalty <= 1e-12 {
            continue;
        }
        let mut change = [0.; C];
        for c in 0..C {
            let t = domain.optimal(row[c], dot[c], e, penalty);
            change[c] = t - row[c];
            row[c] = t;
        }
        if change == [0.; C] {
            continue;
        }
        for (a, res) in f.iter().zip(&mut r) {
            let v = a[k];
            if v != 0. {
                for c in 0..C {
                    res[c] -= v * change[c]
                }
            }
        }
    }
}

/// Independent filter and head constraints. All trainable parameters are
/// represented directly, with no gradient or shadow parameters.
pub struct NumericCnn {
    weights: Vec<f64>,
    filters: Domain,
    head: Domain,
    sites: Rng,
    order: Rng,
    radius: Rng,
    indices: Vec<usize>,
}
impl NumericCnn {
    pub fn new(seed: u64, filters: &str, head: &str) -> Result<Self> {
        let filters = Domain::parse(filters)?;
        let head = Domain::parse(head)?;
        let mut r = Rng(seed ^ 0x18209);
        let mut weights = vec![0.; N];
        for w in weights.as_chunks_mut::<B>().0 {
            for v in &mut w[..F] {
                *v = filters.init(&mut r)
            }
        }
        Ok(Self {
            weights,
            filters,
            head,
            sites: Rng(seed ^ 0x1754),
            order: Rng(seed ^ 0x7568),
            radius: Rng(seed ^ 0xf930a),
            indices: vec![],
        })
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn restore(&mut self, w: &[f64]) -> Result<()> {
        if w.len() != N {
            return Err("expected 4440 weights");
        }
        for (i, &v) in w.iter().enumerate() {
            let d = if i % B < F { self.filters } else { self.head };
            if !v.is_finite()
                || v.abs() > 1e100
                || (d == Domain::Ternary && v != 0. && v.abs() != 1.)
            {
                return Err("invalid checkpoint for this weight domain");
            }
        }
        self.weights.copy_from_slice(w);
        Ok(())
    }
    fn forward(&self, data: &GrayImages, ids: &[usize]) -> (Vec<Vec<Map>>, Vec<Score>) {
        let mut all = Vec::with_capacity(H);
        let mut total = vec![[0.; C]; ids.len()];
        for w in self.weights.as_chunks::<B>().0 {
            let maps = data.maps(ids, w);
            for (z, part) in total.iter_mut().zip(predict(&maps, w)) {
                for c in 0..C {
                    z[c] += part[c]
                }
            }
            all.push(maps);
        }
        (all, total)
    }
    fn batch(&mut self, data: &GrayImages, ids: &[usize], arm: &str, penalty: f64) -> [usize; 2] {
        let (all, mut total) = self.forward(data, ids);
        let goals: Vec<_> = ids.iter().map(|&i| target(data.labels[i])).collect();
        let mid = ids.len() / 2;
        let mut order: [usize; H] = std::array::from_fn(|i| i);
        self.sites.shuffle(&mut order);
        let mut stats = [0; 2];
        for h in order {
            let w = &mut self.weights[h * B..(h + 1) * B];
            let j = self.sites.pick(F);
            let orig = w[j];
            let old = predict(&all[h], w);
            let goal: Vec<Score> = (0..ids.len())
                .map(|i| std::array::from_fn(|c| goals[i][c] - total[i][c] + old[i][c]))
                .collect();
            let mut best = loss(&old[mid..], &goal[mid..]);
            let mut chosen = None;
            let mut shared = w.to_vec();
            for _ in 0..if matches!(arm, "frozen3" | "triple") {
                3
            } else {
                1
            } {
                fit(&all[h], &mut shared, &goal[..mid], self.head, penalty);
            }
            let [a, b] = self.filters.propose(orig, 0.25 + 0.5 * self.radius.unit());
            for (idx, value) in [orig, a, b].into_iter().enumerate() {
                if idx > 0 && matches!(arm, "frozen" | "frozen3") {
                    break;
                }
                let mut u = if idx > 0 && arm == "refit" {
                    w.to_vec()
                } else {
                    shared.clone()
                };
                u[j] = value;
                let extra;
                let f = if idx == 0 {
                    &all[h]
                } else {
                    extra = data.maps(ids, &u);
                    if arm == "refit" {
                        fit(&extra, &mut u, &goal[..mid], self.head, penalty)
                    }
                    &extra
                };
                let z = predict(f, &u);
                let score = loss(&z[mid..], &goal[mid..]);
                if score < best {
                    best = score;
                    chosen = Some((u, z))
                }
            }
            if let Some((u, z)) = chosen {
                stats[0] += 1;
                stats[1] += usize::from(u[j] != orig);
                for i in 0..ids.len() {
                    for c in 0..C {
                        total[i][c] += z[i][c] - old[i][c]
                    }
                }
                w.copy_from_slice(&u);
            }
        }
        stats
    }
    pub fn epoch(
        &mut self,
        data: &GrayImages,
        arm: &str,
        batch: usize,
        penalty: f64,
    ) -> Result<[usize; 2]> {
        if !penalty.is_finite() || penalty < 0. {
            return Err("expected a nonnegative finite head penalty");
        }
        if !matches!(arm, "fixed" | "frozen" | "frozen3" | "triple" | "refit") {
            return Err("unknown arm");
        }
        if batch < 2 || !batch.is_multiple_of(2) || !data.len().is_multiple_of(batch) {
            return Err("expected an even batch dividing dataset length");
        }
        if self.indices.len() != data.len() {
            self.indices = (0..data.len()).collect()
        }
        self.order.shuffle(&mut self.indices);
        let ids = std::mem::take(&mut self.indices);
        let mut stats = [0; 2];
        for rows in ids.chunks_exact(batch) {
            let edits = self.batch(data, rows, arm, penalty);
            stats[0] += edits[0];
            stats[1] += edits[1];
        }
        self.indices = ids;
        Ok(stats)
    }
    pub fn evaluate(&self, data: &GrayImages) -> (usize, f64, Vec<u8>) {
        let mut hits = 0;
        let mut sse = 0.;
        let mut p = Vec::with_capacity(data.len());
        for start in (0..data.len()).step_by(500) {
            let ids: Vec<_> = (start..(start + 500).min(data.len())).collect();
            let (_, out) = self.forward(data, &ids);
            for (&i, row) in ids.iter().zip(&out) {
                let y = data.labels[i];
                let mut winner = 0;
                for c in 1..C {
                    if row[c] > row[winner] {
                        winner = c
                    }
                }
                p.push(winner as u8);
                hits += usize::from(winner == y as usize);
                for (a, b) in row.iter().zip(target(y)) {
                    sse += (a - b).powi(2)
                }
            }
        }
        (hits, sse, p)
    }
}

impl NumericCnn {
    fn visit_features(&self, data: &GrayImages, mut visit: impl FnMut(&[f64], usize)) {
        let mut x = [1.; K * H + 1];
        for start in (0..data.len()).step_by(500) {
            let ids: Vec<_> = (start..(start + 500).min(data.len())).collect();
            let maps: Vec<_> = self
                .weights
                .as_chunks::<B>()
                .0
                .iter()
                .map(|w| data.maps(&ids, w))
                .collect();
            for (i, &id) in ids.iter().enumerate() {
                for (dst, m) in x.as_chunks_mut::<K>().0.iter_mut().zip(&maps) {
                    *dst = m[i]
                }
                visit(&x, data.labels[id] as usize)
            }
        }
    }
    /// Non-mutating ridge probe with an intercept and a one-hot response.
    pub fn ridge(
        &self,
        train: &GrayImages,
        test: &GrayImages,
        penalty: f64,
    ) -> Result<(usize, Vec<u8>)> {
        if !penalty.is_finite() || penalty <= 0. {
            return Err("expected a positive finite penalty");
        }
        const P: usize = K * H + 1;
        let mut g = vec![0.; P * P];
        let mut b = vec![[0.; C]; P];
        self.visit_features(train, |x, y| {
            for (j, &v) in x.iter().enumerate() {
                if v == 0. {
                    continue;
                }
                b[j][y] += v;
                for (cell, &u) in g[j * P..j * P + j + 1].iter_mut().zip(x) {
                    *cell += u * v
                }
            }
        });
        let beta = solve(g, b, penalty)?;
        let mut hits = 0;
        let mut p = Vec::with_capacity(test.len());
        self.visit_features(test, |x, y| {
            let mut z = [0.; C];
            for (&v, row) in x.iter().zip(&beta) {
                for c in 0..C {
                    z[c] += v * row[c]
                }
            }
            let mut best = 0;
            for c in 1..C {
                if z[c] > z[best] {
                    best = c
                }
            }
            hits += usize::from(y == best);
            p.push(best as u8);
        });
        Ok((hits, p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_and_ternary_sweeps_match_their_objectives() {
        // The only active feature takes values 2 and -1. Its response dot is 7.
        let mut x = [[0.; K]; 2];
        x[0][0] = 2.;
        x[1][0] = -1.;
        let y = [[3.; C], [-1.; C]];
        for (dom, lambda, t) in [
            (Domain::Real, 0., 1.4),
            (Domain::Real, 2., 1.),
            (Domain::Real, 9., 0.5),
            (Domain::Ternary, 0., 1.),
            (Domain::Ternary, 10., 0.),
        ] {
            let mut w = [0.; B];
            w[F] = 1.;
            fit(&x, &mut w, &y, dom, lambda);
            for &v in &w[F..F + C] {
                assert!((v - t).abs() < 1e-12)
            }
            assert!(w[F + C..].iter().all(|&v| v == 0.));
        }
    }
    #[test]
    fn binary_and_gray_agree_on_black_and_white_pooled_pixels() {
        let mut rng = Rng(702);
        let mut px = [0; 784];
        for j in 0..196 {
            let p = (j / 14) * 56 + 2 * (j % 14);
            let v = if rng.pick(2) == 0 { 255 } else { 0 };
            for d in [0, 1, 28, 29] {
                px[p + d] = v
            }
        }
        let gray = GrayImages::new(&px, &[5], false).unwrap();
        let binary = GrayImages::new(&px, &[5], true).unwrap();
        let m = NumericCnn::new(47, "real", "real").unwrap();
        for w in m.weights.as_chunks::<B>().0 {
            let a = gray.maps(&[0], w);
            let b = binary.maps(&[0], w);
            for j in 0..K {
                assert!((a[0][j] - b[0][j]).abs() < 1e-12)
            }
        }
    }
    #[test]
    fn grayscale_keeps_information_below_the_binary_threshold() {
        let w = [1., 0., 0., 0., 0., 0., 0., 0., 0., 2.];
        let response = |v, b| GrayImages::new(&[v; 784], &[0], b).unwrap().maps(&[0], &w)[0][0];
        assert_eq!(response(32, true), response(64, true));
        assert!(response(32, false) < response(64, false));
    }
}
