//! (1+2) evolution strategies with a common selection rule.
use crate::{kernels::Rng, Result};

/// Each selected coordinate takes both alternatives, in random order.
pub(crate) fn alternatives(value: i8, rng: &mut Rng) -> [i8; 2] {
    let mut v = match value {
        -1 => [0, 1],
        0 => [-1, 1],
        1 => [-1, 0],
        _ => unreachable!(),
    };
    if rng.pick(2) > 0 {
        v.swap(0, 1)
    }
    v
}

pub struct PairSearch<T> {
    parent: Vec<T>,
    rng: Rng,
    pending: Option<[Vec<T>; 2]>,
}
pub type Search = PairSearch<i8>;
pub type RealSearch = PairSearch<f64>;

impl PairSearch<i8> {
    pub fn new(parent: Vec<i8>, seed: u64) -> Result<Self> {
        if parent.is_empty() || parent.iter().any(|v| !(-1..=1).contains(v)) {
            return Err("expected nonempty ternary weights");
        }
        Ok(Self {
            parent,
            rng: Rng(seed),
            pending: None,
        })
    }
    /// Return the parent followed by two alternatives. Score all on the same data.
    pub fn ask(&mut self, edits: usize) -> Result<[Vec<i8>; 3]> {
        self.propose(edits, |x, r| Ok(alternatives(x, r)))
    }
}
impl PairSearch<f64> {
    pub fn new(parent: Vec<f64>, seed: u64) -> Result<Self> {
        if parent.is_empty() || parent.iter().any(|x| !x.is_finite()) {
            return Err("expected nonempty finite weights");
        }
        Ok(Self {
            parent,
            rng: Rng(seed),
            pending: None,
        })
    }
    /// Sample a continuous perturbation per selected coordinate from
    /// [-radius, radius) and also evaluate its reflection around the parent.
    pub fn ask(&mut self, radius: f64, edits: usize) -> Result<[Vec<f64>; 3]> {
        if !radius.is_finite() || radius <= 0. {
            return Err("expected finite positive radius");
        }
        self.propose(edits, |x, r| {
            let delta = (2. * r.unit() - 1.) * radius;
            let pair = [x + delta, x - delta];
            if pair.iter().any(|&z| !z.is_finite() || z == x) {
                return Err("proposal overflow or no representable change");
            }
            Ok(pair)
        })
    }
}
impl<T: Copy> PairSearch<T> {
    pub fn weights(&self) -> &[T] {
        &self.parent
    }
    fn propose(
        &mut self,
        edits: usize,
        mut pair: impl FnMut(T, &mut Rng) -> Result<[T; 2]>,
    ) -> Result<[Vec<T>; 3]> {
        if self.pending.is_some() {
            return Err("call tell or cancel before another ask");
        }
        let n = self.parent.len();
        if !(1..=n).contains(&edits) {
            return Err("edits must be in 1..=number of weights");
        }
        let mut a = self.parent.clone();
        let mut b = self.parent.clone();
        let mut indices: Vec<_> = (0..n).collect();
        for i in 0..edits {
            indices.swap(i, i + self.rng.pick(n - i));
            let j = indices[i];
            [a[j], b[j]] = pair(self.parent[j], &mut self.rng)?;
        }
        self.pending = Some([a.clone(), b.clone()]);
        Ok([self.parent.clone(), a, b])
    }
    /// Minimize finite losses. Preserve the parent on ties.
    pub fn tell(&mut self, losses: [f64; 3]) -> Result<usize> {
        if losses.iter().any(|x| !x.is_finite()) {
            return Err("all three losses must be finite");
        }
        let [a, b] = self.pending.take().ok_or("ask before tell")?;
        let mut winner = 0;
        for i in 1..3 {
            if losses[i] < losses[winner] {
                winner = i
            }
        }
        match winner {
            1 => self.parent = a,
            2 => self.parent = b,
            _ => {}
        }
        Ok(winner)
    }
    pub fn cancel(&mut self) {
        self.pending = None;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_search_is_mirrored_and_atomic() {
        let mut opt = RealSearch::new(vec![0.5; 7], 3).unwrap();
        assert!(opt.ask(f64::NAN, 2).is_err());
        let [x, a, b] = opt.ask(0.25, 4).unwrap();
        assert_eq!(a.iter().filter(|&&v| v != 0.5).count(), 4);
        for i in 0..7 {
            assert!((a[i] + b[i] - 2. * x[i]).abs() < 1e-14)
        }
        assert!(opt.tell([0., 1., f64::INFINITY]).is_err());
        assert_eq!(opt.tell([2., 1., 0.]), Ok(2));
        assert_eq!(opt.weights(), b);
    }
    #[test]
    fn coverage_and_ties() {
        let mut s = Search::new(vec![-1, 0, 1, 1, 0], 9).unwrap();
        let candidates = s.ask(5).unwrap();
        for i in 0..5 {
            let mut vals = candidates.each_ref().map(|v| v[i]);
            vals.sort();
            assert_eq!(vals, [-1, 0, 1]);
        }
        assert!(s.tell([0., f64::NAN, 0.]).is_err());
        assert_eq!(s.tell([0.; 3]), Ok(0));
        assert_eq!(s.weights(), candidates[0]);
        assert!(s.tell([0.; 3]).is_err());
    }
}
