//! A (1+2) discrete evolution strategy for arbitrary scalar losses.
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

pub struct Search {
    parent: Vec<i8>,
    rng: Rng,
    pending: Option<[Vec<i8>; 2]>,
}
impl Search {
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
    pub fn weights(&self) -> &[i8] {
        &self.parent
    }
    /// Return the parent followed by two alternatives. Score all on the same data.
    pub fn ask(&mut self, edits: usize) -> Result<[Vec<i8>; 3]> {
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
            [a[j], b[j]] = alternatives(self.parent[j], &mut self.rng);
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
