//! Full-dataset readouts. Both reuse the same integer sufficient statistics.
use super::{Cnn, Images, H};
use crate::Result;

impl Cnn {
    fn features(&self, data: &Images, mut consume: impl FnMut(&[i64], usize)) {
        let area = self.net.side * self.net.side;
        let mut x = vec![1i64; area * H + 1];
        for chunk in data.rows.chunks(500) {
            let rows = chunk.iter().collect::<Vec<_>>();
            let maps: Vec<_> = self
                .weights
                .chunks_exact(self.net.width())
                .map(|w| self.net.feat(w, &rows))
                .collect();
            for (i, row) in rows.iter().enumerate() {
                for (dest, map) in x.chunks_exact_mut(area).zip(&maps) {
                    for (v, &s) in dest.iter_mut().zip(&map[i * area..(i + 1) * area]) {
                        *v = i64::from(s)
                    }
                }
                consume(&x, row.y as usize);
            }
        }
    }

    fn moments(&self, train: &Images) -> (Vec<i64>, Vec<[i64; 10]>) {
        let n = H * self.net.side * self.net.side + 1;
        let mut gram = vec![0i64; n * n];
        let mut rhs = vec![[0i64; 10]; n];
        self.features(train, |x, y| {
            for (j, &v) in x.iter().enumerate() {
                if v == 0 {
                    continue;
                }
                rhs[j][y] += v;
                for (cell, &u) in gram[j * n..j * n + j + 1].iter_mut().zip(x) {
                    *cell += v * u
                }
            }
        });
        (gram, rhs)
    }

    /// Optimize only the original trits. The last Gram row supplies feature sums,
    /// so Y = 80 * one_hot - 8 needs no intercept in the deployed model.
    pub fn polish(&mut self, train: &Images, sweeps: usize) -> Result<usize> {
        self.check(train)?;
        if sweeps == 0 {
            return Err("expected at least one sweep");
        }
        let (g, b) = self.moments(train);
        let n = b.len();
        let mut w: Vec<_> = self
            .weights
            .chunks_exact(self.net.width())
            .flat_map(|branch| branch[self.net.cut()..].iter().copied())
            .collect();
        let mut changes = 0;
        for _ in 0..sweeps {
            let edits = sweep(&g, &b, &mut w);
            changes += edits;
            if edits == 0 {
                break;
            }
        }
        let size = self.net.side * self.net.side * 10;
        debug_assert_eq!(w.len(), (n - 1) * 10);
        for (branch, head) in self
            .weights
            .chunks_exact_mut(self.net.width())
            .zip(w.chunks_exact(size))
        {
            branch[self.net.cut()..].copy_from_slice(head);
        }
        Ok(changes)
    }

    /// Fit a separate one-hot ridge readout with a penalized intercept.
    /// Neither the ternary parameters nor the training RNG is changed.
    pub fn ridge(&self, train: &Images, test: &Images, lambda: f64) -> Result<(usize, Vec<u8>)> {
        self.check(train)?;
        self.check(test)?;
        if !lambda.is_finite() || lambda <= 0. {
            return Err("lambda must be finite and positive");
        }
        let (gram, rhs) = self.moments(train);
        let a: Vec<_> = gram.into_iter().map(|v| v as f64).collect();
        let b: Vec<_> = rhs.into_iter().map(|row| row.map(|v| v as f64)).collect();
        let beta = solve(a, b, lambda)?;
        let mut hits = 0;
        let mut pred = Vec::with_capacity(test.len());
        self.features(test, |x, y| {
            let mut z = [0.; 10];
            for (&a, row) in x.iter().zip(&beta) {
                for j in 0..10 {
                    z[j] += a as f64 * row[j]
                }
            }
            let mut winner = 0;
            for j in 1..10 {
                if z[j] > z[winner] {
                    winner = j
                }
            }
            pred.push(winner as u8);
            hits += usize::from(winner == y);
        });
        Ok((hits, pred))
    }
}

fn sweep(g: &[i64], b: &[[i64; 10]], w: &mut [i8]) -> usize {
    let n = b.len();
    let mut changes = 0;
    for j in 0..n - 1 {
        let energy = g[j * n + j];
        if energy == 0 {
            continue;
        }
        let mut cross = b[j].map(|v| 80 * v - 8 * g[(n - 1) * n + j]);
        for (k, other) in w.as_chunks::<10>().0.iter().enumerate() {
            if k == j {
                continue;
            }
            let xy = g[k.max(j) * n + k.min(j)];
            for c in 0..10 {
                cross[c] -= xy * i64::from(other[c]);
            }
        }
        for c in 0..10 {
            let prev = w[10 * j + c];
            let next = [prev, 0, -1, 1]
                .into_iter()
                .min_by_key(|&v| {
                    let v = i64::from(v);
                    energy * v * v - 2 * v * cross[c]
                })
                .unwrap();
            changes += usize::from(prev != next);
            w[10 * j + c] = next;
        }
    }
    changes
}

pub(super) fn solve(mut a: Vec<f64>, mut b: Vec<[f64; 10]>, lambda: f64) -> Result<Vec<[f64; 10]>> {
    let n = b.len();
    for i in 0..n {
        a[i * n + i] += lambda;
        for j in 0..=i {
            let mut q = a[i * n + j];
            for k in 0..j {
                q -= a[i * n + k] * a[j * n + k]
            }
            a[i * n + j] = if i == j {
                if q <= 0. || !q.is_finite() {
                    return Err("ill-conditioned ridge system");
                }
                q.sqrt()
            } else {
                q / a[j * n + j]
            };
        }
        for c in 0..10 {
            let mut q = b[i][c];
            for k in 0..i {
                q -= a[i * n + k] * b[k][c]
            }
            b[i][c] = q / a[i * n + i];
        }
    }
    for i in (0..n).rev() {
        for c in 0..10 {
            let mut q = b[i][c];
            for k in i + 1..n {
                q -= a[k * n + i] * b[k][c]
            }
            b[i][c] = q / a[i * n + i];
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gram_matches_direct_coordinate_updates() {
        let mut rng = crate::kernels::Rng(17);
        let pixels: Vec<_> = (0..12 * 784).map(|_| rng.pick(256) as u8).collect();
        let rows = Images::new(&pixels, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0], 1).unwrap();
        let mut m = Cnn::new(6, 2, 1).unwrap();
        m.epoch(&rows, "fixed", 6).unwrap();
        let (g, b) = m.moments(&rows);
        let mut x = vec![];
        let mut y = vec![];
        m.features(&rows, |v, label| {
            x.extend(v[..v.len() - 1].iter().map(|&z| z as i16));
            let mut target = [-8; 10];
            target[label] = 72;
            y.extend(target);
        });
        let mut w: Vec<_> = m
            .weights
            .chunks_exact(m.net.width())
            .flat_map(|a| a[m.net.cut()..].iter().copied())
            .collect();
        let mut direct = w.clone();
        for _ in 0..3 {
            crate::kernels::fit::<10>(&x, &mut direct, &y);
            sweep(&g, &b, &mut w);
            assert_eq!(w, direct);
        }
    }
    #[test]
    fn solves_both_triangles() {
        let x = solve(vec![2., 0., 1., 1.], vec![[4.; 10], [3.; 10]], 1.).unwrap();
        for row in x {
            for v in row {
                assert!((v - 1.).abs() < 1e-10);
            }
        }
    }
}
