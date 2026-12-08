pub struct Rng(pub u64);
impl Rng {
    pub(crate) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn pick(&mut self, k: usize) -> usize {
        ((self.next() as u128 * k as u128) >> 64) as usize
    }
    pub fn shuffle<T>(&mut self, x: &mut [T]) {
        for i in (1..x.len()).rev() {
            x.swap(i, self.pick(i + 1));
        }
    }
    pub fn trit(&mut self) -> i8 {
        self.pick(3) as i8 - 1
    }
}
pub fn pack(w: &[i8]) -> Vec<u8> {
    w.chunks(5)
        .map(|a| {
            a.iter().rev().fold(0u8, |n, &x| {
                assert!((-1..=1).contains(&x));
                n * 3 + (x + 1) as u8
            })
        })
        .collect()
}
pub fn unpack(b: &[u8], n: usize) -> Vec<i8> {
    let w: Vec<_> = (0..n)
        .map(|i| ((b[i / 5] / 3u8.pow((i % 5) as u32)) % 3) as i8 - 1)
        .collect();
    assert_eq!(pack(&w), b);
    w
}
pub fn winner(z: &[i32]) -> usize {
    let mut best = 0;
    for i in 1..z.len() {
        if z[i] > z[best] {
            best = i;
        }
    }
    best
}
pub fn sse(pred: &[i32], y: &[i32]) -> i64 {
    assert_eq!(pred.len(), y.len());
    pred.iter()
        .zip(y)
        .map(|(x, y)| i64::from(x - y).pow(2))
        .sum()
}
pub fn linear<const C: usize>(x: &[i16], w: &[i8], z: &mut [i32]) {
    let d = w.len() / C;
    assert_eq!(w.len(), C * d);
    assert_eq!(z.len() * d, x.len() * C);
    for (feat, out) in x.chunks_exact(d).zip(z.as_chunks_mut::<C>().0) {
        for (&v, ws) in feat.iter().zip(w.as_chunks::<C>().0) {
            if v == 0 {
                continue;
            }
            for j in 0..C {
                out[j] += i32::from(v) * i32::from(ws[j]);
            }
        }
    }
}
// One discrete coordinate sweep on the fitting half. Initial weights are part
// of the input, and a tie always preserves them.
pub fn fit<const C: usize>(x: &[i16], w: &mut [i8], goal: &[i32]) {
    let d = w.len() / C;
    let rows = goal.len() / C;
    let f = &x[..d * rows];
    let mut r = vec![0; goal.len()];
    linear::<C>(f, w, &mut r);
    for (v, &y) in r.iter_mut().zip(goal) {
        *v = y - *v;
    }
    let err = r.as_chunks_mut::<C>().0;
    for k in 0..d {
        let mut e = 0i64;
        let mut dot = [0i64; C];
        for (a, er) in f.chunks_exact(d).zip(err.iter()) {
            let v = i64::from(a[k]);
            if v == 0 {
                continue;
            }
            e += v * v;
            for j in 0..C {
                dot[j] += v * i64::from(er[j]);
            }
        }
        let step: [i32; C] = std::array::from_fn(|j| {
            let u = &mut w[k * C + j];
            let old = *u;
            let b = dot[j] + i64::from(old) * e;
            *u = [old, 0, -1, 1]
                .into_iter()
                .min_by_key(|&v| {
                    let t = i64::from(v);
                    e * t * t - 2 * t * b
                })
                .unwrap();
            i32::from(*u - old)
        });
        if step != [0; C] {
            for (a, er) in f.chunks_exact(d).zip(err.iter_mut()) {
                let v = i32::from(a[k]);
                if v != 0 {
                    for j in 0..C {
                        er[j] -= v * step[j];
                    }
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trit_roundtrip() {
        for byte in 0..243u8 {
            let v = unpack(&[byte], 5);
            assert_eq!(pack(&v), vec![byte]);
            for i in 1..=5 {
                assert_eq!(unpack(&pack(&v[..i]), i), v[..i]);
            }
        }
    }
    #[test]
    fn head_uses_only_first_half_and_minimizes_one_coordinate() {
        let x = [-2, 3, 2, 0, 1, 8];
        let y = [-20, 3, 4, 5, 6, 7];
        let mut w = [1, 0];
        let mut h = w;
        fit::<2>(&x, &mut w, &y);
        fit::<2>(&x[..3], &mut h, &y);
        assert_eq!(w, h);
        let loss = |u: &[i8]| {
            let mut z = [0; 6];
            linear::<2>(&x[..3], u, &mut z);
            sse(&z, &y)
        };
        for a in -1..=1 {
            for b in -1..=1 {
                assert!(loss(&w) <= loss(&[a, b]));
            }
        }
    }
}
