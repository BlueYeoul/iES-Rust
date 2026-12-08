//! Independent ternary CNN branches with a ten-class readout.
pub mod precision;
mod readout;
use crate::{kernels::*, Result};
const H: usize = 12;
struct Image {
    p: Vec<u32>,
    y: u8,
}
fn image(raw: &[u8], y: u8, n: usize, c: usize) -> Image {
    assert!(y < 10);
    let l = n / 2;
    let mut x = [[0u32; 256]; 3];
    for (j, plane) in x.iter_mut().enumerate().take(c) {
        for (i, v) in plane.iter_mut().take(l * l).enumerate() {
            let k = j * n * n + 2 * (i / l) * n + 2 * (i % l);
            let a = raw[k] as u32 + raw[k + 1] as u32 + raw[k + n] as u32 + raw[k + n + 1] as u32;
            *v = u32::from(a >= if c == 1 { 384 } else { 512 });
        }
    }
    let side = (l - 2) / 2;
    let mut p = Vec::with_capacity(side * side * 4);
    for i in 0..side * side {
        for d in [0, 1, l, l + 1] {
            let at = 2 * (i / side) * l + 2 * (i % side) + d;
            let mut b = 0;
            for (j, plane) in x.iter().take(c).enumerate() {
                for k in 0..9 {
                    b |= plane[at + (k / 3) * l + k % 3] << (j * 9 + k);
                }
            }
            p.push(b);
        }
    }
    Image { p, y }
}
#[derive(Clone, Copy)]
struct Net {
    side: usize,
    first: usize,
    depth: usize,
}
impl Net {
    fn cut(self) -> usize {
        self.first + 10 * (self.depth - 1)
    }
    fn width(self) -> usize {
        self.cut() + self.side * self.side * 10
    }
    fn init(self, seed: u64) -> Vec<i8> {
        let mut w = vec![0; H * self.width()];
        let mut rng = Rng(seed ^ 0x18209);
        for h in w.chunks_exact_mut(self.width()) {
            for v in &mut h[..self.first] {
                *v = rng.trit();
            }
        }
        w
    }
    fn feat(self, w: &[i8], rows: &[&Image]) -> Vec<i16> {
        let n = self.side;
        let size = n * n;
        let mut a = 0u32;
        let mut b = 0u32;
        for (i, &v) in w[..self.first - 1].iter().enumerate() {
            if v > 0 {
                a |= 1 << i;
            }
            if v < 0 {
                b |= 1 << i;
            }
        }
        let bias = b.count_ones() as i16 - a.count_ones() as i16 + w[self.first - 1] as i16;
        let conv = |x: u32| 2 * ((a & x).count_ones() as i16 - (b & x).count_ones() as i16) + bias;
        let mut f = Vec::with_capacity(rows.len() * size);
        let mut v = [0i16; 49];
        let mut tmp = [0i16; 81];
        for row in rows {
            for (z, x) in v.iter_mut().zip(row.p.as_chunks::<4>().0) {
                *z = (conv(x[0])
                    .max(conv(x[1]))
                    .max(conv(x[2]))
                    .max(conv(x[3]))
                    .max(0)
                    - bias.max(0))
                .clamp(-12, 12);
            }
            for kernel in w[self.first..self.cut()].as_chunks::<10>().0 {
                if kernel == &[0; 10] {
                    continue;
                }
                let s = n + 2;
                for y in 0..n {
                    tmp[(y + 1) * s + 1..(y + 1) * s + 1 + n].copy_from_slice(&v[y * n..y * n + n]);
                }
                for y in 0..n {
                    for x in 0..n {
                        let j = y * s + x;
                        let mut sum = kernel[9] as i16;
                        for k in 0..3 {
                            let r = j + k * s;
                            sum += tmp[r] * kernel[3 * k] as i16
                                + tmp[r + 1] * kernel[3 * k + 1] as i16
                                + tmp[r + 2] * kernel[3 * k + 2] as i16;
                        }
                        let i = y * n + x;
                        v[i] = (v[i] + sum / 3).clamp(-12, 12);
                    }
                }
            }
            f.extend_from_slice(&v[..size]);
        }
        f
    }
    fn forward(self, m: &[i8], rows: &[&Image]) -> (Vec<Vec<i16>>, Vec<i32>) {
        let mut z = vec![0; 10 * rows.len()];
        let f = m
            .chunks_exact(self.width())
            .map(|w| {
                let a = self.feat(w, rows);
                linear::<10>(&a, &w[self.cut()..], &mut z);
                a
            })
            .collect();
        (f, z)
    }
    fn train(
        self,
        m: &mut [i8],
        rows: &[&Image],
        r: &mut Rng,
        arm: &str,
        stat: &mut [usize; 4],
        check: bool,
    ) {
        let (features, mut total) = self.forward(m, rows);
        let mut target = vec![-8; 10 * rows.len()];
        for (i, row) in rows.iter().enumerate() {
            target[10 * i + row.y as usize] = 72;
        }
        let half = total.len() / 2;
        let cut = self.cut();
        let mut order: [usize; H] = std::array::from_fn(|i| i);
        r.shuffle(&mut order);
        let mut old = vec![0; total.len()];
        let mut cand = old.clone();
        let mut goal = old.clone();
        for h in order {
            let w = &mut m[h * self.width()..(h + 1) * self.width()];
            let j = r.pick(cut);
            let orig = w[j];
            old.fill(0);
            linear::<10>(&features[h], &w[cut..], &mut old);
            for i in 0..goal.len() {
                goal[i] = target[i] - total[i] + old[i];
            }
            let mut best = sse(&old[half..], &goal[half..]);
            let mut chosen = None;
            let mut shared = w.to_vec();
            for _ in 0..if matches!(arm, "triple" | "frozen3") {
                3
            } else {
                1
            } {
                fit::<10>(&features[h], &mut shared[cut..], &goal[..half]);
            }
            for v in std::iter::once(orig).chain([-1, 0, 1].into_iter().filter(|&x| x != orig)) {
                // Draw the same branch order and sites even when filters are frozen.
                if v != orig && matches!(arm, "frozen" | "frozen3") {
                    break;
                }
                let mut u = shared.clone();
                u[j] = v;
                let extra;
                let f = if v == orig {
                    &features[h]
                } else {
                    extra = self.feat(&u, rows);
                    if matches!(arm, "refit" | "warm") {
                        if arm == "refit" {
                            u[cut..].copy_from_slice(&w[cut..]);
                        }
                        fit::<10>(&extra, &mut u[cut..], &goal[..half]);
                    }
                    &extra
                };
                cand.fill(0);
                linear::<10>(f, &u[cut..], &mut cand);
                let score = sse(&cand[half..], &goal[half..]);
                if score < best {
                    best = score;
                    chosen = Some((u, cand.clone()));
                }
            }
            if let Some((u, z)) = chosen {
                stat[0] += 1;
                if u[j] != orig {
                    stat[if j < self.first {
                        1
                    } else {
                        2 + (j - self.first) / 10
                    }] += 1;
                }
                for i in 0..z.len() {
                    total[i] += z[i] - old[i];
                }
                w.copy_from_slice(&u);
            }
            assert_eq!(sse(&total[half..], &target[half..]), best);
        }
        if check {
            assert_eq!(self.forward(m, rows).1, total);
        }
    }
    fn eval(self, m: &[i8], data: &[Image]) -> (usize, i64, Vec<u8>) {
        let mut bytes = vec![];
        let mut hits = 0;
        let mut loss = 0i64;
        for rows in data.chunks(500) {
            let (_, z) = self.forward(m, &rows.iter().collect::<Vec<_>>());
            for (row, scores) in rows.iter().zip(z.as_chunks::<10>().0) {
                let y = row.y as usize;
                let a = winner(scores);
                bytes.extend([y as u8, a as u8]);
                hits += usize::from(y == a);
                for (j, v) in scores.iter().enumerate() {
                    loss += i64::from(*v - if y == j { 72 } else { -8 }).pow(2);
                }
            }
        }
        (hits, loss, bytes)
    }
}

/// A fixed set of raw grayscale 28x28 or planar RGB 32x32 images.
pub struct Images {
    rows: Vec<Image>,
    channels: usize,
}
impl Images {
    pub fn new(pixels: &[u8], labels: &[u8], channels: usize) -> Result<Self> {
        let side = match channels {
            1 => 28,
            3 => 32,
            _ => return Err("channels must be 1 (28x28) or 3 (32x32 planar)"),
        };
        let size = channels * side * side;
        if labels.is_empty()
            || labels.iter().any(|&v| v > 9)
            || Some(pixels.len()) != labels.len().checked_mul(size)
        {
            return Err("expected one label in 0..9 per image and a nonempty dataset");
        }
        let rows = pixels
            .chunks_exact(size)
            .zip(labels)
            .map(|(x, &y)| image(x, y, side, channels))
            .collect();
        Ok(Self { rows, channels })
    }
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}
/// Single training run. RNGs for example order and mutations are independent.
pub struct Cnn {
    net: Net,
    weights: Vec<i8>,
    sites: Rng,
    perm: Rng,
    indices: Vec<usize>,
    channels: usize,
}
impl Cnn {
    pub fn new(seed: u64, depth: usize, channels: usize) -> Result<Self> {
        if !(1..=3).contains(&depth) || !matches!(channels, 1 | 3) {
            return Err("depth must be 1..3 and channels 1 or 3");
        }
        let net = Net {
            depth,
            first: channels * 9 + 1,
            side: if channels == 1 { 6 } else { 7 },
        };
        Ok(Self {
            net,
            weights: net.init(seed),
            channels,
            sites: Rng(seed ^ 0x1754),
            perm: Rng(seed ^ 0x7568),
            indices: vec![],
        })
    }
    fn check(&self, data: &Images) -> Result<()> {
        if data.channels != self.channels {
            return Err("image and model channel counts differ");
        }
        Ok(())
    }
    /// Returns accepted updates and the number of structural changes per layer.
    pub fn epoch(&mut self, data: &Images, arm: &str, batch: usize) -> Result<[usize; 4]> {
        self.check(data)?;
        if !matches!(
            arm,
            "refit" | "fixed" | "triple" | "warm" | "frozen" | "frozen3"
        ) {
            return Err("unknown CNN arm");
        }
        if batch < 2 || !batch.is_multiple_of(2) || !data.len().is_multiple_of(batch) {
            return Err("batch size must be positive, even and divide the dataset length");
        }
        if self.indices.len() != data.len() {
            self.indices = (0..data.len()).collect()
        }
        self.perm.shuffle(&mut self.indices);
        let mut stats = [0; 4];
        for (i, ids) in self.indices.chunks_exact(batch).enumerate() {
            let rows: Vec<_> = ids.iter().map(|&j| &data.rows[j]).collect();
            self.net.train(
                &mut self.weights,
                &rows,
                &mut self.sites,
                arm,
                &mut stats,
                i == 0,
            );
        }
        Ok(stats)
    }
    pub fn evaluate(&self, data: &Images) -> Result<(usize, i64, Vec<u8>)> {
        self.check(data)?;
        let (a, b, bytes) = self.net.eval(&self.weights, &data.rows);
        Ok((a, b, bytes.into_iter().skip(1).step_by(2).collect()))
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        pack(&self.weights)
    }
    /// Only model parameters are restored. RNG and shuffle state are unchanged.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<()> {
        self.weights = crate::ternary::unpack(bytes, self.weights.len())?;
        Ok(())
    }
    pub fn n_weights(&self) -> usize {
        self.weights.len()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residual_stack() {
        let mut r = Rng(142);
        for c in [1, 3] {
            let n = if c == 1 { 28 } else { 32 };
            let px: Vec<_> = (0..n * n * c).map(|_| r.pick(256) as u8).collect();
            let im = image(&px, 1, n, c);
            let base = Net {
                side: n / 4 - 1,
                depth: 1,
                first: c * 9 + 1,
            };
            let mut w = base.init(543);
            let x = base.feat(&w, &[&im]);
            let mut deep = base;
            deep.depth = 3;
            assert_eq!(deep.feat(&w, &[&im]), x);
            for v in &mut w[..deep.first] {
                *v = 0;
            }
            w[0] = 1;
            w[deep.first + 4] = 1;
            w[deep.first + 1] = 1;
            w[deep.first + 3] = 1;
            w[deep.first + 9] = 1;
            w[deep.first + 10 + 4] = -1;
            let mut direct = vec![];
            let side = deep.side;
            for i in 0..side * side {
                let j = 4 * i;
                direct.push(i16::from(im.p[j..j + 4].iter().any(|p| p & 1 != 0)));
            }
            for k in 0..2 {
                let prior = direct.clone();
                for i in 0..side * side {
                    let mut sum = w[deep.first + 10 * k + 9] as i16;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let a = i / side + dy;
                            let b = i % side + dx;
                            if a > 0 && a <= side && b > 0 && b <= side {
                                sum += prior[(a - 1) * side + b - 1]
                                    * w[deep.first + 10 * k + dy * 3 + dx] as i16;
                            }
                        }
                    }
                    direct[i] = (prior[i] + sum / 3).clamp(-12, 12);
                }
            }
            assert_eq!(deep.feat(&w, &[&im]), direct);
        }
    }
}
