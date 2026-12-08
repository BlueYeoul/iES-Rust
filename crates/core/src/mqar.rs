//! Compact multi-query associative recall (MQAR) experiments.
use crate::Result;
use crate::{
    blocks::{Kind, Tables, D},
    kernels::*,
};
pub const CASES: [(usize, usize); 4] = [(32, 2), (32, 4), (32, 8), (128, 4)];
#[derive(Clone)]
struct Row {
    pub x: Vec<u8>,
    pub pos: Vec<usize>,
    pub y: Vec<u8>,
}
fn generate(n: usize, l: usize, d: usize, r: &mut Rng) -> Vec<Row> {
    assert!(d <= 8 && l >= d * 4);
    let slots = (l - 2 * d) / 2;
    (0..n)
        .map(|_| {
            let mut x = vec![0u8; l];
            let mut keys = [1, 2, 3, 4, 5, 6, 7, 8];
            r.shuffle(&mut keys);
            for i in 0..d {
                x[2 * i] = keys[i];
                x[2 * i + 1] = 9 + r.pick(8) as u8;
            }
            let mut weights: Vec<_> = (1..=slots).map(|v| 65536 / v).collect();
            let mut order: Vec<_> = (0..d).collect();
            r.shuffle(&mut order);
            let mut labels = vec![];
            for i in order {
                let mut j = r.pick(weights.iter().sum());
                let mut k = 0;
                while j >= weights[k] {
                    j -= weights[k];
                    k += 1;
                }
                weights[k] = 0;
                let at = 2 * d + 2 * k;
                x[at] = keys[i];
                labels.push((at, x[2 * i + 1] - 9));
            }
            labels.sort_unstable();
            let (pos, y) = labels.into_iter().unzip();
            Row { x, pos, y }
        })
        .collect()
}
#[cfg(test)]
fn testset(l: usize, d: usize) -> Vec<Row> {
    generate(512, l, d, &mut Rng(0xd4000000 + (l * 128 + d) as u64))
}
fn permute(rows: &[Row]) -> Vec<Row> {
    let mut rows = rows.to_vec();
    for row in &mut rows {
        let d = row.y.len();
        let first = row.x[0];
        for j in 0..d - 1 {
            row.x[2 * j] = row.x[2 * j + 2];
        }
        row.x[2 * d - 2] = first;
    }
    rows
}
#[cfg(test)]
fn oracle(row: &Row) -> (Vec<u8>, Vec<u8>) {
    let mut dict = [99u8; 9];
    let mut count = [0; 8];
    for j in 0..row.y.len() {
        let y = row.x[2 * j + 1] - 9;
        dict[row.x[2 * j] as usize] = y;
        count[y as usize] += 1;
    }
    (
        row.pos.iter().map(|&i| dict[row.x[i] as usize]).collect(),
        vec![winner(&count) as u8; row.y.len()],
    )
}
fn feats(kind: Kind, m: &[i8], rows: &[Row], t: &Tables) -> Vec<i16> {
    let mut h = [[0i16; D]; 128];
    let mut x = Vec::with_capacity(rows.len() * rows[0].y.len() * D);
    for row in rows {
        kind.run(&row.x, m, t, &mut h[..row.x.len()]);
        for &i in &row.pos {
            x.extend_from_slice(&h[i]);
        }
    }
    x
}
fn labels(rows: &[Row]) -> Vec<i32> {
    let mut goal = vec![-64; rows.len() * rows[0].y.len() * 8];
    for (j, &y) in rows.iter().flat_map(|r| &r.y).enumerate() {
        goal[8 * j + y as usize] = 448;
    }
    goal
}
fn scores(f: &[i16], w: &[i8]) -> Vec<i32> {
    let mut z = vec![0; f.len()];
    linear::<8>(f, w, &mut z);
    z
}
fn eval(kind: Kind, m: &[i8], rows: &[Row], t: &Tables) -> (usize, i64, Vec<u8>) {
    let x = feats(kind, m, rows, t);
    let z = scores(&x, &m[kind.size()..]);
    let pred: Vec<_> = z
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| winner(v) as u8)
        .collect();
    let hit = pred
        .iter()
        .zip(rows.iter().flat_map(|r| &r.y))
        .filter(|(a, b)| a == b)
        .count();
    (hit, sse(&z, &labels(rows)), pred)
}
struct Edit {
    site: usize,
    values: [i8; 2],
}
fn propose(kind: Kind, w: &[i8], phase: usize, r: &mut Rng) -> Vec<Edit> {
    let n = if kind == Kind::Lag {
        1
    } else {
        [8, 4, 2, 1][(phase - 1) % 4]
    };
    let mut edits: Vec<Edit> = vec![];
    while edits.len() < n {
        let j = r.pick(kind.size());
        if edits.iter().any(|e| e.site == j) {
            continue;
        }
        let v = crate::search::alternatives(w[j], r);
        edits.push(Edit { site: j, values: v });
    }
    edits
}
#[derive(Default)]
struct Stats {
    accept: usize,
    layer: [usize; 3],
    fits: usize,
    passes: usize,
}
struct Runner<'a> {
    kind: Kind,
    arm: &'a str,
    t: &'a Tables,
}
impl Runner<'_> {
    fn update(&self, m: &mut Vec<i8>, rows: &[Row], edits: &[Edit], s: &mut Stats, check: bool) {
        let k = self.kind;
        let cut = k.size();
        let goal = labels(rows);
        let half = goal.len() / 2;
        let base = feats(k, m, rows, self.t);
        let old = scores(&base, &m[cut..]);
        s.passes += 1;
        let mut best = sse(&old[half..], &goal[half..]);
        let mut winner = None;
        let mut head = m[cut..].to_vec();
        fit::<8>(&base, &mut head, &goal[..half]);
        s.fits += 1;
        let mut assess = |u: Vec<i8>, f: &[i16]| {
            let z = scores(f, &u[cut..]);
            let cost = sse(&z[half..], &goal[half..]);
            if cost < best {
                best = cost;
                winner = Some(u);
            }
        };
        let mut shared = m.clone();
        shared[cut..].copy_from_slice(&head);
        assess(shared, &base);
        if self.arm != "frozen" {
            for l in 0..2 {
                let mut u = m.clone();
                for e in edits {
                    u[e.site] = e.values[l];
                }
                let f = feats(k, &u, rows, self.t);
                s.passes += 1;
                if self.arm == "refit" {
                    fit::<8>(&f, &mut u[cut..], &goal[..half]);
                    s.fits += 1;
                } else {
                    u[cut..].copy_from_slice(&head);
                }
                assess(u, &f);
            }
        }
        if let Some(w) = winner {
            s.accept += 1;
            for e in edits {
                if w[e.site] != m[e.site] {
                    s.layer[k.layer(e.site)] += 1;
                }
            }
            *m = w;
        }
        if check {
            assert_eq!(eval(k, m, &rows[rows.len() / 2..], self.t).1, best);
        }
    }
}

/// Model and training state. Evaluation always starts from an empty context.
pub struct Mqar {
    kind: Kind,
    weights: Vec<i8>,
    tables: Tables,
    sites: Rng,
    data: Rng,
    phase: usize,
}
pub struct Evaluation {
    pub hits: usize,
    pub sse: i64,
    pub labels: Vec<u8>,
    pub predictions: Vec<u8>,
}
impl Mqar {
    pub fn new(name: &str, seed: u64) -> Result<Self> {
        let kind = match name {
            "lag" => Kind::Lag,
            "transformer" => Kind::Transformer,
            "mamba" => Kind::Mamba,
            _ => return Err("expected lag, transformer or mamba"),
        };
        Ok(Self {
            kind,
            weights: kind.init(&mut Rng(seed ^ 0x987632)),
            tables: Tables::new(),
            sites: Rng(seed ^ 0x7823),
            data: Rng(seed ^ 0x72e60),
            phase: 0,
        })
    }
    pub fn n_weights(&self) -> usize {
        self.weights.len()
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        pack(&self.weights)
    }
    pub fn restore(&mut self, w: &[u8]) -> Result<()> {
        self.weights = crate::ternary::unpack(w, self.weights.len())?;
        Ok(())
    }
    /// Train on fresh length-32 examples with four key/value pairs.
    pub fn train_phase(&mut self, arm: &str, steps: usize) -> Result<[usize; 3]> {
        if !matches!(arm, "refit" | "fixed" | "frozen") || steps == 0 {
            return Err("expected refit, fixed or frozen and positive steps");
        }
        let run = Runner {
            kind: self.kind,
            arm,
            t: &self.tables,
        };
        let mut stats = Stats::default();
        self.phase = self.phase % 4 + 1;
        for i in 0..steps {
            let rows = generate(32, 32, 4, &mut self.data);
            let edits = propose(self.kind, &self.weights, self.phase, &mut self.sites);
            run.update(&mut self.weights, &rows, &edits, &mut stats, i % 64 == 0);
        }
        Ok([stats.accept, stats.fits, stats.passes])
    }
    /// Rotate prefix keys only. Labels remain those of the original examples.
    pub fn evaluate(
        &self,
        seed: u64,
        n: usize,
        length: usize,
        pairs: usize,
        rotate: bool,
    ) -> Result<Evaluation> {
        if !(1..=8).contains(&pairs)
            || !(4 * pairs..=128).contains(&length)
            || !length.is_multiple_of(2)
            || !(1..=65536).contains(&n)
        {
            return Err("need 1..8 pairs, even length in 4*pairs..128 and 1..65536 examples");
        }
        let mut rows = generate(n, length, pairs, &mut Rng(seed));
        if rotate {
            rows = permute(&rows);
        }
        let (hits, sse, predictions) = eval(self.kind, &self.weights, &rows, &self.tables);
        Ok(Evaluation {
            hits,
            sse,
            predictions,
            labels: rows.into_iter().flat_map(|r| r.y).collect(),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_answer_tokens_in_query_region() {
        for (l, d) in CASES {
            for r in testset(l, d) {
                assert_eq!(r.y, oracle(&r).0);
                assert_eq!(r.pos.len(), d);
                assert!(r.x[2 * d..].iter().all(|&x| x <= 8));
                for &p in &r.pos {
                    assert_eq!(r.x[p + 1], 0);
                    assert_eq!(r.x.iter().filter(|&&x| x == r.x[p]).count(), 2);
                }
            }
        }
    }
    #[test]
    fn lag_can_represent_exact_dictionary() {
        let t = Tables::new();
        let k = Kind::Lag;
        let mut w = k.init(&mut Rng(7));
        for j in 0..8 {
            w[j * 17 + j + 1] = 1;
            w[k.size() + j * 8 + j] = 1;
        }
        for (l, d) in CASES {
            assert_eq!(eval(k, &w, &testset(l, d), &t).0, 512 * d);
        }
    }
}
