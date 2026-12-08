//! One-sided variant. Each measured secant spans a small legal code alphabet.
use super::{partition, validate, Batch, Choice, Gram, Response, Result, Rule};

#[derive(Debug, Clone)]
pub(super) struct Layout {
    // Digit 2 uses this many measured steps. Zero disables the digit.
    factors: Vec<i8>,
    alternate: Vec<Vec<f64>>,
}

impl Batch {
    /// Spend the same forward budget on twice as many distinct supports.
    pub fn rays(
        parent: &[f64],
        scales: &[f64],
        levels: usize,
        blocks: usize,
        edits: usize,
        radius: f64,
        seed: u64,
    ) -> Result<Self> {
        if blocks < 2 {
            return Err("need at least two blocks for one-sided search");
        }
        let pair = Self::new(
            parent,
            scales,
            levels,
            blocks,
            edits.checked_mul(2).ok_or("too many edits")?,
            radius,
            seed,
        )?;
        let base = &pair.probes[0];
        let mut sampled = Vec::new();
        for (b, positions) in pair.positions.iter().enumerate() {
            for &j in positions {
                let code = if levels == 0 {
                    0
                } else {
                    (base[j] / scales[j]).round() as i32
                };
                let boundary = levels != 0 && code.unsigned_abs() as usize == levels;
                sampled.push((j, code, boundary, pair.probes[1 + 2 * b][j]));
            }
        }
        // Group boundary coordinates together. At most one mixed ray has
        // incompatible legal alphabets, so only that ray loses its third digit.
        sampled.sort_by_key(|item| item.2);
        let mut probes = vec![base.clone()];
        let mut positions = Vec::new();
        let mut layout = Layout {
            factors: Vec::new(),
            alternate: Vec::new(),
        };
        for chunk in sampled.chunks_exact(edits) {
            let factor = if chunk.iter().all(|item| item.2) {
                2
            } else if chunk.iter().any(|item| item.2) {
                0
            } else {
                -1
            };
            let mut measured = base.clone();
            let mut group = Vec::with_capacity(edits);
            let mut other = Vec::with_capacity(edits);
            for &(j, c, edge, trial) in chunk {
                group.push(j);
                if levels == 0 {
                    measured[j] = trial;
                    other.push(base[j] - (trial - base[j]));
                } else {
                    let step = if edge {
                        -c.signum()
                    } else if trial > base[j] {
                        1
                    } else {
                        -1
                    };
                    measured[j] = (c + step) as f64 * scales[j];
                    other.push((c + step * factor as i32) as f64 * scales[j]);
                }
            }
            if !super::finite(&other) {
                return Err("ray overflow");
            }
            probes.push(measured);
            positions.push(group);
            layout.factors.push(factor);
            layout.alternate.push(other);
        }
        Ok(Self {
            blocks: 2 * blocks,
            probes,
            positions,
            rays: Some(layout),
        })
    }
}

impl Layout {
    pub(super) fn merge(&self, batch: &Batch, mut code: usize) -> Result<Vec<f64>> {
        if code >= 3usize.pow(batch.blocks as u32) {
            return Err("invalid ray code");
        }
        let mut result = batch.probes[0].clone();
        for (i, positions) in batch.positions.iter().enumerate() {
            let digit = code % 3;
            code /= 3;
            if digit == 0 {
                continue;
            }
            if digit == 2 && self.factors[i] == 0 {
                return Err("incompatible lattice endpoints");
            }
            for (l, &j) in positions.iter().enumerate() {
                result[j] = if digit == 1 {
                    batch.probes[i + 1][j]
                } else {
                    self.alternate[i][l]
                };
            }
        }
        Ok(result)
    }

    fn expand(&self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        validate(inputs, self.factors.len() + 1)?;
        let mut v = vec![inputs[0].clone()];
        for (row, &a) in inputs[1..].iter().zip(&self.factors) {
            v.push(row.clone());
            v.push(
                row.iter()
                    .zip(&inputs[0])
                    .map(|(x, z)| z + (a as f64) * (x - z))
                    .collect(),
            );
        }
        Ok(v)
    }

    // Extend the unknown linear part from a single measured loss on each ray.
    pub(super) fn observations(
        &self,
        loss: &[f64],
        out: &[Vec<f64>],
        rule: Rule,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
        let expanded = if matches!(rule, Rule::Additive) {
            vec![]
        } else {
            self.expand(out)?
        };
        if let Rule::CrossEntropy(c) = rule {
            if c < 2 || expanded[0].len() % c != 0 {
                return Err("invalid class width");
            }
        }
        let phi = |i: usize| match rule {
            Rule::Additive => 0.,
            Rule::Mse => expanded[i].iter().map(|x| x * x).sum::<f64>() / expanded[i].len() as f64,
            Rule::CrossEntropy(c) => partition(&expanded[i], c),
        };
        let origin = loss[0] - phi(0);
        let mut scores = vec![loss[0]];
        for (i, &a) in self.factors.iter().enumerate() {
            scores.push(loss[i + 1]);
            scores.push(
                phi(2 * i + 2) + origin + (a as f64) * (loss[i + 1] - phi(2 * i + 1) - origin),
            );
        }
        if !super::finite(&scores) {
            return Err("nonfinite extrapolated losses");
        }
        Ok((scores, expanded))
    }

    pub(super) fn select(
        &self,
        losses: &[f64],
        outputs: &[Vec<f64>],
        traces: &[Vec<f64>],
        rule: Rule,
    ) -> Result<[Choice; 2]> {
        let (scores, expanded) = self.observations(losses, outputs, rule)?;
        let mut response = Response::new(&scores, &expanded, rule)?;
        let gram = if traces.is_empty() {
            None
        } else {
            let mut g = Gram::new(&self.expand(traces)?, scores.len())?;
            g.bound = (0..self.factors.len())
                .map(|i| g.matrix[2 * i][2 * i])
                .fold(0., f64::max);
            Some(g)
        };
        let mut visited = Vec::new();
        let mut selected = Vec::new();
        // Two sweeps from zero in each alphabet. The measured-only path
        // supplies conservative alternatives even if extrapolation is poor.
        for signed in [true, false] {
            let mut digits = vec![0; self.factors.len()];
            for reverse in [false, true] {
                for t in 0..digits.len() {
                    let i = if reverse { digits.len() - 1 - t } else { t };
                    let mut chosen = 0;
                    let mut score = f64::INFINITY;
                    let end = if signed && self.factors[i] != 0 { 2 } else { 1 };
                    for d in 0..=end {
                        digits[i] = d;
                        selected.clear();
                        let mut code = 0;
                        for (g, &v) in digits.iter().enumerate().rev() {
                            code = 3 * code + v;
                            if v > 0 {
                                selected.push(2 * g + v - 1)
                            }
                        }
                        let prediction = response.predict(&selected);
                        if !prediction.is_finite() {
                            return Err("invalid predicted loss");
                        }
                        if prediction < score {
                            chosen = d;
                            score = prediction
                        }
                        if selected.len() >= 2 {
                            visited.push((
                                Choice {
                                    code,
                                    prediction,
                                    drift_squared: 0.,
                                    changed_blocks: selected.len(),
                                },
                                signed,
                            ));
                        }
                    }
                    digits[i] = chosen;
                }
            }
        }
        // Always offer distinct, measured-only pairs even when no single move wins.
        for i in 1..self.factors.len() {
            let prediction = response.predict(&[2 * i, 0]);
            visited.push((
                Choice {
                    code: 1 + 3usize.pow(i as u32),
                    prediction,
                    drift_squared: 0.,
                    changed_blocks: 2,
                },
                false,
            ));
        }
        for (v, _) in &mut visited {
            if let Some(g) = &gram {
                selected.clear();
                let mut code = v.code;
                for i in 0..self.factors.len() {
                    if code % 3 != 0 {
                        selected.push(2 * i + code % 3 - 1)
                    }
                    code /= 3;
                }
                v.drift_squared = g.norm2(&selected);
            }
            if !v.prediction.is_finite() || !v.drift_squared.is_finite() {
                return Err("invalid composite");
            }
        }
        let first = visited
            .iter()
            .map(|x| x.0)
            .min_by(|a, b| a.prediction.total_cmp(&b.prediction))
            .unwrap();
        let bound = gram.map_or(0., |g| g.bound);
        let excess = |v: &Choice| (v.drift_squared - bound).max(0.);
        let second = visited
            .iter()
            .filter(|(x, signed)| !*signed && x.code != first.code)
            .map(|x| x.0)
            .min_by(|a, b| {
                excess(a)
                    .total_cmp(&excess(b))
                    .then_with(|| a.prediction.total_cmp(&b.prediction))
            })
            .unwrap();
        Ok([first, second])
    }
}
