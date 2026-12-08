//! A small reverse-mode tape for one example at a time. Slot zero represents
//! constants. Slots 1..=n are weights and later slots store operation results.
use std::{
    cell::RefCell,
    ops::{Add, Mul, Neg, Sub},
};

struct Edge {
    a: u32,
    b: u32,
    da: f64,
    db: f64,
}

pub(super) struct Tape {
    offset: usize,
    ops: RefCell<Vec<Edge>>,
    adjoints: Vec<f64>,
}

#[derive(Clone, Copy)]
pub(super) struct V<'a> {
    tape: &'a Tape,
    id: u32,
    pub value: f64,
}

impl Tape {
    pub fn new(n: usize) -> Self {
        Self {
            offset: n + 1,
            ops: RefCell::new(Vec::new()),
            adjoints: Vec::new(),
        }
    }

    pub fn constant(&self, value: f64) -> V<'_> {
        V {
            tape: self,
            id: 0,
            value,
        }
    }

    pub fn parameter(&self, i: usize, value: f64) -> V<'_> {
        V {
            tape: self,
            id: (i + 1) as u32,
            value,
        }
    }

    pub fn backward(&mut self, id: u32, dw: &mut [f64]) {
        let ops = self.ops.get_mut();
        let adj = &mut self.adjoints;
        adj.clear();
        adj.resize(ops.len() + self.offset, 0.);
        adj[id as usize] = 1.;
        for (i, op) in ops.iter().enumerate().rev() {
            let u = adj[self.offset + i];
            if u != 0. {
                adj[op.a as usize] += op.da * u;
                adj[op.b as usize] += op.db * u;
            }
        }
        for (out, d) in dw.iter_mut().zip(&adj[1..self.offset]) {
            *out += d;
        }
        ops.clear();
    }
}

impl V<'_> {
    pub fn index(self) -> u32 {
        self.id
    }

    pub fn c(self, val: f64) -> Self {
        self.tape.constant(val)
    }

    #[inline]
    fn op(self, other: Self, value: f64, da: f64, db: f64) -> Self {
        if self.id == 0 && other.id == 0 {
            return self.c(value);
        }
        let mut ops = self.tape.ops.borrow_mut();
        let id = (self.tape.offset + ops.len()) as u32;
        ops.push(Edge {
            a: self.id,
            b: other.id,
            da,
            db,
        });
        Self {
            tape: self.tape,
            id,
            value,
        }
    }

    #[inline]
    fn unary(self, value: f64, d: f64) -> Self {
        self.op(self.c(0.), value, d, 0.)
    }

    pub fn exp(self) -> Self {
        let v = self.value.exp();
        self.unary(v, v)
    }

    pub fn log(self) -> Self {
        self.unary(self.value.ln(), self.value.recip())
    }

    pub fn inv(self) -> Self {
        let v = self.value.recip();
        self.unary(v, -v * v)
    }

    pub fn rsqrt(self) -> Self {
        let v = self.value.sqrt().recip();
        self.unary(v, -0.5 * v * v * v)
    }

    pub fn tanh(self) -> Self {
        let v = self.value.tanh();
        self.unary(v, 1. - v * v)
    }

    pub fn sigmoid(self) -> Self {
        let v = 1. / (1. + (-self.value).exp());
        self.unary(v, v * (1. - v))
    }

    pub fn silu(self) -> Self {
        let u = 1. / (1. + (-self.value).exp());
        self.unary(self.value * u, u + self.value * u * (1. - u))
    }

    pub fn softplus(self) -> Self {
        let x = self.value;
        self.unary(x.max(0.) + (-x.abs()).exp().ln_1p(), 1. / (1. + (-x).exp()))
    }

    pub fn sin(self) -> Self {
        self.unary(self.value.sin(), self.value.cos())
    }

    pub fn cos(self) -> Self {
        self.unary(self.value.cos(), -self.value.sin())
    }

    pub fn relu(self) -> Self {
        if self.value > 0. {
            self
        } else {
            self.c(0.)
        }
    }

    pub fn wrap(self) -> Self {
        self.unary(self.value.rem_euclid(std::f64::consts::TAU), 1.)
    }
}

impl Add for V<'_> {
    type Output = Self;
    fn add(self, y: Self) -> Self {
        self.op(y, self.value + y.value, 1., 1.)
    }
}

impl Sub for V<'_> {
    type Output = Self;
    fn sub(self, y: Self) -> Self {
        self.op(y, self.value - y.value, 1., -1.)
    }
}

impl Mul for V<'_> {
    type Output = Self;
    fn mul(self, y: Self) -> Self {
        self.op(y, self.value * y.value, y.value, self.value)
    }
}

impl Mul<f64> for V<'_> {
    type Output = Self;
    fn mul(self, y: f64) -> Self {
        self.unary(self.value * y, y)
    }
}

impl Add<f64> for V<'_> {
    type Output = Self;
    fn add(self, y: f64) -> Self {
        self.unary(self.value + y, 1.)
    }
}

impl Neg for V<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(-self.value, -1.)
    }
}
