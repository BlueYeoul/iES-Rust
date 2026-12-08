//! Discrete and continuous search kernels and small reproducible learning problems.
#![forbid(unsafe_code)]
pub mod backprop;
pub mod behavior;
mod blocks;
pub mod es_push;
mod kernels;
pub mod mqar;
pub mod nn;
pub mod scaling;
pub mod search;
pub mod ternary;
pub mod vision;
pub type Result<T> = std::result::Result<T, &'static str>;
