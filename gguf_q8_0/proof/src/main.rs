//! What Lean proves about a submission. The judge replaces the block size and the body with the submitted ones.
#![feature(f16)]
#![allow(unused_imports)]
use cuda_device::{cuda_module, kernel, launch_contract, thread, verify, warp};

#[cuda_module]
mod kernels {
    use super::*;

    #[launch_contract(
        domain = 1,
        block = (BLOCK, 1, 1),
        requires = (
            stride >= 34 * groups,
            w.len() >= rows * stride,
            x.len() >= 32 * groups,
            y.len() >= rows,
        ),
    )]
    #[verify(no_oob_idx(w, x, y), disjoint_writes(y))]
    #[kernel]
    pub fn q8_0(w: &[u8], x: &[f32], y: &mut [f32], groups: u32, stride: u32, rows: u32) {
        BODY
    }
}

fn main() {}
