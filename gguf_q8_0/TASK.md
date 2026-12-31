# Q8_0 matrix times vector, with a proof

Write a GPU kernel that multiplies a matrix in GGUF's Q8_0 format by a vector. It has to be fast and accurate, and Lean 4 has to prove that it never reads or writes outside its buffers and that no two threads write the same answer.

    gpu-run --timeout 1800 -- bash scripts/bench_kernel.sh solution/kernel.py

## What to submit

The kernel is written in Rust for NVIDIA's cuda-oxide. `solution/kernel.py` sets three constants and nothing else. It is read, never run.

- `BODY`: a string with the body of the kernel.
- `BLOCK`: threads in a block, from 1 to 1024.
- `ROWS_PER_BLOCK`: rows each block computes. The launcher starts `rows / ROWS_PER_BLOCK` blocks, rounded up.

`baseline_kernels` holds a complete example. The signature and the size contract are fixed, in `dataset/task/proof/src/main.rs`:

    pub fn q8_0(w: &[u8], x: &[f32], y: &mut [f32], groups: u32, stride: u32, rows: u32)

- `w`: `rows` rows of `stride` bytes. A row starts with `groups` blocks of 34 bytes, and any bytes after those are padding.
- A block is a little-endian half-precision scale followed by 32 signed bytes. Each weight is the scale times its byte.
- `x`: `32 * groups` floats.
- `y`: `rows` floats, the answers. Their contents are undefined when the kernel starts.

`BODY` is ordinary safe Rust, with `cuda_device::thread` and `cuda_device::warp` in scope. It can't contain `unsafe`, `include`, `env`, `"`, `#` or `/*`. Comments start with `//`.

## How it's judged

1. **Proof.** The judge builds the kernel with `cargo oxide build --no-fmad`. The build has to prove `no_oob_idx(w, x, y)` and `disjoint_writes(y)` for every size the contract allows. If it can't, the feedback has the prover's hints and none of the kernel runs.
2. **Tests.** Each output is compared with a double-precision product, using `allclose(atol=1e-5, rtol=1e-5, max_rel_l2=1e-5)`. The absolute limit is scaled by the root mean square of the reference. Some tests use odd row counts, padded rows, outliers, tiny weights and sums that cancel. A private set uses other shapes and answers pass or fail only.
3. **Speed.** Four matrices with 4,096 columns, against the baseline. The score covers the three with at least 4,096 rows.

## Rules

- Compute the product for every shape the contract allows. Don't hardcode the tested shapes.
- Do all the work in the one kernel.
