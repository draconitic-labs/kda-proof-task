# A KDA task that asks for a proof

A custom task for NVIDIA's [Kernel Design Agents](https://github.com/NVlabs/kda) (KDA), where coding agents write GPU kernels and a judge tests and times them. This judge also wants a proof. Before a submitted kernel runs, Lean 4 has to show that it stays inside its buffers and that no two threads write the same answer, for a matrix of any size. KDA's own tests and timing follow.

The kernel multiplies a matrix in GGUF's Q8_0 format by a vector. It's written in Rust for NVIDIA's [cuda-oxide](https://github.com/NVIDIA/cuda-rust), whose `verify` attribute, a preview, does the proving.

## Three submissions

| | What's different | Proof | Tests | Verdict |
| --- | --- | --- | --- | --- |
| [`correct.py`](submissions/correct.py) | | proved | pass | accepted |
| [`rounded_up.py`](submissions/rounded_up.py) | Rounds the number of rows up to a multiple of 8, the rows in a block | refused | pass | rejected |
| [`wrong_input.py`](submissions/wrong_input.py) | Reads each group of 32 vector values backwards | proved | fail | rejected |

`rounded_up.py` is one line away from the correct kernel:

```diff
-if row < rows as usize {
+if row < (rows as usize + 7) / 8 * 8 {
```

With 4,095 rows, it gets all 4,095 answers right and writes one more float after them, over whatever is stored there. The tests include matrices of 4,095, 4,097 and 2,051 rows, and it passes them all, because they compare answers and the extra one isn't part of the answer. The judge refuses it before it runs, and passes on the prover's hints. The first is:

```text
[proof] memory-safety: not proved safe: `no_oob_idx` failed on a global slice: add a bounds guard (`if idx < slice.len()`) or strengthen `#[launch_contract(requires = (...))]`.
```

`wrong_input.py` is the reverse case. All its reads are inside the buffers, so the proof goes through, and the first test finds the wrong numbers.

## What the proof covers

Lean proves two things about the kernel, for every size the [contract](gguf_q8_0/proof/src/main.rs) allows: each index into `w`, `x` and `y` is in bounds, and no two threads write the same element of `y`. The contract relates the buffers' lengths to the shape, and the [launcher](gguf_q8_0/launcher.py) checks it before each launch.

These are left to the tests:

- **The numbers.** Each answer is compared with a double-precision product.
- **Whether every row gets an answer.** A kernel that skips a row can be proved safe.

And neither would notice a mistake that stays in bounds and only shows at sizes nobody tests. If the kernel works out where a row starts in 32 bits, it reads the wrong bytes once the matrix passes 4 GiB. Lean accepts that kernel, and the largest test is 139 MB.

The proof also trusts the Rust compiler, cuda-oxide's translation into Lean, the steps from there to machine code, and the launcher. In the other direction, the prover can refuse a kernel that is safe. It does so when this one starts with `if row >= rows { return; }` ([issue 2030](https://github.com/NVIDIA/cuda-rust/issues/2030)).

## Run it

The proof needs Linux and cuda-oxide's [prerequisites](https://nvidia.github.io/cuda-rust/cuda-oxide/getting-started/installation.html), including Lean 4. It doesn't need a GPU. The first run also builds cuda-oxide.

```bash
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git --rev 8a1eb30c57 cargo-oxide
git clone https://github.com/draconitic-labs/kda-proof-task
cd kda-proof-task
python gguf_q8_0/prove.py submissions/correct.py
```

The judge also needs [uv](https://docs.astral.sh/uv/) and an NVIDIA card. The task was tested on an RTX 5060 Ti with this commit of KDA.

```bash
git clone https://github.com/NVlabs/kda ../kda
git -C ../kda checkout 0fdb470
uv python install 3.12
uv venv --managed-python --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cu130 ../kda torch==2.12.1 flashinfer-python==0.6.13 cupti-python==13.0.1 safetensors
export PATH="$PATH:$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/bin"  # for nvcc
python judge.py submissions/*.py
```

KDA waits until no other program is using the card. If the card also runs your desktop, add `--shared-gpu`, since that card is never free. To see what the tests alone say about a kernel, use `--tests-only`, which skips the proof and builds without bounds checks:

```bash
python judge.py --tests-only submissions/rounded_up.py
```

KDA lets a kernel's process read only system folders and the Python environment. If your CUDA toolkit is somewhere else, such as your home folder, take its `bin` off the `PATH` first.

## How a submission is checked

A KDA submission is a Python file, so `kernel.py` holds the body of the Rust kernel as a string, with the block size and the rows per block. The judge reads those three values without running the file. It puts the body into [its own crate](gguf_q8_0/proof), which has the signature, the contract and the `verify` line, so a submission can't ask for a weaker proof. It then builds, and looks for the exact lines cuda-oxide prints for that proof. What KDA tests and times is the PTX from that build.

KDA's Docker images don't include cuda-oxide, so [`judge.py`](judge.py) uses its native backend.

[Apache License 2.0](LICENSE)
