"""The judge: a proof in Lean first, then KDA's own stages."""
import sys
from pathlib import Path

import torch
from kda.harness import bench_common as common
from kda.harness.pipeline import load_holdout_fn, run_task
from kda.harness.verify import allclose, per_output

import workloads
from prove import Refused, prove

TASK = Path(__file__).resolve().parent
NAME = 'gguf_q8_0_matvec'
VERIFIER = per_output(allclose(atol=1e-5, rtol=1e-5, max_rel_l2=1e-5))


def make_workloads(*, fast=False):
    official = workloads.OFFICIAL[:2] if fast else workloads.OFFICIAL
    return [
        {'suite': 'official', 'id': id, 'axes': {'rows': rows, 'columns': columns}, 'padding': 0,
         'weights': 'normal', 'raw': None}
        for id, rows, columns in official
    ] + [
        {'suite': 'stress', 'id': id, 'axes': {'rows': rows, 'columns': columns}, 'padding': padding,
         'weights': weights, 'timed': False, 'raw': None}
        for id, rows, columns, padding, weights in workloads.STRESS
    ]


def make_inputs(entry, device):
    gen = torch.Generator(device=device).manual_seed(common.seed_for_entry('gguf-q8-0', entry))
    axes = entry['axes']
    return workloads.make_inputs(axes['rows'], axes['columns'], entry['padding'], entry['weights'], gen, device)


def refuse(reason):
    print(f'[proof] {reason}')
    common._emit_output_jsonl(NAME, [{
        'suite': 'proof', 'id': 'memory-safety', 'stage': 'proof', 'axes': {'rows': 4096}, 'size_class': 'large',
        'passed': False, 'status': 'incorrect', 'note': reason, 'baseline_ms': None, 'kernel_ms': None,
        'speedup': None, 'timing_mode': 'cuda_graph',
    }])


def main(argv):
    # The baseline is proved the same way each time. If that fails, the judge is broken and says so.
    baseline = common.load_kernel(prove(TASK / 'baseline.py', 'baseline'), 'gguf_q8_0_baseline')
    at = argv.index('--candidate') + 1
    try:
        argv[at] = str(prove(Path(argv[at]), 'submitted'))
    except Refused as reason:
        return refuse(str(reason))
    run_task(
        name=NAME, task_dir=TASK, workloads=make_workloads, make_inputs=make_inputs,
        reference_fn=workloads.reference, timing_baseline_fn=baseline, verifier=VERIFIER,
        input_names=workloads.INPUT_NAMES, group_axis='rows',
        holdout_fn=load_holdout_fn(TASK, workloads.reference, VERIFIER, workloads.INPUT_NAMES),
        argv=argv, description=__doc__,
    )


if __name__ == '__main__':
    main(sys.argv[1:])
