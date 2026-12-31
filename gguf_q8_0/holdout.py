"""Private tests: four shapes that depend on the judge's secret."""
import hashlib
import hmac
import random

import torch
from kda.harness import bench_common as common

import workloads


def verify_holdout(candidate, reference, verifier, input_names, device):
    secret = common._BENCH_INPUT_SECRET
    if not secret:
        return None
    rng = random.Random(hmac.digest(secret.encode(), b'gguf-q8-0-holdout', hashlib.sha256))
    passed = True
    for _ in range(4):
        gen = torch.Generator(device=device).manual_seed(rng.getrandbits(60))
        args = workloads.make_inputs(
            rng.randrange(1, 9000), 32 * rng.randrange(1, 200), rng.choice([0, 0, 2, 14, 62]),
            rng.choice(['normal', 'outliers', 'near_zero', 'cancelling']), gen, device)
        expected = reference(*common.clone_args(args))
        try:
            actual = candidate(*common.clone_args(args))
            torch.cuda.synchronize(device)
        except Exception:  # noqa: BLE001 - the submitter learns only that a private test failed
            passed = False
            break
        if not verifier.check(actual, expected, inputs=args, input_names=input_names)[0]:
            passed = False
            break
    return {
        'suite': 'holdout', 'id': 'holdout', 'axes': {'rows': 4096}, 'size_class': 'large',
        'passed': passed, 'status': 'candidate_only' if passed else 'incorrect',
        'note': 'ok' if passed else 'numerical mismatch',
        'baseline_ms': None, 'kernel_ms': None, 'speedup': None,
    }
