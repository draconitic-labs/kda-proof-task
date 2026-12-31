"""Run KDA's judge on submissions, with this machine's GPU and toolchain.

    python judge.py submissions/*.py
    python judge.py --tests-only submissions/rounded_up.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from kda.judge.packaging import pack_submission
from kda.judge.server import build_server

TASK = Path(__file__).resolve().parent / 'gguf_q8_0'
PASSED = ('PATH', 'LD_LIBRARY_PATH', 'CARGO_HOME', 'RUSTUP_HOME', 'ELAN_HOME', 'CUDA_TOOLKIT_PATH',
          'CARGO_BUILD_JOBS', 'LIBCLANG_PATH', 'BINDGEN_EXTRA_CLANG_ARGS')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('submissions', nargs='+', type=Path)
    parser.add_argument('--tests-only', action='store_true', help='skip the proof, and build without bounds checks')
    parser.add_argument('--shared-gpu', action='store_true', help="don't wait for other programs to leave the card")
    parser.add_argument('--out', type=Path, default=Path('runs') / time.strftime('%Y%m%d-%H%M%S'))
    args = parser.parse_args()
    out = args.out.resolve()

    # The judge starts from an empty environment and a new home folder, so name the tools it needs.
    home = Path.home()
    env = {'CARGO_HOME': str(home / '.cargo'), 'RUSTUP_HOME': str(home / '.rustup'), 'ELAN_HOME': str(home / '.elan')}
    env |= {name: value for name, value in os.environ.items() if name in PASSED}
    if args.tests_only:
        env['TESTS_ONLY'] = '1'
    # The judge refuses to score if a file in the Python environment changes, and that includes bytecode.
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True

    server = build_server(
        submissions_dir=out / 'submissions', results_dir=out / 'results', work_root=out / 'work',
        ledger=out / 'ledger.csv', per_workload_dir=out / 'per_workload', backend='native',
        native_python=Path(sys.executable), native_env=env, lease_gpus=not args.shared_gpu,
        task_dir=TASK, synchronous=True)
    rejected = 0
    try:
        for path in args.submissions:
            name = path.stem + ('-tests-only' if args.tests_only else '')
            solution = out / 'solutions' / name
            solution.mkdir(parents=True)
            (solution / 'kernel.py').write_text(path.read_text())
            drop = out / 'submissions' / 'local' / name
            drop.mkdir(parents=True)
            pack_submission(solution, drop / 'submission.tar.gz')
            (drop / 'request.json').write_text(json.dumps({
                'submission_id': name, 'kernel': TASK.name, 'entrypoint': 'solution/kernel.py', 'token': 'local'}))
            (drop / 'READY').touch()
            server.poll_once()
            feedback = (out / 'results' / 'local' / name / 'feedback.txt').read_text()
            print(f'\n{name}\n{feedback}', flush=True)
            rejected += not feedback.startswith('SUBMISSION ACCEPTED')
    finally:
        server.close()
    return rejected


if __name__ == '__main__':
    sys.exit(main())
