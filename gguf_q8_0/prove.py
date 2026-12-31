"""Prove a submitted kernel in Lean, before any of it runs.

    python prove.py ../submissions/correct.py

A submission is only the kernel's body. The signature, the size contract and the `verify` line
are in proof/src/main.rs, which is the task's, so a submission can't weaken what gets proved.
"""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parent
BUILD = Path.home() / '.cache' / 'gguf_q8_0'
# `include` and `env` could read the judge's private files while the kernel compiles. Without
# strings and attributes, a submission can't print a line that looks like the prover's.
BANNED = ('unsafe', 'include', 'env', '"', '#', '/*', "'{'", "'}'")
PROVED = '''
[lean-verifier] Verified kernel `q8_0` (1D block = {block}x1x1):
  requires:      param[4] >= 34 * param[3], param[0].len() >= param[5] * param[4], param[1].len() >= 32 * param[3], param[2].len() >= param[5]
  proved:        no_oob_idx(param 0, param 1, param 2) -> CudaOxide.Contracts.Program.MirNoOobGlobal
  proved:        disjoint_writes(param 2) -> CudaOxide.Contracts.Program.MirDisjointWrites
'''


class Refused(Exception):
    """The submission has no proof. The message goes to whoever submitted it."""


def constants(path):
    """The file's top-level constants. It's parsed and never run."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            found.update({t.id: node.value.value for t in node.targets if isinstance(t, ast.Name)})
    return found


def balanced(code):
    """Whether the code stays inside the function it's put in, where it can't redefine the signature's types."""
    depth = 0
    for brace in re.findall('[{}]', code):
        depth += 1 if brace == '{' else -1
        if depth < 0:
            return False
    return depth == 0


def prove(submission, name):
    """Return a kernel.py that launches the submitted kernel, or raise Refused.

    TESTS_ONLY=1 in the judge's own environment builds the kernel with no proof and no bounds
    checks, as CUDA C++ would be, to show what the tests alone say about it.
    """
    given = constants(submission)
    body, block, rows = given.get('BODY'), given.get('BLOCK'), given.get('ROWS_PER_BLOCK')
    if type(body) is not str or type(block) is not int or type(rows) is not int:
        raise Refused('kernel.py must set BODY to a string, and BLOCK and ROWS_PER_BLOCK to whole numbers')
    if not 1 <= block <= 1024 or rows < 1:
        raise Refused('BLOCK must be from 1 to 1024, and ROWS_PER_BLOCK at least 1')
    code = re.sub('//.*', '', body)
    if used := [word for word in BANNED if word in code]:
        raise Refused('BODY contains ' + ' and '.join(used))
    if not balanced(code):
        raise Refused('the braces in BODY do not match')

    crate = BUILD / name
    shutil.rmtree(crate, ignore_errors=True)
    (crate / 'src').mkdir(parents=True)
    for file in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml'):
        (crate / file).write_bytes((TASK / 'proof' / file).read_bytes())
    source = (TASK / 'proof/src/main.rs').read_text()
    tests_only = os.environ.get('TESTS_ONLY') == '1'
    if tests_only:
        source = re.sub(r'#\[launch_contract.*#\[kernel\]', '#[kernel(unchecked_indexing)]', source, flags=re.S)
    (crate / 'src/main.rs').write_text(source.replace('BLOCK', str(block)).replace('BODY', code))

    env = {**os.environ, 'CARGO_TARGET_DIR': str(BUILD / 'target'),
           'CARGO_TERM_COLOR': 'never', 'RUSTC_BOOTSTRAP': '1'}
    build = subprocess.run(['cargo', 'oxide', 'build', '--no-fmad'], cwd=crate, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(build.stdout, flush=True)
    if build.returncode or not (tests_only or PROVED.format(block=block) in build.stdout):
        raise Refused(why(build.stdout))
    shutil.copy(TASK / 'launcher.py', crate / 'kernel.py')
    (crate / 'shape.json').write_text(json.dumps({'block': block, 'rows_per_block': rows}))
    return crate / 'kernel.py'


def why(log):
    """The prover's hints, or the compiler's errors."""
    hints = re.findall(r'- hint: (.*)', log)
    errors = re.findall(r'^error(?:\[\w+\])?: (.*)', log, re.M)
    return ('not proved safe: ' if hints else 'did not build: ') + ' '.join(dict.fromkeys(hints or errors[:3]))


if __name__ == '__main__':
    try:
        prove(Path(sys.argv[1]), 'by-hand')
    except Refused as reason:
        sys.exit(str(reason))
