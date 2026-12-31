"""Shapes, inputs and the reference, for the public tests and the private ones."""
import torch

# (id, rows, columns). These are timed.
OFFICIAL = [
    ('r512-c4096', 512, 4096),
    ('r4096-c4096', 4096, 4096),
    ('r14336-c4096', 14336, 4096),
    ('r32000-c4096', 32000, 4096),
]

# (id, rows, columns, padding bytes after each row, weights). These only have to be right.
STRESS = [
    ('one-row', 1, 4096, 0, 'normal'),
    ('one-group', 4096, 32, 0, 'normal'),
    ('one-row-short', 4095, 4096, 0, 'normal'),
    ('one-row-over', 4097, 4096, 0, 'normal'),
    ('three-rows-over', 2051, 1056, 0, 'normal'),
    ('padded-rows', 1021, 2080, 30, 'normal'),
    ('outliers', 2048, 2048, 0, 'outliers'),
    ('near-zero', 2048, 2048, 0, 'near_zero'),
    ('cancelling', 2048, 2048, 0, 'cancelling'),
]

INPUT_NAMES = ('w', 'x', 'groups', 'stride', 'rows')


def make_inputs(rows, columns, padding, weights, gen, device):
    """Quantize random weights the way GGUF's Q8_0 does. The padding bytes are random too."""
    groups = columns // 32
    stride = 34 * groups + padding
    w = torch.randint(0, 256, (rows, stride), dtype=torch.uint8, device=device, generator=gen)
    x = torch.randn(columns, device=device, generator=gen)
    for start in range(0, rows, 4096):
        part = torch.randn((min(4096, rows - start), groups, 32), device=device, generator=gen)
        if weights == 'outliers':
            part *= 1 + 511 * (torch.rand(part.shape[:2] + (1,), device=device, generator=gen) < 0.01)
        elif weights == 'near_zero':
            part *= 1e-5
        elif weights == 'cancelling':
            part = part.abs() * (1 - 2 * (torch.arange(32, device=device) % 2))
        scale = (part.abs().amax(-1, keepdim=True) / 127).to(torch.float16)
        codes = torch.round(part / scale.float()).nan_to_num().clamp(-128, 127).to(torch.int8)
        blocks = torch.cat((scale.view(torch.uint8), codes.view(torch.uint8)), -1)
        w[start:start + len(part), :34 * groups] = blocks.view(len(part), -1)
    if weights == 'cancelling':
        x = x.abs()
    return [w.view(-1), x, groups, stride, rows]


@torch.no_grad()
def reference(w, x, groups, stride, rows):
    """The product in double precision."""
    out = torch.empty(rows, dtype=torch.float64, device=w.device)
    for start in range(0, rows, 1024):
        table = w.view(rows, stride)[start:start + 1024, :34 * groups].reshape(-1, groups, 34)
        scale = table[..., :2].contiguous().view(torch.float16).double()
        weights = table[..., 2:].contiguous().view(torch.int8).double() * scale
        out[start:start + 1024] = weights.view(-1, 32 * groups) @ x.double()
    return out.float()
