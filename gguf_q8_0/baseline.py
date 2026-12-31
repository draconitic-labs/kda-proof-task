"""The starting point: one thread for each row."""

BLOCK = 256
ROWS_PER_BLOCK = 256

BODY = '''
let row = thread::index_1d().get();
if row < rows as usize {
    let base = row * stride as usize;
    let mut sum = 0.0f32;
    let mut g = 0usize;
    while g < groups as usize {
        let block = base + 34 * g;
        let scale = f16::from_bits(w[block] as u16 | ((w[block + 1] as u16) << 8)) as f32;
        let mut i = 0usize;
        while i < 32 {
            let weight = scale * (w[block + 2 + i] as i8 as f32);
            sum = weight.mul_add(x[32 * g + i], sum);
            i += 1;
        }
        g += 1;
    }
    y[row] = sum;
}
'''
