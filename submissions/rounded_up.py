"""The same kernel, with the number of rows rounded up to a whole block of eight."""

BLOCK = 256
ROWS_PER_BLOCK = 8

BODY = '''
let thread = thread::index_1d().get();
let row = thread / 32;
let lane = thread % 32;
if row < (rows as usize + 7) / 8 * 8 {
    let base = row * stride as usize;
    let mut sum = 0.0f32;
    let mut g = 0usize;
    while g < groups as usize {
        let block = base + 34 * g;
        let scale = f16::from_bits(w[block] as u16 | ((w[block + 1] as u16) << 8)) as f32;
        let weight = scale * (w[block + 2 + lane] as i8 as f32);
        sum = weight.mul_add(x[32 * g + lane], sum);
        g += 1;
    }
    sum += warp::shuffle_xor_f32(sum, 8);
    sum += warp::shuffle_xor_f32(sum, 16);
    let mut total = -0.0f32;
    let mut j = 0u32;
    while j < 8 {
        total += warp::shuffle_f32(sum, j);
        j += 1;
    }
    if lane == 0 {
        y[row] = total;
    }
}
'''
