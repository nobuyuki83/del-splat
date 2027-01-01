//! stable radix sort

use crate::{
    mtlvec::Workspace as Buffer,
    scan::{self, GROUP_SIZE},
    stream::Groups,
    MtlVecMut, Stream,
};

/// number of the bits sorted in one pass. This should be the same as the one in "array1d.metal"
const NUM_BIT: u32 = 4;

/// Temporary memory. Keep it over the frames
#[derive(Default)]
pub struct Workspace {
    histogram: Buffer<u32>,
    scan: scan::Workspace,
}

/// Sort the pairs of the key and the value by the lower `num_bit` bits of the key.
/// The order of the pairs with the same key is kept.
///
/// * `keys`, `vals` - the input is in the first array, and the second is temporary memory. Both are overwritten
///
/// # Returns
/// index (0 or 1) of the array that has the sorted pairs
pub fn sort_by_key_u32_u32(
    stream: &mut Stream,
    keys: [&MtlVecMut<u32>; 2],
    vals: [&MtlVecMut<u32>; 2],
    num_bit: u32,
    ws: &mut Workspace,
) -> anyhow::Result<usize> {
    let n = keys[0].n;
    assert!(num_bit <= 32);
    assert!([keys[1], vals[0], vals[1]].iter().all(|a| a.n == n));
    let num_group = n.div_ceil(GROUP_SIZE);
    let groups = || Groups {
        grid: (num_group, 1),
        size: (GROUP_SIZE, 1),
        memory: &[GROUP_SIZE * 16],
    };
    let histogram = ws.histogram.view(stream, num_group << NUM_BIT)?;
    let num_pass = num_bit.div_ceil(NUM_BIT);
    for i_pass in 0..num_pass {
        let (src, dst) = (i_pass as usize % 2, (i_pass as usize + 1) % 2);
        let params = [n as u32, i_pass * NUM_BIT, num_group as u32];
        stream.launch_groups("array1d", "radix_histogram", groups(), |b| {
            b.arg_vec(keys[src]);
            b.arg_array(&params);
            b.arg_vec(&histogram);
        })?;
        scan::exclusive_scan(stream, &histogram, &histogram, &mut ws.scan)?;
        stream.launch_groups("array1d", "radix_scatter", groups(), |b| {
            b.arg_vec(keys[src]);
            b.arg_vec(vals[src]);
            b.arg_array(&params);
            b.arg_vec(&histogram);
            b.arg_vec(keys[dst]);
            b.arg_vec(vals[dst]);
        })?;
    }
    Ok(num_pass as usize % 2)
}
