//! prefix sum

use crate::{mtlvec::Workspace as Buffer, stream::Groups, MtlVec, MtlVecMut, Stream};

/// number of the threads in a group. This should be the same as `GROUP_SIZE` in "array1d.metal"
pub(crate) const GROUP_SIZE: usize = 256;

/// Temporary memory. Keep it over the frames
#[derive(Default)]
pub struct Workspace(Vec<Buffer<u32>>);

/// `output[i]` is the sum of `input[0..i]`. `output` can be the same array as `input`
pub fn exclusive_scan(
    stream: &mut Stream,
    input: &MtlVec<u32>,
    output: &MtlVecMut<u32>,
    ws: &mut Workspace,
) -> anyhow::Result<()> {
    assert_eq!(input.n, output.n);
    scan_level(stream, input, output, &mut ws.0, 0)
}

fn scan_level(
    stream: &mut Stream,
    input: &MtlVec<u32>,
    output: &MtlVecMut<u32>,
    buffers: &mut Vec<Buffer<u32>>,
    i_level: usize,
) -> anyhow::Result<()> {
    let num_group = input.n.div_ceil(GROUP_SIZE);
    if buffers.len() == i_level {
        buffers.push(Buffer::default());
    }
    // sum of the elements before each group
    let sums = buffers[i_level].view(stream, num_group.max(1))?;
    if num_group > 1 {
        stream.launch_groups("array1d", "reduce", groups(num_group), |b| {
            b.arg_vec(input);
            b.arg_u32(input.n as u32);
            b.arg_vec(&sums);
        })?;
        scan_level(stream, &sums, &sums, buffers, i_level + 1)?;
    } else {
        sums.fill(stream, 0)?;
    }
    stream.launch_groups("array1d", "scan", groups(num_group), |b| {
        b.arg_vec(input);
        b.arg_u32(input.n as u32);
        b.arg_vec(&sums);
        b.arg_vec(output);
    })
}

fn groups(num_group: usize) -> Groups<'static> {
    Groups {
        grid: (num_group, 1),
        size: (GROUP_SIZE, 1),
        memory: &[GROUP_SIZE * 4],
    }
}
