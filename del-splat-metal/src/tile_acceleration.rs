//! list of the splats for each tile, sorted by the depth

use crate::{
    mtlvec::Workspace as Buffer, scan, scan::exclusive_scan, sort, MtlVec, MtlVecMut, Stream,
};
use anyhow::ensure;

/// Memory to make the list of the splats for each tile.
/// Keep it over the frames, because the allocation takes time
#[derive(Default)]
pub struct Workspace {
    scan: scan::Workspace,
    sort: sort::Workspace,
    tile2idx: Buffer<u32>,
    pnt2cnt: Buffer<u32>,
    pnt2vis: Buffer<u32>,
    vis2pnt: [Buffer<u32>; 2],
    vis2key: [Buffer<u32>; 2],
    ord2idx: Buffer<u32>,
    idx2tile: [Buffer<u32>; 2],
    idx2pnt: [Buffer<u32>; 2],
    /// tile2idx and idx2pnt
    output: Option<(MtlVecMut<u32>, MtlVecMut<u32>)>,
}

impl Workspace {
    pub fn new() -> Self {
        Self::default()
    }
}

/// The points outside the image are removed, and the rest are sorted by the depth. The pairs of the tile and the point
/// are written in this order, and then sorted by the tile. The order of the depth is kept in each tile because the sort is stable
pub(crate) fn tile2idx_idx2pnt<'a>(
    stream: &mut Stream,
    pnt2pixaabb: &MtlVec<f32>,
    pnt2pixxyndcz: &MtlVec<f32>,
    tile_shape: (u32, u32),
    tile_size: u32,
    ws: &'a mut Workspace,
) -> anyhow::Result<(&'a MtlVec<u32>, &'a MtlVec<u32>)> {
    const MODULE: &str = "tile_acceleration";
    let num_pnt = pnt2pixxyndcz.n / 3;
    let num_tile = tile_shape.0 as usize * tile_shape.1 as usize;
    assert_eq!(pnt2pixaabb.n, num_pnt * 4);
    assert!(num_tile > 0, "the image is empty");
    let tile_params = [tile_shape.0, tile_shape.1, tile_size];
    // number of the splats for each tile, and number of the tiles for each splat.
    // the last elements are zero such that the prefix sums have the total
    let tile2idx = ws.tile2idx.view(stream, num_tile + 1)?;
    tile2idx.fill(stream, 0)?;
    let pnt2cnt = ws.pnt2cnt.view(stream, num_pnt.max(1))?;
    let pnt2vis = ws.pnt2vis.view(stream, num_pnt + 1)?;
    pnt2vis.fill(stream, 0)?;
    stream.launch(MODULE, "count_splat_in_tile", num_pnt, |b| {
        b.arg_vec(pnt2pixaabb);
        b.arg_array(&tile_params);
        b.arg_vec(&tile2idx);
        b.arg_vec(&pnt2cnt);
        b.arg_vec(&pnt2vis);
    })?;
    exclusive_scan(stream, &tile2idx, &tile2idx, &mut ws.scan)?;
    exclusive_scan(stream, &pnt2vis, &pnt2vis, &mut ws.scan)?;
    // the sizes of the arrays below are necessary on the CPU
    stream.synchronize()?;
    let num_vis = pnt2vis.as_slice()[num_pnt] as usize;
    let num_idx = tile2idx.as_slice()[num_tile] as usize;
    // the kernels would write out of the arrays if the sum overflows
    ensure!(
        tile2idx.as_slice().is_sorted(),
        "the number of the pairs of the tile and the splat exceeds uint32"
    );
    // list the points on the image
    let [vis2pnt0, vis2pnt1] = views(stream, &mut ws.vis2pnt, num_vis)?;
    let [vis2key0, vis2key1] = views(stream, &mut ws.vis2key, num_vis)?;
    let num_listed = if num_vis == 0 { 0 } else { num_pnt };
    stream.launch(MODULE, "list_visible", num_listed, |b| {
        b.arg_vec(pnt2pixxyndcz);
        b.arg_vec(&pnt2cnt);
        b.arg_vec(&pnt2vis);
        b.arg_vec(&vis2pnt0);
        b.arg_vec(&vis2key0);
    })?;
    // sort the points from back to front
    let i = sort::sort_by_key_u32_u32(
        stream,
        [&vis2key0, &vis2key1],
        [&vis2pnt0, &vis2pnt1],
        32,
        &mut ws.sort,
    )?;
    let ord2pnt = if i == 0 { vis2pnt0 } else { vis2pnt1 };
    // where to write the pairs for each of the sorted points
    let ord2idx = ws.ord2idx.view(stream, num_vis)?;
    stream.launch(MODULE, "permute", num_vis, |b| {
        b.arg_vec(&pnt2cnt);
        b.arg_vec(&ord2pnt);
        b.arg_vec(&ord2idx);
    })?;
    exclusive_scan(stream, &ord2idx, &ord2idx, &mut ws.scan)?;
    let [idx2tile0, idx2tile1] = views(stream, &mut ws.idx2tile, num_idx)?;
    let [idx2pnt0, idx2pnt1] = views(stream, &mut ws.idx2pnt, num_idx)?;
    stream.launch(MODULE, "fill_index_info", num_vis, |b| {
        b.arg_vec(pnt2pixaabb);
        b.arg_array(&tile_params);
        b.arg_vec(&ord2pnt);
        b.arg_vec(&ord2idx);
        b.arg_vec(&idx2tile0);
        b.arg_vec(&idx2pnt0);
    })?;
    // sort the pairs by the tile
    let num_bit = usize::BITS - (num_tile - 1).leading_zeros();
    let i = sort::sort_by_key_u32_u32(
        stream,
        [&idx2tile0, &idx2tile1],
        [&idx2pnt0, &idx2pnt1],
        num_bit,
        &mut ws.sort,
    )?;
    let idx2pnt = if i == 0 { idx2pnt0 } else { idx2pnt1 };
    let (tile2idx, idx2pnt) = ws.output.insert((tile2idx, idx2pnt));
    Ok((tile2idx, idx2pnt))
}

fn views(
    stream: &Stream,
    buffers: &mut [Buffer<u32>; 2],
    n: usize,
) -> anyhow::Result<[MtlVecMut<u32>; 2]> {
    let [a, b] = buffers;
    Ok([a.view(stream, n)?, b.view(stream, n)?])
}
