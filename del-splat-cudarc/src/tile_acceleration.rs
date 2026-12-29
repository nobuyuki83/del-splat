//! list of the splats for each tile, sorted by the depth

use del_cudarc::{cu::CUstream, sort_by_key_cub, CuVec, CuVecMut};

/// device memory that grows when necessary
struct Buffer<T>(Option<CuVecMut<T>>);

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> Buffer<T> {
    /// The returned array refers to the memory of this buffer. The values are not initialized.
    fn view(&mut self, n: usize) -> anyhow::Result<CuVecMut<T>> {
        if self.0.as_ref().is_none_or(|a| a.n < n) {
            self.0 = None; // free the old memory first
            self.0 = Some(CuVecMut::with_capacity(n).map_err(anyhow::Error::msg)?);
        }
        Ok(CuVecMut::from_dptr(self.0.as_ref().unwrap().dptr, n))
    }
}

/// Temporary device memory to make the list of the splats for each tile.
/// Keep it over the frames, because the allocation takes time.
#[derive(Default)]
pub struct Workspace {
    sort: sort_by_key_cub::Workspace,
    tile2cnt: Buffer<u32>,
    pnt2cnt: Buffer<u32>,
    pnt2flag: Buffer<u32>,
    pnt2vis: Buffer<u32>,
    vis2pnt: Buffer<u32>,
    vis2key: Buffer<u32>,
    ord2key: Buffer<u32>,
    ord2pnt: Buffer<u32>,
    ord2cnt: Buffer<u32>,
    ord2idx: Buffer<u32>,
    idx2tile: Buffer<u32>,
    idx2pnt: Buffer<u32>,
    idx2tile_sorted: Buffer<u32>,
}

impl Workspace {
    pub fn new() -> Self {
        Self::default()
    }
}

/// The points outside the image are removed, and the rest are sorted by the depth. The pairs of the tile and the point are written in this order,
/// and then sorted by the tile. The order of the depth is kept in each tile because the sort is stable.
/// This is faster than sorting the pairs by the tile and the depth,
/// because there are much more pairs than the points, and the index of the tile has only a few bits.
///
/// * `kernel` - name of the module and the file that has `count_splat_in_tile` and `fill_index_info`
/// * `pnt2shape` - arguments of these kernels for the shape of the splats
#[allow(clippy::too_many_arguments)]
pub(crate) fn tile2idx_idx2pnt(
    stream: CUstream,
    kernel: (&'static str, &'static str),
    pnt2shape: &[&CuVec<f32>],
    pnt2pixxydepth: &CuVec<f32>,
    tile_shape: (u32, u32),
    tile_size: u32,
    ws: &mut Workspace,
) -> anyhow::Result<(CuVecMut<u32>, CuVecMut<u32>)> {
    use del_cudarc::cumsum::exclusive_scan;
    let msg = anyhow::Error::msg::<String>;
    let num_pnt = pnt2pixxydepth.n / 3;
    let num_tile = (tile_shape.0 * tile_shape.1) as usize;
    let launch = |kernel: (&'static str, &'static str),
                  name: &'static str,
                  num_thread: usize,
                  arrays: &[u64],
                  params: &[u32]|
     -> anyhow::Result<()> {
        let fatbin = del_splat_cuda_kernels::get(kernel.1).unwrap();
        let fnc =
            del_cudarc::cache_func::get_function_cached(kernel.0, fatbin, name).map_err(msg)?;
        let mut builder = del_cudarc::Builder::new(stream);
        // the builder keeps the pointers to the elements of this vector
        builder.vec_u32.reserve(params.len() + 1);
        builder.arg_u32(num_thread as u32);
        arrays.iter().for_each(|&a| builder.arg_dptr(a));
        params.iter().for_each(|&a| builder.arg_u32(a));
        let cfg = del_cudarc::LaunchConfig::from_num_thread_for_max_occupancy(
            num_thread as u32,
            fnc,
            0,
            0,
        )
        .map_err(msg)?;
        builder.launch_kernel(fnc, cfg).map_err(msg)
    };
    let tile_params = [tile_shape.0, tile_shape.1, tile_size];
    let shape: Vec<u64> = pnt2shape.iter().map(|a| a.dptr).collect();
    // number of the splats for each tile, and number of the tiles for each splat
    let tile2cnt = ws.tile2cnt.view(num_tile + 1)?;
    tile2cnt.set_zeros(stream).map_err(msg)?;
    let pnt2cnt = ws.pnt2cnt.view(num_pnt)?;
    launch(
        kernel,
        "count_splat_in_tile",
        num_pnt,
        &[&shape[..], &[tile2cnt.dptr, pnt2cnt.dptr]].concat(),
        &tile_params,
    )?;
    let tile2idx = CuVecMut::<u32>::with_capacity(num_tile + 1).map_err(msg)?;
    exclusive_scan(stream, &tile2cnt, &tile2idx);
    // list the points on the image
    let kernel_tile = ("del_splat::tile_acceleration", "tile_acceleration");
    let pnt2flag = ws.pnt2flag.view(num_pnt + 1)?;
    pnt2flag.set_zeros(stream).map_err(msg)?; // the last element should be zero
    launch(
        kernel_tile,
        "pnt2flag_visible",
        num_pnt,
        &[pnt2cnt.dptr, pnt2flag.dptr],
        &[],
    )?;
    let pnt2vis = ws.pnt2vis.view(num_pnt + 1)?;
    exclusive_scan(stream, &pnt2flag, &pnt2vis);
    let num_vis = pnt2vis.last().map_err(msg)? as usize;
    if num_vis == 0 {
        // A device array of the size zero cannot be allocated
        return Ok((tile2idx, CuVecMut::new(0, 0, false)));
    }
    let vis2pnt = ws.vis2pnt.view(num_vis)?;
    let vis2key = ws.vis2key.view(num_vis)?;
    launch(
        kernel_tile,
        "list_visible",
        num_pnt,
        &[
            pnt2pixxydepth.dptr,
            pnt2cnt.dptr,
            pnt2vis.dptr,
            vis2pnt.dptr,
            vis2key.dptr,
        ],
        &[],
    )?;
    // sort the points from back to front
    let ord2pnt = ws.ord2pnt.view(num_vis)?;
    sort_by_key_cub::sort_by_key_u32_u32(
        stream,
        &vis2key,
        &ws.ord2key.view(num_vis)?,
        &vis2pnt,
        &ord2pnt,
        0..32,
        &mut ws.sort,
    )
    .map_err(msg)?;
    // where to write the pairs for each of the sorted points
    let ord2cnt = ws.ord2cnt.view(num_vis + 1)?;
    ord2cnt.set_zeros(stream).map_err(msg)?; // the last element should be zero
    del_cudarc::array1d::permute(
        stream,
        &CuVecMut::from_dptr(ord2cnt.dptr, num_vis),
        &ord2pnt,
        &pnt2cnt,
    );
    let ord2idx = ws.ord2idx.view(num_vis + 1)?;
    exclusive_scan(stream, &ord2cnt, &ord2idx);
    let num_idx = ord2idx.last().map_err(msg)? as usize;
    debug_assert_eq!(num_idx, tile2idx.last().unwrap() as usize);
    let idx2tile = ws.idx2tile.view(num_idx)?;
    let idx2pnt = ws.idx2pnt.view(num_idx)?;
    launch(
        kernel,
        "fill_index_info",
        num_vis,
        &[
            &shape[..],
            &[ord2pnt.dptr, ord2idx.dptr, idx2tile.dptr, idx2pnt.dptr],
        ]
        .concat(),
        &tile_params,
    )?;
    // sort the pairs by the tile
    let idx2pnt_sorted = CuVecMut::<u32>::with_capacity(num_idx).map_err(msg)?;
    let num_bit = usize::BITS - (num_tile - 1).leading_zeros();
    sort_by_key_cub::sort_by_key_u32_u32(
        stream,
        &idx2tile,
        &ws.idx2tile_sorted.view(num_idx)?,
        &idx2pnt,
        &idx2pnt_sorted,
        0..num_bit,
        &mut ws.sort,
    )
    .map_err(msg)?;
    Ok((tile2idx, idx2pnt_sorted))
}
