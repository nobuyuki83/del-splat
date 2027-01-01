#include <metal_stdlib>
using namespace metal;

/// Number of the threads in a group, which process the same number of the elements.
/// This should be the same as the one in "scan.rs"
constant uint GROUP_SIZE = 256;

/// number of the values of the digit for the radix sort. This should be consistent with `NUM_BIT` in "sort.rs"
constant uint NUM_DIGIT = 16;

kernel void fill(
    device uint* out [[buffer(0)]],
    constant uint& value [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    out[i] = value;
}

// In the kernels below, the element of a thread is `i_simd * num_lane + lane` in the group, because the prefix sum
// in a SIMD group is in the order of `lane`. The SIMD groups are full, because GROUP_SIZE is a multiple of their size

/// sum of the elements for each group
kernel void reduce(
    device const uint* in [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    device uint* group2sum [[buffer(2)]],
    threadgroup uint* simd2sum [[threadgroup(0)]],
    uint i_group [[threadgroup_position_in_grid]],
    uint i_simd [[simdgroup_index_in_threadgroup]],
    uint num_simd [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint num_lane [[threads_per_simdgroup]])
{
    const uint i = i_group * GROUP_SIZE + i_simd * num_lane + lane;
    const uint sum = simd_sum(i < n ? in[i] : 0);
    if( lane == 0 ){ simd2sum[i_simd] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if( i_simd == 0 && lane == 0 ){
        uint res = 0;
        for(uint k=0;k<num_simd;++k){ res += simd2sum[k]; }
        group2sum[i_group] = res;
    }
}

/// exclusive prefix sum. `group2offset` is the sum of the elements before each group
kernel void scan(
    device const uint* in [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    device const uint* group2offset [[buffer(2)]],
    device uint* out [[buffer(3)]],
    threadgroup uint* simd2sum [[threadgroup(0)]],
    uint i_group [[threadgroup_position_in_grid]],
    uint i_simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint num_lane [[threads_per_simdgroup]])
{
    const uint i = i_group * GROUP_SIZE + i_simd * num_lane + lane;
    const uint v = i < n ? in[i] : 0;
    uint res = simd_prefix_exclusive_sum(v);
    if( lane == num_lane - 1 ){ simd2sum[i_simd] = res + v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<i_simd;++k){ res += simd2sum[k]; }
    if( i < n ){ out[i] = group2offset[i_group] + res; }
}

struct RadixParam {
    uint n;
    uint shift; // the first bit of the digit
    uint num_group;
};

/// Number of the elements for each digit and group.
/// The prefix sum of this is where to write the elements, because the digit comes first in the index
kernel void radix_histogram(
    device const uint* keys [[buffer(0)]],
    constant RadixParam& param [[buffer(1)]],
    device uint* histogram [[buffer(2)]],
    threadgroup atomic_uint* digit2cnt [[threadgroup(0)]],
    uint i_group [[threadgroup_position_in_grid]],
    uint i_thread [[thread_index_in_threadgroup]])
{
    if( i_thread < NUM_DIGIT ){ atomic_store_explicit(digit2cnt + i_thread, 0, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = i_group * GROUP_SIZE + i_thread;
    if( i < param.n ){
        const uint digit = (keys[i] >> param.shift) % NUM_DIGIT;
        atomic_fetch_add_explicit(digit2cnt + digit, 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if( i_thread < NUM_DIGIT ){
        histogram[i_thread * param.num_group + i_group] = atomic_load_explicit(digit2cnt + i_thread, memory_order_relaxed);
    }
}

/// `histogram`: exclusive prefix sum of the output of `radix_histogram`
kernel void radix_scatter(
    device const uint* keys [[buffer(0)]],
    device const uint* vals [[buffer(1)]],
    constant RadixParam& param [[buffer(2)]],
    device const uint* histogram [[buffer(3)]],
    device uint* keys_out [[buffer(4)]],
    device uint* vals_out [[buffer(5)]],
    threadgroup uint4* simd2cnt [[threadgroup(0)]],
    uint i_group [[threadgroup_position_in_grid]],
    uint i_simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint num_lane [[threads_per_simdgroup]])
{
    const uint i = i_group * GROUP_SIZE + i_simd * num_lane + lane;
    const bool is_valid = i < param.n;
    const uint key = is_valid ? keys[i] : 0;
    const uint digit = (key >> param.shift) % NUM_DIGIT;
    // Counters of 8 bits for the 16 digits. These do not overflow, because the elements
    // before this one in the group are less than 256
    uint4 one = 0;
    if( is_valid ){ one[digit / 4] = 1u << (digit % 4 * 8); }
    uint4 cnt = simd_prefix_exclusive_sum(one);
    if( lane == num_lane - 1 ){ simd2cnt[i_simd] = cnt + one; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<i_simd;++k){ cnt += simd2cnt[k]; }
    if( !is_valid ){ return; }
    const uint rank = (cnt[digit / 4] >> (digit % 4 * 8)) & 0xff;
    const uint j = histogram[digit * param.num_group + i_group] + rank;
    keys_out[j] = key;
    vals_out[j] = vals[i];
}
