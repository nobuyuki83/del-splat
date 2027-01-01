use crate::Stream;
use anyhow::Context;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};
use std::{marker::PhantomData, ops::Deref, ptr::NonNull};

type Buffer = ProtocolObject<dyn MTLBuffer>;

/// Types that are valid for any bits, and have the same layout in the kernels
pub trait Scalar: Copy + private::Sealed {}
impl Scalar for f32 {}
impl Scalar for u32 {}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u32 {}
}

/// Read-only array of `T` in the memory shared by the CPU and the GPU
pub struct MtlVec<T> {
    /// `None` only if the array is empty
    buffer: Option<Retained<Buffer>>,
    /// number of elements
    pub n: usize,
    phantom: PhantomData<T>,
}

/// Array of `T` that is written by a kernel
pub struct MtlVecMut<T>(MtlVec<T>);

impl<T> Deref for MtlVecMut<T> {
    type Target = MtlVec<T>;
    fn deref(&self) -> &MtlVec<T> {
        &self.0
    }
}

impl<T: Scalar> MtlVec<T> {
    /// New array that has a copy of `slice`
    pub fn from_slice(stream: &Stream, slice: &[T]) -> anyhow::Result<Self> {
        if slice.is_empty() {
            return Ok(Self::from_buffer(None, 0));
        }
        // the buffer copies the bytes during the call
        let buffer = unsafe {
            stream.device().newBufferWithBytes_length_options(
                NonNull::from(slice).cast(),
                size_of_val(slice),
                MTLResourceOptions::StorageModeShared,
            )
        };
        Ok(Self::from_buffer(
            Some(buffer.context("failed to allocate a Metal buffer")?),
            slice.len(),
        ))
    }

    /// Wait for all the kernels in `stream`, and copy the array to the host.
    /// `stream` should be the one where the kernels write this array
    pub fn copy_to_host(&self, stream: &mut Stream) -> anyhow::Result<Vec<T>> {
        stream.synchronize()?;
        Ok(self.as_slice().to_vec())
    }

    /// The kernels that write this array should be finished
    pub(crate) fn as_slice(&self) -> &[T] {
        match &self.buffer {
            // the buffer is in the shared memory and has at least `n` elements
            Some(b) => unsafe {
                std::slice::from_raw_parts(b.contents().as_ptr() as *const T, self.n)
            },
            None => &[],
        }
    }

    fn from_buffer(buffer: Option<Retained<Buffer>>, n: usize) -> Self {
        Self {
            buffer,
            n,
            phantom: PhantomData,
        }
    }

    pub(crate) fn buffer(&self) -> Option<&Buffer> {
        self.buffer.as_deref()
    }
}

impl<T: Scalar> MtlVecMut<T> {
    /// New array filled with zero
    pub fn zeros(stream: &Stream, n: usize) -> anyhow::Result<Self> {
        if n == 0 {
            return Ok(Self(MtlVec::from_buffer(None, 0)));
        }
        let num_byte = n.checked_mul(size_of::<T>()).context("too large array")?;
        // Metal clears the new buffer
        let buffer = stream
            .device()
            .newBufferWithLength_options(num_byte, MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("failed to allocate a Metal buffer of {num_byte} bytes"))?;
        Ok(Self(MtlVec::from_buffer(Some(buffer), n)))
    }

    /// New array that has a copy of `slice`
    pub fn from_slice(stream: &Stream, slice: &[T]) -> anyhow::Result<Self> {
        Ok(Self(MtlVec::from_slice(stream, slice)?))
    }

    /// Put the kernel that fills the array with `value` in the stream
    pub fn fill(&self, stream: &mut Stream, value: T) -> anyhow::Result<()> {
        // all the scalars have 32 bits
        let bits: u32 = unsafe { std::mem::transmute_copy(&value) };
        stream.launch("array1d", "fill", self.n, |b| {
            b.arg_vec(self);
            b.arg_u32(bits);
        })
    }

    /// The first `n` elements of the same memory
    fn view(&self, n: usize) -> Self {
        assert!(n <= self.n);
        Self(MtlVec::from_buffer(self.0.buffer.clone(), n))
    }
}

/// Memory that grows when necessary. Keep it over the frames, because the allocation takes time
pub(crate) struct Workspace<T>(Option<MtlVecMut<T>>);

impl<T> Default for Workspace<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: Scalar> Workspace<T> {
    /// The returned array refers to the memory of this workspace. The values are not initialized
    pub(crate) fn view(&mut self, stream: &Stream, n: usize) -> anyhow::Result<MtlVecMut<T>> {
        match &self.0 {
            Some(v) if v.n >= n => Ok(v.view(n)),
            _ => {
                // The extra memory avoids the allocation for each frame when the size grows slowly.
                // The old memory is released after the kernels that use it
                let v = MtlVecMut::zeros(stream, n + n / 4)?;
                Ok(self.0.insert(v).view(n))
            }
        }
    }
}
