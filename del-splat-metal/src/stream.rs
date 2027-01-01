use crate::{mtlvec::Scalar, MtlVec};
use anyhow::{anyhow, ensure, Context};
use objc2::{
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLSize,
};
use std::{collections::HashMap, ptr::NonNull};

type Device = ProtocolObject<dyn MTLDevice>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

// necessary for `MTLCreateSystemDefaultDevice`
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

/// macOS aborts a command buffer that occupies the GPU for several seconds,
/// so submit the kernels after this number of launches
const MAX_LAUNCH_PER_COMMAND_BUFFER: usize = 64;

/// The kernels run in the order of the launch on the default device.
/// The functions return before the kernels finish. Use [`Stream::synchronize`] to wait for them
pub struct Stream {
    device: Retained<Device>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    active: Option<Active>,
    submitted: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    pipelines: HashMap<(&'static str, &'static str), Pipeline>,
}

struct Active {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    num_launch: usize,
}

/// number of the threads for [`Stream::launch_groups`]
pub(crate) struct Groups<'a> {
    /// number of the thread groups
    pub grid: (usize, usize),
    /// number of the threads in a group
    pub size: (usize, usize),
    /// bytes of the arrays in the thread group memory. This should be a multiple of 16
    pub memory: &'a [usize],
}

impl Stream {
    pub fn new() -> anyhow::Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let queue = device
            .newCommandQueue()
            .context("failed to create a Metal command queue")?;
        Ok(Self {
            device,
            queue,
            active: None,
            submitted: vec![],
            pipelines: HashMap::new(),
        })
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Wait for all the kernels launched so far
    pub fn synchronize(&mut self) -> anyhow::Result<()> {
        self.submit();
        let mut result = Ok(());
        for c in self.submitted.drain(..) {
            autoreleasepool(|_| {
                c.waitUntilCompleted();
                if c.status() != MTLCommandBufferStatus::Completed && result.is_ok() {
                    let msg = c.error().map(|e| e.localizedDescription().to_string());
                    result = Err(anyhow!(
                        "Metal command buffer failed: {}",
                        msg.unwrap_or_default()
                    ));
                }
            });
        }
        result
    }

    /// Start the launched kernels without waiting for them
    fn submit(&mut self) {
        if let Some(a) = self.active.take() {
            a.encoder.endEncoding();
            a.command_buffer.commit();
            self.submitted.push(a.command_buffer);
        }
    }

    /// Launch a kernel with `num_thread` threads
    /// * `module` - name of the file in the `metal` directory
    /// * `set_args` - set the arguments of the kernel in the order of their buffer indices
    pub(crate) fn launch(
        &mut self,
        module: &'static str,
        kernel: &'static str,
        num_thread: usize,
        set_args: impl FnOnce(&mut Builder),
    ) -> anyhow::Result<()> {
        u32::try_from(num_thread).context("too many threads")?;
        if num_thread == 0 {
            return Ok(());
        }
        self.encode(module, kernel, set_args, |encoder, pipeline| {
            let width = pipeline.maxTotalThreadsPerThreadgroup().min(num_thread);
            encoder.dispatchThreads_threadsPerThreadgroup(
                mtl_size((num_thread, 1)),
                mtl_size((width, 1)),
            );
            Ok(())
        })
    }

    /// Launch a kernel with the thread groups of the specified size
    pub(crate) fn launch_groups(
        &mut self,
        module: &'static str,
        kernel: &'static str,
        groups: Groups,
        set_args: impl FnOnce(&mut Builder),
    ) -> anyhow::Result<()> {
        if groups.grid.0 * groups.grid.1 == 0 {
            return Ok(());
        }
        self.encode(module, kernel, set_args, |encoder, pipeline| {
            let num = groups.size.0 * groups.size.1;
            let num_max = pipeline.maxTotalThreadsPerThreadgroup();
            ensure!(
                num <= num_max,
                "{kernel}: {num} threads in a group exceed the limit {num_max} of this GPU"
            );
            for (i, &num_byte) in groups.memory.iter().enumerate() {
                unsafe { encoder.setThreadgroupMemoryLength_atIndex(num_byte, i) };
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                mtl_size(groups.grid),
                mtl_size(groups.size),
            );
            Ok(())
        })
    }

    fn encode(
        &mut self,
        module: &'static str,
        kernel: &'static str,
        set_args: impl FnOnce(&mut Builder),
        dispatch: impl FnOnce(
            &ProtocolObject<dyn MTLComputeCommandEncoder>,
            &ProtocolObject<dyn MTLComputePipelineState>,
        ) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        autoreleasepool(|_| {
            let pipeline = self.pipeline(module, kernel)?;
            let active = self.active()?;
            let encoder = &active.encoder;
            encoder.setComputePipelineState(&pipeline);
            set_args(&mut Builder { encoder, i_arg: 0 });
            dispatch(encoder, &pipeline)?;
            // the next kernel reads the output of this one
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            active.num_launch += 1;
            if active.num_launch == MAX_LAUNCH_PER_COMMAND_BUFFER {
                self.submit();
            }
            Ok(())
        })
    }

    fn active(&mut self) -> anyhow::Result<&mut Active> {
        if self.active.is_none() {
            // the command buffer retains the arrays until the kernels finish
            let command_buffer = self
                .queue
                .commandBuffer()
                .context("failed to create a Metal command buffer")?;
            let encoder = command_buffer
                .computeCommandEncoder()
                .context("failed to create a Metal command encoder")?;
            self.active = Some(Active {
                command_buffer,
                encoder,
                num_launch: 0,
            });
        }
        self.active.as_mut().context("no command encoder")
    }

    /// Compile all the kernels in the module at the first call
    fn pipeline(&mut self, module: &'static str, kernel: &'static str) -> anyhow::Result<Pipeline> {
        if let Some(pipeline) = self.pipelines.get(&(module, kernel)) {
            return Ok(pipeline.clone());
        }
        let source = crate::kernels::get(module)
            .with_context(|| format!("missing kernel file: {module}"))?;
        let options = MTLCompileOptions::new();
        // the kernels detect NaN by the comparison, which the fast math removes.
        // The new API `mathMode` needs macOS 15
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = self
            .device
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|e| anyhow!("{module}.metal: {}", e.localizedDescription()))?;
        let function = library
            .newFunctionWithName(&NSString::from_str(kernel))
            .with_context(|| format!("missing kernel: {kernel} in {module}.metal"))?;
        let pipeline = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("{kernel}: {}", e.localizedDescription()))?;
        self.pipelines.insert((module, kernel), pipeline.clone());
        Ok(pipeline)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // Metal aborts the process if an encoder is released before the end of the encoding
        self.submit();
    }
}

fn mtl_size((width, height): (usize, usize)) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

/// Set the arguments of a kernel from the buffer index 0
pub(crate) struct Builder<'a> {
    encoder: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
    i_arg: usize,
}

impl Builder<'_> {
    pub(crate) fn arg_vec<T: Scalar>(&mut self, v: &MtlVec<T>) {
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(v.buffer(), 0, self.i_arg);
        }
        self.i_arg += 1;
    }

    pub(crate) fn arg_u32(&mut self, v: u32) {
        self.arg_array(&[v]);
    }

    /// constant array in the kernel
    pub(crate) fn arg_array<T: Scalar, const N: usize>(&mut self, v: &[T; N]) {
        // the values are copied in this function
        unsafe {
            self.encoder.setBytes_length_atIndex(
                NonNull::from(v).cast(),
                size_of_val(v),
                self.i_arg,
            );
        }
        self.i_arg += 1;
    }
}

#[test]
fn error_is_returned() {
    let mut stream = Stream::new().unwrap();
    let v = crate::MtlVecMut::<u32>::zeros(&stream, 4).unwrap();
    v.fill(&mut stream, 3).unwrap();
    // the encoder is open when the second launch fails
    let e = stream
        .launch("array1d", "no_such_kernel", 1, |_| {})
        .unwrap_err();
    assert!(e.to_string().contains("no_such_kernel"));
    assert_eq!(v.copy_to_host(&mut stream).unwrap(), [3; 4]);
}
