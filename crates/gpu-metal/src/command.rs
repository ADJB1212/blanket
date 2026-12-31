use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, Weak};

use blanket_gpu::GpuError;
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandAllocator, MTL4CommandBuffer, MTL4CommandEncoder, MTL4CommandQueue,
    MTL4CommitFeedback, MTL4CommitOptions, MTL4ComputeCommandEncoder, MTL4VisibilityOptions, MTLBuffer, MTLCommandBufferStatus,
    MTLComputePipelineState, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions, MTLSize, MTLStages,
};
use rustc_hash::{FxHashMap, FxHashSet};

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(super) type Command = Arc<CommandBuffer>;

const CONTROL_PAGE_BYTES: usize = 4096;
const CONTROL_ALIGNMENT: usize = 16;
const MAX_CACHED_SUBMISSIONS: usize = 16;
const MAX_CACHED_SUBMISSION_BYTES: u64 = 1024 * 1024;
const PENDING_PRUNE_INTERVAL: usize = 64;

// GPU-visible storage is reused only after commit feedback reports completion.
struct Submission {
    buffer: Retained<ProtocolObject<dyn MTL4CommandBuffer>>,
    allocator: Retained<ProtocolObject<dyn MTL4CommandAllocator>>,
    residency: Retained<ProtocolObject<dyn MTLResidencySet>>,
    table: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    controls: Vec<Buffer>,
    control_page: usize,
    control_offset: usize,
    buffers: FxHashMap<usize, Buffer>,
    pipelines: FxHashMap<usize, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    resident: FxHashSet<usize>,
}

impl Submission {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
        let descriptor = MTL4ArgumentTableDescriptor::new();
        descriptor.setMaxBufferBindCount(6);
        descriptor.setInitializeBindings(true);
        Some(Self {
            buffer: device.newCommandBuffer()?,
            allocator: device.newCommandAllocator()?,
            residency: device.newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()).ok()?,
            table: device.newArgumentTableWithDescriptor_error(&descriptor).ok()?,
            controls: Vec::new(),
            control_page: 0,
            control_offset: 0,
            buffers: FxHashMap::default(),
            pipelines: FxHashMap::default(),
            resident: FxHashSet::default(),
        })
    }

    fn make_resident(&mut self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        if self.resident.insert(std::ptr::from_ref(buffer) as usize) {
            self.residency.addAllocation(ProtocolObject::from_ref(buffer));
        }
    }

    fn retain_buffer(&mut self, buffer: &ProtocolObject<dyn MTLBuffer>) {
        self.make_resident(buffer);
        self.buffers.entry(std::ptr::from_ref(buffer) as usize).or_insert_with(|| {
            // SAFETY: Encoding callers provide a live buffer.
            unsafe { Retained::retain(std::ptr::from_ref(buffer).cast_mut()) }.unwrap()
        });
    }

    /// # Safety
    /// `bytes` must be readable for `len` bytes and not overlap the control pages.
    /// The device must own this submission's resources.
    unsafe fn copy_controls(&mut self, device: &ProtocolObject<dyn MTLDevice>, bytes: NonNull<std::ffi::c_void>, len: usize) -> Option<u64> {
        let size = len.checked_add(CONTROL_ALIGNMENT - 1)? / CONTROL_ALIGNMENT * CONTROL_ALIGNMENT;
        while self.controls.get(self.control_page).is_some_and(|page| size > page.length().saturating_sub(self.control_offset)) {
            self.control_page += 1;
            self.control_offset = 0;
        }
        if self.control_page == self.controls.len() {
            self.controls.push(device.newBufferWithLength_options(CONTROL_PAGE_BYTES.max(size), MTLResourceOptions::StorageModeShared)?);
        }
        let page = self.controls[self.control_page].clone();
        let offset = self.control_offset;
        if size > page.length() {
            return None;
        }
        // SAFETY: Each control slice owns a distinct aligned range until GPU completion.
        unsafe { std::ptr::copy_nonoverlapping(bytes.cast::<u8>().as_ptr(), page.contents().cast::<u8>().as_ptr().add(offset), len) };
        self.control_offset += size;
        self.make_resident(&page);
        Some(page.gpuAddress() + offset as u64)
    }

    fn recycle(&mut self) {
        self.residency.removeAllAllocations();
        self.residency.commit();
        self.buffers.clear();
        self.pipelines.clear();
        self.resident.clear();
        self.control_page = 0;
        self.control_offset = 0;
        self.allocator.reset();
    }

    fn cached_bytes(&self) -> u64 {
        self.controls.iter().fold(self.allocator.allocatedSize(), |bytes, page| bytes.saturating_add(page.length() as u64))
    }
}

// Completion records remain independent when their Metal storage is recycled.
// A command settles only after its own feedback and all of its inputs, so an
// upstream failure reaches every image computed from the failed output.
struct Completion {
    status: MTLCommandBufferStatus,
    error: Option<GpuError>,
    done: bool,
    unsettled_inputs: usize,
    dependents: Vec<Command>,
}

impl Completion {
    fn settled(&self) -> bool {
        matches!(self.status, MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }
}

#[derive(Default)]
struct QueueState {
    pending: Mutex<Vec<Weak<CommandBuffer>>>,
    // Finished commands may be dropped before wait_idle can inspect them.
    failure: Mutex<Option<GpuError>>,
    storage: Mutex<Vec<Submission>>,
}

// SAFETY: Submission storage is exclusively owned while encoding or cached under a lock.
unsafe impl Send for Submission {}

pub(super) struct Queue {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    state: Arc<QueueState>,
}

pub(super) struct CommandBuffer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTL4CommandQueue>>,
    submission: Mutex<Option<Submission>>,
    completion: Mutex<Completion>,
    completed: Condvar,
    state: Arc<QueueState>,
}

// SAFETY: Encoding is private to one caller; submitted resources survive through feedback.
unsafe impl Send for CommandBuffer {}
// SAFETY: Submission mutation is locked; shared completion queries use a separate lock.
unsafe impl Sync for CommandBuffer {}

pub(super) struct Encoder {
    encoder: Retained<ProtocolObject<dyn MTL4ComputeCommandEncoder>>,
    command: Command,
}

impl Queue {
    pub(super) fn new(device: &Retained<ProtocolObject<dyn MTLDevice>>) -> Result<Self, GpuError> {
        let queue = device.newMTL4CommandQueue().ok_or_else(|| GpuError::allocation("cannot allocate Metal 4 command queue"))?;
        Ok(Self { device: device.clone(), queue, state: Arc::default() })
    }

    pub(super) fn command_buffer(&self) -> Option<Command> {
        let cached = self.state.storage.lock().unwrap_or_else(|error| error.into_inner()).pop();
        let submission = cached.or_else(|| Submission::new(&self.device))?;
        submission.buffer.beginCommandBufferWithAllocator(&submission.allocator);
        submission.buffer.useResidencySet(&submission.residency);
        for slot in 0..6 {
            // SAFETY: Slots 0 through 5 are valid for the six-entry argument table; zero unbinds each slot.
            unsafe { submission.table.setAddress_atIndex(0, slot) };
        }
        Some(Arc::new(CommandBuffer {
            device: self.device.clone(),
            queue: self.queue.clone(),
            submission: Mutex::new(Some(submission)),
            completion: Mutex::new(Completion {
                status: MTLCommandBufferStatus::NotEnqueued,
                error: None,
                done: false,
                unsettled_inputs: 0,
                dependents: Vec::new(),
            }),
            completed: Condvar::new(),
            state: Arc::clone(&self.state),
        }))
    }

    /// Wait for submitted work and report the first execution failure since the last call.
    pub(super) fn wait_idle(&self) -> Result<(), GpuError> {
        let commands: Vec<_> = self.state.pending.lock().unwrap_or_else(|error| error.into_inner()).iter().filter_map(Weak::upgrade).collect();
        for command in commands {
            command.wait_until_completed();
        }
        self.state.failure.lock().unwrap_or_else(|error| error.into_inner()).take().map_or(Ok(()), Err)
    }
}

impl CommandBuffer {
    pub(super) fn compute_encoder(self: &Arc<Self>) -> Option<Encoder> {
        let submission = self.submission.lock().unwrap_or_else(|error| error.into_inner());
        let storage = submission.as_ref()?;
        let encoder = storage.buffer.computeCommandEncoder()?;
        encoder.setArgumentTable(Some(&storage.table));
        encoder.barrierAfterQueueStages_beforeStages_visibilityOptions(
            MTLStages::Dispatch | MTLStages::Blit,
            MTLStages::Dispatch | MTLStages::Blit,
            MTL4VisibilityOptions::Device,
        );
        drop(submission);
        Some(Encoder { encoder, command: Arc::clone(self) })
    }

    pub(super) fn status(&self) -> MTLCommandBufferStatus {
        self.completion.lock().unwrap_or_else(|error| error.into_inner()).status
    }

    pub(super) fn error(&self) -> Option<GpuError> {
        self.completion.lock().unwrap_or_else(|error| error.into_inner()).error.clone()
    }

    /// Inherit the failure of a submitted command whose output this one reads.
    /// Call before `commit`; a source that already failed makes `commit` fail.
    pub(super) fn depend_on(self: &Arc<Self>, source: &Command) {
        self.completion.lock().unwrap_or_else(|error| error.into_inner()).unsettled_inputs += 1;
        let mut upstream = source.completion.lock().unwrap_or_else(|error| error.into_inner());
        if upstream.settled() {
            let error = upstream.error.clone();
            drop(upstream);
            self.settle(error, false);
        } else {
            upstream.dependents.push(Arc::clone(self));
        }
    }

    pub(super) fn commit(self: &Arc<Self>) -> Result<(), GpuError> {
        let mut completion = self.completion.lock().unwrap_or_else(|error| error.into_inner());
        assert_eq!(completion.status, MTLCommandBufferStatus::NotEnqueued);
        completion.status = MTLCommandBufferStatus::Committed;
        drop(completion);
        let mut pending = self.state.pending.lock().unwrap_or_else(|error| error.into_inner());
        if pending.len().is_multiple_of(PENDING_PRUNE_INTERVAL) {
            pending.retain(|command| command.upgrade().is_some_and(|command| command.status() == MTLCommandBufferStatus::Committed));
        }
        pending.push(Arc::downgrade(self));
        drop(pending);
        let submission = self.submission.lock().unwrap_or_else(|error| error.into_inner());
        let storage = submission.as_ref().expect("command storage must exist until completion");
        storage.residency.commit();
        storage.buffer.endCommandBuffer();
        if let Some(error) = self.error() {
            drop(submission);
            self.complete(Some(error.clone()));
            return Err(error);
        }
        let command = Arc::clone(self);
        let feedback = RcBlock::new(move |feedback: NonNull<ProtocolObject<dyn MTL4CommitFeedback>>| {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: Metal owns the feedback object for the duration of this callback.
                let error = unsafe { feedback.as_ref() }.error().map(super::metal_error);
                command.finish(error);
            }));
            if result.is_err() {
                command.settle(Some(GpuError::execution("Metal completion callback panicked")), true);
            }
        });
        let options = MTL4CommitOptions::new();
        let mut buffer = NonNull::from(&*storage.buffer);
        // SAFETY: the single buffer pointer and feedback block stay live through commit;
        // the locked submission retains GPU resources even if feedback arrives earlier.
        unsafe {
            options.addFeedbackHandler((&raw const *feedback).cast_mut());
            self.queue.commit_count_options(NonNull::from(&mut buffer), 1, &options);
        }
        drop(submission);
        Ok(())
    }

    fn finish(self: &Arc<Self>, error: Option<GpuError>) {
        if let Some(error) = &error {
            self.state.failure.lock().unwrap_or_else(|error| error.into_inner()).get_or_insert_with(|| error.clone());
        }
        self.complete(error);
    }

    fn complete(self: &Arc<Self>, error: Option<GpuError>) {
        let storage = self.submission.lock().unwrap_or_else(|error| error.into_inner()).take();
        if let Some(mut storage) = storage {
            storage.recycle();
            if storage.cached_bytes() <= MAX_CACHED_SUBMISSION_BYTES {
                let mut cache = self.state.storage.lock().unwrap_or_else(|error| error.into_inner());
                if cache.len() < MAX_CACHED_SUBMISSIONS {
                    cache.push(storage);
                }
                drop(cache);
            }
        }
        self.settle(error, true);
    }

    /// Record this command's own result or one input's result, then notify dependents.
    fn settle(self: &Arc<Self>, error: Option<GpuError>, own: bool) {
        // Iterate because dependency chains can be arbitrarily long.
        let mut work = vec![(Arc::clone(self), error, own)];
        while let Some((command, error, own)) = work.pop() {
            let mut completion = command.completion.lock().unwrap_or_else(|error| error.into_inner());
            if let Some(error) = error {
                completion.error.get_or_insert(error);
            }
            if own {
                completion.done = true;
            } else {
                completion.unsettled_inputs -= 1;
            }
            if completion.done && completion.unsettled_inputs == 0 {
                completion.status = if completion.error.is_some() { MTLCommandBufferStatus::Error } else { MTLCommandBufferStatus::Completed };
                let dependents = std::mem::take(&mut completion.dependents);
                work.extend(dependents.into_iter().map(|dependent| (dependent, completion.error.clone(), false)));
                drop(completion);
                command.completed.notify_all();
            }
        }
    }

    fn encoding_error(&self, error: GpuError) {
        self.completion.lock().unwrap_or_else(|error| error.into_inner()).error.get_or_insert(error);
    }

    pub(super) fn wait_until_completed(&self) {
        let mut completion = self.completion.lock().unwrap_or_else(|error| error.into_inner());
        while !completion.settled() {
            completion = self.completed.wait(completion).unwrap_or_else(|error| error.into_inner());
        }
        drop(completion);
    }
}

impl Encoder {
    pub(super) fn set_pipeline(&self, pipeline: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.encoder.setComputePipelineState(pipeline);
        let mut submission = self.command.submission.lock().unwrap_or_else(|error| error.into_inner());
        submission.as_mut().unwrap().pipelines.entry(std::ptr::from_ref(pipeline) as usize).or_insert_with(|| {
            // SAFETY: The pipeline belongs to the context and remains live during encoding.
            unsafe { Retained::retain(std::ptr::from_ref(pipeline).cast_mut()) }.unwrap()
        });
        drop(submission);
    }

    /// # Safety
    /// `slot` must be below six and the buffer must belong to this command's device.
    /// Every shader access must fit the bound range. External writes must be ordered
    /// before submission; sources must not be modified during execution.
    pub(super) unsafe fn set_buffer(&self, buffer: Option<&ProtocolObject<dyn MTLBuffer>>, offset: usize, slot: usize) {
        let mut submission = self.command.submission.lock().unwrap_or_else(|error| error.into_inner());
        let storage = submission.as_mut().unwrap();
        let address = buffer.map_or(0, |buffer| {
            storage.retain_buffer(buffer);
            buffer.gpuAddress() + offset as u64
        });
        // SAFETY: The caller guarantees a valid slot and range; the locked submission retains the buffer.
        unsafe { storage.table.setAddress_atIndex(address, slot) };
        drop(submission);
    }

    /// # Safety
    /// `slot` must be below six. `bytes` must be readable for `len` bytes, with a
    /// layout and length covering every shader access. The data is copied now.
    pub(super) unsafe fn set_bytes(&self, bytes: NonNull<std::ffi::c_void>, len: usize, slot: usize) {
        let mut submission = self.command.submission.lock().unwrap_or_else(|error| error.into_inner());
        let storage = submission.as_mut().unwrap();
        // SAFETY: The encoding caller supplies a readable slice of the stated length.
        if let Some(address) = unsafe { storage.copy_controls(&self.command.device, bytes, len) } {
            // SAFETY: The caller guarantees a valid slot and range; the locked submission retains the buffer.
            unsafe { storage.table.setAddress_atIndex(address, slot) };
        } else {
            self.command.encoding_error(GpuError::allocation("cannot allocate Metal 4 control storage"));
        }
        drop(submission);
    }

    fn barrier(&self) {
        let stages = MTLStages::Dispatch | MTLStages::Blit;
        self.encoder.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(stages, stages, MTL4VisibilityOptions::Device);
    }

    pub(super) fn dispatch_threads(&self, grid: MTLSize, group: MTLSize) {
        if self.command.error().is_none() {
            self.encoder.dispatchThreads_threadsPerThreadgroup(grid, group);
            self.barrier();
        }
    }

    pub(super) fn dispatch_threadgroups(&self, grid: MTLSize, group: MTLSize) {
        if self.command.error().is_none() {
            self.encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, group);
            self.barrier();
        }
    }

    /// # Safety
    /// Both buffers must belong to this command's device. The ranges must be
    /// in bounds, nonoverlapping, and ordered against other GPU/CPU accesses.
    pub(super) unsafe fn copy_buffer(
        &self, source: &ProtocolObject<dyn MTLBuffer>, source_offset: usize, destination: &ProtocolObject<dyn MTLBuffer>, destination_offset: usize,
        len: usize,
    ) {
        let mut submission = self.command.submission.lock().unwrap_or_else(|error| error.into_inner());
        let storage = submission.as_mut().unwrap();
        storage.retain_buffer(source);
        storage.retain_buffer(destination);
        drop(submission);
        // SAFETY: The caller validates ranges, devices, and access ordering; storage retains both buffers.
        unsafe {
            self.encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(source, source_offset, destination, destination_offset, len)
        };
        self.barrier();
    }

    pub(super) fn end_encoding(&self) {
        self.encoder.endEncoding();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_returns_encoding_errors_and_finishes_the_command() {
        let Some(context) = super::super::test_context() else { return };
        let command = context.queue.command_buffer().unwrap();
        command.encoding_error(GpuError::allocation("control allocation failed"));
        assert_eq!(command.commit().unwrap_err().kind(), blanket_gpu::GpuErrorKind::Allocation);
        command.wait_until_completed();
        assert_eq!(command.status(), MTLCommandBufferStatus::Error);
    }

    #[test]
    fn upstream_failures_reach_transitive_dependents_and_wait_idle() {
        let Some(context) = super::super::test_context() else { return };
        let new = || context.queue.command_buffer().unwrap();
        // Leave the source unsubmitted so its feedback can be simulated after its readers finish.
        let (source, middle, last, independent) = (new(), new(), new(), new());
        middle.depend_on(&source);
        middle.commit().unwrap();
        last.depend_on(&middle);
        last.depend_on(&source);
        last.commit().unwrap();
        independent.commit().unwrap();
        independent.wait_until_completed();
        assert_eq!(last.status(), MTLCommandBufferStatus::Committed);
        source.finish(Some(GpuError::execution("device fault")));
        for command in [&middle, &last] {
            command.wait_until_completed();
            assert_eq!(command.status(), MTLCommandBufferStatus::Error);
            assert_eq!(command.error().unwrap().to_string(), "device fault");
        }
        assert_eq!(independent.status(), MTLCommandBufferStatus::Completed);
        let late = new();
        late.depend_on(&last);
        assert_eq!(late.commit().unwrap_err().to_string(), "device fault");
        drop((source, middle, last, late));
        assert_eq!(context.queue.wait_idle().unwrap_err().to_string(), "device fault");
        context.queue.wait_idle().unwrap();
    }

    #[test]
    fn completed_submission_storage_is_reused_without_changing_completion_records() {
        let Some(context) = super::super::test_context() else { return };
        let command = context.queue.command_buffer().unwrap();
        let identity = {
            let submission = command.submission.lock().unwrap();
            let storage = submission.as_ref().unwrap();
            let identity = (Retained::as_ptr(&storage.buffer), Retained::as_ptr(&storage.allocator), Retained::as_ptr(&storage.table));
            drop(submission);
            identity
        };
        command.commit().unwrap();
        command.wait_until_completed();
        let next = context.queue.command_buffer().unwrap();
        {
            let submission = next.submission.lock().unwrap();
            let storage = submission.as_ref().unwrap();
            assert_eq!(identity, (Retained::as_ptr(&storage.buffer), Retained::as_ptr(&storage.allocator), Retained::as_ptr(&storage.table)));
            drop(submission);
        }
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
        assert_eq!(next.status(), MTLCommandBufferStatus::NotEnqueued);
        next.commit().unwrap();
        next.wait_until_completed();
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    }

    #[test]
    fn submission_cache_is_bounded_and_drops_oversized_control_pages() {
        let Some(context) = super::super::test_context() else { return };
        let commands: Vec<_> = (0..MAX_CACHED_SUBMISSIONS + 3).map(|_| context.queue.command_buffer().unwrap()).collect();
        for command in &commands {
            command.commit().unwrap();
        }
        for command in commands {
            command.wait_until_completed();
        }
        assert_eq!(context.queue.state.storage.lock().unwrap().len(), MAX_CACHED_SUBMISSIONS);
        context.queue.state.storage.lock().unwrap().clear();
        let command = context.queue.command_buffer().unwrap();
        let encoder = command.compute_encoder().unwrap();
        let controls = vec![0u8; MAX_CACHED_SUBMISSION_BYTES as usize + CONTROL_ALIGNMENT];
        // SAFETY: The live byte slice covers the copied controls and slot 3 is valid.
        unsafe { encoder.set_bytes(NonNull::from(controls.as_slice()).cast(), controls.len(), 3) };
        encoder.end_encoding();
        command.commit().unwrap();
        command.wait_until_completed();
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
        assert!(context.queue.state.storage.lock().unwrap().is_empty());
    }
}
