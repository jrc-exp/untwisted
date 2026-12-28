//! Cycle-level and OS-thread-tick profiling primitives (matching hunter_core's hc-lab methodology).

/// Read Windows `QueryThreadCycleTime` ticks for the current thread.
#[cfg(windows)]
pub fn thread_cycle_ticks() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn QueryThreadCycleTime(handle: *mut std::ffi::c_void, ticks: *mut u64) -> i32;
    }
    let mut ticks = 0u64;
    unsafe {
        QueryThreadCycleTime(GetCurrentThread(), &mut ticks);
    }
    ticks
}

#[cfg(not(windows))]
pub fn thread_cycle_ticks() -> u64 {
    0
}

/// Serializing hardware timestamp counter (`RDTSCP`) for sub-microsecond kernel profiling.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn rdtscp() -> u64 {
    let mut aux = 0u32;
    unsafe { std::arch::x86_64::__rdtscp(&mut aux) }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn rdtscp() -> u64 {
    0
}

/// Pin current thread to a specific logical CPU core on Windows to prevent migration during cycle profiling.
#[cfg(windows)]
pub fn pin_to_core(core_id: usize) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadAffinityMask(thread: *mut std::ffi::c_void, mask: usize) -> usize;
    }
    if core_id >= 64 {
        return false;
    }
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << core_id) != 0 }
}

#[cfg(not(windows))]
pub fn pin_to_core(_core_id: usize) -> bool {
    false
}
