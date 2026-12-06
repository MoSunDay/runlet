// CUDA driver API types and error codes (no cudart, no nvrtc: dlopen libcuda.so.1 only).

pub const Result = c_int; // CUresult

// Values from cuda.h (CUDA 12.x); keep in sync when adding codes.
pub const result_ok: Result = 0;
pub const result_error_invalid_value: Result = 1;
pub const result_error_out_of_memory: Result = 2;
pub const result_error_not_initialized: Result = 100;
pub const result_error_no_device: Result = 101;
pub const result_error_invalid_device: Result = 102;
pub const result_error_no_binary_for_gpu: Result = 209;
pub const result_error_invalid_ptx: Result = 218;
pub const result_error_jit_compiler_not_found: Result = 221;
pub const result_error_unsupported_ptx_version: Result = 222;
pub const result_error_invalid_handle: Result = 400;
pub const result_error_invalid_source: Result = 300;
pub const result_error_file_not_found: Result = 301;
pub const result_error_shared_object_symbol_not_found: Result = 302;
pub const result_error_shared_object_init_failed: Result = 303;
pub const result_error_not_found: Result = 500;

/// Printable CUDA_ERROR_* name for a CUresult (unknown codes fall back).
pub fn resultName(r: Result) []const u8 {
    return switch (r) {
        result_ok => "CUDA_SUCCESS",
        result_error_invalid_value => "CUDA_ERROR_INVALID_VALUE",
        result_error_out_of_memory => "CUDA_ERROR_OUT_OF_MEMORY",
        result_error_not_initialized => "CUDA_ERROR_NOT_INITIALIZED",
        result_error_no_device => "CUDA_ERROR_NO_DEVICE",
        result_error_invalid_device => "CUDA_ERROR_INVALID_DEVICE",
        result_error_no_binary_for_gpu => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        result_error_invalid_ptx => "CUDA_ERROR_INVALID_PTX",
        result_error_jit_compiler_not_found => "CUDA_ERROR_JIT_COMPILER_NOT_FOUND",
        result_error_unsupported_ptx_version => "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
        result_error_invalid_handle => "CUDA_ERROR_INVALID_HANDLE",
        result_error_invalid_source => "CUDA_ERROR_INVALID_SOURCE",
        result_error_file_not_found => "CUDA_ERROR_FILE_NOT_FOUND",
        result_error_shared_object_symbol_not_found => "CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND",
        result_error_shared_object_init_failed => "CUDA_ERROR_SHARED_OBJECT_INIT_FAILED",
        result_error_not_found => "CUDA_ERROR_NOT_FOUND",
        else => "CUDA_ERROR_UNKNOWN",
    };
}

pub const Device = c_int;
pub const Context = *opaque {};
pub const Module = *opaque {};
pub const Function = *opaque {};
pub const Stream = *opaque {};
pub const DevicePtr = usize;

pub const MemcpyKind = c_int;
pub const memcpy_host_to_device: MemcpyKind = 1;
pub const memcpy_device_to_host: MemcpyKind = 2;

// CUdevice_attribute subset used by runlet
pub const attr_compute_capability_major: c_int = 75;
pub const attr_compute_capability_minor: c_int = 76;
pub const attr_max_shared_memory_per_block: c_int = 8;
pub const attr_warp_size: c_int = 10;
pub const attr_max_threads_per_block: c_int = 1;

// context creation flags
pub const ctx_sched_spin: c_int = 0x01;
pub const ctx_sched_yield: c_int = 0x04;
pub const ctx_sched_blocking_sync: c_int = 0x10;

// CU_JIT options (for PTX JIT path)
pub const jit_info_log_buffer: c_int = 3;
pub const jit_info_log_buffer_size_bytes: c_int = 4;
pub const jit_error_log_buffer: c_int = 5;
pub const jit_error_log_buffer_size_bytes: c_int = 6;
pub const jit_optimization_level: c_int = 1;
pub const jit_target_from_context: c_int = 7;
pub const jit_max_registers: c_int = 0;
