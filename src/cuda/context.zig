const std = @import("std");
const t = @import("types.zig");
const dyn = @import("dyn.zig");

// init / device / context / module loading. State is passed explicitly:
// Ctx is a plain record, every function here is free of hidden globals.

pub const Error = error{Cuda};

/// Buffers for driver JIT diagnostics; the driver NUL-terminates both logs.
pub const JitLog = struct {
    info: [2048]u8 = undefined,
    err: [2048]u8 = undefined,
    info_bytes: usize = 0,
    err_bytes: usize = 0,
};

/// Driver info log (NUL-terminated by the driver).
pub fn jitInfoText(l: *const JitLog) []const u8 {
    const n = @min(l.info_bytes, l.info.len);
    return std.mem.sliceTo(l.info[0..n], 0);
}

/// Driver error log (NUL-terminated by the driver).
pub fn jitErrText(l: *const JitLog) []const u8 {
    const n = @min(l.err_bytes, l.err.len);
    return std.mem.sliceTo(l.err[0..n], 0);
}

pub const Ctx = struct {
    tbl: *const dyn.Table,
    device: t.Device = -1,
    context: ?t.Context = null,
    name_buf: [256]u8 = undefined,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    warp_size: c_int = 0,
    total_mem: usize = 0,
    driver_ver: c_int = 0,
    /// Last CUresult seen through this Ctx (for failure reporting).
    last_result: t.Result = t.result_ok,
};

/// Map a CUresult to error.Cuda, printing the printable name on stderr.
pub fn ok(r: t.Result) Error!void {
    if (r != t.result_ok) {
        std.debug.print("cuda: {s} ({d})\n", .{ t.resultName(r), r });
        return Error.Cuda;
    }
}

fn chk(c: *Ctx, r: t.Result) Error!void {
    c.last_result = r;
    try ok(r);
}

/// deviceName returns the NUL-terminated name stored inside `c` (stable while
/// `c` lives, so callers must not copy Ctx and keep the old slice around).
pub fn deviceName(c: *const Ctx) []const u8 {
    return std.mem.sliceTo(&c.name_buf, 0);
}

/// cuInit + device query + context creation (CU_CTX_SCHED_SPIN).
pub fn init(tbl: *const dyn.Table, device_ordinal: c_int) Error!Ctx {
    var c: Ctx = .{ .tbl = tbl };
    var ver: c_int = 0;
    var dev: t.Device = 0;
    var bytes: usize = 0;

    try chk(&c, tbl.cuInit(0));
    try chk(&c, tbl.cuDriverGetVersion(&ver));
    c.driver_ver = ver;
    try chk(&c, tbl.cuDeviceGet(&dev, device_ordinal));
    c.device = dev;
    try chk(&c, tbl.cuDeviceGetName(&c.name_buf, @intCast(c.name_buf.len), dev));
    try chk(&c, tbl.cuDeviceTotalMemV2(&bytes, dev));
    c.total_mem = bytes;
    try chk(&c, tbl.cuDeviceGetAttribute(&c.cc_major, t.attr_compute_capability_major, dev));
    try chk(&c, tbl.cuDeviceGetAttribute(&c.cc_minor, t.attr_compute_capability_minor, dev));
    try chk(&c, tbl.cuDeviceGetAttribute(&c.warp_size, t.attr_warp_size, dev));

    var ctx: t.Context = undefined;
    try chk(&c, tbl.cuCtxCreateV2(&ctx, @intCast(t.ctx_sched_spin), dev));
    c.context = ctx;
    return c;
}

pub fn deinit(c: *Ctx) void {
    if (c.context) |ctx| {
        c.context = null;
        c.last_result = c.tbl.cuCtxDestroyV2(ctx);
    }
}

/// Load a cubin/fatbin image (cuModuleLoadData).
pub fn loadModule(c: *Ctx, image: []const u8) Error!t.Module {
    var mod: t.Module = undefined;
    try chk(c, c.tbl.cuModuleLoadData(&mod, @ptrCast(image.ptr)));
    return mod;
}

/// Load PTX text (NUL-terminated slice) and let the driver JIT it for the
/// current context. JIT log buffers are passed so a compile failure can be
/// shown; `log` receives the driver's info/error output either way.
pub fn loadModuleJit(c: *Ctx, image: []const u8, log: *JitLog) Error!t.Module {
    const opts = [4]c_int{
        t.jit_info_log_buffer,  t.jit_info_log_buffer_size_bytes,
        t.jit_error_log_buffer, t.jit_error_log_buffer_size_bytes,
    };
    // Buffer options take a pointer; size options take the size by value.
    var vals = [4]?*anyopaque{
        @ptrCast(&log.info),
        @ptrFromInt(@as(usize, log.info.len)),
        @ptrCast(&log.err),
        @ptrFromInt(@as(usize, log.err.len)),
    };
    var mod: t.Module = undefined;
    const r = c.tbl.cuModuleLoadDataEx(&mod, @ptrCast(image.ptr), opts.len, &opts, &vals);
    // Size options are IN/OUT: the driver writes the filled byte count back.
    if (vals[1]) |v| log.info_bytes = @intFromPtr(v);
    if (vals[3]) |v| log.err_bytes = @intFromPtr(v);
    try chk(c, r);
    return mod;
}

pub fn unloadModule(c: *Ctx, mod: t.Module) void {
    c.last_result = c.tbl.cuModuleUnload(mod);
}

pub fn getFunction(c: *Ctx, mod: t.Module, name: [:0]const u8) Error!t.Function {
    var func: t.Function = undefined;
    try chk(c, c.tbl.cuModuleGetFunction(&func, mod, name.ptr));
    return func;
}
