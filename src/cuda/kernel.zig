const std = @import("std");
const t = @import("types.zig");
const dyn = @import("dyn.zig");
const context = @import("context.zig");

// Device buffer + launch helpers. Pure functions, all state passed explicitly.

pub const Buffer = struct {
    ptr: t.DevicePtr = 0,
    bytes: usize = 0,
};

/// cuLaunchKernel kernelParams capacity (vector_add needs 4).
pub const max_args = 16;

pub fn alloc(tbl: *const dyn.Table, bytes: usize) !Buffer {
    var ptr: t.DevicePtr = 0;
    try context.ok(tbl.cuMemAllocV2(&ptr, bytes));
    return .{ .ptr = ptr, .bytes = bytes };
}

pub fn free(tbl: *const dyn.Table, buf: Buffer) void {
    if (buf.ptr != 0) _ = tbl.cuMemFreeV2(buf.ptr);
}

pub fn htoD(tbl: *const dyn.Table, dst: t.DevicePtr, src: []const u8) !void {
    try context.ok(tbl.cuMemcpyHtoDV2(dst, @ptrCast(src.ptr), src.len));
}

pub fn dtoH(tbl: *const dyn.Table, dst: []u8, src: t.DevicePtr) !void {
    try context.ok(tbl.cuMemcpyDtoHV2(@ptrCast(dst.ptr), src, dst.len));
}

/// args: one pointer to each kernel argument value, in parameter order.
pub fn launch(tbl: *const dyn.Table, f: t.Function, grid: [3]c_uint, block: [3]c_uint, shared_bytes: c_uint, args: []const *const anyopaque) !void {
    if (args.len > max_args) return error.TooManyKernelArgs;
    var params: [max_args]?*const anyopaque = undefined;
    for (args, 0..) |arg, i| params[i] = arg;
    try context.ok(tbl.cuLaunchKernel(
        f,
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        shared_bytes,
        null, // default (null) stream
        params[0..args.len].ptr,
        null, // extra
    ));
}

/// Block until all work queued on the null stream completes.
pub fn sync(tbl: *const dyn.Table) !void {
    try context.ok(tbl.cuStreamSynchronize(null));
}
