const std = @import("std");
const t = @import("types.zig");

// Function pointer table for libcuda.so.1, resolved at runtime via dlopen/dlsym.
// Plain struct of function pointers + free functions; no classes, no globals.

pub const Error = error{ LibNotFound, MissingSymbol };

// Prefer the versioned soname, then the unversioned dev symlink.
const sonames = [_][:0]const u8{ "libcuda.so.1", "libcuda.so" };

// cuda.h exposes these CamelCase spellings only as preprocessor aliases;
// libcuda.so.1 exports the C symbols on the right, so dlsym must use those.
const Alias = struct { field: [:0]const u8, symbol: [:0]const u8 };
const aliases = [_]Alias{
    .{ .field = "cuCtxCreateV2", .symbol = "cuCtxCreate_v2" },
    .{ .field = "cuCtxDestroyV2", .symbol = "cuCtxDestroy_v2" },
    .{ .field = "cuDeviceTotalMemV2", .symbol = "cuDeviceTotalMem_v2" },
    .{ .field = "cuMemAllocV2", .symbol = "cuMemAlloc_v2" },
    .{ .field = "cuMemFreeV2", .symbol = "cuMemFree_v2" },
    .{ .field = "cuMemcpyHtoDV2", .symbol = "cuMemcpyHtoD_v2" },
    .{ .field = "cuMemcpyDtoHV2", .symbol = "cuMemcpyDtoH_v2" },
};

pub const Table = struct {
    lib: ?std.DynLib = null,

    cuInit: *const fn (c_int) callconv(.c) t.Result = undefined,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) t.Result = undefined,
    cuDeviceGet: *const fn (*t.Device, c_int) callconv(.c) t.Result = undefined,
    cuDeviceGetName: *const fn ([*]u8, c_int, t.Device) callconv(.c) t.Result = undefined,
    cuDeviceTotalMemV2: *const fn (*usize, t.Device) callconv(.c) t.Result = undefined,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, t.Device) callconv(.c) t.Result = undefined,
    cuCtxCreateV2: *const fn (*t.Context, c_uint, t.Device) callconv(.c) t.Result = undefined,
    cuCtxDestroyV2: *const fn (t.Context) callconv(.c) t.Result = undefined,
    cuModuleLoadData: *const fn (*t.Module, *const anyopaque) callconv(.c) t.Result = undefined,
    cuModuleLoadDataEx: *const fn (*t.Module, *const anyopaque, c_uint, ?[*]const c_int, ?[*]?*anyopaque) callconv(.c) t.Result = undefined,
    cuModuleUnload: *const fn (t.Module) callconv(.c) t.Result = undefined,
    cuModuleGetFunction: *const fn (*t.Function, t.Module, [*:0]const u8) callconv(.c) t.Result = undefined,
    cuMemAllocV2: *const fn (*t.DevicePtr, usize) callconv(.c) t.Result = undefined,
    cuMemFreeV2: *const fn (t.DevicePtr) callconv(.c) t.Result = undefined,
    cuMemcpyHtoDV2: *const fn (t.DevicePtr, *const anyopaque, usize) callconv(.c) t.Result = undefined,
    cuMemcpyDtoHV2: *const fn (*anyopaque, t.DevicePtr, usize) callconv(.c) t.Result = undefined,
    cuLaunchKernel: *const fn (t.Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?t.Stream, ?[*]const ?*const anyopaque, ?[*]const ?*const anyopaque) callconv(.c) t.Result = undefined,
    cuStreamSynchronize: *const fn (?t.Stream) callconv(.c) t.Result = undefined,
};

fn isFnPtr(comptime T: type) bool {
    const info = @typeInfo(T);
    if (info != .pointer) return false;
    const p = info.pointer;
    return p.size == .one and @typeInfo(p.child) == .@"fn";
}

fn symbolOf(comptime field: [:0]const u8) [:0]const u8 {
    inline for (aliases) |a| {
        if (comptime std.mem.eql(u8, a.field, field)) return a.symbol;
    }
    return field;
}

/// Open libcuda and resolve every function pointer field.
pub fn load(alloc: std.mem.Allocator) Error!Table {
    _ = alloc;
    var lib: std.DynLib = blk: {
        for (sonames) |name| {
            if (std.DynLib.open(name)) |opened| break :blk opened else |_| {}
        }
        return Error.LibNotFound;
    };
    errdefer lib.close();

    var tbl: Table = .{};
    inline for (@typeInfo(Table).@"struct".fields) |f| {
        if (comptime isFnPtr(f.type)) {
            @field(tbl, f.name) = lib.lookup(f.type, symbolOf(f.name)) orelse {
                std.debug.print("cuda: missing symbol {s}\n", .{symbolOf(f.name)});
                return Error.MissingSymbol;
            };
        }
    }
    tbl.lib = lib;
    return tbl;
}

pub fn unload(tbl: *Table) void {
    if (tbl.lib) |*lib| lib.close();
    tbl.lib = null;
}
