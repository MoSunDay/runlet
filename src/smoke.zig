const std = @import("std");
const t = @import("cuda/types.zig");
const dyn = @import("cuda/dyn.zig");
const context = @import("cuda/context.zig");
const kernel = @import("cuda/kernel.zig");

// GPU smoke test: vector_add through two module-load paths.
//   path 1: sm_75 cubin (ptxas output) loaded directly
//   path 2: compute_70 PTX text, JIT-compiled by the driver for the local GPU

// Paths are relative to this file (module root is src/).
const cubin_sm75 = @embedFile("cuda/gen/sm75/hello.cubin");
// PTX must be NUL-terminated for cuModuleLoadData; comptime concat appends it.
const ptx_sm70_z = @embedFile("cuda/gen/sm70/hello.ptx") ++ "\x00";

const n = 1024;
const threads = 256;

pub fn run(io: std.Io, alloc: std.mem.Allocator) !u8 {
    var out_buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);

    var tbl = dyn.load(alloc) catch |e| return fail(io, "dyn.load", @errorName(e));
    defer dyn.unload(&tbl);

    var ctx = context.init(&tbl, 0) catch |e| return fail(io, "context.init", @errorName(e));
    defer context.deinit(&ctx);

    try out.interface.print("device: {s} (cc {d}.{d}, {d} MiB, driver {d})\n", .{
        context.deviceName(&ctx),
        ctx.cc_major,
        ctx.cc_minor,
        ctx.total_mem / (1024 * 1024),
        ctx.driver_ver,
    });
    try out.interface.flush();

    var detail_buf: [256]u8 = undefined;

    // --- path 1: sm_75 cubin, direct load
    {
        const mod = context.loadModule(&ctx, cubin_sm75) catch |e|
            return fail(io, "cubin sm_75", detailOf(&detail_buf, &ctx, e));
        defer context.unloadModule(&ctx, mod);
        vectorAdd(&ctx, mod) catch |e|
            return fail(io, "cubin sm_75", detailOf(&detail_buf, &ctx, e));
        try out.interface.print("PASS cubin sm_75\n", .{});
        try out.interface.flush();
    }

    // --- path 2: compute_70 PTX text, driver JIT to the local sm_75
    {
        var log: context.JitLog = .{};
        const mod = context.loadModuleJit(&ctx, ptx_sm70_z, &log) catch |e| {
            printJitLog(io, &log);
            return fail(io, "ptx-jit compute_70", detailOf(&detail_buf, &ctx, e));
        };
        defer context.unloadModule(&ctx, mod);
        vectorAdd(&ctx, mod) catch |e|
            return fail(io, "ptx-jit compute_70", detailOf(&detail_buf, &ctx, e));
        try out.interface.print("PASS ptx-jit compute_70\n", .{});
        try out.interface.flush();
    }

    try out.interface.print("smoke: all paths passed\n", .{});
    try out.interface.flush();
    return 0;
}

/// Upload a[i]=i, b[i]=2i, run vector_add, verify c[i]=3i.
fn vectorAdd(ctx: *context.Ctx, mod: t.Module) !void {
    const tbl = ctx.tbl;
    const func = try context.getFunction(ctx, mod, "vector_add");
    const bytes = n * @sizeOf(f32);

    var ha: [n]f32 = undefined;
    var hb: [n]f32 = undefined;
    var hc: [n]f32 = undefined;
    for (0..n) |i| {
        const fi: f32 = @floatFromInt(i);
        ha[i] = fi;
        hb[i] = 2 * fi;
    }

    const da = try kernel.alloc(tbl, bytes);
    defer kernel.free(tbl, da);
    const db = try kernel.alloc(tbl, bytes);
    defer kernel.free(tbl, db);
    const dc = try kernel.alloc(tbl, bytes);
    defer kernel.free(tbl, dc);

    try kernel.htoD(tbl, da.ptr, std.mem.sliceAsBytes(&ha));
    try kernel.htoD(tbl, db.ptr, std.mem.sliceAsBytes(&hb));

    const p_a: t.DevicePtr = da.ptr;
    const p_b: t.DevicePtr = db.ptr;
    const p_c: t.DevicePtr = dc.ptr;
    const p_n: u32 = n;
    const args = [_]*const anyopaque{ &p_a, &p_b, &p_c, &p_n };

    const blocks: c_uint = @intCast((n + threads - 1) / threads);
    try kernel.launch(tbl, func, .{ blocks, 1, 1 }, .{ threads, 1, 1 }, 0, &args);
    try kernel.sync(tbl);
    try kernel.dtoH(tbl, std.mem.sliceAsBytes(&hc), dc.ptr);

    for (0..n) |i| {
        const want: f32 = @floatFromInt(3 * i);
        if (hc[i] != want) {
            std.debug.print("verify: c[{d}] = {d}, want {d}\n", .{ i, hc[i], want });
            return error.VerifyFailed;
        }
    }
}

fn detailOf(buf: []u8, ctx: *const context.Ctx, e: anyerror) []const u8 {
    if (ctx.last_result != t.result_ok) {
        return std.fmt.bufPrint(buf, "{s} ({s} {d})", .{
            @errorName(e), t.resultName(ctx.last_result), ctx.last_result,
        }) catch @errorName(e);
    }
    return @errorName(e);
}

fn printJitLog(io: std.Io, log: *const context.JitLog) void {
    var buf: [4096]u8 = undefined;
    var err_w = std.Io.File.stderr().writer(io, &buf);
    const info = context.jitInfoText(log);
    const err_text = context.jitErrText(log);
    if (info.len != 0) err_w.interface.print("jit info: {s}\n", .{info}) catch {};
    if (err_text.len != 0) err_w.interface.print("jit error: {s}\n", .{err_text}) catch {};
    err_w.interface.flush() catch {};
}

fn fail(io: std.Io, path: []const u8, detail: []const u8) u8 {
    var buf: [1024]u8 = undefined;
    var w = std.Io.File.stderr().writer(io, &buf);
    w.interface.print("FAIL {s} {s}\n", .{ path, detail }) catch {};
    w.interface.flush() catch {};
    return 1;
}
