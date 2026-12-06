// Tensor summary for `runlet inspect`: totals, per-type counts/sizes, block
// structure and the notable tensors of the model.

const std = @import("std");
const model = @import("../gguf/model.zig");
const types = @import("../gguf/types.zig");

const TypeCount = struct { type: types.GgmlType, count: u64, bytes: u64 };

pub fn printSummary(w: anytype, mv: *const model.ModelView) !void {
    const tensors = mv.tensors();
    var total: u64 = 0;
    for (tensors) |t| total += t.nbytes();
    var hb: [32]u8 = undefined;
    try w.interface.print("tensors: {d}, {d} bytes ({s}), data section aligned to {d}\n", .{
        tensors.len, total, human(total, &hb), mv.parsed.alignment,
    });

    var counts: [64]TypeCount = undefined;
    var n_counts: usize = 0;
    for (tensors) |t| {
        var found = false;
        for (counts[0..n_counts]) |*c| {
            if (c.type == t.type) {
                c.count += 1;
                c.bytes += t.nbytes();
                found = true;
            }
        }
        if (!found and n_counts < counts.len) {
            counts[n_counts] = .{ .type = t.type, .count = 1, .bytes = t.nbytes() };
            n_counts += 1;
        }
    }
    std.mem.sort(TypeCount, counts[0..n_counts], {}, struct {
        fn less(_: void, a: TypeCount, b: TypeCount) bool {
            return a.bytes > b.bytes or (a.bytes == b.bytes and a.count > b.count);
        }
    }.less);
    try w.interface.print("  by type:\n", .{});
    for (counts[0..n_counts]) |c| {
        var hb_t: [32]u8 = undefined;
        try w.interface.print("    {s:8} {d:5} tensors {d:14} bytes ({s})\n", .{ c.type.name(), c.count, c.bytes, human(c.bytes, &hb_t) });
    }
    try printBlocks(w, mv);
    try printNotable(w, mv);
}

/// Groups "blk.<N>." tensors by layer index and reports the per-block layout.
fn printBlocks(w: anytype, mv: *const model.ModelView) !void {
    var n_blocks: u32 = 0;
    var block_bytes: u64 = 0;
    var first_block_n: usize = 0;
    var last_block_n: usize = 0;
    for (mv.tensors()) |t| {
        if (!std.mem.startsWith(u8, t.name, "blk.")) continue;
        const dot = std.mem.indexOfScalarPos(u8, t.name, 4, '.') orelse continue;
        const idx = std.fmt.parseInt(u32, t.name[4..dot], 10) catch continue;
        if (idx + 1 > n_blocks) {
            n_blocks = idx + 1;
            last_block_n = 0;
        }
        if (idx == 0) {
            first_block_n += 1;
            block_bytes += t.nbytes();
        }
        last_block_n += 1;
    }
    if (n_blocks == 0) return;
    try w.interface.print("  blocks: blk.0..blk.{d} ({d} layers)\n", .{ n_blocks - 1, n_blocks });
    var hb: [32]u8 = undefined;
    try w.interface.print("    blk.0: {d} tensors, {d} bytes ({s})\n", .{ first_block_n, block_bytes, human(block_bytes, &hb) });
    if (n_blocks > 1) try w.interface.print("    blk.{d}: {d} tensors (last block, MTP/nextn if present)\n", .{ n_blocks - 1, last_block_n });
}

fn printNotable(w: anytype, mv: *const model.ModelView) !void {
    try w.interface.print("  notable tensors:\n", .{});
    const names = [_][]const u8{ "token_embd.weight", "output_norm.weight", "output.weight" };
    for (names) |n| printTensor(w, mv, n, "    ");
    var name_buf: [96]u8 = undefined;
    for ([_][]const u8{ "0", "1", "63", "64" }) |blk| {
        for ([_][]const u8{ "attn_norm.weight", "attn_q.weight", "ssm_conv1d.weight", "ffn_gate.weight", "nextn.eh_proj.weight", "nextn.enorm.weight" }) |suffix| {
            const n = std.fmt.bufPrint(&name_buf, "blk.{s}.{s}", .{ blk, suffix }) catch continue;
            printTensor(w, mv, n, "    ");
        }
    }
}

fn printTensor(w: anytype, mv: *const model.ModelView, name: []const u8, indent: []const u8) void {
    const t = mv.findTensor(name) orelse return;
    w.interface.print("{s}{s}: {s} [{d}", .{ indent, name, t.type.name(), t.ne[0] }) catch return;
    for (t.ne[1..]) |d| w.interface.print(", {d}", .{d}) catch return;
    w.interface.print("] {d} bytes at +{d}\n", .{ t.nbytes(), mv.dataOffset(t) }) catch return;
}

/// Human-readable byte count rendered into `buf` (caller keeps it alive).
fn human(n: u64, buf: *[32]u8) []const u8 {
    const units = [_][]const u8{ "B", "KiB", "MiB", "GiB", "TiB" };
    var v: f64 = @floatFromInt(n);
    var u: usize = 0;
    while (v >= 1024 and u + 1 < units.len) : (u += 1) v /= 1024;
    return std.fmt.bufPrint(buf, "{d:.2} {s}", .{ v, units[u] }) catch "?";
}
