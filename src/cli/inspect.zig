// `runlet inspect`: prints the GGUF header, every KV pair, the architecture
// config and a tensor summary of a mmapped model file.

const std = @import("std");
const model = @import("../gguf/model.zig");
const reader = @import("../gguf/reader.zig");
const tensors_mod = @import("inspect_tensors.zig");

const max_str = 72;

pub fn run(io: std.Io, alloc: std.mem.Allocator, args: []const []const u8) !u8 {
    if (args.len == 0 or args[0].len == 0) {
        std.debug.print("usage: runlet inspect <model.gguf>\n", .{});
        return 1;
    }
    const path = args[0];
    const dir = std.Io.Dir.cwd();
    const mv = model.open(alloc, dir, io, path) catch |e| {
        std.debug.print("inspect: cannot open '{s}': {s}\n", .{ path, @errorName(e) });
        return 1;
    };
    defer model.close(mv);

    var buf: [1 << 16]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    try printHeader(&w, mv, path);
    try printKvs(&w, mv);
    try tensors_mod.printSummary(&w, mv);
    try w.flush();
    return 0;
}

fn printHeader(w: anytype, mv: *const model.ModelView, path: []const u8) !void {
    const p = &mv.parsed;
    const h = p.header;
    const expected = reader.expectedFileSize(p);
    try w.interface.print("file: {s}\n", .{path});
    var hb: [32]u8 = undefined;
    try w.interface.print("size: {d} bytes ({s})\n", .{ mv.map.len, humanSize(mv.map.len, &hb) });
    try w.interface.print("gguf: version {d}, {d} tensors, {d} kv, alignment {d}\n", .{ h.version, h.tensor_count, h.kv_count, p.alignment });
    var hb2: [32]u8 = undefined;
    try w.interface.print("data: offset {d} (0x{X}), size {d} bytes ({s}), {s}\n", .{
        p.data_offset, p.data_offset, p.data_size, humanSize(p.data_size, &hb2),
        if (mv.map.len >= expected) "complete" else "TRUNCATED",
    });
    if (mv.map.len < expected) {
        try w.interface.print("      file is {d} bytes shorter than the tensors need\n", .{expected - mv.map.len});
    }
}

/// Human-readable byte count rendered into `buf` (caller keeps it alive).
fn humanSize(n: u64, buf: *[32]u8) []const u8 {
    const units = [_][]const u8{ "B", "KiB", "MiB", "GiB", "TiB" };
    var v: f64 = @floatFromInt(n);
    var u: usize = 0;
    while (v >= 1024 and u + 1 < units.len) : (u += 1) v /= 1024;
    return std.fmt.bufPrint(buf, "{d:.2} {s}", .{ v, units[u] }) catch "?";
}

fn printKvs(w: anytype, mv: *const model.ModelView) !void {
    const kvs = mv.parsed.kvs.kvs;
    try w.interface.print("kv ({d} entries):\n", .{kvs.len});
    for (kvs) |kv| {
        try w.interface.print("  {s} = ", .{kv.key});
        try printValue(w, kv.value);
        try w.interface.writeAll("\n");
    }
    try printConfig(w, mv);
}

fn printValue(w: anytype, v: reader.Value) !void {
    switch (v) {
        .string => |s| {
            try printStr(w, s);
            try w.interface.writeAll(" (str)");
        },
        .array => |a| {
            try w.interface.print("arr[{s} x {d}] = ", .{ a.elem_type.name(), a.len });
            switch (a.value) {
                .strings => |s| for (s[0..@min(s.len, 4)], 0..) |x, i| {
                    if (i > 0) try w.interface.writeAll(", ");
                    try printStr(w, x);
                },
                inline else => |arr| for (arr[0..@min(arr.len, 8)], 0..) |x, i| {
                    if (i > 0) try w.interface.writeAll(", ");
                    try printScalar(w, x);
                },
            }
            if (a.len > 4) try w.interface.writeAll(", ...");
        },
        inline else => |x| {
            try printScalar(w, x);
            try w.interface.print(" ({s})", .{v.valueType().name()});
        },
    }
}

fn printScalar(w: anytype, x: anytype) !void {
    const T = @TypeOf(x);
    if (T == bool) {
        try w.interface.writeAll(if (x) "true" else "false");
    } else if (@typeInfo(T) == .float) {
        try w.interface.print("{d}", .{x});
    } else {
        try w.interface.print("{d}", .{x});
    }
}

/// Printable-ASCII rendering with \xNN escapes, truncated with "...".
fn printStr(w: anytype, s: []const u8) !void {
    try w.interface.writeByte('"');
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len and n < max_str) : (i += 1) {
        const c = s[i];
        if (c == '"' or c == '\\') {
            try w.interface.writeByte('\\');
            try w.interface.writeByte(c);
            n += 2;
        } else if (c >= 0x20 and c < 0x7f) {
            try w.interface.writeByte(c);
            n += 1;
        } else {
            try w.interface.print("\\x{X:0>2}", .{c});
            n += 4;
        }
    }
    if (i < s.len) try w.interface.writeAll("...");
    try w.interface.writeByte('"');
}

/// Decoded architecture parameters (the keys the engine reads for qwen35).
fn printConfig(w: anytype, mv: *const model.ModelView) !void {
    const kvs = mv.kvs();
    try w.interface.print("config ({s}):\n", .{mv.arch()});
    const u32_keys = [_][]const u8{
        "block_count",             "context_length",         "embedding_length",   "feed_forward_length",
        "attention.head_count",    "attention.head_count_kv", "attention.key_length", "attention.value_length",
        "rope.dimension_count",    "full_attention_interval", "nextn_predict_layers", "ssm.conv_kernel",
        "ssm.state_size",          "ssm.group_count",        "ssm.time_step_rank", "ssm.inner_size",
    };
    for (u32_keys) |k| {
        if (mv.archU32(k)) |v| try w.interface.print("  {s} = {d}\n", .{ k, v });
    }
    for ([_][]const u8{ "rope.freq_base", "attention.layer_norm_rms_epsilon", "ssm.time_step_max", "ssm.time_step_min" }) |k| {
        if (mv.archF32(k)) |v| try w.interface.print("  {s} = {d}\n", .{ k, v });
    }
    if (kvs.getArray("tokenizer.ggml.tokens")) |a| {
        try w.interface.print("  tokenizer: model={s} pre={s} tokens={d} merges={d} eos={d} bos={d} pad={d}\n", .{
            kvs.getString("tokenizer.ggml.model") orelse "?",
            kvs.getString("tokenizer.ggml.pre") orelse "?",
            a.len,
            if (kvs.getArray("tokenizer.ggml.merges")) |m| m.len else 0,
            kvs.getU64("tokenizer.ggml.eos_token_id") orelse 0,
            kvs.getU64("tokenizer.ggml.bos_token_id") orelse 0,
            kvs.getU64("tokenizer.ggml.padding_token_id") orelse 0,
        });
    }
    if (kvs.getU64("general.file_type")) |ft| try w.interface.print("  file_type = {d}\n", .{ft});
}
