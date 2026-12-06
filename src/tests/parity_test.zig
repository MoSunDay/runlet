// Tokenizer parity regression: every prompt line of the fixtures must
// tokenize exactly like llama.cpp (golden .tokcpp files produced by
// tools/tokenize_parity.py --gen-only via llama-server /tokenize with
// add_special=false, parse_special=true). Skipped when the real model or
// the goldens are not available on this machine.

const std = @import("std");
const model = @import("../gguf/model.zig");
const vocab_mod = @import("../tokenizer/vocab.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const real_model = "/root/models/Qwen3.8-27B-Cold-Fusion-GAIN-V1.1-NM-DAU-NEO-MAX-NEO-MTP-IQ4_NL.gguf";
const fixture_dir = "src/tests/fixtures";
const stems = [_][]const u8{ "prompts", "prompts_esc" };

/// Same escape decoding as the harness (\n \r \t \\, anything else kept).
fn decodeEscapes(alloc: std.mem.Allocator, line: []const u8, out: *std.ArrayList(u8)) ![]const u8 {
    out.clearRetainingCapacity();
    var i: usize = 0;
    while (i < line.len) {
        if (line[i] == '\\' and i + 1 < line.len) {
            const rep: ?u8 = switch (line[i + 1]) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '\\' => '\\',
                else => null,
            };
            if (rep) |c| {
                try out.append(alloc, c);
                i += 2;
                continue;
            }
        }
        try out.append(alloc, line[i]);
        i += 1;
    }
    return out.items;
}

fn parseGolden(alloc: std.mem.Allocator, line: []const u8, out: *std.ArrayList(u32)) !void {
    out.clearRetainingCapacity();
    var it = std.mem.tokenizeAny(u8, line, "[],");
    while (it.next()) |n| try out.append(alloc, try std.fmt.parseInt(u32, n, 10));
}

fn readOrSkip(io: std.Io, alloc: std.mem.Allocator, path: []const u8) ?[]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(64 * 1024 * 1024)) catch null;
}

test "tokenizer matches llama.cpp goldens (2400 lines)" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.Io.Dir.cwd();
    dir.access(io, real_model, .{}) catch return error.SkipZigTest;
    var inputs: [stems.len]?[]u8 = undefined;
    var goldens: [stems.len]?[]u8 = undefined;
    var n_files: usize = 0;
    for (stems, 0..) |stem, i| {
        var pb: [128]u8 = undefined;
        var gb: [128]u8 = undefined;
        inputs[i] = readOrSkip(io, alloc, std.fmt.bufPrint(&pb, "{s}/{s}.txt", .{ fixture_dir, stem }) catch unreachable);
        goldens[i] = readOrSkip(io, alloc, std.fmt.bufPrint(&gb, "{s}/{s}.tokcpp", .{ fixture_dir, stem }) catch unreachable);
        if (inputs[i] != null and goldens[i] != null) n_files += 1;
    }
    defer for (inputs) |f| if (f) |x| alloc.free(x);
    defer for (goldens) |f| if (f) |x| alloc.free(x);
    if (n_files == 0) return error.SkipZigTest;

    const mv = try model.open(alloc, dir, io, real_model);
    defer model.close(mv);
    var v = try vocab_mod.load(alloc, mv);
    defer v.deinit();
    var tok = tokenizer_mod.Tokenizer.init(&v);
    defer tok.deinit(alloc);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(alloc);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(alloc);
    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(alloc);

    var total: usize = 0;
    var bad: usize = 0;
    for (stems, 0..) |stem, i| {
        const input = inputs[i] orelse continue;
        const golden = goldens[i] orelse continue;
        const escaped = std.mem.endsWith(u8, stem, "_esc");
        var lines = std.mem.splitScalar(u8, input, '\n');
        var wants = std.mem.splitScalar(u8, golden, '\n');
        while (lines.next()) |raw| {
            const g = wants.next() orelse break;
            if (lines.index == null and raw.len == 0) break; // trailing newline
            const line = if (escaped) try decodeEscapes(alloc, raw, &text_buf) else raw;
            try parseGolden(alloc, g, &want);
            ids.clearRetainingCapacity();
            try tok.tokenize(alloc, line, true, &ids);
            total += 1;
            if (!std.mem.eql(u32, ids.items, want.items)) {
                if (bad < 3) std.debug.print("mismatch: {s}: {s}\n  llama: {any}\n  runlet: {any}\n", .{ stem, line, want.items, ids.items });
                bad += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 2400), total);
    try std.testing.expectEqual(@as(usize, 0), bad);
}
