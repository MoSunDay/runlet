// `runlet tokenize`: byte-level BPE tokenization with a GGUF model's vocab.
// Prints one JSON array of token ids per input line (llama.cpp parity).

const std = @import("std");
const args_mod = @import("args.zig");
const model = @import("../gguf/model.zig");
const vocab_mod = @import("../tokenizer/vocab.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const max_line = 1024 * 1024;

fn fail(comptime fmt: []const u8, vals: anytype) u8 {
    std.debug.print("tokenize: " ++ fmt ++ "\n", vals);
    return 1;
}

pub fn run(io: std.Io, alloc: std.mem.Allocator, args: []const []const u8) !u8 {
    const opts = args_mod.parseTokenize(alloc, args) catch |e| {
        return switch (e) {
            error.MissingValue => fail("--model/--file need a value", .{}),
            error.UnknownOption => fail("unknown option (see `runlet tokenize --help`)", .{}),
            error.MissingModel => fail("--model <path> is required", .{}),
            error.NoInput => fail("no input: pass --file <path> or text arguments", .{}),
            error.OutOfMemory => fail("out of memory", .{}),
            error.Help => {
                std.debug.print("{s}", .{args_mod.tokenize_usage});
                return 0;
            },
        };
    };
    var options = opts;
    defer options.deinit(alloc);

    const dir = std.Io.Dir.cwd();
    const mv = model.open(alloc, dir, io, options.model) catch |e| {
        return fail("cannot open '{s}': {s}", .{ options.model, @errorName(e) });
    };
    defer model.close(mv);
    var v = vocab_mod.load(alloc, mv) catch |e| {
        return fail("cannot load vocabulary from '{s}': {s}", .{ options.model, @errorName(e) });
    };
    defer v.deinit();
    var tok = tokenizer_mod.Tokenizer.init(&v);
    defer tok.deinit(alloc);

    var out_buf: [1 << 16]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &out_buf);

    if (options.file) |path| {
        const input = args_mod.readFile(alloc, dir, io, path) catch |e| {
            return fail("cannot read '{s}': {s}", .{ path, @errorName(e) });
        };
        defer alloc.free(input);
        var it = std.mem.splitScalar(u8, input, '\n');
        while (it.next()) |raw| {
            // a trailing newline yields one empty last piece: skip it
            if (it.index == null and raw.len == 0) break;
            const line = if (options.escape) try args_mod.decodeEscapes(alloc, raw) else raw;
            defer if (options.escape) alloc.free(line);
            if (line.len > max_line) return fail("line longer than 1 MiB", .{});
            try tokenizeLine(&tok, alloc, &w, line);
        }
    } else {
        for (options.texts) |text| {
            const line = if (options.escape) try args_mod.decodeEscapes(alloc, text) else text;
            defer if (options.escape) alloc.free(line);
            try tokenizeLine(&tok, alloc, &w, line);
        }
    }
    try w.flush();
    return 0;
}

fn tokenizeLine(tok: *tokenizer_mod.Tokenizer, alloc: std.mem.Allocator, w: anytype, text: []const u8) !void {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(alloc);
    try tok.tokenize(alloc, text, true, &ids);
    try w.interface.writeByte('[');
    for (ids.items, 0..) |id, i| {
        if (i > 0) try w.interface.writeByte(',');
        try w.interface.print("{d}", .{id});
    }
    try w.interface.writeAll("]\n");
}
