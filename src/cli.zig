// CLI subcommands: `inspect` (GGUF header / KV / tensor summary) and
// `tokenize` (byte-level BPE with a GGUF vocabulary).

const std = @import("std");
const args_mod = @import("cli/args.zig");
const inspect_mod = @import("cli/inspect.zig");
const tokenize_mod = @import("cli/tokenize.zig");

pub fn inspect(io: std.Io, alloc: std.mem.Allocator, args: []const [*:0]const u8) !u8 {
    const argv = try args_mod.spans(alloc, args);
    defer alloc.free(argv);
    return inspect_mod.run(io, alloc, argv);
}

pub fn tokenize(io: std.Io, alloc: std.mem.Allocator, args: []const [*:0]const u8) !u8 {
    const argv = try args_mod.spans(alloc, args);
    defer alloc.free(argv);
    return tokenize_mod.run(io, alloc, argv);
}

test {
    _ = args_mod;
}
