// Shared CLI plumbing: argument conversion and option parsing for `tokenize`.

const std = @import("std");

pub const ArgError = error{ MissingValue, UnknownOption, MissingModel, NoInput, OutOfMemory, Help };

pub const tokenize_usage =
    \\usage: runlet tokenize --model <model.gguf> [--file <path>] [--escape] [text...]
    \\  --model <path>   GGUF model path (required)
    \\  --file <path>    tokenize each line of the file (one JSON array per line)
    \\  --escape         decode \n \r \t \\ escapes in each input line
    \\  text...          inline text (one JSON array of token ids per argument)
    \\
;

/// Converts the C-style argv tail into Zig slices (caller frees).
pub fn spans(alloc: std.mem.Allocator, args: []const [*:0]const u8) ![][]const u8 {
    const out = try alloc.alloc([]const u8, args.len);
    for (args, 0..) |a, i| out[i] = std.mem.span(a);
    return out;
}

pub const TokenizeOptions = struct {
    model: []const u8,
    file: ?[]const u8 = null,
    escape: bool = false,
    /// inline texts (one output line each) when --file is absent
    texts: []const []const u8 = &.{},

    pub fn deinit(self: *TokenizeOptions, alloc: std.mem.Allocator) void {
        alloc.free(self.texts);
        self.* = undefined;
    }
};

/// Parses: --model <path> --file <path> --escape text...
/// `--help` yields error.Help (the caller prints the usage text).
pub fn parseTokenize(alloc: std.mem.Allocator, args: []const []const u8) ArgError!TokenizeOptions {
    var model: ?[]const u8 = null;
    var file: ?[]const u8 = null;
    var escape = false;
    var texts: std.ArrayList([]const u8) = .empty;
    errdefer texts.deinit(alloc);
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model") or std.mem.eql(u8, a, "--file")) {
            if (i + 1 >= args.len) return error.MissingValue;
            if (std.mem.eql(u8, a, "--model")) model = args[i + 1] else file = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, a, "--escape")) {
            escape = true;
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            return error.Help;
        } else if (a.len > 1 and a[0] == '-') {
            return error.UnknownOption;
        } else {
            try texts.append(alloc, a);
        }
    }
    const m = model orelse return error.MissingModel;
    if (file == null and texts.items.len == 0) return error.NoInput;
    return .{ .model = m, .file = file, .escape = escape, .texts = try texts.toOwnedSlice(alloc) };
}

/// Decodes \n \r \t \\ like tools/tokenize_parity.py (unknown escapes stay).
pub fn decodeEscapes(alloc: std.mem.Allocator, line: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < line.len) {
        if (line[i] == '\\' and i + 1 < line.len) {
            const n = line[i + 1];
            const rep: ?u8 = switch (n) {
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
    return out.toOwnedSlice(alloc);
}

/// Reads a whole file (text input for --file).
pub fn readFile(alloc: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, path: []const u8) ![]u8 {
    return dir.readFileAlloc(io, path, alloc, .limited(64 * 1024 * 1024));
}

test "decodeEscapes matches the parity harness" {
    const alloc = std.testing.allocator;
    const s = try decodeEscapes(alloc, "a\\nb\\rc\\td\\e\\x\\");
    defer alloc.free(s);
    try std.testing.expectEqualStrings("a\nb\rc\td\\e\\x\\", s);
}

test "parseTokenize options" {
    const alloc = std.testing.allocator;
    var opts = try parseTokenize(alloc, &.{ "--model", "m.gguf", "--escape", "hello", "--file", "f.txt" });
    defer opts.deinit(alloc);
    try std.testing.expectEqualStrings("m.gguf", opts.model);
    try std.testing.expectEqualStrings("f.txt", opts.file.?);
    try std.testing.expect(opts.escape);
    try std.testing.expectEqualStrings("hello", opts.texts[0]);
    try std.testing.expectError(error.MissingModel, parseTokenize(alloc, &.{"x"}));
}
