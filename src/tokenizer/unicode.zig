// Unicode helpers replicating llama.cpp src/unicode.cpp: UTF-8 decoding
// (no overlong/surrogate checks, U+FFFD on error), codepoint category flags
// from the generated unicode_tables.bin (tools/gen_unicode.py),
// unicode_tolower and the GPT-2 byte <-> codepoint maps of byte-level BPE.

const std = @import("std");

pub const max_codepoints: u32 = 0x110000;
pub const replacement: u32 = 0xFFFD;
pub const out_of_range: u32 = 0xFFFFFFFF;

// unicode_cpt_flags bits (unicode.h)
pub const fl_undefined: u16 = 0x0001;
pub const fl_number: u16 = 0x0002;
pub const fl_letter: u16 = 0x0004;
pub const fl_separator: u16 = 0x0008;
pub const fl_accent_mark: u16 = 0x0010;
pub const fl_punctuation: u16 = 0x0020;
pub const fl_symbol: u16 = 0x0040;
pub const fl_control: u16 = 0x0080;
pub const fl_whitespace: u16 = 0x0100;
/// \p{L} | \p{M} | \p{N}: the classes the qwen35 scanner treats as word chars.
pub const fl_word_like: u16 = fl_letter | fl_accent_mark | fl_number;

pub const Utf8Error = error{InvalidCharacter};

const blob = @embedFile("unicode_tables.bin");

const Range = struct { start: u32, flags: u16 };
const Pair = struct { src: u32, dst: u32 };
const Tables = struct { ranges: []const Range, ws: []const u32, lower: []const Pair };

fn readInt(b: []const u8, comptime T: type, off: usize) T {
    return std.mem.readInt(T, b[off..][0..@sizeOf(T)], .little);
}

fn buildRanges(b: []const u8, off: usize, n: usize) [n]Range {
    var arr: [n]Range = undefined;
    for (&arr, 0..) |*r, i| {
        r.* = .{ .start = readInt(b, u32, off + 6 * i), .flags = readInt(b, u16, off + 6 * i + 4) };
    }
    return arr;
}

fn buildU32(b: []const u8, off: usize, n: usize) [n]u32 {
    var arr: [n]u32 = undefined;
    for (&arr, 0..) |*v, i| v.* = readInt(b, u32, off + 4 * i);
    return arr;
}

fn buildPairs(b: []const u8, off: usize, n: usize) [n]Pair {
    var arr: [n]Pair = undefined;
    for (&arr, 0..) |*p, i| {
        p.* = .{ .src = readInt(b, u32, off + 8 * i), .dst = readInt(b, u32, off + 8 * i + 4) };
    }
    return arr;
}

/// Sections of the blob as comptime arrays (no runtime parsing, no globals).
fn parseTables(b: []const u8) Tables {
    @setEvalBranchQuota(100000);
    if (!std.mem.eql(u8, b[0..4], "UFL1")) @compileError("unicode_tables.bin: bad magic");
    const n_ranges: usize = readInt(b, u32, 4);
    const off_ws = 8 + 6 * n_ranges;
    const n_ws: usize = readInt(b, u32, off_ws);
    const off_lower = off_ws + 4 + 4 * n_ws;
    const n_lower: usize = readInt(b, u32, off_lower);
    if (off_lower + 4 + 8 * n_lower != b.len) @compileError("unicode_tables.bin: trailing bytes");
    const ranges = buildRanges(b, 8, n_ranges);
    const ws = buildU32(b, off_ws + 4, n_ws);
    const lower = buildPairs(b, off_lower + 4, n_lower);
    return .{ .ranges = &ranges, .ws = &ws, .lower = &lower };
}

const tables = parseTables(blob);

/// unicode_cpt_flags_from_cpt(): codepoints beyond the table are UNDEFINED.
pub fn flagsOf(cpt: u32) u16 {
    if (cpt >= max_codepoints) return fl_undefined;
    // last range whose start <= cpt (ranges are sorted, sentinel at 0x110000)
    var lo: usize = 0;
    var hi: usize = tables.ranges.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (tables.ranges[mid].start <= cpt) lo = mid else hi = mid;
    }
    return tables.ranges[lo].flags;
}

/// unicode_tolower(): identity when no mapping exists.
pub fn toLower(cpt: u32) u32 {
    const lower = tables.lower;
    var lo: usize = 0;
    var hi: usize = lower.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (lower[mid].src < cpt) lo = mid + 1 else hi = mid;
    }
    if (lo < lower.len and lower[lo].src == cpt) return lower[lo].dst;
    return cpt;
}

pub const Decoded = struct { cpt: u32, len: u8 };

/// unicode_cpt_from_utf8(): lead byte 10xxxxxx, truncated sequences and
/// 5+ byte leads throw. No overlong or surrogate rejection.
pub fn cptFromUtf8(s: []const u8, offset: usize) Utf8Error!Decoded {
    if (offset >= s.len) return error.InvalidCharacter;
    const b0 = s[offset];
    if (b0 & 0x80 == 0) return .{ .cpt = b0, .len = 1 };
    if (b0 & 0x40 == 0) return error.InvalidCharacter;
    if (b0 & 0x20 == 0) {
        if (offset + 1 >= s.len or s[offset + 1] & 0xC0 != 0x80) return error.InvalidCharacter;
        return .{ .cpt = (@as(u32, b0 & 0x1f) << 6) | (s[offset + 1] & 0x3f), .len = 2 };
    }
    if (b0 & 0x10 == 0) {
        if (offset + 2 >= s.len or s[offset + 1] & 0xC0 != 0x80 or s[offset + 2] & 0xC0 != 0x80) return error.InvalidCharacter;
        return .{ .cpt = (@as(u32, b0 & 0x0f) << 12) | (@as(u32, s[offset + 1] & 0x3f) << 6) | (s[offset + 2] & 0x3f), .len = 3 };
    }
    if (b0 & 0x08 == 0) {
        if (offset + 3 >= s.len or s[offset + 1] & 0xC0 != 0x80 or s[offset + 2] & 0xC0 != 0x80 or s[offset + 3] & 0xC0 != 0x80) return error.InvalidCharacter;
        return .{
            .cpt = (@as(u32, b0 & 0x07) << 18) | (@as(u32, s[offset + 1] & 0x3f) << 12) | (@as(u32, s[offset + 2] & 0x3f) << 6) | (s[offset + 3] & 0x3f),
            .len = 4,
        };
    }
    return error.InvalidCharacter;
}

/// unicode_cpts_from_utf8(): a bad byte becomes U+FFFD and consumes 1 byte.
pub fn cptsFromUtf8(alloc: std.mem.Allocator, s: []const u8) std.mem.Allocator.Error![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, s.len);
    var offset: usize = 0;
    while (offset < s.len) {
        if (cptFromUtf8(s, offset)) |d| {
            try out.append(alloc, d.cpt);
            offset += d.len;
        } else |_| {
            offset += 1;
            try out.append(alloc, replacement);
        }
    }
    return out.toOwnedSlice(alloc);
}

/// unicode_cpt_to_utf8(): codepoints above 0x10FFFF are invalid (surrogates allowed).
pub fn cptToUtf8(cpt: u32, buf: *[4]u8) error{InvalidCodepoint}![]const u8 {
    if (cpt <= 0x7f) {
        buf[0] = @intCast(cpt);
        return buf[0..1];
    }
    if (cpt >= 0x80 and cpt <= 0x7ff) {
        buf[0] = 0xc0 | @as(u8, @intCast((cpt >> 6) & 0x1f));
        buf[1] = 0x80 | @as(u8, @intCast(cpt & 0x3f));
        return buf[0..2];
    }
    if (cpt >= 0x800 and cpt <= 0xffff) {
        buf[0] = 0xe0 | @as(u8, @intCast((cpt >> 12) & 0x0f));
        buf[1] = 0x80 | @as(u8, @intCast((cpt >> 6) & 0x3f));
        buf[2] = 0x80 | @as(u8, @intCast(cpt & 0x3f));
        return buf[0..3];
    }
    if (cpt >= 0x10000 and cpt <= 0x10ffff) {
        buf[0] = 0xf0 | @as(u8, @intCast((cpt >> 18) & 0x07));
        buf[1] = 0x80 | @as(u8, @intCast((cpt >> 12) & 0x3f));
        buf[2] = 0x80 | @as(u8, @intCast((cpt >> 6) & 0x3f));
        buf[3] = 0x80 | @as(u8, @intCast(cpt & 0x3f));
        return buf[0..4];
    }
    return error.InvalidCodepoint;
}

/// unicode_len_utf8(): UTF-8 char length from the lead byte.
pub fn lenUtf8(lead: u8) usize {
    const lookup = [16]usize{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
    return lookup[lead >> 4];
}

// GPT-2 byte-level BPE maps: printable latin-1 bytes map to themselves,
// every other byte maps to 256+n (n counting the "other" bytes ascending).
fn isDirectByte(b: u8) bool {
    return (b >= 0x21 and b <= 0x7E) or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE and b <= 0xFF);
}

const byte_cpts: [256]u32 = blk: {
    var t: [256]u32 = undefined;
    var n: u32 = 0;
    for (0..256) |i| {
        if (isDirectByte(i)) t[i] = @intCast(i) else {
            t[i] = 256 + n;
            n += 1;
        }
    }
    break :blk t;
};

/// unicode_byte_to_utf8(): codepoint representing `byte` in byte-encoded text.
pub fn byteToCpt(byte: u8) u32 {
    return byte_cpts[byte];
}

/// unicode_utf8_to_byte(): inverse of byteToCpt; null when `cpt` is not in the image.
pub fn cptToByte(cpt: u32) ?u8 {
    if (cpt < 0x100) return if (isDirectByte(@intCast(cpt))) @intCast(cpt) else null;
    if (cpt < 256 or cpt >= 256 + 69) return null;
    var n: u32 = cpt - 256;
    for (0..256) |i| {
        if (!isDirectByte(@intCast(i))) {
            if (n == 0) return @intCast(i);
            n -= 1;
        }
    }
    return null;
}

test "flags and tolower match llama.cpp tables" {
    try std.testing.expectEqual(fl_letter, flagsOf('a'));
    try std.testing.expectEqual(fl_whitespace | fl_control, flagsOf('\n'));
    try std.testing.expectEqual(fl_whitespace | fl_separator, flagsOf(0x00A0));
    try std.testing.expectEqual(fl_whitespace | fl_separator, flagsOf(0x2003));
    try std.testing.expectEqual(fl_number, flagsOf('5'));
    try std.testing.expectEqual(fl_accent_mark, flagsOf(0x0301));
    try std.testing.expectEqual(fl_symbol, flagsOf(0x2764));
    try std.testing.expectEqual(fl_control, flagsOf(0x200D)); // ZWJ (Cf) is CONTROL, non-zero
    try std.testing.expectEqual(fl_undefined, flagsOf(0x110000));
    try std.testing.expectEqual(@as(u32, 's'), toLower('S'));
    try std.testing.expectEqual(@as(u32, 0x00E9), toLower(0x00C9));
    try std.testing.expectEqual(@as(u32, '!'), toLower('!'));
}

test "utf8 round trip and llama.cpp error handling" {
    const d = try cptFromUtf8("\xF0\x9F\x98\x80", 0);
    try std.testing.expectEqual(@as(u32, 0x1F600), d.cpt);
    try std.testing.expectEqual(@as(u8, 4), d.len);
    try std.testing.expectError(error.InvalidCharacter, cptFromUtf8("\xE2\x82", 0));
    const cps = try cptsFromUtf8(std.testing.allocator, "a\xFF\xE2\x82\xAC");
    defer std.testing.allocator.free(cps);
    try std.testing.expectEqualSlices(u32, &.{ 'a', 0xFFFD, 0x20AC }, cps);
    var buf: [4]u8 = undefined;
    try std.testing.expectEqualSlices(u8, "\xF0\x9F\x98\x80", try cptToUtf8(0x1F600, &buf));
    try std.testing.expectError(error.InvalidCodepoint, cptToUtf8(0x110000, &buf));
    try std.testing.expectEqual(@as(usize, 2), lenUtf8(0xC4));
}

test "gpt2 byte maps" {
    try std.testing.expectEqual(@as(u32, '!'), byteToCpt('!'));
    try std.testing.expectEqual(@as(u32, 256 + 32), byteToCpt(' ')); // U+0120 "Ġ"
    try std.testing.expectEqual(@as(u32, 256 + 10), byteToCpt('\n')); // U+010A "Ċ"
    try std.testing.expectEqual(@as(u32, 0xE9), byteToCpt(0xE9));
    for (0..256) |i| {
        const cpt = byteToCpt(@intCast(i));
        try std.testing.expectEqual(@as(?u8, @intCast(i)), cptToByte(cpt));
    }
    try std.testing.expectEqual(@as(?u8, null), cptToByte(256 + 69));
    try std.testing.expectEqual(@as(?u8, null), cptToByte(0x7F)); // DEL is not a direct byte
    try std.testing.expectEqual(@as(?u8, null), cptToByte(0x1000));
}
