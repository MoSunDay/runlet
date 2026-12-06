// Qwen3.5 pre-tokenizer: a literal port of llama.cpp's hand-written scanner
// unicode_regex_split_custom_qwen35 (src/unicode.cpp), which stands in for
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//   ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// The scanner walks codepoints (invalid UTF-8 bytes already became U+FFFD),
// then every word is rebuilt from codepoints and GPT-2 byte-encoded so the
// BPE stage can match the vocabulary strings stored in the GGUF file.

const std = @import("std");
const unicode = @import("unicode.zig");

const fl_letter = unicode.fl_letter;
const fl_accent_mark = unicode.fl_accent_mark;
const fl_number = unicode.fl_number;
const fl_whitespace = unicode.fl_whitespace;
const fl_word_like = unicode.fl_word_like;
const out_of_range = unicode.out_of_range;

pub const Span = struct { start: u32, end: u32 };

/// Byte-encoded words sharing one buffer.
pub const Words = struct {
    buf: []u8,
    items: [][]const u8,

    pub fn deinit(self: *Words, alloc: std.mem.Allocator) void {
        alloc.free(self.items);
        alloc.free(self.buf);
        self.* = undefined;
    }
};

fn flagsAt(cpts: []const u32, pos: usize) u16 {
    return if (pos < cpts.len) unicode.flagsOf(cpts[pos]) else 0;
}

fn cptAt(cpts: []const u32, pos: usize) u32 {
    return if (pos < cpts.len) cpts[pos] else out_of_range;
}

fn isWs(f: u16) bool {
    return f & fl_whitespace != 0;
}

fn isWordClass(f: u16) bool {
    return f & (fl_letter | fl_accent_mark | fl_number) != 0;
}

/// _add_token: emits [prev_end, end) when non-empty; returns its length.
fn addSpan(prev_end: *usize, end: usize, out: *std.ArrayList(Span), alloc: std.mem.Allocator) !usize {
    const len = end - prev_end.*;
    if (len > 0) try out.append(alloc, .{ .start = @intCast(prev_end.*), .end = @intCast(end) });
    prev_end.* = end;
    return len;
}

/// Appends the qwen35 word boundaries of `cpts` (one chunk) to `out`.
pub fn qwen35Split(cpts: []const u32, alloc: std.mem.Allocator, out: *std.ArrayList(Span)) !void {
    const end = cpts.len;
    var prev_end: usize = 0;
    var pos: usize = 0;
    while (pos < end) {
        const cpt = cpts[pos];
        const flags = flagsAt(cpts, pos);

        // regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)  (case insensitive)
        if (cpt == '\'' and pos + 1 < end) {
            const next = unicode.toLower(cpts[pos + 1]);
            if (next == 's' or next == 't' or next == 'm' or next == 'd') {
                pos += try addSpan(&prev_end, pos + 2, out, alloc);
                continue;
            }
            if (pos + 2 < end) {
                const nn = unicode.toLower(cpts[pos + 2]);
                if ((next == 'r' and nn == 'e') or (next == 'v' and nn == 'e') or (next == 'l' and nn == 'l')) {
                    pos += try addSpan(&prev_end, pos + 3, out, alloc);
                    continue;
                }
            }
        }

        // regex: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' or cpt == '\n' or flags & fl_number != 0)) {
            const next = flagsAt(cpts, pos + 1);
            if (flags & fl_letter != 0 or flags & fl_accent_mark != 0 or next & fl_accent_mark != 0 or next & fl_letter != 0) {
                pos += 1;
                while (flagsAt(cpts, pos) & (fl_letter | fl_accent_mark) != 0) pos += 1;
                _ = try addSpan(&prev_end, pos, out, alloc);
                continue;
            }
        }

        // regex: \p{N}  (single digit)
        if (flags & fl_number != 0) {
            pos += 1;
            _ = try addSpan(&prev_end, pos, out, alloc);
            continue;
        }

        // regex: ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        var flags2 = if (cpt == ' ') flagsAt(cpts, pos + 1) else flags;
        if (!isWordClass(flags2) and !isWs(flags2) and flags != 0) {
            pos += @intFromBool(cpt == ' ');
            while (!isWordClass(flags2) and !isWs(flags2) and flags2 != 0) {
                pos += 1;
                flags2 = flagsAt(cpts, pos);
            }
            var cpt2 = cptAt(cpts, pos);
            while (cpt2 == '\r' or cpt2 == '\n') {
                pos += 1;
                cpt2 = cptAt(cpts, pos);
            }
            _ = try addSpan(&prev_end, pos, out, alloc);
            continue;
        }

        // regex: \s*[\r\n]+ | \s+(?!\S) | \s+
        var num_ws: usize = 0;
        var last_end_r_or_n: usize = 0;
        while (isWs(flagsAt(cpts, pos + num_ws))) {
            const cpt2 = cptAt(cpts, pos + num_ws);
            if (cpt2 == '\r' or cpt2 == '\n') last_end_r_or_n = pos + num_ws + 1;
            num_ws += 1;
        }
        if (last_end_r_or_n > 0) {
            pos = last_end_r_or_n;
            _ = try addSpan(&prev_end, pos, out, alloc);
            continue;
        }
        if (num_ws > 1 and cptAt(cpts, pos + num_ws) != out_of_range) {
            pos += num_ws - 1;
            _ = try addSpan(&prev_end, pos, out, alloc);
            continue;
        }
        if (num_ws > 0) {
            pos += num_ws;
            _ = try addSpan(&prev_end, pos, out, alloc);
            continue;
        }

        // no matches: single codepoint
        pos += 1;
        _ = try addSpan(&prev_end, pos, out, alloc);
    }
}

// GPT-2 byte encoding table: utf8(byte_to_unicode(b)) for every byte.
const enc_len: [256]u8 = blk: {
    var lens: [256]u8 = undefined;
    for (0..256) |i| {
        const cpt = unicode.byteToCpt(@intCast(i));
        lens[i] = if (cpt <= 0x7f) 1 else if (cpt <= 0x7ff) 2 else 3;
    }
    break :blk lens;
};

const enc_table: [256][3]u8 = blk: {
    var t: [256][3]u8 = undefined;
    for (0..256) |i| {
        const cpt = unicode.byteToCpt(@intCast(i));
        var e = t[i];
        if (cpt <= 0x7f) {
            e[0] = @intCast(cpt);
        } else if (cpt <= 0x7ff) {
            e[0] = 0xc0 | @as(u8, @intCast((cpt >> 6) & 0x1f));
            e[1] = 0x80 | @as(u8, @intCast(cpt & 0x3f));
        } else {
            e[0] = 0xe0 | @as(u8, @intCast((cpt >> 12) & 0x0f));
            e[1] = 0x80 | @as(u8, @intCast((cpt >> 6) & 0x3f));
            e[2] = 0x80 | @as(u8, @intCast(cpt & 0x3f));
        }
        t[i] = e;
    }
    break :blk t;
};

/// unicode_byte_to_utf8(): appends the codepoint of `byte` to `out`.
pub fn encodeByte(byte: u8, out: *std.ArrayList(u8), alloc: std.mem.Allocator) !void {
    const n = enc_len[byte];
    try out.appendSlice(alloc, enc_table[byte][0..n]);
}

/// Decodes a byte-encoded word back to raw bytes (null if some codepoint is
/// outside the GPT-2 byte range). `buf` must have at least `word.len` bytes.
pub fn decodeToBytes(word: []const u8, buf: []u8) ?[]const u8 {
    var n: usize = 0;
    var off: usize = 0;
    while (off < word.len) {
        const d = unicode.cptFromUtf8(word, off) catch return null;
        const b = unicode.cptToByte(d.cpt) orelse return null;
        buf[n] = b;
        n += 1;
        off += d.len;
    }
    return buf[0..n];
}

/// Splits `text` into byte-encoded words (qwen35 pre-tokenization).
pub fn pretokenize(alloc: std.mem.Allocator, text: []const u8) !Words {
    const cpts = try unicode.cptsFromUtf8(alloc, text);
    defer alloc.free(cpts);
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(alloc);
    try qwen35Split(cpts, alloc, &spans);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);
    // offsets first; slices only after the buffer stops moving (toOwnedSlice)
    const offsets = try alloc.alloc(usize, spans.items.len + 1);
    defer alloc.free(offsets);
    var tmp: [4]u8 = undefined;
    for (spans.items, 0..) |sp, i| {
        offsets[i] = buf.items.len;
        for (cpts[sp.start..sp.end]) |cpt| {
            const utf8 = try unicode.cptToUtf8(cpt, &tmp);
            for (utf8) |b| try encodeByte(b, &buf, alloc);
        }
    }
    offsets[spans.items.len] = buf.items.len;
    const final = try buf.toOwnedSlice(alloc);
    const items = try alloc.alloc([]const u8, spans.items.len);
    for (items, 0..) |*item, i| item.* = final[offsets[i]..offsets[i + 1]];
    return .{ .buf = final, .items = items };
}

/// Renders byte-encoded words as raw text separated by '|', for tests/diagnostics.
pub fn debugRender(alloc: std.mem.Allocator, words: []const []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var scratch = try alloc.alloc(u8, 1024);
    defer alloc.free(scratch);
    for (words, 0..) |w, i| {
        if (i > 0) try out.append(alloc, '|');
        const raw = decodeToBytes(w, scratch[0..@min(w.len, scratch.len)]) orelse {
            try out.appendSlice(alloc, "<invalid>");
            continue;
        };
        for (raw) |b| {
            if (b >= 0x20 and b < 0x7f) {
                try out.append(alloc, b);
            } else {
                try out.appendSlice(alloc, "<");
                try out.print(alloc, "{X:0>2}", .{b});
                try out.append(alloc, '>');
            }
        }
    }
    return out.toOwnedSlice(alloc);
}

test "qwen35 split: words, digits, punctuation, contractions" {
    const alloc = std.testing.allocator;
    var words = try pretokenize(alloc, "Hello, world! It's Peter's and they're ALL we've got. I'd go, you'll see. o'clock rock 'n' roll.");
    defer words.deinit(alloc);
    const s = try debugRender(alloc, words.items);
    defer alloc.free(s);
    try std.testing.expectEqualStrings(
        // "rock 'n' roll": 'n is not a contraction, so "'" and "n" are separate words
        "Hello|,| world|!| It|'s| Peter|'s| and| they|'re| ALL| we|'ve| got|.| I|'d| go|,| you|'ll| see|.| o|'clock| rock| '|n|'| roll|.",
        s,
    );
}

test "qwen35 split: digits, whitespace rules, newlines, combining marks" {
    const alloc = std.testing.allocator;
    var words = try pretokenize(alloc, "a  b   12345 x \ny\r\nz  \n w\t\tv  ");
    defer words.deinit(alloc);
    const s = try debugRender(alloc, words.items);
    defer alloc.free(s);
    // "a  b" -> "a", " ", " b"  (\s+(?!\S) keeps all but one space with the word)
    // "   1" -> "  ", " ", then single digits
    try std.testing.expectEqualStrings("a| | b|  | |1|2|3|4|5| x| <0A>|y|<0D><0A>|z|  <0A>| w|<09>|<09>v|  ", s);

    var m = try pretokenize(alloc, "e\xCC\x81cole \xE2\x9D\xA4\xEF\xB8\x8F ok");
    defer m.deinit(alloc);
    const t = try debugRender(alloc, m.items);
    defer alloc.free(t);
    // U+0301 (Mn) joins the letter run; U+FE0F (Mn) is an accent mark so the
    // symbol run " \u2764" stops before it and VS16 becomes its own word.
    try std.testing.expectEqualStrings("e<CC><81>cole| <E2><9D><A4>|<EF><B8><8F>| ok", t);
}
