// Top-level text tokenization = llama.cpp llama_vocab::impl::tokenize for BPE
// vocabularies: special-token partition of the raw text (parse_special), then
// qwen35 pre-tokenization + byte-level BPE per raw fragment.

const std = @import("std");
const vocab_mod = @import("vocab.zig");
const bpe = @import("bpe.zig");
const pretokenize = @import("pretokenize.zig");

pub const Vocab = vocab_mod.Vocab;

/// One piece of the raw text after the special-token partition
/// (fragment_buffer_variant): a byte range of the input or a token id.
const Fragment = struct { start: u32, len: u32, token: ?u32 = null };

pub const Tokenizer = struct {
    vocab: *const Vocab,
    session: bpe.Session = .{},
    fragments: std.ArrayList(Fragment) = .empty,
    scratch: std.ArrayList(Fragment) = .empty,

    pub fn init(v: *const Vocab) Tokenizer {
        return .{ .vocab = v };
    }

    pub fn deinit(self: *Tokenizer, alloc: std.mem.Allocator) void {
        self.scratch.deinit(alloc);
        self.fragments.deinit(alloc);
        self.session.deinit(alloc);
        self.* = undefined;
    }

    /// Appends the token ids of `text` to `out` (no BOS/EOS added).
    pub fn tokenize(self: *Tokenizer, alloc: std.mem.Allocator, text: []const u8, parse_special: bool, out: *std.ArrayList(u32)) !void {
        if (text.len == 0) return;
        self.fragments.clearRetainingCapacity();
        try self.fragments.append(alloc, .{ .start = 0, .len = @intCast(text.len) });
        for (self.vocab.special) |id| {
            if (!parse_special and self.vocab.attr(id).isControlOrUnknown()) continue;
            try self.splitOnSpecial(alloc, text, id);
        }
        for (self.fragments.items) |fr| {
            if (fr.token) |id| {
                try out.append(alloc, id);
                continue;
            }
            var words = try pretokenize.pretokenize(alloc, text[fr.start..][0..fr.len]);
            defer words.deinit(alloc);
            for (words.items) |w| try self.session.tokenizeWord(alloc, self.vocab, w, out);
        }
    }

    /// tokenizer_st_partition for one special token: every raw fragment is cut
    /// at each occurrence (first to last) into raw / token / raw pieces.
    fn splitOnSpecial(self: *Tokenizer, alloc: std.mem.Allocator, text: []const u8, id: u32) !void {
        const needle = self.vocab.tokens[id];
        self.scratch.clearRetainingCapacity();
        for (self.fragments.items) |fr| {
            if (fr.token != null) {
                try self.scratch.append(alloc, fr);
                continue;
            }
            const end: usize = fr.start + fr.len;
            var base: usize = fr.start;
            while (std.mem.indexOfPos(u8, text[0..end], base, needle)) |match| {
                if (match > base) try self.scratch.append(alloc, .{ .start = @intCast(base), .len = @intCast(match - base) });
                try self.scratch.append(alloc, .{ .start = @intCast(match), .len = @intCast(needle.len), .token = id });
                base = match + needle.len;
            }
            if (base < end) try self.scratch.append(alloc, .{ .start = @intCast(base), .len = @intCast(end - base) });
        }
        std.mem.swap(std.ArrayList(Fragment), &self.fragments, &self.scratch);
    }
};
