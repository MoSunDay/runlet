// Byte-level BPE merge loop, a port of llm_tokenizer_bpe_session::tokenize
// (llama-vocab.cpp). Works on byte-encoded words; every symbol is a UTF-8
// character of that word (i.e. one original byte). All state lives in a
// reusable `Session` so tokenizing many words does not reallocate.

const std = @import("std");
const vocab_mod = @import("vocab.zig");
const unicode = @import("unicode.zig");

const Vocab = vocab_mod.Vocab;

/// llm_symbol: a byte range of the current word plus neighbour indices.
const Symbol = struct { prev: i32, next: i32, start: u32, n: u32 };

/// llm_bigram_bpe: candidate merge of symbols `left` and `right`.
const Bigram = struct {
    left: u32,
    right: u32,
    text_start: u32,
    text_len: u32,
    rank: u32,
};

/// Comparator of llama.cpp's priority queue: min rank, then min left index.
fn less(a: Bigram, b: Bigram) bool {
    return a.rank < b.rank or (a.rank == b.rank and a.left < b.left);
}

const Heap = struct {
    items: std.ArrayList(Bigram) = .empty,

    fn deinit(self: *Heap, alloc: std.mem.Allocator) void {
        self.items.deinit(alloc);
    }

    fn clearRetainingCapacity(self: *Heap) void {
        self.items.clearRetainingCapacity();
    }

    fn push(self: *Heap, alloc: std.mem.Allocator, b: Bigram) !void {
        const items = try self.items.addOne(alloc);
        items.* = b;
        var i = self.items.items.len - 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (!less(self.items.items[i], self.items.items[parent])) break;
            std.mem.swap(Bigram, &self.items.items[i], &self.items.items[parent]);
            i = parent;
        }
    }

    fn pop(self: *Heap) Bigram {
        const items = self.items.items;
        const top = items[0];
        const last = items.len - 1;
        items[0] = items[last];
        self.items.items.len = last;
        var i: usize = 0;
        while (true) {
            const l = 2 * i + 1;
            if (l >= last) break;
            const r = l + 1;
            var best = l;
            if (r < last and less(items[r], items[l])) best = r;
            if (!less(items[best], items[i])) break;
            std.mem.swap(Bigram, &items[best], &items[i]);
            i = best;
        }
        return top;
    }
};

/// Scratch buffers shared across words (explicit state, no globals).
pub const Session = struct {
    symbols: std.ArrayList(Symbol) = .empty,
    queue: Heap = .{},

    pub fn deinit(self: *Session, alloc: std.mem.Allocator) void {
        self.queue.deinit(alloc);
        self.symbols.deinit(alloc);
        self.* = undefined;
    }

    /// Tokenizes one byte-encoded word, appending ids to `out`.
    pub fn tokenizeWord(self: *Session, alloc: std.mem.Allocator, v: *const Vocab, word: []const u8, out: *std.ArrayList(u32)) !void {
        self.symbols.clearRetainingCapacity();
        self.queue.clearRetainingCapacity();

        // split into UTF-8 characters (unicode_len_utf8 on the lead byte)
        var offset: usize = 0;
        while (offset < word.len) {
            const n = @min(word.len - offset, unicode.lenUtf8(word[offset]));
            const index: i32 = @intCast(self.symbols.items.len);
            const next = offset + n;
            try self.symbols.append(alloc, .{
                .prev = index - 1,
                .next = if (next == word.len) -1 else index + 1,
                .start = @intCast(offset),
                .n = @intCast(n),
            });
            offset = next;
        }
        const nsym: i32 = @intCast(self.symbols.items.len);
        var i: i32 = 1;
        while (i < nsym) : (i += 1) try self.addNewBigram(alloc, v, word, i - 1, i);

        while (self.queue.items.items.len > 0) {
            const bigram = self.queue.pop();
            const syms = self.symbols.items;
            const left = &syms[bigram.left];
            const right = &syms[bigram.right];
            if (left.n == 0 or right.n == 0) continue;
            if (!self.isCurrent(word, bigram, left.*, right.*)) continue;

            // merge right into left and unlink right
            left.n += right.n;
            right.n = 0;
            left.next = right.next;
            if (right.next >= 0) syms[@intCast(right.next)].prev = @intCast(bigram.left);

            try self.addNewBigram(alloc, v, word, left.prev, @intCast(bigram.left));
            try self.addNewBigram(alloc, v, word, @intCast(bigram.left), left.next);
        }

        for (self.symbols.items) |sym| {
            if (sym.n == 0) continue;
            const text = word[sym.start..][0..sym.n];
            if (v.textToToken(text)) |id| {
                try out.append(alloc, id);
                continue;
            }
            // fallback: every single byte of the encoded text (byte_encode)
            for (0..text.len) |j| {
                if (v.textToToken(text[j .. j + 1])) |id| try out.append(alloc, id);
            }
        }
    }

    /// left_token + right_token == bigram.text, without building strings.
    fn isCurrent(self: *Session, word: []const u8, bigram: Bigram, left: Symbol, right: Symbol) bool {
        _ = self;
        if (@as(usize, left.n) + right.n != bigram.text_len) return false;
        const lt = word[left.start..][0..left.n];
        const rt = word[right.start..][0..right.n];
        const bt = word[bigram.text_start..][0..bigram.text_len];
        return std.mem.eql(u8, lt, bt[0..lt.len]) and std.mem.eql(u8, rt, bt[lt.len..]);
    }

    /// add_new_bigram: ranks the pair (left, right) and queues it when known.
    fn addNewBigram(self: *Session, alloc: std.mem.Allocator, v: *const Vocab, word: []const u8, left: i32, right: i32) !void {
        if (left == -1 or right == -1) return;
        const syms = self.symbols.items;
        const l = syms[@intCast(left)];
        const r = syms[@intCast(right)];
        const lt = word[l.start..][0..l.n];
        const rt = word[r.start..][0..r.n];
        const rank = v.bpeRank(lt, rt) orelse return;
        try self.queue.push(alloc, .{
            .left = @intCast(left),
            .right = @intCast(right),
            .text_start = l.start,
            .text_len = l.n + r.n,
            .rank = rank,
        });
    }
};

test "min-heap orders by (rank, left)" {
    var h: Heap = .{};
    defer h.deinit(std.testing.allocator);
    const alloc = std.testing.allocator;
    for ([_]Bigram{
        .{ .left = 3, .right = 4, .text_start = 0, .text_len = 0, .rank = 5 },
        .{ .left = 1, .right = 2, .text_start = 0, .text_len = 0, .rank = 5 },
        .{ .left = 9, .right = 10, .text_start = 0, .text_len = 0, .rank = 1 },
        .{ .left = 0, .right = 1, .text_start = 0, .text_len = 0, .rank = 7 },
    }) |b| try h.push(alloc, b);
    try std.testing.expectEqual(@as(u32, 9), h.pop().left);
    try std.testing.expectEqual(@as(u32, 1), h.pop().left);
    try std.testing.expectEqual(@as(u32, 3), h.pop().left);
    try std.testing.expectEqual(@as(u32, 0), h.pop().left);
    try std.testing.expectEqual(@as(usize, 0), h.items.items.len);
}

