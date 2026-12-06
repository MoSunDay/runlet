// Tokenizer vocabulary read from a GGUF model: token strings, token types,
// BPE merge ranks and the special-token list, mirroring llama_vocab::impl::load
// (llama-vocab.cpp) for the "gpt2" BPE vocabulary type.
//
// Token and merge strings are zero-copy slices into the mmap and stay in
// their byte-encoded (GPT-2 byte-level) form: the BPE stage compares them
// directly, exactly like llama.cpp's token_to_id / bpe_ranks.

const std = @import("std");
const model = @import("../gguf/model.zig");

pub const LoadError = error{
    NotGpt2Vocab,
    MissingTokens,
    MissingTokenType,
    MissingMerges,
    TypeArrayTooShort,
    UnsupportedModel,
    OutOfMemory,
};

/// enum llama_token_type (gguf token_type array values).
pub const TokenType = enum(i32) { undefined = 0, normal = 1, unknown = 2, control = 3, user_defined = 4, unused = 5, byte = 6, _ };

/// llama_token_attr bits (lstrip/rstrip are SPM/phi-only and not modelled).
pub const Attr = struct {
    unknown: bool = false,
    unused: bool = false,
    normal: bool = true,
    control: bool = false,
    user_defined: bool = false,
    byte: bool = false,

    /// Tokens the special-token pre-pass splits on (CONTROL | USER_DEFINED | UNKNOWN).
    pub fn isSpecial(self: Attr) bool {
        return self.control or self.user_defined or self.unknown;
    }

    /// CONTROL | UNKNOWN: skipped by the pre-pass when parse_special is false
    /// (user-defined tokens are still split, like llama.cpp).
    pub fn isControlOrUnknown(self: Attr) bool {
        return self.control or self.unknown;
    }
};

/// Merge pair: two byte-encoded vocabulary strings.
pub const Pair = struct { left: []const u8, right: []const u8 };

pub const PairContext = struct {
    pub fn hash(_: PairContext, k: Pair) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(k.left);
        h.update(&[1]u8{0});
        h.update(k.right);
        return h.final();
    }
    pub fn eql(_: PairContext, a: Pair, b: Pair) bool {
        return std.mem.eql(u8, a.left, b.left) and std.mem.eql(u8, a.right, b.right);
    }
};

pub const RankMap = std.HashMap(Pair, u32, PairContext, 80);

pub const Vocab = struct {
    alloc: std.mem.Allocator,
    /// byte-encoded token text per id (empty tokens renamed "[EMPTY_<i>]")
    tokens: []const []const u8,
    token_types: []const i32,
    /// text -> id (last duplicate wins, like token_to_id[word] = i)
    token_to_id: std.StringHashMap(u32),
    /// (left, right) -> merge index (first duplicate wins, like emplace)
    bpe_ranks: RankMap,
    /// ids with CONTROL | USER_DEFINED | UNKNOWN attr, longest text first
    special: []const u32,
    /// true when `tokens` is a private copy holding "[EMPTY_i]" strings
    owns_tokens: bool = false,

    pub fn deinit(self: *Vocab) void {
        self.alloc.free(self.special);
        self.bpe_ranks.deinit();
        self.token_to_id.deinit();
        if (self.owns_tokens) freeOwnedTokens(self.alloc, self.tokens);
        self.* = undefined;
    }

    pub fn textToToken(self: *const Vocab, text: []const u8) ?u32 {
        return self.token_to_id.get(text);
    }

    /// find_bpe_rank(): null when the pair has no merge entry.
    pub fn bpeRank(self: *const Vocab, left: []const u8, right: []const u8) ?u32 {
        return self.bpe_ranks.get(.{ .left = left, .right = right });
    }

    pub fn attr(self: *const Vocab, id: u32) Attr {
        const tt: TokenType = @enumFromInt(self.token_types[id]);
        return switch (tt) {
            .undefined => .{ .normal = false },
            .unknown => .{ .normal = false, .unknown = true },
            .unused => .{ .normal = false, .unused = true },
            .control => .{ .normal = false, .control = true },
            .user_defined => .{ .normal = false, .user_defined = true },
            .byte => .{ .normal = false, .byte = true },
            .normal => .{},
            _ => .{ .normal = false },
        };
    }

    fn isSpecialToken(self: *const Vocab, id: u32) bool {
        return self.attr(id).isSpecial();
    }
};

fn splitMerge(word: []const u8) Pair {
    // word.find(' ', 1): the first space at index >= 1; none -> ("", "")
    if (word.len < 2) return .{ .left = "", .right = "" };
    const pos = std.mem.indexOfScalarPos(u8, word, 1, ' ') orelse return .{ .left = "", .right = "" };
    return .{ .left = word[0..pos], .right = word[pos + 1 ..] };
}

fn buildSpecial(alloc: std.mem.Allocator, v: *const Vocab) std.mem.Allocator.Error![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(alloc);
    for (0..v.tokens.len) |id| {
        if (v.isSpecialToken(@intCast(id))) try list.append(alloc, @intCast(id));
    }
    // longest text first; ties keep id order (llama.cpp uses std::sort here)
    const items = try list.toOwnedSlice(alloc);
    std.mem.sort(u32, items, v.tokens, struct {
        fn lessThan(tokens: []const []const u8, a: u32, b: u32) bool {
            return tokens[a].len > tokens[b].len;
        }
    }.lessThan);
    return items;
}

fn freeOwnedTokens(alloc: std.mem.Allocator, tokens: []const []const u8) void {
    for (tokens) |t| {
        if (std.mem.startsWith(u8, t, "[EMPTY_")) alloc.free(t);
    }
    alloc.free(tokens);
}

/// Loads the gpt2 BPE vocabulary of `mv` (token strings must stay mapped).
pub fn load(alloc: std.mem.Allocator, mv: *const model.ModelView) LoadError!Vocab {
    const kvs = mv.kvs();
    const vocab_model = kvs.getString("tokenizer.ggml.model") orelse return error.UnsupportedModel;
    if (!std.mem.eql(u8, vocab_model, "gpt2")) return error.NotGpt2Vocab;

    const src_tokens = kvs.getStringArray("tokenizer.ggml.tokens") orelse return error.MissingTokens;
    const tt = kvs.getArray("tokenizer.ggml.token_type") orelse return error.MissingTokenType;
    const types_arr = switch (tt.value) {
        .int32 => |t| t,
        else => return error.MissingTokenType,
    };
    if (types_arr.len < src_tokens.len) return error.TypeArrayTooShort;
    const merges = kvs.getStringArray("tokenizer.ggml.merges") orelse return error.MissingMerges;

    // empty tokens become "[EMPTY_<i>]" (text + lookup key); rare, so only
    // materialise a private copy of the token table when needed
    var tokens: []const []const u8 = src_tokens;
    var n_empty: usize = 0;
    for (src_tokens) |t| {
        if (t.len == 0) n_empty += 1;
    }
    if (n_empty > 0) {
        const copy = try alloc.alloc([]const u8, src_tokens.len);
        @memcpy(copy, src_tokens);
        errdefer freeOwnedTokens(alloc, copy);
        for (copy, 0..) |*t, i| {
            if (t.len == 0) t.* = try std.fmt.allocPrint(alloc, "[EMPTY_{d}]", .{i});
        }
        tokens = copy;
    }
    errdefer if (n_empty > 0) freeOwnedTokens(alloc, tokens);

    var token_to_id = std.StringHashMap(u32).init(alloc);
    errdefer token_to_id.deinit();
    try token_to_id.ensureTotalCapacity(@intCast(tokens.len));
    for (tokens, 0..) |t, i| token_to_id.putAssumeCapacity(t, @intCast(i)); // last wins

    var bpe_ranks = RankMap.init(alloc);
    errdefer bpe_ranks.deinit();
    try bpe_ranks.ensureTotalCapacity(@intCast(merges.len));
    for (merges, 0..) |m, i| {
        const gop = bpe_ranks.getOrPutAssumeCapacity(splitMerge(m));
        if (!gop.found_existing) gop.value_ptr.* = @intCast(i); // first wins (emplace)
    }

    var v = Vocab{
        .alloc = alloc,
        .tokens = tokens,
        .token_types = types_arr[0..src_tokens.len],
        .token_to_id = token_to_id,
        .owns_tokens = n_empty > 0,
        .bpe_ranks = bpe_ranks,
        .special = &.{},
    };
    v.special = try buildSpecial(alloc, &v);
    return v;
}
