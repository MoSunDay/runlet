// Vocabulary loading + end-to-end tokenization on a tiny synthetic gpt2 GGUF
// built with the gguf builder: duplicate tokens/merges, empty tokens,
// special-token attributes/ordering and parse_special behaviour.

const std = @import("std");
const builder = @import("../gguf/builder.zig");
const model = @import("../gguf/model.zig");
const vocab_mod = @import("../tokenizer/vocab.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectEqualSlices = std.testing.expectEqualSlices;

// ids: 0 <|endoftext|> (control) 1 ! 2 a 3 b 4 ab 5 Ġ 6 Ġa 7 <|tool|> (user)
//      8 "" 9 a (dup) 10 <unk> (unknown) 11 c
const tokens = [_][]const u8{ "<|endoftext|>", "!", "a", "b", "ab", "\xC4\xA0", "\xC4\xA0a", "<|tool|>", "", "a", "<unk>", "c" };
const token_types = [_]i32{ 3, 1, 1, 1, 1, 1, 1, 4, 1, 1, 2, 1 };
const merges = [_][]const u8{ "a b", "\xC4\xA0 a", "a b" };

fn buildVocabModel(alloc: std.mem.Allocator, b: *builder.Buf) !*model.ModelView {
    try builder.header(b, 0, 5);
    try b.kvString("general.architecture", "test");
    try b.kvString("tokenizer.ggml.model", "gpt2");
    try b.kvStringArray("tokenizer.ggml.tokens", &tokens);
    try b.kvIntArray("tokenizer.ggml.token_type", &token_types);
    try b.kvStringArray("tokenizer.ggml.merges", &merges);
    return model.fromBytes(alloc, b.bytes());
}

fn tokenizeIds(tok: *tokenizer_mod.Tokenizer, alloc: std.mem.Allocator, text: []const u8, parse_special: bool, out: *std.ArrayList(u32)) ![]const u32 {
    out.clearRetainingCapacity();
    try tok.tokenize(alloc, text, parse_special, out);
    return out.items;
}

test "load: duplicates, empty tokens, special order, attributes" {
    const alloc = std.testing.allocator;
    var b = builder.Buf.init(alloc);
    defer b.deinit();
    const mv = try buildVocabModel(alloc, &b);
    defer model.close(mv);
    var v = try vocab_mod.load(alloc, mv);
    defer v.deinit();

    try expectEqual(@as(usize, tokens.len), v.tokens.len);
    try expect(v.owns_tokens); // one empty token forced a private copy
    try expectEqualStrings("[EMPTY_8]", v.tokens[8]);
    try expectEqual(@as(?u32, 9), v.textToToken("a")); // last duplicate wins
    try expectEqual(@as(?u32, 8), v.textToToken("[EMPTY_8]"));
    try expectEqual(@as(?u32, null), v.textToToken("zz"));
    try expectEqual(@as(?u32, 0), v.bpeRank("a", "b")); // first duplicate wins
    try expectEqual(@as(?u32, 1), v.bpeRank("\xC4\xA0", "a"));
    try expectEqual(@as(?u32, null), v.bpeRank("b", "a"));

    try expect(v.attr(0).control and v.attr(0).isSpecial() and v.attr(0).isControlOrUnknown());
    try expect(v.attr(7).user_defined and v.attr(7).isSpecial() and !v.attr(7).isControlOrUnknown());
    try expect(v.attr(10).unknown and v.attr(10).isControlOrUnknown());
    try expect(v.attr(1).normal and !v.attr(1).isSpecial());
    // specials sorted by text length descending
    try expectEqualSlices(u32, &.{ 0, 7, 10 }, v.special);
}

test "load rejects non-gpt2 vocabularies" {
    const alloc = std.testing.allocator;
    var b = builder.Buf.init(alloc);
    defer b.deinit();
    try builder.header(&b, 0, 1);
    try b.kvString("tokenizer.ggml.model", "llama");
    const mv = try model.fromBytes(alloc, b.bytes());
    defer model.close(mv);
    try std.testing.expectError(error.NotGpt2Vocab, vocab_mod.load(alloc, mv));
}

test "end-to-end BPE with specials" {
    const alloc = std.testing.allocator;
    var b = builder.Buf.init(alloc);
    defer b.deinit();
    const mv = try buildVocabModel(alloc, &b);
    defer model.close(mv);
    var v = try vocab_mod.load(alloc, mv);
    defer v.deinit();
    var tok = tokenizer_mod.Tokenizer.init(&v);
    defer tok.deinit(alloc);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(alloc);

    try expectEqualSlices(u32, &.{4}, try tokenizeIds(&tok, alloc, "ab", true, &ids));
    try expectEqualSlices(u32, &.{ 5, 4 }, try tokenizeIds(&tok, alloc, " ab", true, &ids)); // " ab" -> Ġ + ab
    try expectEqualSlices(u32, &.{ 1 }, try tokenizeIds(&tok, alloc, "!", true, &ids));
    try expectEqualSlices(u32, &.{ 9, 0, 3 }, try tokenizeIds(&tok, alloc, "a<|endoftext|>b", true, &ids));
    // CONTROL specials are not split when parse_special is false; unknown
    // single characters have no fallback token and disappear
    try expectEqualSlices(u32, &.{ 9, 3 }, try tokenizeIds(&tok, alloc, "a<|endoftext|>b", false, &ids));
    // USER_DEFINED specials are split regardless of parse_special
    try expectEqualSlices(u32, &.{ 9, 7, 3 }, try tokenizeIds(&tok, alloc, "a<|tool|>b", true, &ids));
    try expectEqualSlices(u32, &.{ 9, 7, 3 }, try tokenizeIds(&tok, alloc, "a<|tool|>b", false, &ids));
    try expectEqualSlices(u32, &.{}, try tokenizeIds(&tok, alloc, "", true, &ids));
    try expectEqual(@as(usize, 0), (try tokenizeIds(&tok, alloc, "zz", true, &ids)).len);
}
