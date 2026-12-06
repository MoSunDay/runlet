const std = @import("std");

test {
    _ = @import("../tokenizer/unicode.zig");
    _ = @import("../tokenizer/pretokenize.zig");
    _ = @import("../tokenizer/bpe.zig");
    _ = @import("../tokenizer/tokenizer.zig");
}
