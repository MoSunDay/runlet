// Test entry: module root is src/, so tests may import ../-free via tests/ relative paths.
test {
    _ = @import("tests/all_tests_inner.zig");
}
