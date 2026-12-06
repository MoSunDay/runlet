// GGUF container types: magic/version constants, KV value types, ggml tensor
// types and their block geometry. Numbers mirror ggml/include/ggml.h,
// ggml/src/ggml.c type_traits[] and ggml/include/gguf.h of llama.cpp.

pub const magic = "GGUF";
pub const version: u32 = 3;
pub const default_alignment: u32 = 32;
pub const max_dims = 4;

pub const header_size = 4 + 4 + 8 + 8; // magic + version + tensor_count + kv_count

pub const ValueType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
    _,

    pub fn name(self: ValueType) []const u8 {
        return switch (self) {
            .uint8 => "u8",
            .int8 => "i8",
            .uint16 => "u16",
            .int16 => "i16",
            .uint32 => "u32",
            .int32 => "i32",
            .float32 => "f32",
            .bool => "bool",
            .string => "str",
            .array => "arr",
            .uint64 => "u64",
            .int64 => "i64",
            .float64 => "f64",
            _ => "unknown",
        };
    }

    pub fn scalarSize(self: ValueType) ?usize {
        return switch (self) {
            .uint8, .int8, .bool => 1,
            .uint16, .int16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64, .float64 => 8,
            else => null,
        };
    }
};

/// ggml_type (ggml.h). Values 4,5,31..33,36..38 are removed/reserved slots.
pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_K = 10,
    q3_K = 11,
    q4_K = 12,
    q5_K = 13,
    q6_K = 14,
    q8_K = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    q1_0 = 41,
    _,

    pub const count = 42;

    pub fn fromU32(v: u32) ?GgmlType {
        if (v >= count) return null;
        return switch (v) {
            4, 5, 31, 32, 33, 36, 37, 38 => null,
            else => @enumFromInt(v),
        };
    }

    /// ggml type name as used by llama.cpp ("iq4_nl", "f32", ...).
    pub fn name(self: GgmlType) []const u8 {
        const info = tensorTypeInfo(self) orelse return "unknown";
        return info.type_name;
    }
};

pub const TensorTypeInfo = struct {
    type_name: []const u8,
    /// elements per block (ggml_blck_size)
    block_size: u64,
    /// bytes per block (ggml_type_size)
    type_size: u64,
};

/// Returns null for removed/reserved type ids.
pub fn tensorTypeInfo(t: GgmlType) ?TensorTypeInfo {
    return switch (t) {
        .f32 => .{ .type_name = "f32", .block_size = 1, .type_size = 4 },
        .f16 => .{ .type_name = "f16", .block_size = 1, .type_size = 2 },
        .bf16 => .{ .type_name = "bf16", .block_size = 1, .type_size = 2 },
        .f64 => .{ .type_name = "f64", .block_size = 1, .type_size = 8 },
        .i8 => .{ .type_name = "i8", .block_size = 1, .type_size = 1 },
        .i16 => .{ .type_name = "i16", .block_size = 1, .type_size = 2 },
        .i32 => .{ .type_name = "i32", .block_size = 1, .type_size = 4 },
        .i64 => .{ .type_name = "i64", .block_size = 1, .type_size = 8 },
        .q4_0 => .{ .type_name = "q4_0", .block_size = 32, .type_size = 18 },
        .q4_1 => .{ .type_name = "q4_1", .block_size = 32, .type_size = 20 },
        .q5_0 => .{ .type_name = "q5_0", .block_size = 32, .type_size = 22 },
        .q5_1 => .{ .type_name = "q5_1", .block_size = 32, .type_size = 24 },
        .q8_0 => .{ .type_name = "q8_0", .block_size = 32, .type_size = 34 },
        .q8_1 => .{ .type_name = "q8_1", .block_size = 32, .type_size = 36 },
        .q2_K => .{ .type_name = "q2_K", .block_size = 256, .type_size = 84 },
        .q3_K => .{ .type_name = "q3_K", .block_size = 256, .type_size = 110 },
        .q4_K => .{ .type_name = "q4_K", .block_size = 256, .type_size = 144 },
        .q5_K => .{ .type_name = "q5_K", .block_size = 256, .type_size = 176 },
        .q6_K => .{ .type_name = "q6_K", .block_size = 256, .type_size = 210 },
        .q8_K => .{ .type_name = "q8_K", .block_size = 256, .type_size = 292 },
        .iq2_xxs => .{ .type_name = "iq2_xxs", .block_size = 256, .type_size = 66 },
        .iq2_xs => .{ .type_name = "iq2_xs", .block_size = 256, .type_size = 74 },
        .iq2_s => .{ .type_name = "iq2_s", .block_size = 256, .type_size = 82 },
        .iq3_xxs => .{ .type_name = "iq3_xxs", .block_size = 256, .type_size = 98 },
        .iq3_s => .{ .type_name = "iq3_s", .block_size = 256, .type_size = 110 },
        .iq1_s => .{ .type_name = "iq1_s", .block_size = 256, .type_size = 50 },
        .iq1_m => .{ .type_name = "iq1_m", .block_size = 256, .type_size = 56 },
        .iq4_nl => .{ .type_name = "iq4_nl", .block_size = 32, .type_size = 18 },
        .iq4_xs => .{ .type_name = "iq4_xs", .block_size = 256, .type_size = 136 },
        .tq1_0 => .{ .type_name = "tq1_0", .block_size = 256, .type_size = 54 },
        .tq2_0 => .{ .type_name = "tq2_0", .block_size = 256, .type_size = 66 },
        .mxfp4 => .{ .type_name = "mxfp4", .block_size = 32, .type_size = 17 },
        .nvfp4 => .{ .type_name = "nvfp4", .block_size = 64, .type_size = 36 },
        .q1_0 => .{ .type_name = "q1_0", .block_size = 128, .type_size = 18 },
        _ => null,
    };
}

/// ggml_nbytes(): ne[0] is the contiguous row; remaining dims are multiplied in.
pub fn tensorNbytes(t: GgmlType, ne: []const u64) u64 {
    const info = tensorTypeInfo(t) orelse return 0;
    var n: u64 = 1;
    for (ne) |d| {
        if (d == 0) return 0;
        n *|= d;
    }
    if (info.block_size == 1) return n * info.type_size;
    return (n / info.block_size) * info.type_size;
}

pub fn alignPad(v: u64, alignment: u64) u64 {
    if (alignment == 0) return v;
    const rem = v % alignment;
    return if (rem == 0) v else v + (alignment - rem);
}

test "block geometry matches ggml type_traits" {
    try @import("std").testing.expectEqual(@as(u64, 18), tensorTypeInfo(.iq4_nl).?.type_size);
    try @import("std").testing.expectEqual(@as(u64, 32), tensorTypeInfo(.iq4_nl).?.block_size);
    try @import("std").testing.expectEqual(@as(u64, 20), tensorTypeInfo(.q4_1).?.type_size);
    try @import("std").testing.expectEqual(@as(u64, 210), tensorTypeInfo(.q6_K).?.type_size);
    try @import("std").testing.expectEqual(@as(u64, 4 * 34), tensorNbytes(.q8_0, &.{ 64, 2 }));
    try @import("std").testing.expectEqual(@as(u64, 0), tensorNbytes(.f32, &.{ 0, 1 }));
    try @import("std").testing.expect(GgmlType.fromU32(4) == null);
    try @import("std").testing.expect(GgmlType.fromU32(30) != null);
}
