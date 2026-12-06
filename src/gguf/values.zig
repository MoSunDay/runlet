// GGUF KV value model: the 12 scalar value types, tagged scalar `Value`,
// typed `Array`, key/value pairs and the string-keyed `KvStore` index.
// Mirrors gguf.cpp (gguf_kv) / gguf.h enum gguf_type.

const std = @import("std");
const types = @import("types.zig");

pub const ValueType = types.ValueType;
pub const GgmlType = types.GgmlType;

pub const ParseError = error{
    BadMagic,
    UnsupportedVersion,
    Truncated,
    BadValueType,
    BadTensorType,
    BadNDims,
    BadDimension,
    BadAlignment,
    LengthOverflow,
    OutOfMemory,
};

/// Numeric array elements are copied (endian-safe); string arrays are zero-copy.
pub const ArrayValue = union(enum) {
    uint8: []const u8,
    int8: []const i8,
    uint16: []const u16,
    int16: []const i16,
    uint32: []const u32,
    int32: []const i32,
    float32: []const f32,
    bool: []const bool,
    strings: []const []const u8,
    uint64: []const u64,
    int64: []const i64,
    float64: []const f64,
};

pub const ValueTag = @typeInfo(Value).@"union".tag_type.?;

pub const Value = union(enum) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    uint64: u64,
    int64: i64,
    float64: f64,

    pub fn valueType(self: Value) ValueType {
        return switch (self) {
            .uint8 => .uint8,
            .int8 => .int8,
            .uint16 => .uint16,
            .int16 => .int16,
            .uint32 => .uint32,
            .int32 => .int32,
            .float32 => .float32,
            .bool => .bool,
            .string => .string,
            .array => .array,
            .uint64 => .uint64,
            .int64 => .int64,
            .float64 => .float64,
        };
    }

    /// Loose numeric accessor: any integer type fits in u64.
    pub fn asU64(self: Value) ?u64 {
        return switch (self) {
            .uint8 => |v| v,
            .uint16 => |v| v,
            .uint32 => |v| v,
            .uint64 => |v| v,
            .int8 => |v| if (v >= 0) @intCast(v) else null,
            .int16 => |v| if (v >= 0) @intCast(v) else null,
            .int32 => |v| if (v >= 0) @intCast(v) else null,
            .int64 => |v| if (v >= 0) @intCast(v) else null,
            .bool => |v| @intFromBool(v),
            else => null,
        };
    }

    pub fn asF64(self: Value) ?f64 {
        return switch (self) {
            .float32 => |v| v,
            .float64 => |v| v,
            else => if (self.asU64()) |v| @floatFromInt(v) else null,
        };
    }

    /// Frees a copied array payload (no-op for scalars / zero-copy strings).
    pub fn freeArray(self: Value, alloc: std.mem.Allocator) void {
        switch (self) {
            .array => |a| {
                switch (a.value) {
                    inline else => |s| alloc.free(s),
                }
            },
            else => {},
        }
    }
};

pub const Array = struct {
    elem_type: ValueType,
    len: usize,
    value: ArrayValue,
};

pub const Kv = struct {
    key: []const u8,
    value: Value,
};

pub const Header = struct {
    version: u32,
    tensor_count: u64,
    kv_count: u64,
};

/// Key -> index into `kvs` (last duplicate wins in the index, like gguf_find_key
/// semantics on models that load).
pub const KvStore = struct {
    kvs: []Kv,
    index: std.StringHashMap(u32),
    owned_index: bool,

    pub fn deinit(self: *KvStore, alloc: std.mem.Allocator) void {
        alloc.free(self.kvs);
        if (self.owned_index) self.index.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const KvStore, key: []const u8) ?Value {
        const i = self.index.get(key) orelse return null;
        return self.kvs[i].value;
    }

    /// Typed accessor: returns null when the key is absent or has another type.
    pub fn getAs(self: *const KvStore, comptime tag: ValueTag, key: []const u8) ?@FieldType(Value, @tagName(tag)) {
        const v = self.get(key) orelse return null;
        return switch (v) {
            tag => |p| p,
            else => null,
        };
    }

    pub fn getU64(self: *const KvStore, key: []const u8) ?u64 {
        const v = self.get(key) orelse return null;
        return v.asU64();
    }

    pub fn getF32(self: *const KvStore, key: []const u8) ?f32 {
        const v = self.get(key) orelse return null;
        const f = v.asF64() orelse return null;
        return @floatCast(f);
    }

    pub fn getString(self: *const KvStore, key: []const u8) ?[]const u8 {
        return self.getAs(.string, key);
    }

    pub fn getArray(self: *const KvStore, key: []const u8) ?Array {
        return self.getAs(.array, key);
    }

    pub fn getStringArray(self: *const KvStore, key: []const u8) ?[]const []const u8 {
        const a = self.getArray(key) orelse return null;
        return switch (a.value) {
            .strings => |s| s,
            else => null,
        };
    }
};
