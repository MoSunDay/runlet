// Bounds-checked little-endian binary cursor plus the scalar/array value
// readers of the GGUF KV section. No allocation except numeric array copies.

const std = @import("std");
const types = @import("types.zig");
const values = @import("values.zig");

const ValueType = types.ValueType;
pub const ParseError = values.ParseError;
pub const Value = values.Value;
pub const Array = values.Array;
pub const ArrayValue = values.ArrayValue;

pub const Cursor = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn bytes(self: *Cursor, n: usize) ParseError![]const u8 {
        const end = self.pos + n;
        if (end > self.data.len) return error.Truncated;
        const out = self.data[self.pos..end];
        self.pos = end;
        return out;
    }

    pub fn int(self: *Cursor, comptime T: type) ParseError!T {
        const b = try self.bytes(@divExact(@typeInfo(T).int.bits, 8));
        return std.mem.readInt(T, b[0..@sizeOf(T)], .little);
    }

    pub fn string(self: *Cursor) ParseError![]const u8 {
        const n = try self.int(u64);
        if (n > self.data.len) return error.LengthOverflow;
        return self.bytes(@intCast(n));
    }

    pub fn skip(self: *Cursor, n: usize) ParseError!void {
        _ = try self.bytes(n);
    }
};

/// Scalar element payload. Field names mirror `values.Value` / `values.ArrayValue`.
pub const Scalar = union(enum) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    uint64: u64,
    int64: i64,
    float64: f64,
};

/// Reads one element of scalar type `t` (`.array` is not a valid element type).
pub fn readScalar(cur: *Cursor, t: ValueType) ParseError!Scalar {
    return switch (t) {
        .uint8 => .{ .uint8 = try cur.int(u8) },
        .int8 => .{ .int8 = try cur.int(i8) },
        .uint16 => .{ .uint16 = try cur.int(u16) },
        .int16 => .{ .int16 = try cur.int(i16) },
        .uint32 => .{ .uint32 = try cur.int(u32) },
        .int32 => .{ .int32 = try cur.int(i32) },
        .float32 => .{ .float32 = @bitCast(try cur.int(u32)) },
        .bool => .{ .bool = (try cur.int(u8)) != 0 },
        .string => .{ .string = try cur.string() },
        .uint64 => .{ .uint64 = try cur.int(u64) },
        .int64 => .{ .int64 = try cur.int(i64) },
        .float64 => .{ .float64 = @bitCast(try cur.int(u64)) },
        else => error.BadValueType,
    };
}

pub fn readValue(cur: *Cursor, alloc: std.mem.Allocator) ParseError!Value {
    const raw = try cur.int(u32);
    if (raw > @intFromEnum(ValueType.float64)) return error.BadValueType;
    const t: ValueType = @enumFromInt(raw);
    if (t == .array) return .{ .array = try readArray(cur, alloc) };
    const s = try readScalar(cur, t);
    return switch (s) {
        inline else => |v, tag| @unionInit(Value, @tagName(tag), v),
    };
}

fn readArray(cur: *Cursor, alloc: std.mem.Allocator) ParseError!Array {
    const elem_raw = try cur.int(u32);
    if (elem_raw > @intFromEnum(ValueType.float64)) return error.BadValueType;
    const elem_type: ValueType = @enumFromInt(elem_raw);
    const n = try cur.int(u64);
    if (n > cur.data.len) return error.LengthOverflow;
    const count: usize = @intCast(n);
    var value: ArrayValue = undefined;
    switch (elem_type) {
        .string => {
            const out = try alloc.alloc([]const u8, count);
            errdefer alloc.free(out);
            for (out) |*s| s.* = try cur.string();
            value = .{ .strings = out };
        },
        inline .uint8, .int8, .uint16, .int16, .uint32, .int32, .float32, .bool, .uint64, .int64, .float64 => |tag| {
            const out = try alloc.alloc(@FieldType(Scalar, @tagName(tag)), count);
            errdefer alloc.free(out);
            for (out) |*e| e.* = @field(try readScalar(cur, tag), @tagName(tag));
            value = @unionInit(ArrayValue, @tagName(tag), out);
        },
        else => return error.BadValueType,
    }
    return .{ .elem_type = elem_type, .len = count, .value = value };
}
