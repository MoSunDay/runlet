// In-memory GGUF v3 writer used by tests to build synthetic images.
// Mirrors the layout read by reader.zig / ggml/src/gguf.cpp.

const std = @import("std");
const types = @import("types.zig");
const reader = @import("reader.zig");

pub const Buf = struct {
    alloc: std.mem.Allocator,
    list: std.ArrayList(u8) = .empty,

    pub fn init(alloc: std.mem.Allocator) Buf {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *Buf) void {
        self.list.deinit(self.alloc);
    }

    pub fn bytes(self: *const Buf) []const u8 {
        return self.list.items;
    }

    pub fn int(self: *Buf, comptime T: type, v: T) !void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, v, .little);
        try self.list.appendSlice(self.alloc, &tmp);
    }

    pub fn str(self: *Buf, s: []const u8) !void {
        try self.int(u64, s.len);
        try self.list.appendSlice(self.alloc, s);
    }

    /// Raw bytes (tensor payloads / padding).
    pub fn raw(self: *Buf, data: []const u8) !void {
        try self.list.appendSlice(self.alloc, data);
    }

    pub fn kvString(self: *Buf, key: []const u8, v: []const u8) !void {
        try self.str(key);
        try self.int(u32, @intFromEnum(types.ValueType.string));
        try self.str(v);
    }

    pub fn kvInt(self: *Buf, comptime tag: types.ValueType, key: []const u8, comptime T: type, v: T) !void {
        try self.str(key);
        try self.int(u32, @intFromEnum(tag));
        try self.int(T, v);
    }

    pub fn kvFloat(self: *Buf, key: []const u8, v: f32) !void {
        try self.str(key);
        try self.int(u32, @intFromEnum(types.ValueType.float32));
        try self.int(u32, @bitCast(v));
    }

    pub fn kvBool(self: *Buf, key: []const u8, v: bool) !void {
        try self.str(key);
        try self.int(u32, @intFromEnum(types.ValueType.bool));
        try self.int(u8, @intFromBool(v));
    }

    /// Array header; the caller writes `count` elements with `int`/`str`.
    pub fn kvArrayHeader(self: *Buf, key: []const u8, elem: types.ValueType, count: usize) !void {
        try self.str(key);
        try self.int(u32, @intFromEnum(types.ValueType.array));
        try self.int(u32, @intFromEnum(elem));
        try self.int(u64, count);
    }

    pub fn kvStringArray(self: *Buf, key: []const u8, items: []const []const u8) !void {
        try self.kvArrayHeader(key, .string, items.len);
        for (items) |s| try self.str(s);
    }

    pub fn kvIntArray(self: *Buf, key: []const u8, items: []const i32) !void {
        try self.kvArrayHeader(key, .int32, items.len);
        for (items) |v| try self.int(i32, v);
    }

    pub fn tensor(self: *Buf, name: []const u8, dims: []const u64, t: types.GgmlType, offset: u64) !void {
        try self.str(name);
        try self.int(u32, @intCast(dims.len));
        for (dims) |d| try self.int(u64, d);
        try self.int(u32, @intFromEnum(t));
        try self.int(u64, offset);
    }

    pub fn padTo(self: *Buf, alignment: u64) !usize {
        const target = types.alignPad(self.list.items.len, alignment);
        while (self.list.items.len < target) try self.list.append(self.alloc, 0);
        return target;
    }
};

pub fn header(self: *Buf, n_tensors: u64, n_kv: u64) !void {
    try self.list.appendSlice(self.alloc, types.magic);
    try self.int(u32, types.version);
    try self.int(u64, n_tensors);
    try self.int(u64, n_kv);
}

/// Positions the tensor data cursor: writes `offset` zero bytes relative to `base`.
pub fn seekData(self: *Buf, base: usize, offset: u64) !void {
    const target = base + @as(usize, @intCast(offset));
    while (self.list.items.len < target) try self.list.append(self.alloc, 0);
}

pub fn parse(self: *const Buf, alloc: std.mem.Allocator) !reader.Parsed {
    return reader.parse(alloc, self.bytes());
}
