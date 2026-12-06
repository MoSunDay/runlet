// Pure GGUF v3 parsing over an in-memory byte slice (typically an mmap).
// No I/O here: every function takes the buffer (+ allocator) and returns
// parsed structures. Strings are zero-copy slices into the input buffer.
//
// Layout (ggml/src/gguf.cpp):
//   magic "GGUF" | version u32 | n_tensors u64 | n_kv u64
//   kv[n]  : key string | type u32 | value   (array: elem_type u32, count u64, elems)
//   tensor : name string | n_dims u32 | dims u64[n_dims] | type u32 | offset u64
//   data section starts at align(header + kvs + tensor infos, alignment)
//
// Value/KV model lives in values.zig, the byte cursor in cursor.zig.

const std = @import("std");
const types = @import("types.zig");
const values = @import("values.zig");
const cursor = @import("cursor.zig");

pub const ValueType = types.ValueType;
pub const GgmlType = types.GgmlType;
pub const Cursor = cursor.Cursor;
pub const ParseError = values.ParseError;
pub const ArrayValue = values.ArrayValue;
pub const ValueTag = values.ValueTag;
pub const Value = values.Value;
pub const Array = values.Array;
pub const Kv = values.Kv;
pub const Header = values.Header;
pub const KvStore = values.KvStore;
pub const readValue = cursor.readValue;

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    /// ggml "ne" order: ne[0] is contiguous (row length), remaining default to 1.
    ne: [types.max_dims]u64,
    type: GgmlType,
    /// offset relative to the data section start
    offset: u64,

    pub fn nbytes(self: TensorInfo) u64 {
        return types.tensorNbytes(self.type, &self.ne);
    }

    pub fn nElements(self: TensorInfo) u64 {
        var n: u64 = 1;
        for (self.ne) |d| n *|= d;
        return n;
    }
};

pub const Parsed = struct {
    header: Header,
    kvs: KvStore,
    tensors: []TensorInfo,
    alignment: u64,
    /// file offset of the (aligned) data section
    data_offset: u64,
    /// sum of alignment-padded tensor sizes (gguf ctx->size)
    data_size: u64,
};

pub fn parseHeader(cur: *Cursor) ParseError!Header {
    const m = try cur.bytes(4);
    if (!std.mem.eql(u8, m, types.magic)) return error.BadMagic;
    const ver = try cur.int(u32);
    // (version & 0xFFFF) == 0 catches byte-swapped files, as gguf.cpp does
    if (ver != types.version) return error.UnsupportedVersion;
    const n_tensors = try cur.int(u64);
    const n_kv = try cur.int(u64);
    if (n_tensors > cur.data.len or n_kv > cur.data.len) return error.LengthOverflow;
    return .{ .version = ver, .tensor_count = n_tensors, .kv_count = n_kv };
}

fn parseKv(cur: *Cursor, alloc: std.mem.Allocator) ParseError!Kv {
    const key = try cur.string();
    const value = try readValue(cur, alloc);
    return .{ .key = key, .value = value };
}

fn parseTensorInfo(cur: *Cursor) ParseError!TensorInfo {
    var info: TensorInfo = .{ .name = "", .n_dims = 0, .ne = .{ 1, 1, 1, 1 }, .type = .f32, .offset = 0 };
    info.name = try cur.string();
    const n_dims = try cur.int(u32);
    if (n_dims > types.max_dims) return error.BadNDims;
    info.n_dims = n_dims;
    for (0..types.max_dims) |j| {
        if (j < n_dims) {
            const d = try cur.int(u64);
            if (d == std.math.maxInt(u64)) return error.BadDimension;
            info.ne[j] = d;
        }
    }
    const t_raw = try cur.int(u32);
    info.type = GgmlType.fromU32(t_raw) orelse return error.BadTensorType;
    const ti = types.tensorTypeInfo(info.type) orelse return error.BadTensorType;
    if (ti.block_size == 0 or info.ne[0] % ti.block_size != 0) return error.BadTensorType;
    info.offset = try cur.int(u64);
    return info;
}

/// Parses a complete GGUF v3 image. Caller owns the result (`deinit` +
/// `deinitArrays`). Tensor offsets must be contiguous like gguf_init_from_file.
/// Only the metadata is parsed, so a truncated file still inspects (see
/// `expectedFileSize`).
pub fn parse(alloc: std.mem.Allocator, data: []const u8) ParseError!Parsed {
    var cur: Cursor = .{ .data = data };
    const header = try parseHeader(&cur);

    const kvs = try alloc.alloc(Kv, @intCast(header.kv_count));
    // unwind order (LIFO): array payloads, index, then the kv vector itself
    errdefer alloc.free(kvs);
    var index: std.StringHashMap(u32) = .init(alloc);
    errdefer index.deinit();
    var parsed_kvs: usize = 0;
    errdefer for (kvs[0..parsed_kvs]) |kv| kv.value.freeArray(alloc);
    for (kvs, 0..) |*kv, i| {
        kv.* = try parseKv(&cur, alloc);
        parsed_kvs += 1;
        try index.put(kv.key, @intCast(i));
    }

    var alignment: u64 = types.default_alignment;
    if (index.get("general.alignment")) |idx| {
        switch (kvs[idx].value) {
            .uint32 => |a| alignment = a,
            else => return error.BadAlignment,
        }
        if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.BadAlignment;
    }

    const tensors = try alloc.alloc(TensorInfo, @intCast(header.tensor_count));
    errdefer alloc.free(tensors);
    for (tensors) |*t| t.* = try parseTensorInfo(&cur);

    const data_offset: u64 = if (tensors.len > 0) types.alignPad(cur.pos, alignment) else cur.pos;
    var data_size: u64 = 0;
    for (tensors) |t| {
        if (t.offset != data_size) return error.BadDimension;
        data_size += types.alignPad(t.nbytes(), alignment);
    }
    return .{
        .header = header,
        .kvs = .{ .kvs = kvs, .index = index, .owned_index = true },
        .tensors = tensors,
        .alignment = alignment,
        .data_offset = data_offset,
        .data_size = data_size,
    };
}

/// File size implied by the header (data section end, unpadded).
pub fn expectedFileSize(parsed: *const Parsed) u64 {
    var end: u64 = parsed.data_offset;
    for (parsed.tensors) |t| {
        if (t.nbytes() == 0) continue;
        end = @max(end, parsed.data_offset + t.offset + t.nbytes());
    }
    return end;
}

pub fn deinit(alloc: std.mem.Allocator, parsed: *Parsed) void {
    parsed.kvs.deinit(alloc);
    alloc.free(parsed.tensors);
    parsed.* = undefined;
}

/// Frees array payload buffers allocated by `parse` (numeric copies + string vectors).
pub fn deinitArrays(alloc: std.mem.Allocator, parsed: *Parsed) void {
    for (parsed.kvs.kvs) |kv| kv.value.freeArray(alloc);
}

test "parse header rejects bad magic" {
    var cur: Cursor = .{ .data = "GGUX\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00" };
    try std.testing.expectError(error.BadMagic, parseHeader(&cur));
}

test "parse header rejects wrong version" {
    var cur: Cursor = .{ .data = "GGUF\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00" };
    try std.testing.expectError(error.UnsupportedVersion, parseHeader(&cur));
}
