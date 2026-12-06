// High-level read-only view over a mmapped GGUF file: header, KV store,
// tensor infos (with name lookup) and convenience accessors for the
// qwen35 architecture and the tokenizer metadata.

const std = @import("std");
const types = @import("types.zig");
const reader = @import("reader.zig");
const mmap = @import("mmap.zig");

pub const TensorInfo = reader.TensorInfo;
pub const KvStore = reader.KvStore;
pub const Value = reader.Value;

pub const OpenError = reader.ParseError || mmap.OpenError || std.mem.Allocator.Error;

pub const ModelView = struct {
    alloc: std.mem.Allocator,
    map: mmap.Map,
    parsed: reader.Parsed,
    tensor_index: std.StringHashMap(u32),
    path: []const u8,
    owned_path: bool,

    /// Releases everything the view owns: copied array payloads, the KV
    /// vector + index, the mapping and the owned path copy.
    pub fn deinit(self: *ModelView) void {
        reader.deinitArrays(self.alloc, &self.parsed);
        self.tensor_index.deinit();
        reader.deinit(self.alloc, &self.parsed);
        mmap.unmap(self.map);
        if (self.owned_path) self.alloc.free(self.path);
        self.* = undefined;
    }

    pub fn bytes(self: *const ModelView) []const u8 {
        return self.map.bytes;
    }

    pub fn header(self: *const ModelView) reader.Header {
        return self.parsed.header;
    }

    pub fn kvs(self: *const ModelView) *const KvStore {
        return &self.parsed.kvs;
    }

    pub fn tensors(self: *const ModelView) []TensorInfo {
        return self.parsed.tensors;
    }

    pub fn findTensor(self: *const ModelView, name: []const u8) ?*const TensorInfo {
        const i = self.tensor_index.get(name) orelse return null;
        return &self.parsed.tensors[i];
    }

    /// Absolute file offset of a tensor's data.
    pub fn dataOffset(self: *const ModelView, t: *const TensorInfo) u64 {
        return self.parsed.data_offset + t.offset;
    }

    /// Tensor payload (untyped bytes, length == ggml_nbytes).
    pub fn dataSlice(self: *const ModelView, t: *const TensorInfo) []const u8 {
        const start = self.dataOffset(t);
        const end = start + t.nbytes();
        if (end > self.map.bytes.len) return &.{};
        return self.map.bytes[@intCast(start)..@intCast(end)];
    }

    pub fn arch(self: *const ModelView) []const u8 {
        return self.kvs().getString("general.architecture") orelse "unknown";
    }

    /// "<arch>.<suffix>" lookup, typed by tag.
    pub fn archKey(self: *const ModelView, suffix: []const u8, buf: []u8) []const u8 {
        const a = self.arch();
        if (a.len + suffix.len + 1 > buf.len) return suffix;
        @memcpy(buf[0..a.len], a);
        buf[a.len] = '.';
        @memcpy(buf[a.len + 1 ..][0..suffix.len], suffix);
        return buf[0 .. a.len + 1 + suffix.len];
    }

    pub fn archU32(self: *const ModelView, suffix: []const u8) ?u32 {
        var buf: [128]u8 = undefined;
        const v = self.kvs().get(self.archKey(suffix, &buf)) orelse return null;
        const u = v.asU64() orelse return null;
        return std.math.cast(u32, u);
    }

    pub fn archF32(self: *const ModelView, suffix: []const u8) ?f32 {
        var buf: [128]u8 = undefined;
        return self.kvs().getF32(self.archKey(suffix, &buf));
    }

    pub fn archString(self: *const ModelView, suffix: []const u8) ?[]const u8 {
        var buf: [128]u8 = undefined;
        return self.kvs().getString(self.archKey(suffix, &buf));
    }
};

pub fn open(alloc: std.mem.Allocator, dir: std.Io.Dir, io: std.Io, path: []const u8) OpenError!*ModelView {
    const map = try mmap.openFile(dir, io, path);
    errdefer mmap.unmap(map);
    var parsed = try reader.parse(alloc, map.bytes);
    errdefer reader.deinit(alloc, &parsed);
    const owned_path = try alloc.dupe(u8, path);
    errdefer alloc.free(owned_path);
    var index: std.StringHashMap(u32) = .init(alloc);
    errdefer index.deinit();
    try index.ensureTotalCapacity(@intCast(parsed.tensors.len));
    for (parsed.tensors, 0..) |t, i| {
        // duplicate names: first wins (ggml_create_tensor semantics)
        const gop = try index.getOrPut(t.name);
        if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
    }
    const mv = try alloc.create(ModelView);
    mv.* = .{
        .alloc = alloc,
        .map = map,
        .parsed = parsed,
        .tensor_index = index,
        .path = owned_path,
        .owned_path = true,
    };
    return mv;
}

pub fn close(mv: *ModelView) void {
    const alloc = mv.alloc;
    mv.deinit();
    alloc.destroy(mv);
}

/// Opens an in-memory image (tests). Does not take ownership of `data`.
pub fn fromBytes(alloc: std.mem.Allocator, data: []const u8) OpenError!*ModelView {
    const map = mmap.fromBytes(data);
    var parsed = try reader.parse(alloc, map.bytes);
    errdefer reader.deinit(alloc, &parsed);
    var index: std.StringHashMap(u32) = .init(alloc);
    errdefer index.deinit();
    try index.ensureTotalCapacity(@intCast(parsed.tensors.len));
    for (parsed.tensors, 0..) |t, i| {
        const gop = try index.getOrPut(t.name);
        if (!gop.found_existing) gop.value_ptr.* = @intCast(i);
    }
    const mv = try alloc.create(ModelView);
    mv.* = .{ .alloc = alloc, .map = map, .parsed = parsed, .tensor_index = index, .path = "<memory>", .owned_path = false };
    return mv;
}

/// Alias of `close` (the view always owns its copied array payloads).
pub fn closeFreeArrays(mv: *ModelView) void {
    close(mv);
}
