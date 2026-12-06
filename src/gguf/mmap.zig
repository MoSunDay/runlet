// Read-only memory mapping of a file (PROT_READ, MAP_PRIVATE).
// Only the pages that are actually touched are paged in, so a multi-GB
// model can be inspected by reading its header alone.

const std = @import("std");
const posix = std.posix;

pub const Map = struct {
    /// Whole file contents. Valid until `unmap` is called.
    bytes: []const u8,
    len: usize,
    mapping: []align(std.heap.page_size_min) const u8,
    owned: bool,
};

pub const OpenError = error{
    IsDir,
    NotAFile,
    OutOfMemory,
} || std.Io.File.OpenError || std.Io.File.StatError || posix.MMapError;

/// Opens `path` relative to `cwd` read-only, fstat()s it and maps it.
/// The fd is closed afterwards; the mapping stays valid.
pub fn openFile(dir: std.Io.Dir, io: std.Io, path: []const u8) OpenError!Map {
    const file = try dir.openFile(io, path, .{ .mode = .read_only, .allow_directory = false });
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind == .directory) return error.IsDir;
    return mapFile(file.handle, st.size);
}

pub fn mapFile(fd: posix.fd_t, size: u64) OpenError!Map {
    if (size == 0) {
        return .{ .bytes = &.{}, .len = 0, .mapping = &.{}, .owned = false };
    }
    if (size > std.math.maxInt(usize)) return error.OutOfMemory;
    const len: usize = @intCast(size);
    const mapping = try posix.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    const bytes: []const u8 = mapping;
    return .{ .bytes = bytes, .len = len, .mapping = mapping, .owned = true };
}

/// Wraps an already owned buffer (used by tests / synthetic data).
pub fn fromBytes(bytes: []const u8) Map {
    return .{ .bytes = bytes, .len = bytes.len, .mapping = &.{}, .owned = false };
}

pub fn unmap(m: Map) void {
    if (m.owned) posix.munmap(m.mapping);
}

pub fn statSize(dir: std.Io.Dir, io: std.Io, path: []const u8) OpenError!u64 {
    const st = try dir.statFile(io, path, .{});
    if (st.kind == .directory) return error.IsDir;
    return st.size;
}
