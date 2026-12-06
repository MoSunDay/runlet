// GGUF layer tests: synthetic v3 images built with builder.zig are parsed back
// and checked field by field; malformed headers are rejected; the ModelView
// accessors are exercised on both a synthetic image and (when present) the real
// qwen35 model file via mmap.

const std = @import("std");
const types = @import("../gguf/types.zig");
const values = @import("../gguf/values.zig");
const reader = @import("../gguf/reader.zig");
const model = @import("../gguf/model.zig");
const mmap = @import("../gguf/mmap.zig");
const builder = @import("../gguf/builder.zig");

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectError = std.testing.expectError;

const real_model = "/root/models/Qwen3.8-27B-Cold-Fusion-GAIN-V1.1-NM-DAU-NEO-MAX-NEO-MTP-IQ4_NL.gguf";

// Layout of the synthetic image written by buildImage().
const img = struct {
    const n_kv = 17;
    const t0_bytes: u64 = 48; // f32 [4,3]
    const t1_bytes: u64 = 8 * 34; // q8_0 [64,4]: 8 blocks of 32 elements
    const t1_offset: u64 = 64; // t0 (48 bytes) padded to the 32-byte alignment
    const t2_offset: u64 = 352; // t1 end (64+272) padded
    const t2_bytes: u64 = 64; // f32 [2,2,2,2]
    const data_size: u64 = t2_offset + t2_bytes;
};

const Layout = struct {
    /// end of the tensor infos (before the alignment padding)
    meta_end: usize,
    /// aligned start of the data section
    data_offset: usize,
};

fn kvArray(b: *builder.Buf, key: []const u8, elem: types.ValueType, items: anytype) !void {
    try b.kvArrayHeader(key, elem, items.len);
    for (items) |it| try b.int(@TypeOf(it), it);
}

/// 3 tensors + 17 KVs covering every scalar type and several array types.
/// `layout` receives the metadata end and the aligned data section start.
fn buildImage(alloc: std.mem.Allocator, alignment: u32, layout: *Layout) !builder.Buf {
    var b = builder.Buf.init(alloc);
    errdefer b.deinit();
    try builder.header(&b, 3, img.n_kv);
    try b.kvString("general.architecture", "testarch");
    try b.kvInt(.uint32, "general.alignment", u32, alignment);
    try b.kvInt(.uint8, "k.u8", u8, 255);
    try b.kvInt(.int8, "k.i8", i8, -1);
    try b.kvInt(.uint16, "k.u16", u16, 65535);
    try b.kvInt(.int16, "k.i16", i16, -2);
    try b.kvInt(.uint32, "testarch.block_count", u32, 3);
    try b.kvInt(.int32, "k.i32", i32, -70000);
    try b.kvInt(.uint64, "k.u64", u64, std.math.maxInt(u64));
    try b.kvInt(.int64, "k.i64", i64, std.math.minInt(i64));
    try b.kvFloat("k.f32", 1.5);
    try b.kvInt(.float64, "k.f64", u64, @bitCast(@as(f64, -2.25)));
    try b.kvBool("k.bool", true);
    try b.kvBool("k.bool0", false);
    try b.kvStringArray("k.strings", &.{ "a", "bb", "", "\xC3\xA9" });
    try kvArray(&b, "k.i32s", .int32, &[_]i32{ 1, -2, 3 });
    try kvArray(&b, "k.f32s", .float32, &[_]u32{ @bitCast(@as(f32, 0.5)), @bitCast(@as(f32, -1.0)) });
    try b.tensor("t.f32", &.{ 4, 3 }, .f32, 0);
    try b.tensor("t.q8_0", &.{ 64, 4 }, .q8_0, img.t1_offset);
    try b.tensor("t.f32d4", &.{ 2, 2, 2, 2 }, .f32, img.t2_offset);
    layout.meta_end = b.list.items.len;
    const base = try b.padTo(32);
    try builder.seekData(&b, base, img.data_size);
    try b.raw(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }); // trailing bytes beyond data_size
    layout.data_offset = base;
    return b;
}

test "synthetic image round-trips through parse" {
    const alloc = std.testing.allocator;
    var lay: Layout = undefined;
    var b = try buildImage(alloc, 32, &lay);
    defer b.deinit();
    var p = try builder.parse(&b, alloc);
    defer reader.deinit(alloc, &p);
    defer reader.deinitArrays(alloc, &p);

    try expectEqual(@as(u32, 3), p.header.version);
    try expectEqual(@as(u64, 3), p.header.tensor_count);
    try expectEqual(@as(u64, img.n_kv), p.header.kv_count);
    try expectEqual(@as(u64, 32), p.alignment);
    try expectEqual(img.data_size, p.data_size);
    try expectEqual(lay.data_offset, @as(usize, @intCast(p.data_offset)));
    try expectEqual(@as(u64, 0), p.data_offset % 32);
    try expect(p.data_offset > types.header_size and p.data_offset <= b.bytes().len - img.data_size);

    const kvs = &p.kvs;
    try expectEqual(@as(usize, img.n_kv), kvs.kvs.len);
    try expectEqual(@as(u32, 0), kvs.index.get("general.architecture").?);
    try expectEqualStrings("testarch", kvs.getString("general.architecture").?);
    try expectEqual(@as(u64, 255), kvs.getU64("k.u8").?);
    try expectEqual(@as(i8, -1), kvs.getAs(.int8, "k.i8").?);
    try expect(kvs.getU64("k.i8") == null); // negative values do not fit u64
    try expectEqual(@as(u64, 65535), kvs.getU64("k.u16").?);
    try expectEqual(@as(i16, -2), kvs.getAs(.int16, "k.i16").?);
    try expectEqual(@as(u32, 3), kvs.getAs(.uint32, "testarch.block_count").?);
    try expectEqual(@as(i32, -70000), kvs.getAs(.int32, "k.i32").?);
    try expectEqual(std.math.maxInt(u64), kvs.getU64("k.u64").?);
    try expectEqual(@as(i64, std.math.minInt(i64)), kvs.getAs(.int64, "k.i64").?);
    try expectEqual(@as(f32, 1.5), kvs.getF32("k.f32").?);
    try expectEqual(@as(f64, -2.25), kvs.getAs(.float64, "k.f64").?);
    try expectEqual(@as(?f64, -2.25), kvs.get("k.f64").?.asF64());
    try expectEqual(@as(?f64, 3), kvs.get("testarch.block_count").?.asF64());
    try expect(kvs.getAs(.bool, "k.bool").?);
    try expect(!kvs.getAs(.bool, "k.bool0").?);
    try expectEqual(@as(u64, 1), kvs.getU64("k.bool").?); // bools read as 0/1
    try expect(kvs.get("missing") == null);

    const strs = kvs.getStringArray("k.strings").?;
    try expectEqual(@as(usize, 4), strs.len);
    try expectEqualStrings("a", strs[0]);
    try expectEqualStrings("", strs[2]);
    try expectEqualStrings("\xC3\xA9", strs[3]);
    // strings are zero-copy slices into the image
    const lo = @intFromPtr(b.bytes().ptr);
    const hi = lo + b.bytes().len;
    try expect(@intFromPtr(strs[0].ptr) >= lo and @intFromPtr(strs[0].ptr) < hi);
    try expect(@intFromPtr(kvs.kvs[0].key.ptr) >= lo and @intFromPtr(kvs.kvs[0].key.ptr) < hi);

    const i32s = kvs.getArray("k.i32s").?;
    try expectEqual(types.ValueType.int32, i32s.elem_type);
    try expectEqual(@as(usize, 3), i32s.len);
    try expectEqualSlices(i32, &.{ 1, -2, 3 }, i32s.value.int32);
    const f32s = kvs.getArray("k.f32s").?;
    try expectEqualSlices(f32, &.{ 0.5, -1.0 }, f32s.value.float32);

    try expectEqual(@as(usize, 3), p.tensors.len);
    try expectEqualStrings("t.f32", p.tensors[0].name);
    try expectEqual(@as(u32, 2), p.tensors[0].n_dims);
    try expectEqualSlices(u64, &.{ 4, 3, 1, 1 }, &p.tensors[0].ne);
    try expectEqual(types.GgmlType.f32, p.tensors[0].type);
    try expectEqual(img.t0_bytes, p.tensors[0].nbytes());
    try expectEqual(@as(u64, 12), p.tensors[0].nElements());
    try expectEqual(types.GgmlType.q8_0, p.tensors[1].type);
    try expectEqual(img.t1_bytes, p.tensors[1].nbytes());
    try expectEqual(img.t1_offset, p.tensors[1].offset);
    try expectEqual(@as(u32, 4), p.tensors[2].n_dims);
    try expectEqualSlices(u64, &.{ 2, 2, 2, 2 }, &p.tensors[2].ne);
    try expectEqual(p.data_offset + img.data_size, reader.expectedFileSize(&p));
}

test "header and layout errors" {
    const alloc = std.testing.allocator;
    var lay: Layout = undefined;
    var b = try buildImage(alloc, 32, &lay);
    defer b.deinit();

    // header corruptions; `restore` puts the original bytes back afterwards
    // (copies of `b` share the same backing memory)
    const restore = struct {
        fn run(buf: *builder.Buf, comptime T: type, off: usize, v: T, expected: anyerror) !void {
            const orig = std.mem.readInt(T, buf.list.items[off..][0..@sizeOf(T)], .little);
            std.mem.writeInt(T, buf.list.items[off..][0..@sizeOf(T)], v, .little);
            defer std.mem.writeInt(T, buf.list.items[off..][0..@sizeOf(T)], orig, .little);
            try expectError(expected, builder.parse(buf, std.testing.allocator));
        }
    }.run;
    try restore(&b, u8, 0, 'X', error.BadMagic);
    try restore(&b, u32, 4, 2, error.UnsupportedVersion);
    try restore(&b, u32, 4, 0x03000000, error.UnsupportedVersion); // byte-swapped v3
    try restore(&b, u64, 8, std.math.maxInt(u64), error.LengthOverflow);
    try restore(&b, u64, 16, std.math.maxInt(u64), error.LengthOverflow);
    // truncated at every header/KV/tensor-info byte boundary (data may be short)
    var n: usize = types.header_size;
    while (n < lay.meta_end) : (n += 1) {
        var cut = b;
        cut.list.items = cut.list.items[0..n];
        if (builder.parse(&cut, alloc)) |r| {
            var ok = r;
            reader.deinit(alloc, &ok);
            reader.deinitArrays(alloc, &ok);
            return error.TestUnexpectedResult;
        } else |e| try expectEqual(error.Truncated, e);
    }
    // a cut inside the alignment padding still parses (padding is not metadata)
    {
        var cut = b;
        cut.list.items = cut.list.items[0 .. lay.data_offset - 1];
        var ok = try builder.parse(&cut, alloc);
        defer reader.deinit(alloc, &ok);
        defer reader.deinitArrays(alloc, &ok);
        try expectEqual(@as(u64, lay.data_offset), ok.data_offset);
    }
    // metadata only (no tensor bytes at all) still parses
    {
        var cut = b;
        cut.list.items = cut.list.items[0..lay.meta_end];
        var short = try builder.parse(&cut, alloc);
        defer reader.deinit(alloc, &short);
        defer reader.deinitArrays(alloc, &short);
        try expectEqual(img.data_size, short.data_size);
        try expectEqual(short.data_offset + img.data_size, reader.expectedFileSize(&short));
    }
}

test "bad value, tensor and alignment fields are rejected" {
    const alloc = std.testing.allocator;
    // unknown value type id
    {
        var b = builder.Buf.init(alloc);
        defer b.deinit();
        try builder.header(&b, 0, 1);
        try b.str("k");
        try b.int(u32, 13);
        try b.int(u32, 7);
        try expectError(error.BadValueType, builder.parse(&b, alloc));
        b.list.items.len -= 8; // drop value type + payload
        try b.int(u32, std.math.maxInt(u32));
        try b.int(u32, 7);
        try expectError(error.BadValueType, builder.parse(&b, alloc));
    }
    // reserved ggml type id 4 and out-of-range id
    for ([_]u32{ 4, 31, 100 }) |t| {
        var b = builder.Buf.init(alloc);
        defer b.deinit();
        try builder.header(&b, 1, 0);
        try b.tensor("t", &.{32}, @enumFromInt(t), 0);
        try expectError(error.BadTensorType, builder.parse(&b, alloc));
    }
    // too many dims
    {
        var b = builder.Buf.init(alloc);
        defer b.deinit();
        try builder.header(&b, 1, 0);
        try b.tensor("t", &.{ 1, 1, 1, 1, 1 }, .f32, 0);
        try expectError(error.BadNDims, builder.parse(&b, alloc));
    }
    // non power-of-two alignment
    {
        var lay_bad: Layout = undefined;
        var bad = try buildImage(alloc, 3, &lay_bad);
        defer bad.deinit();
        try expectError(error.BadAlignment, builder.parse(&bad, alloc));
    }
    // non-contiguous tensor offsets (second tensor must follow the first)
    {
        var b = builder.Buf.init(alloc);
        defer b.deinit();
        try builder.header(&b, 2, 0);
        try b.tensor("a", &.{4}, .f32, 0);
        try b.tensor("b", &.{4}, .f32, 8); // a occupies 16 bytes
        try expectError(error.BadDimension, builder.parse(&b, alloc));
    }
    // row length not a multiple of the block size
    {
        var b = builder.Buf.init(alloc);
        defer b.deinit();
        try builder.header(&b, 1, 0);
        try b.tensor("a", &.{33}, .q8_0, 0);
        try expectError(error.BadTensorType, builder.parse(&b, alloc));
    }
}

test "ModelView over a synthetic image" {
    const alloc = std.testing.allocator;
    var lay: Layout = undefined;
    var b = try buildImage(alloc, 32, &lay);
    defer b.deinit();
    const mv = try model.fromBytes(alloc, b.bytes());
    defer model.close(mv);
    try expectEqual(@as(usize, 3), mv.tensors().len);
    try expectEqualStrings("testarch", mv.arch());
    try expectEqual(@as(u32, 3), mv.archU32("block_count").?);
    try expect(mv.archU32("missing") == null);
    try expectEqual(@as(?f32, 3), mv.archF32("block_count")); // ints convert loosely
    try expectEqualStrings("testarch", mv.kvs().getString("general.architecture").?);
    const t1 = mv.findTensor("t.q8_0").?;
    try expectEqual(mv.parsed.data_offset + img.t1_offset, mv.dataOffset(t1));
    try expectEqualSlices(u8, b.bytes()[@intCast(mv.dataOffset(t1))..][0..@intCast(img.t1_bytes)], mv.dataSlice(t1));
    try expectEqualSlices(u64, &.{ 64, 4, 1, 1 }, &t1.ne);
    try expect(mv.findTensor("nope") == null);
}

test "fromBytes parse failure leaks nothing" {
    const alloc = std.testing.allocator;
    const bad = "GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01";
    _ = values;
    try expectError(error.Truncated, model.fromBytes(alloc, bad));
}

test "mmap wrapper over borrowed bytes" {
    const data = "hello";
    const m = mmap.fromBytes(data);
    try expect(!m.owned);
    try expectEqual(data.len, m.len);
    try expectEqualSlices(u8, data, m.bytes);
    mmap.unmap(m); // no-op for borrowed mappings
}

test "real qwen35 model header via mmap" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = std.Io.Dir.cwd();
    dir.access(io, real_model, .{}) catch return error.SkipZigTest;
    const mv = model.open(alloc, dir, io, real_model) catch return error.SkipZigTest;
    defer model.close(mv);
    try expectEqual(@as(u64, 17753101824), mv.map.len);
    try expectEqual(@as(u64, 17753101824), reader.expectedFileSize(&mv.parsed));
    try expectEqual(@as(u64, 10995200), mv.parsed.data_offset);
    try expectEqual(@as(u64, 17742106624), mv.parsed.data_size);
    try expectEqual(@as(u64, 32), mv.parsed.alignment);
    try expectEqualStrings("qwen35", mv.arch());
    try expectEqual(@as(u32, 65), mv.archU32("block_count").?);
    try expectEqual(@as(u32, 262144), mv.archU32("context_length").?);
    try expectEqual(@as(u32, 5120), mv.archU32("embedding_length").?);
    try expectEqual(@as(u32, 17408), mv.archU32("feed_forward_length").?);
    try expectEqual(@as(u32, 24), mv.archU32("attention.head_count").?);
    try expectEqual(@as(u32, 4), mv.archU32("attention.head_count_kv").?);
    try expectEqual(@as(?f32, 1e7), mv.archF32("rope.freq_base"));
    try expectEqual(@as(usize, 866), mv.tensors().len);
    try expectEqual(@as(usize, 43), mv.kvs().kvs.len);
    try expectEqualStrings("gpt2", mv.kvs().getString("tokenizer.ggml.model").?);
    try expectEqualStrings("qwen35", mv.kvs().getString("tokenizer.ggml.pre").?);
    try expectEqual(@as(usize, 248320), mv.kvs().getStringArray("tokenizer.ggml.tokens").?.len);
    try expectEqual(@as(usize, 247587), mv.kvs().getStringArray("tokenizer.ggml.merges").?.len);
    try expectEqual(@as(u64, 248046), mv.kvs().getU64("tokenizer.ggml.eos_token_id").?);
    const eh = mv.findTensor("blk.64.nextn.eh_proj.weight").?;
    try expectEqual(types.GgmlType.q8_0, eh.type);
    try expectEqualSlices(u64, &.{ 10240, 5120, 1, 1 }, &eh.ne);
    try expectEqual(@as(u64, 55705600), eh.nbytes());
    try expectEqual(@as(u64, 17697314304), mv.dataOffset(eh));
    try expectEqual(eh.nbytes(), mv.dataSlice(eh).len);
    const out = mv.findTensor("output.weight").?;
    try expectEqual(@as(u64, 10995200), mv.dataOffset(out));
    try expectEqual(@as(u64, 2542796800), out.nbytes());
}
