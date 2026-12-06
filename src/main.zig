const std = @import("std");
const cli = @import("cli.zig");
const smoke = @import("smoke.zig");

pub fn main(init: std.process.Init) !u8 {
    const io = init.io;
    const alloc = init.gpa;
    const argv: []const [*:0]const u8 = init.minimal.args.vector;

    if (argv.len < 2) {
        try printHelp(io);
        return 0;
    }
    const cmd = std.mem.span(argv[1]);
    const rest = if (argv.len > 2) argv[2..] else argv[argv.len..];

    if (eql(cmd, "--help") or eql(cmd, "-h") or eql(cmd, "help")) {
        try printHelp(io);
        return 0;
    }
    if (eql(cmd, "smoke")) return smoke.run(io, alloc);
    if (eql(cmd, "inspect")) return cli.inspect(io, alloc, rest);
    if (eql(cmd, "tokenize")) return cli.tokenize(io, alloc, rest);

    std.debug.print("unknown command: {s}\n\n", .{cmd});
    try printHelp(io);
    return 2;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn printHelp(io: std.Io) !void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    try w.interface.writeAll(
        \\runlet - single-GPU minimal LLM inference engine
        \\
        \\usage: runlet <command> [args]
        \\
        \\commands:
        \\  smoke                     GPU driver-API smoke test (cubin direct load + PTX JIT)
        \\  inspect <model.gguf>      print GGUF header / KV config / tensor summary
        \\  tokenize [options]        tokenize text with a GGUF model's vocab
        \\      --model <path>        GGUF model path (required)
        \\      --file <path>         one input line per text line
        \\      --escape              decode \n \r \t \\ escapes in each input line
        \\      text...               inline text to tokenize
        \\
    );
    try w.flush();
}
