const std = @import("std");

// runlet build pipeline (T2):
//   ptx step: ptxas -> cubin (sm_75) + compute_70 syntax validation
//   gen cubins live under src/cuda/gen/ so @embedFile stays inside the module root.
//   Override toolchain: zig build -Dptxas=/path/to/ptxas

const default_ptxas = "/usr/local/cuda-12.8/bin/ptxas";

const gen_sm75 = "src/cuda/gen/sm75";
const gen_sm70 = "src/cuda/gen/sm70";

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const ptxas = b.option([]const u8, "ptxas", "absolute path to ptxas") orelse default_ptxas;

    // ensure embed target dirs exist before ptxas writes into them
    const mkdir_sm75 = b.addSystemCommand(&.{ "mkdir", "-p", gen_sm75 });
    const mkdir_sm70 = b.addSystemCommand(&.{ "mkdir", "-p", gen_sm70 });

    // --- ptx step: compile sm_75 cubin (runtime direct load) and validate
    //     sm_70 SASS cubin (V100 native artifact check; runtime JIT embeds PTX text).
    const ptx_sm75 = b.addSystemCommand(&.{ ptxas, "-arch=sm_75", "-o" });
    ptx_sm75.addArg(gen_sm75 ++ "/hello.cubin");
    ptx_sm75.addFileArg(b.path("kernels/ptx/sm75/hello.ptx"));
    ptx_sm75.step.dependOn(&mkdir_sm75.step);

    const ptx_sm70 = b.addSystemCommand(&.{ ptxas, "-arch=sm_70", "-o" });
    ptx_sm70.addArg(gen_sm70 ++ "/hello.cubin"); // artifact check only
    ptx_sm70.addFileArg(b.path("kernels/ptx/sm70/hello.ptx"));
    ptx_sm70.step.dependOn(&mkdir_sm70.step);

    const ptx_step = b.step("ptx", "compile PTX kernels (ptxas)");
    ptx_step.dependOn(&ptx_sm75.step);
    ptx_step.dependOn(&ptx_sm70.step);

    // JIT path embeds the sm_70 PTX text; copy into module root so
    // @embedFile can reach it (src/ is the package root).
    const cp_ptx70 = b.addSystemCommand(&.{ "cp", "kernels/ptx/sm70/hello.ptx" });
    cp_ptx70.addArg(gen_sm70 ++ "/hello.ptx");

    // --- main executable (embeds sm_75 cubin + sm_70 PTX text)
    const exe = b.addExecutable(.{
        .name = "runlet",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            // dlopen(libcuda.so.1) needs the platform loader; without libc Zig
            // falls back to its minimal ELF loader, which cannot resolve the
            // driver library's DT_NEEDED deps (cudart/nvrtc stay unlinked).
            .link_libc = true,
        }),
    });
    exe.step.dependOn(&ptx_sm75.step);
    exe.step.dependOn(&ptx_sm70.step);
    exe.step.dependOn(&cp_ptx70.step);
    b.installArtifact(exe);

    // --- unit tests
    const unit_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests/all_tests.zig"),
            .target = target,
            .optimize = .Debug,
        }),
    });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "run unit tests");
    test_step.dependOn(&run_tests.step);

    // --- smoke: `zig build smoke` runs `runlet smoke` (GPU dual-path check)
    const smoke_run = b.addRunArtifact(exe);
    smoke_run.addArg("smoke");
    const smoke_step = b.step("smoke", "GPU driver-API smoke (cubin direct load + PTX JIT)");
    smoke_step.dependOn(&smoke_run.step);

    // --- run: passthrough args
    const run_cmd = b.addRunArtifact(exe);
    if (b.args) |a| run_cmd.addArgs(a);
    const run_step = b.step("run", "run runlet with passthrough args");
    run_step.dependOn(&run_cmd.step);
}
