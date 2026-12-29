const std = @import("std");
const cfg = @import("cfg.zig");
const net_mod = @import("net.zig");
const rng = @import("rng.zig");
const verify = @import("verify.zig");
const case_mod = @import("case.zig");

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();
    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    const stdout = std.io.getStdOut().writer();
    if (args.len >= 4 and std.mem.eql(u8, args[1], "cuda")) {
        const code = try cudaCase(alloc, args[2], args[3], stdout);
        if (code != 0) std.process.exit(1);
        return;
    }
    const outcome = try verify.run(alloc, stdout);
    if (!outcome.passed) std.process.exit(1);
}

fn cudaCase(alloc: std.mem.Allocator, binary: []const u8, directory: []const u8, printer: anytype) !u8 {
    const c = verify.configFor(64, 32, 2, 4, 4, 8);
    var tc = cfg.TrainConfig{};
    tc.lr = 1e-3;
    tc.clip = 1.0;
    tc.trust = 0.05;
    tc.fisher_block = 2;
    tc.fisher_damp = 1e-4;
    tc.fisher_decay = 0.98;
    tc.spectral_every = 0;
    const lr: f32 = 1e-3;
    const weight_decay: f32 = 0.01;
    const seed: u64 = 0xC0FFEE;
    var net = try net_mod.Net.init(alloc, c, seed);
    defer net.deinit();
    const positions: u32 = 4;
    const logits: u32 = 32;
    const mem_count = c.slots;
    const meta = try alloc.alloc(case_mod.CudaMeta, positions);
    defer alloc.free(meta);
    const mem_index = try alloc.alloc(u32, positions * mem_count);
    defer alloc.free(mem_index);
    const mem_value = try alloc.alloc(f32, positions * mem_count);
    defer alloc.free(mem_value);
    var generator = rng.Rng.init(0x1234);
    for (0..positions) |p| {
        meta[p] = .{
            .token = 4 + generator.bounded(c.vocab - 4),
            .target = 4 + generator.bounded(logits - 4),
            .role = generator.bounded(c.roles),
            .bank = generator.bounded(c.banks),
            .dist = generator.bounded(c.dist_buckets),
            .weight = 1.0,
        };
        for (0..mem_count) |slot| {
            mem_index[p * mem_count + slot] = generator.bounded(c.latent);
            mem_value[p * mem_count + slot] = if (generator.bounded(2) == 0) generator.signed() else 0;
        }
    }
    const built = try case_mod.buildCase(alloc, &net, c, meta, mem_index, mem_value, mem_count, @floatCast(lr), @floatCast(weight_decay), seed, logits);
    defer built.deinit(alloc);
    try std.fs.cwd().makePath(directory);
    const case_path = try std.fmt.allocPrint(alloc, "{s}/case.bin", .{directory});
    defer alloc.free(case_path);
    const gpu_path = try std.fmt.allocPrint(alloc, "{s}/case.gpu.bin", .{directory});
    defer alloc.free(gpu_path);
    try case_mod.writeCase(alloc, case_path, built);
    const cpu = try case_mod.reference(alloc, &net, c, meta, mem_index, mem_value, mem_count, logits, tc, lr, weight_decay);
    defer cpu.deinit(alloc);
    try printer.print("case {s} positions {d} logits {d} params {d}\n", .{ case_path, positions, logits, built.header.param_count });
    if (std.mem.eql(u8, binary, "self")) {
        var mean: f32 = 0;
        for (cpu.nll) |value| mean += value;
        mean /= @floatFromInt(positions);
        try case_mod.writeOutputs(alloc, gpu_path, built, cpu.logits, cpu.grad_norm, mean, cpu.params);
    } else {
        case_mod.runCuda(alloc, binary, &.{ "verify", case_path, gpu_path }) catch |failure| {
            try printer.print("cuda run failed {s}\n", .{@errorName(failure)});
            return 1;
        };
    }
    const gpu = case_mod.readOutputs(alloc, gpu_path, positions, logits, built.header.param_count) catch |failure| {
        try printer.print("cuda output unreadable {s}\n", .{@errorName(failure)});
        return 1;
    };
    defer gpu.deinit(alloc);
    var cpu_mean: f64 = 0;
    for (cpu.nll) |value| cpu_mean += value;
    cpu_mean /= @floatFromInt(positions);
    const nll_delta = @abs(cpu_mean - @as(f64, gpu.mean_nll)) / @max(@abs(cpu_mean), 1e-6);
    var deltas = case_mod.compare(cpu.logits, gpu.logits, cpu.params, gpu.params);
    deltas.nll = nll_delta;
    deltas.grad_norm = @abs(@as(f64, cpu.grad_norm) - @as(f64, gpu.grad_norm)) / @max(@abs(@as(f64, cpu.grad_norm)), 1e-6);
    deltas.passed = deltas.logits <= case_mod.limits.logits and deltas.nll <= case_mod.limits.nll and deltas.grad_norm <= case_mod.limits.grad_norm and deltas.params <= case_mod.limits.params;
    try printer.print("logits {e:.3} limit {e:.3}\n", .{ deltas.logits, case_mod.limits.logits });
    try printer.print("nll {e:.3} limit {e:.3} cpu_grad {e:.3} gpu_grad {e:.3}\n", .{ deltas.nll, case_mod.limits.nll, cpu.grad_norm, gpu.grad_norm });
    try printer.print("grad_norm {e:.3} limit {e:.3}\n", .{ deltas.grad_norm, case_mod.limits.grad_norm });
    try printer.print("params {e:.3} limit {e:.3}\n", .{ deltas.params, case_mod.limits.params });
    try printer.print("cuda parity {s}\n", .{if (deltas.passed) "pass" else "fail"});
    return if (deltas.passed) 0 else 1;
}
