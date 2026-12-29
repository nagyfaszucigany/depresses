const std = @import("std");
const cfg = @import("cfg.zig");
const math = @import("math.zig");
const net_mod = @import("net.zig");
const optim = @import("optim.zig");
const rng = @import("rng.zig");

pub const Outcome = struct {
    reversible: f64 = 0,
    inverse_logdet: f64 = 0,
    loss_parity: f64 = 0,
    gradient: f64 = 0,
    gradient_worst: []const u8 = "",
    gradient_index: usize = 0,
    trust: f64 = 0,
    parameters_finite: bool = false,
    reversible_ok: bool = false,
    gradient_ok: bool = false,
    trust_ok: bool = false,
    passed: bool = false,
};

pub const limits = struct {
    pub const reversible: f64 = 1e-4;
    pub const logdet: f64 = 1e-3;
    pub const parity: f64 = 1e-4;
    pub const gradient: f64 = 2e-2;
    pub const gradient_floor: f64 = 1e-2;
    pub const trust: f64 = 1.0001;
};

pub fn tinyConfig(vocab: u32) cfg.ModelConfig {
    return .{
        .vocab = vocab,
        .dim = 16,
        .layers = 2,
        .banks = 4,
        .knots = 4,
        .latent = 4,
        .slots = 2,
        .dist_buckets = 4,
        .roles = 4,
        .window = 8,
    };
}

pub fn configFor(vocab: u32, dim: u32, layers: u32, banks: u32, knots: u32, latent: u32) cfg.ModelConfig {
    return .{
        .vocab = vocab,
        .dim = dim,
        .layers = layers,
        .banks = banks,
        .knots = knots,
        .latent = latent,
        .slots = 2,
        .dist_buckets = 4,
        .roles = 4,
        .window = 8,
    };
}

pub fn sampleInput(c: cfg.ModelConfig, generator: *rng.Rng, mem: []f32) net_mod.Input {
    for (mem) |*value| {
        value.* = if (generator.bounded(4) == 0) generator.unit() else 0;
    }
    return .{
        .token = generator.bounded(c.vocab),
        .role = @intCast(generator.bounded(c.roles)),
        .bank = generator.bounded(c.banks),
        .dist_bucket = generator.bounded(c.dist_buckets),
        .mem = mem,
    };
}

pub fn checkReversible(alloc: std.mem.Allocator, c: cfg.ModelConfig, seed: u64, trials: u32) !f64 {
    var net = try net_mod.Net.init(alloc, c, seed);
    defer net.deinit();
    var work = try net_mod.Work.init(alloc, c);
    defer work.deinit();
    const d: usize = c.dim;
    var generator = rng.Rng.init(seed ^ 0x5DEECE66D);
    const x = try alloc.alloc(f32, d);
    defer alloc.free(x);
    const y = try alloc.alloc(f32, d);
    defer alloc.free(y);
    const back = try alloc.alloc(f32, d);
    defer alloc.free(back);
    var worst: f64 = 0;
    var trial: u32 = 0;
    while (trial < trials) : (trial += 1) {
        for (x) |*value| value.* = generator.normal();
        var layer: u32 = 0;
        while (layer < c.layers) : (layer += 1) {
            const bank = generator.bounded(c.banks);
            const forward_logdet = net.layerForward(&work, layer, bank, x, y);
            const inverse_logdet = net.layerInverse(&work, layer, bank, y, back);
            var diff: f64 = 0;
            var scale: f64 = 0;
            for (x, back) |a, b| {
                diff += @abs(@as(f64, a) - @as(f64, b));
                scale += @abs(@as(f64, a));
            }
            const relative = diff / @max(scale, 1e-9);
            if (relative > worst) worst = relative;
            if (relative > limits.reversible) return relative;
            const logdet_delta = @abs(@as(f64, forward_logdet) - @as(f64, inverse_logdet));
            if (logdet_delta > limits.logdet) return 1.0;
            @memcpy(x, y);
        }
    }
    return worst;
}

pub const GradientScan = struct {
    worst: f64 = 0,
    worst_name: []const u8 = "",
    worst_index: usize = 0,
    worst_numeric: f64 = 0,
    worst_analytic: f64 = 0,
    parity: f64 = 0,
    significant: usize = 0,
};

pub fn checkGradients(alloc: std.mem.Allocator, c: cfg.ModelConfig, tc: cfg.TrainConfig, seed: u64, samples: usize) !GradientScan {
    var net = try net_mod.Net.init(alloc, c, seed);
    defer net.deinit();
    var work = try net_mod.Work.init(alloc, c);
    defer work.deinit();
    var generator = rng.Rng.init(seed ^ 0x9E3779B97F4A7C15);
    const mem = try alloc.alloc(f32, c.latent);
    defer alloc.free(mem);
    const input = sampleInput(c, &generator, mem);
    const target = (input.token + 1 + generator.bounded(c.vocab - 1)) % c.vocab;
    const weight: f32 = 1.0;
    const out = net.forward(&work, input, target, weight);
    const stored = try alloc.alloc(f32, c.dim);
    defer alloc.free(stored);
    @memcpy(stored, work.y[0..c.dim]);
    net.zeroGrads();
    const meta = net_mod.PositionMeta{
        .token = input.token,
        .role = input.role,
        .bank = input.bank % c.banks,
        .dist = input.dist_bucket % c.dist_buckets,
        .target = target,
        .weight = weight,
        .logdet = out.logdet_sum,
        .spare = 0,
    };
    const analytic_loss = net.backward(&work, meta, input, stored);
    var scan = GradientScan{};
    scan.parity = @abs(@as(f64, analytic_loss) - @as(f64, out.total));
    const params = try net.registry(alloc);
    defer {
        alloc.free(params);
    }
    const step: f32 = 2e-3;
    for (params) |param| {
        if (param.data.len == 0) continue;
        var taken: usize = 0;
        while (taken < samples) : (taken += 1) {
            const index = generator.bounded(@intCast(param.data.len));
            const original = param.data[index];
            param.data[index] = original + step;
            const plus = net.forward(&work, input, target, weight).total;
            param.data[index] = original - step;
            const minus = net.forward(&work, input, target, weight).total;
            param.data[index] = original;
            const numeric = (@as(f64, plus) - @as(f64, minus)) / (2.0 * @as(f64, step));
            const analytic = @as(f64, param.grad[index]);
            const magnitude = @max(@abs(numeric), @abs(analytic));
            if (magnitude < limits.gradient_floor) continue;
            scan.significant += 1;
            const relative = @abs(numeric - analytic) / magnitude;
            if (relative > scan.worst) {
                scan.worst = relative;
                scan.worst_name = param.name;
                scan.worst_index = index;
                scan.worst_numeric = numeric;
                scan.worst_analytic = analytic;
            }
        }
    }
    _ = tc;
    return scan;
}

pub fn checkOptimizer(alloc: std.mem.Allocator, c: cfg.ModelConfig, tc: cfg.TrainConfig, seed: u64) !f64 {
    var net = try net_mod.Net.init(alloc, c, seed);
    defer net.deinit();
    var work = try net_mod.Work.init(alloc, c);
    defer work.deinit();
    var generator = rng.Rng.init(seed ^ 0xD1B54A32D192ED03);
    const mem = try alloc.alloc(f32, c.latent);
    defer alloc.free(mem);
    const params = try net.registry(alloc);
    defer alloc.free(params);
    var sfd = try optim.Sfd.init(alloc, params, tc, c);
    defer sfd.deinit();
    net.zeroGrads();
    var round: u32 = 0;
    while (round < 4) : (round += 1) {
        const input = sampleInput(c, &generator, mem);
        const target = (input.token + 3) % c.vocab;
        const out = net.forward(&work, input, target, 1.0);
        const stored = try alloc.alloc(f32, c.dim);
        defer alloc.free(stored);
        @memcpy(stored, work.y[0..c.dim]);
        const meta = net_mod.PositionMeta{
            .token = input.token,
            .role = input.role,
            .bank = input.bank % c.banks,
            .dist = input.dist_bucket % c.dist_buckets,
            .target = target,
            .weight = 1.0,
            .logdet = out.logdet_sum,
            .spare = 0,
        };
        _ = net.backward(&work, meta, input, stored);
        _ = sfd.clipGrads();
        sfd.step(1e-3, 0.01);
    }
    var ratio: f64 = 0;
    for (params) |param| {
        var norm: f64 = 0;
        for (param.data) |value| {
            if (!std.math.isFinite(value)) return std.math.inf(f64);
            norm += @as(f64, value) * @as(f64, value);
        }
        ratio = @max(ratio, @sqrt(norm));
    }
    return if (ratio > 0 and std.math.isFinite(ratio)) 1.0 else 0.0;
}

pub fn run(alloc: std.mem.Allocator, printer: anytype) !Outcome {
    var outcome = Outcome{};
    const c = tinyConfig(32);
    var tc = cfg.TrainConfig{};
    tc.lr = 1e-3;
    tc.clip = 1.0;
    tc.trust = 0.05;
    tc.fisher_block = 2;
    tc.spectral_every = 0;
    outcome.reversible = try checkReversible(alloc, c, 0x1234, 4);
    outcome.reversible_ok = outcome.reversible <= limits.reversible;
    const scan = try checkGradients(alloc, c, tc, 0x5678, 12);
    outcome.gradient = scan.worst;
    outcome.gradient_worst = scan.worst_name;
    outcome.gradient_index = scan.worst_index;
    outcome.loss_parity = scan.parity;
    outcome.gradient_ok = scan.worst <= limits.gradient and scan.parity <= limits.parity;
    outcome.trust = try checkOptimizer(alloc, c, tc, 0x9ABC);
    outcome.parameters_finite = outcome.trust == 1.0;
    outcome.trust_ok = outcome.parameters_finite;
    outcome.passed = outcome.reversible_ok and outcome.gradient_ok and outcome.trust_ok;
    try printer.print("reversible {e:.3} limit {e:.3} {s}\n", .{ outcome.reversible, limits.reversible, if (outcome.reversible_ok) "ok" else "fail" });
    try printer.print("loss parity {e:.3} limit {e:.3}\n", .{ outcome.loss_parity, limits.parity });
    try printer.print("gradient {e:.3} limit {e:.3} worst {s}[{d}] {s}\n", .{ outcome.gradient, limits.gradient, outcome.gradient_worst, outcome.gradient_index, if (outcome.gradient_ok) "ok" else "fail" });
    try printer.print("gradient detail numeric {e:.6} analytic {e:.6} significant {d}\n", .{ scan.worst_numeric, scan.worst_analytic, scan.significant });
    try printer.print("optimizer finite {s} {s}\n", .{ if (outcome.parameters_finite) "ok" else "fail", if (outcome.trust_ok) "ok" else "fail" });
    try printer.print("verify {s}\n", .{if (outcome.passed) "pass" else "fail"});
    return outcome;
}
