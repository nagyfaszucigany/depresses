const std = @import("std");
const cfg = @import("cfg.zig");
const net_mod = @import("net.zig");
const optim = @import("optim.zig");
const rng = @import("rng.zig");

pub const magic: u32 = 0x4A564331;

pub const CudaConfig = extern struct {
    vocab: u32,
    dim: u32,
    layers: u32,
    banks: u32,
    knots: u32,
    latent: u32,
    slots: u32,
    dist_buckets: u32,
    roles: u32,
    window: u32,
    s_lo: f32,
    s_hi: f32,
    t_lo: f32,
    t_hi: f32,
    mid_weight: f32,
    vol_weight: f32,
    assistant_weight: f32,
    context_weight: f32,
};

pub const CudaMeta = extern struct {
    token: u32,
    target: u32,
    role: u32,
    bank: u32,
    dist: u32,
    weight: f32,
};

pub const Header = extern struct {
    magic: u32,
    positions: u32,
    logits: u32,
    param_count: u32,
    mem_count: u32,
    has_outputs: u32,
    config: CudaConfig,
    lr: f64,
    weight_decay: f64,
    seed: u64,
};

pub const Deltas = struct {
    logits: f64 = 0,
    nll: f64 = 0,
    grad_norm: f64 = 0,
    params: f64 = 0,
    passed: bool = false,
};

pub const limits = struct {
    pub const logits: f64 = 1e-3;
    pub const nll: f64 = 1e-3;
    pub const grad_norm: f64 = 1e-2;
    pub const params: f64 = 1e-3;
};

pub const Layout = struct {
    emb: usize,
    codebook: usize,
    codebook_bias: usize,
    wout: usize,
    wmem: usize,
    wmid0: usize,
    wmid1: usize,
    wlat: usize,
    edist: usize,
    erole: usize,
    s_tab: usize,
    t_tab: usize,
    total: usize,
};

pub fn layout(c: cfg.ModelConfig) Layout {
    const h: usize = c.dim / 2;
    const table: usize = @as(usize, c.layers) * c.banks * h * c.knots;
    const vd: usize = @as(usize, c.vocab) * c.dim;
    const vm: usize = @as(usize, c.vocab) * c.latent;
    const dm: usize = @as(usize, c.dim) * c.latent;
    var offset: usize = 0;
    var result: Layout = undefined;
    result.emb = offset;
    offset += vd;
    result.codebook = offset;
    offset += vm;
    result.codebook_bias = offset;
    offset += c.vocab;
    result.wout = offset;
    offset += dm;
    result.wmem = offset;
    offset += dm;
    result.wmid0 = offset;
    offset += dm;
    result.wmid1 = offset;
    offset += dm;
    result.wlat = offset;
    offset += dm;
    result.edist = offset;
    offset += @as(usize, c.dist_buckets) * c.dim;
    result.erole = offset;
    offset += @as(usize, c.roles) * c.dim;
    result.s_tab = offset;
    offset += table;
    result.t_tab = offset;
    offset += table;
    result.total = offset;
    return result;
}

pub fn collectParams(alloc: std.mem.Allocator, net: *net_mod.Net, c: cfg.ModelConfig) ![]f32 {
    const l = layout(c);
    const blob = try alloc.alloc(f32, l.total);
    @memcpy(blob[l.emb..][0..net.emb.len], net.emb);
    @memcpy(blob[l.codebook..][0..net.codebook.len], net.codebook);
    @memcpy(blob[l.codebook_bias..][0..net.codebook_bias.len], net.codebook_bias);
    @memcpy(blob[l.wout..][0..net.wout.len], net.wout);
    @memcpy(blob[l.wmem..][0..net.wmem.len], net.wmem);
    @memcpy(blob[l.wmid0..][0..net.wmid0.len], net.wmid0);
    @memcpy(blob[l.wmid1..][0..net.wmid1.len], net.wmid1);
    @memcpy(blob[l.wlat..][0..net.wlat.len], net.wlat);
    @memcpy(blob[l.edist..][0..net.edist.len], net.edist);
    @memcpy(blob[l.erole..][0..net.erole.len], net.erole);
    @memcpy(blob[l.s_tab..][0..net.s_tab.len], net.s_tab);
    @memcpy(blob[l.t_tab..][0..net.t_tab.len], net.t_tab);
    return blob;
}

pub fn scatterParams(net: *net_mod.Net, blob: []const f32, c: cfg.ModelConfig) void {
    const l = layout(c);
    @memcpy(net.emb, blob[l.emb..][0..net.emb.len]);
    @memcpy(net.codebook, blob[l.codebook..][0..net.codebook.len]);
    @memcpy(net.codebook_bias, blob[l.codebook_bias..][0..net.codebook_bias.len]);
    @memcpy(net.wout, blob[l.wout..][0..net.wout.len]);
    @memcpy(net.wmem, blob[l.wmem..][0..net.wmem.len]);
    @memcpy(net.wmid0, blob[l.wmid0..][0..net.wmid0.len]);
    @memcpy(net.wmid1, blob[l.wmid1..][0..net.wmid1.len]);
    @memcpy(net.wlat, blob[l.wlat..][0..net.wlat.len]);
    @memcpy(net.edist, blob[l.edist..][0..net.edist.len]);
    @memcpy(net.erole, blob[l.erole..][0..net.erole.len]);
    @memcpy(net.s_tab, blob[l.s_tab..][0..net.s_tab.len]);
    @memcpy(net.t_tab, blob[l.t_tab..][0..net.t_tab.len]);
}

pub fn cudaConfig(c: cfg.ModelConfig) CudaConfig {
    return .{
        .vocab = c.vocab,
        .dim = c.dim,
        .layers = c.layers,
        .banks = c.banks,
        .knots = c.knots,
        .latent = c.latent,
        .slots = c.slots,
        .dist_buckets = c.dist_buckets,
        .roles = c.roles,
        .window = c.window,
        .s_lo = c.s_lo,
        .s_hi = c.s_hi,
        .t_lo = c.t_lo,
        .t_hi = c.t_hi,
        .mid_weight = c.mid_weight,
        .vol_weight = c.vol_weight,
        .assistant_weight = c.assistant_weight,
        .context_weight = c.context_weight,
    };
}

pub const Case = struct {
    header: Header,
    params: []f32,
    meta: []CudaMeta,
    mem_index: []u32,
    mem_value: []f32,
    perm: []u32,
    perm_inv: []u32,
    src_s: []u32,
    src_t: []u32,

    pub fn deinit(self: Case, alloc: std.mem.Allocator) void {
        alloc.free(self.params);
        alloc.free(self.meta);
        alloc.free(self.mem_index);
        alloc.free(self.mem_value);
        alloc.free(self.perm);
        alloc.free(self.perm_inv);
        alloc.free(self.src_s);
        alloc.free(self.src_t);
    }
};

pub fn buildCase(alloc: std.mem.Allocator, net: *net_mod.Net, c: cfg.ModelConfig, meta: []const CudaMeta, mem_index: []const u32, mem_value: []const f32, mem_count: u32, lr: f64, weight_decay: f64, seed: u64, logits: u32) !Case {
    const params = try collectParams(alloc, net, c);
    errdefer alloc.free(params);
    const case_meta = try alloc.dupe(CudaMeta, meta);
    errdefer alloc.free(case_meta);
    const idx = try alloc.dupe(u32, mem_index);
    errdefer alloc.free(idx);
    const val = try alloc.dupe(f32, mem_value);
    errdefer alloc.free(val);
    const perm = try alloc.dupe(u32, net.perm);
    errdefer alloc.free(perm);
    const perm_inv = try alloc.dupe(u32, net.perm_inv);
    errdefer alloc.free(perm_inv);
    const src_s = try alloc.dupe(u32, net.src_s);
    errdefer alloc.free(src_s);
    const src_t = try alloc.dupe(u32, net.src_t);
    errdefer alloc.free(src_t);
    return .{
        .header = .{
            .magic = magic,
            .positions = @intCast(meta.len),
            .logits = logits,
            .param_count = @intCast(params.len),
            .mem_count = mem_count,
            .has_outputs = 0,
            .config = cudaConfig(c),
            .lr = lr,
            .weight_decay = weight_decay,
            .seed = seed,
        },
        .params = params,
        .meta = case_meta,
        .mem_index = idx,
        .mem_value = val,
        .perm = perm,
        .perm_inv = perm_inv,
        .src_s = src_s,
        .src_t = src_t,
    };
}

pub fn writeCase(alloc: std.mem.Allocator, path: []const u8, case: Case) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    try file.writeAll(std.mem.asBytes(&case.header));
    try writeFloats(alloc, file, case.params);
    try writeArray(alloc, file, CudaMeta, case.meta);
    try writeArray(alloc, file, u32, case.mem_index);
    try writeFloats(alloc, file, case.mem_value);
    try writeArray(alloc, file, u32, case.perm);
    try writeArray(alloc, file, u32, case.perm_inv);
    try writeArray(alloc, file, u32, case.src_s);
    try writeArray(alloc, file, u32, case.src_t);
}

fn writeArray(alloc: std.mem.Allocator, file: std.fs.File, comptime T: type, items: []const T) !void {
    _ = alloc;
    try file.writeAll(std.mem.sliceAsBytes(items));
}

fn writeFloats(alloc: std.mem.Allocator, file: std.fs.File, items: []const f32) !void {
    _ = alloc;
    try file.writeAll(std.mem.sliceAsBytes(items));
}

fn readBytes(alloc: std.mem.Allocator, file: std.fs.File, bytes: usize) ![]u8 {
    const buffer = try alloc.alloc(u8, bytes);
    errdefer alloc.free(buffer);
    const read = try file.readAll(buffer);
    if (read != bytes) return error.TruncatedCase;
    return buffer;
}

fn readFloats(alloc: std.mem.Allocator, file: std.fs.File, count: usize) ![]f32 {
    const bytes = try readBytes(alloc, file, count * @sizeOf(f32));
    defer alloc.free(bytes);
    const out = try alloc.alloc(f32, count);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

fn readU32(alloc: std.mem.Allocator, file: std.fs.File, count: usize) ![]u32 {
    const bytes = try readBytes(alloc, file, count * @sizeOf(u32));
    defer alloc.free(bytes);
    const out = try alloc.alloc(u32, count);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

pub const Outputs = struct {
    grad_norm: f32,
    mean_nll: f32,
    logits: []f32,
    params: []f32,

    pub fn deinit(self: Outputs, alloc: std.mem.Allocator) void {
        alloc.free(self.logits);
        alloc.free(self.params);
    }
};

pub fn readOutputs(alloc: std.mem.Allocator, path: []const u8, positions: u32, logits: u32, param_count: u32) !Outputs {
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    const header_buffer = try readBytes(alloc, file, @sizeOf(Header));
    defer alloc.free(header_buffer);
    const header: Header = @bitCast(header_buffer[0..@sizeOf(Header)].*);
    if (header.magic != magic or header.has_outputs != 1) return error.BadCaseFile;
    if (header.positions != positions or header.logits != logits or header.param_count != param_count) return error.CaseMismatch;
    const logit_values = try readFloats(alloc, file, @as(usize, positions) * logits);
    errdefer alloc.free(logit_values);
    const grad_bytes = try readBytes(alloc, file, @sizeOf(f32));
    defer alloc.free(grad_bytes);
    const grad_norm: f32 = @bitCast(grad_bytes[0..4].*);
    const nll_bytes = try readBytes(alloc, file, @sizeOf(f32));
    defer alloc.free(nll_bytes);
    const mean_nll: f32 = @bitCast(nll_bytes[0..4].*);
    const params = try readFloats(alloc, file, param_count);
    return .{ .grad_norm = grad_norm, .mean_nll = mean_nll, .logits = logit_values, .params = params };
}

pub fn compare(cpu_logits: []const f32, gpu_logits: []const f32, cpu_params: []const f32, gpu_params: []const f32) Deltas {
    var deltas = Deltas{};
    for (cpu_logits, gpu_logits) |a, b| deltas.logits = @max(deltas.logits, @abs(@as(f64, a) - @as(f64, b)));
    for (cpu_params, gpu_params) |a, b| deltas.params = @max(deltas.params, @abs(@as(f64, a) - @as(f64, b)));
    return deltas;
}

pub const Reference = struct {
    logits: []f32,
    nll: []f32,
    grad_norm: f32,
    params: []f32,

    pub fn deinit(self: Reference, alloc: std.mem.Allocator) void {
        alloc.free(self.logits);
        alloc.free(self.nll);
        alloc.free(self.params);
    }
};

pub fn reference(alloc: std.mem.Allocator, net: *net_mod.Net, c: cfg.ModelConfig, meta: []const CudaMeta, mem_index: []const u32, mem_value: []const f32, mem_count: u32, logits: u32, tc: cfg.TrainConfig, lr: f32, weight_decay: f32) !Reference {
    var work = try net_mod.Work.init(alloc, c);
    defer work.deinit();
    const count: usize = meta.len;
    const logit_out = try alloc.alloc(f32, count * logits);
    errdefer alloc.free(logit_out);
    const nll_out = try alloc.alloc(f32, count);
    errdefer alloc.free(nll_out);
    const stored = try alloc.alloc(f32, count * c.dim);
    defer alloc.free(stored);
    const dense = try alloc.alloc(f32, @max(c.latent, mem_count));
    defer alloc.free(dense);
    const scatter = struct {
        fn build(store: []f32, index: []const u32, value: []const f32, stride: usize, position: usize) []f32 {
            @memset(store, 0);
            for (0..stride) |slot| {
                const target = index[position * stride + slot];
                if (target < store.len) store[target] += value[position * stride + slot];
            }
            return store;
        }
    }.build;
    const used_logits: u32 = @min(logits, c.vocab);
    for (0..count) |p| {
        const mem_slice = scatter(dense, mem_index, mem_value, mem_count, p)[0..c.latent];
        const input = net_mod.Input{
            .token = meta[p].token,
            .role = @truncate(meta[p].role),
            .bank = meta[p].bank,
            .dist_bucket = meta[p].dist,
            .mem = mem_slice,
        };
        const out = net.forward(&work, input, meta[p].target, meta[p].weight);
        nll_out[p] = out.nll;
        @memcpy(logit_out[p * logits ..][0..used_logits], work.logits[0..used_logits]);
        if (used_logits < logits) @memset(logit_out[p * logits + used_logits ..][0 .. logits - used_logits], 0);
        @memcpy(stored[p * c.dim ..][0..c.dim], work.y[0..c.dim]);
    }
    net.zeroGrads();
    for (0..count) |p| {
        const mem_slice = scatter(dense, mem_index, mem_value, mem_count, p)[0..c.latent];
        const input = net_mod.Input{
            .token = meta[p].token,
            .role = @truncate(meta[p].role),
            .bank = meta[p].bank,
            .dist_bucket = meta[p].dist,
            .mem = mem_slice,
        };
        var position_meta = net_mod.PositionMeta{
            .token = input.token,
            .role = input.role,
            .bank = input.bank % c.banks,
            .dist = input.dist_bucket % c.dist_buckets,
            .target = meta[p].target,
            .weight = meta[p].weight,
            .logdet = 0,
            .spare = 0,
        };
        const before = net.forward(&work, input, meta[p].target, meta[p].weight);
        position_meta.logdet = before.logdet_sum;
        _ = net.backward(&work, position_meta, input, stored[p * c.dim ..][0..c.dim]);
    }
    const params = try net.registry(alloc);
    defer alloc.free(params);
    var sfd = try optim.Sfd.init(alloc, params, tc, c);
    defer sfd.deinit();
    const grad_norm = sfd.clipGrads();
    sfd.step(lr, weight_decay);
    const after = try collectParams(alloc, net, c);
    return .{ .logits = logit_out, .nll = nll_out, .grad_norm = grad_norm, .params = after };
}

pub fn writeOutputs(alloc: std.mem.Allocator, path: []const u8, case: Case, logits: []const f32, grad_norm: f32, mean_nll: f32, params: []const f32) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    var header = case.header;
    header.has_outputs = 1;
    try file.writeAll(std.mem.asBytes(&header));
    try file.writeAll(std.mem.sliceAsBytes(logits));
    try file.writeAll(std.mem.asBytes(&grad_norm));
    try file.writeAll(std.mem.asBytes(&mean_nll));
    try file.writeAll(std.mem.sliceAsBytes(params));
    _ = alloc;
}

pub fn runCuda(alloc: std.mem.Allocator, binary: []const u8, args: []const []const u8) !void {
    var argv: std.ArrayListUnmanaged([]const u8) = .{};
    defer argv.deinit(alloc);
    try argv.append(alloc, binary);
    for (args) |argument| try argv.append(alloc, argument);
    var child = std.process.Child.init(argv.items, alloc);
    child.stdout_behavior = .Inherit;
    child.stderr_behavior = .Inherit;
    const term = try child.spawnAndWait();
    switch (term) {
        .Exited => |code| if (code != 0) return error.CudaRunFailed,
        else => return error.CudaRunFailed,
    }
}
