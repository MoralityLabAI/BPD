"""Small CPU oracle checks for native GPU reference semantics."""
import torch

from mechinterp.bpd.experiments.dg_sass01.checkpoint import geometry
from mechinterp.bpd.experiments.dg_sass01.native_decode import TiedDecoder, compare


def make_model():
    g = torch.Generator().manual_seed(91)
    shapes = geometry(width=32, vocab=64, heads=4, kv=2, core_ff=64,
                      shell_ff=64, blocks=3, core_start=1, core_end=2)
    w = {key: (torch.ones(shape) if len(shape) == 1 else
               torch.randn(shape, generator=g)*.1) for key, shape in shapes.items()}
    return TiedDecoder(w, heads=4, kv=2, visits=(0, 1, 1, 2))


def test_cached_matches_full_at_every_position_and_uses_distinct_kv():
    m = make_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    full = m.forward(ids, last_only=False)
    cache = m.cache(1, 6)
    assert cache[1][0].data_ptr() != cache[2][0].data_ptr()
    pre = m.forward(ids[:, :3], cache=cache, last_only=False)
    torch.testing.assert_close(pre, full[:, :3], atol=2e-5, rtol=2e-5)
    for i in range(3, 6):
        got = m.forward(ids[:, i:i+1], start=i, cache=cache)
        torch.testing.assert_close(got, full[:, i:i+1], atol=2e-5, rtol=2e-5)
        assert compare(got, full[:, i:i+1], "fp32")["top1_equal"]
    assert not torch.equal(cache[1][0], cache[2][0])


def test_tied_schedule_is_semantically_significant():
    m = make_model()
    ids = torch.tensor([[3, 2, 1]])
    expected = m.forward(ids)
    one_visit = TiedDecoder(m.w, heads=4, kv=2, visits=(0, 1, 2))
    reordered = TiedDecoder(m.w, heads=4, kv=2, visits=(0, 1, 2, 1))
    assert not torch.allclose(expected, one_visit.forward(ids))
    assert not torch.allclose(expected, reordered.forward(ids))


def test_packed_tied_model_against_independent_dense_q4(tmp_path):
    from safetensors.numpy import save_file
    from mechinterp.bpd.experiments.dg_sass01.bench import digest
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import open_checkpoint, validate
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import (
        PackedDecoder, PackedMatrix, make_pair, storage_bytes, window,
    )
    g = torch.Generator().manual_seed(92)
    shapes = geometry(width=64, vocab=64, heads=4, kv=2, core_ff=128,
                      shell_ff=64, blocks=3, core_start=1, core_end=2)
    weights = {k: (torch.ones(s) if len(s) == 1 else torch.randn(s, generator=g)*.1).numpy()
               for k, s in shapes.items()}
    path = tmp_path / "tiny.safetensors"
    save_file(weights, str(path))
    with open_checkpoint(path, digest(path)) as reader:
        validate(reader, shapes)
        pw, dw = make_pair(reader, "cpu", chunk=7)
    assert isinstance(pw["embed.weight"], PackedMatrix)
    assert storage_bytes(pw) < storage_bytes(dw)
    for key, value in pw.items():
        if isinstance(value, PackedMatrix):
            torch.testing.assert_close(value.dense(), dw[key], rtol=0, atol=0)
    visits = (0, 1, 1, 2)
    packed = PackedDecoder(pw, heads=4, kv=2, visits=visits)
    ref = TiedDecoder(dw, heads=4, kv=2, visits=visits)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    torch.testing.assert_close(packed.embedding(ids), ref.embedding(ids), rtol=0, atol=0)
    pc, dc = packed.cache(1, 6), ref.cache(1, 6)
    torch.testing.assert_close(packed.forward(ids[:, :3], cache=pc),
                               ref.forward(ids[:, :3], cache=dc), rtol=0, atol=0)
    a, b = window(packed, ids, 3, pc), window(ref, ids, 3, dc)
    for i, (x, y) in enumerate(zip(a, b), start=4):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        torch.testing.assert_close(x, ref.forward(ids[:, :i]), rtol=2e-5, atol=2e-5)


def test_byte_paired_kernel_interface_with_cpu_oracle():
    import numpy as np
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedDecoder, PackedMatrix
    rng = np.random.default_rng(3)
    p, s = pack(rng.standard_normal((7, 64), dtype=np.float32))
    w = PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    seen = []
    def standin(codes, scales, x, out, rows, tile, warps):
        # Emulate the kernel API with a CPU oracle; no Triton compilation here.
        seen.append((rows, tile, warps))
        out.copy_(torch.from_numpy(unpack(codes.numpy(), scales.numpy())) @ x)
    model = PackedDecoder({"embed.weight": w}, heads=4, kv=2, visits=(),
                          kernel=standin)
    x = torch.from_numpy(rng.standard_normal((1, 1, 64), dtype=np.float32))
    out = model.lin(x, w)
    assert out.shape == (1, 1, 7)
    torch.testing.assert_close(out.flatten(), w.dense() @ x.flatten())
    assert seen == [(4, 256, 4)]
    model.lin(x.expand(1, 2, 64), w)
    assert len(seen) == 1


def test_dynamic_device_position_greedy_matches_sliced_and_masks_stale_tail():
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.graph_decode import (
        DynamicDecoder, GreedyState, expected_trace, verify_trace,
    )
    g = torch.Generator().manual_seed(211)
    shapes = geometry(width=64, vocab=64, heads=4, kv=2, core_ff=128,
                      shell_ff=64, blocks=3, core_start=1, core_end=2)
    weights = {}
    for key, shape in shapes.items():
        if len(shape) == 1:
            weights[key] = torch.ones(shape)
        else:
            p, s = pack((torch.randn(shape, generator=g)*.1).numpy())
            weights[key] = PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    m = DynamicDecoder(weights, heads=4, kv=2, visits=(0, 1, 1, 2))
    prefix = torch.tensor([[1, 2, 3]])
    expected = expected_trace(m, prefix, 4)
    state = GreedyState(m, 3, 4, capacity=12)
    # Exercise stale finite future values and a capacity larger than the prefix.
    for k, v in state.cache:
        k.fill_(123.)
        v.fill_(-456.)
    for _ in range(2):
        checks = verify_trace(state, prefix, lambda _: state.step(),
                              expected, "cpu_fixed_eager", 3, 0)
        assert len(checks) == 5 and all(row["top1_equal"] for row in checks)
        assert state.position.tolist() == [7]
        assert torch.equal(state.generated, expected[2])
    assert state.cache[1][0].data_ptr() != state.cache[2][0].data_ptr()


def test_packed_only_loader_matches_pair_and_has_no_dense_matrices(tmp_path):
    from safetensors.numpy import save_file
    from mechinterp.bpd.experiments.dg_sass01.bench import digest
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import open_checkpoint, validate
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix, make_pair, storage_bytes
    from mechinterp.bpd.experiments.dg_sass01.graph_decode import make_packed_only
    g = torch.Generator().manual_seed(212)
    shapes = geometry(width=64, vocab=64, heads=4, kv=2, core_ff=64,
                      shell_ff=64, blocks=1, core_start=0, core_end=1)
    data = {k: (torch.ones(s) if len(s) == 1 else torch.randn(s, generator=g)).numpy()
            for k, s in shapes.items()}
    path = tmp_path / "weights.safetensors"
    save_file(data, str(path))
    with open_checkpoint(path, digest(path)) as reader:
        validate(reader, shapes)
        only = make_packed_only(reader, "cpu", chunk=3)
        pair, dense = make_pair(reader, "cpu", chunk=5)
    assert storage_bytes(only) == storage_bytes(pair) < storage_bytes(dense)
    for k, shape in shapes.items():
        if len(shape) == 2:
            assert isinstance(only[k], PackedMatrix)
            torch.testing.assert_close(only[k].codes, pair[k].codes, rtol=0, atol=0)
            torch.testing.assert_close(only[k].scales, pair[k].scales, rtol=0, atol=0)
        else:
            torch.testing.assert_close(only[k], pair[k], rtol=0, atol=0)


def test_prefill_dispatch_and_exact_represented_weight_sample(monkeypatch):
    import numpy as np
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedDecoder, PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.prefill import fp64_sample, sample_metrics, matrix_metrics
    rng = np.random.default_rng(9)
    p, s = pack(rng.standard_normal((19, 128), dtype=np.float32))
    w = PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    x = torch.from_numpy(rng.standard_normal((2, 5, 128), dtype=np.float32))
    dense = torch.from_numpy(unpack(p, s))
    expected = torch.nn.functional.linear(x, dense)
    calls = []
    def gemm(codes, scales, mat, out, bm, bn, bk, warps, precision):
        calls.append((tuple(mat.shape), bm, bn, bk, warps, precision))
        out.copy_(mat @ torch.from_numpy(unpack(codes.numpy(), scales.numpy())).T)
    def gemv(codes, scales, vec, out, rows, tile, warps):
        calls.append(("gemv", tuple(vec.shape)))
        out.copy_(torch.from_numpy(unpack(codes.numpy(), scales.numpy())) @ vec)
    model = PackedDecoder({"embed.weight": w}, heads=4, kv=2, visits=(),
                          kernel=gemv, prefill_kernel=gemm)
    def forbidden(self):
        raise AssertionError("full matrix materialization")
    monkeypatch.setattr(PackedMatrix, "dense", forbidden)
    result = model.lin(x, w)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert calls == [((10, 128), 32, 64, 32, 4, "tf32x3")]
    ir, ic, ref = fp64_sample(p, s, x.reshape(-1, 128).numpy())
    assert sample_metrics(result.reshape(10, 19), ir, ic, ref) < 3e-5
    assert matrix_metrics(result, expected)["relative_l2"] == 0
    torch.testing.assert_close(model.lin(x[0:1, 0:1], w).flatten(), dense @ x[0, 0])
    assert calls[-1] == ("gemv", (128,))


def test_prefill_cache_checks_ignore_unwritten_tail_and_detect_drift():
    import pytest
    from mechinterp.bpd.experiments.dg_sass01.prefill import snapshot_cache, cache_metrics, matrix_metrics
    k = torch.ones(1, 2, 8, 4)
    v = torch.ones_like(k) * 2
    cache = [(k, v)]
    ref = snapshot_cache(cache, 3)
    k[:, :, 3:] = 123
    v[:, :, 3:] = float("nan")
    assert cache_metrics(cache, ref, 3)[0]["k"]["relative_l2"] == 0
    k[:, :, 0] += 1
    with pytest.raises(ValueError, match="parity"):
        cache_metrics(cache, ref, 3)
    with pytest.raises(ValueError, match="nonfinite"):
        matrix_metrics(v, v)


def test_projection_grouping_preserves_bytes_and_fused_model_parity():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix, storage_bytes
    from mechinterp.bpd.experiments.dg_sass01.fusion import (
        ARMS, FusedDecoder, regroup, unique_storage_bytes, projection_launches,
    )
    from mechinterp.bpd.experiments.dg_sass01.graph_decode import (
        GreedyState, expected_trace, verify_trace,
    )
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import VISITS
    g = torch.Generator().manual_seed(401)
    shapes = geometry(width=64, vocab=64, heads=4, kv=2, core_ff=128,
                      shell_ff=64, blocks=3, core_start=1, core_end=2)
    weights = {}
    for key, shape in shapes.items():
        if len(shape) == 1:
            weights[key] = torch.ones(shape)
        else:
            p, s = pack((torch.randn(shape, generator=g)*.1).numpy())
            weights[key] = PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    original = {k: w.dense() if isinstance(w, PackedMatrix) else w.clone()
                for k, w in weights.items()}
    visits = (0, 1, 1, 2)
    before = storage_bytes(weights)
    groups = regroup(weights, visits)
    assert len(groups) == 6
    assert unique_storage_bytes(weights, groups) == before
    for key, w in weights.items():
        torch.testing.assert_close(w.dense() if isinstance(w, PackedMatrix) else w,
                                   original[key], rtol=0, atol=0)
    for (block, label), (matrix, sizes) in groups.items():
        names = ("q", "kp", "v") if label == "qkv" else ("gate", "up")
        expected = torch.cat([original[f"blocks.{block}.{name}.weight"] for name in names])
        torch.testing.assert_close(matrix.dense(), expected, rtol=0, atol=0)
        for name in names:
            view = weights[f"blocks.{block}.{name}.weight"]
            assert view.codes.untyped_storage().data_ptr() == matrix.codes.untyped_storage().data_ptr()

    calls = []
    def paired_kernel(codes, scales, x, out, rows, tile, warps):
        matrix = PackedMatrix(codes, scales).dense()
        gate, up = (matrix @ x).chunk(2)
        out.copy_(torch.nn.functional.silu(gate)*up)
        calls.append(1)

    prefix = torch.tensor([[1, 2, 3]])
    kwargs = {"heads": 4, "kv": 2, "visits": visits}
    split = FusedDecoder(weights, groups, arm="split", **kwargs)
    expected = expected_trace(split, prefix, 3)
    for arm in ARMS:
        model = FusedDecoder(weights, groups, arm=arm, swiglu_kernel=paired_kernel, **kwargs)
        state = GreedyState(model, 3, 3, capacity=10)
        checks = verify_trace(state, prefix, lambda _: state.step(), expected, arm, 3, 0)
        assert len(checks) == 4 and all(row["top1_equal"] for row in checks)
    assert len(calls) == len(visits)*3
    assert projection_launches(VISITS, "split")["linear_total"] == 169
    assert projection_launches(VISITS, "grouped")["linear_total"] == 97
    assert projection_launches(VISITS, "swiglu")["separate_activation_ops_per_visit"] == 0
    assert projection_launches(VISITS, "swiglu", single_token=False)["separate_activation_ops_per_visit"] == 2


def test_conditional_group_selector_and_compact_oracle():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.conditional import (
        channel_ids, compact_oracle, make_policy, retain_count,
    )
    g = torch.Generator().manual_seed(501)
    def pm(w):
        p, s = pack(w.numpy())
        return PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    gate = torch.randn(256, 64, generator=g)*.1
    up = torch.randn(256, 64, generator=g)*.1
    down = torch.randn(64, 256, generator=g)*.1
    # Group zero by gate, group one by up, group two by down.
    gate[:64] = 0
    up[64:128] = 0
    down[:, 128:192] = 0
    gp, u, d = pm(gate), pm(up), pm(down)
    pair = PackedMatrix(torch.cat((gp.codes, u.codes)), torch.cat((gp.scales, u.scales)))
    p = make_policy(gp, u, d, 17, sketch_width=32, representatives=2)
    z = torch.randn(1, 1, 64, generator=g)
    assert p.certified_active.tolist() == [3]
    assert retain_count(4, .5) == 2
    for policy in ("random", "static", "sketch"):
        ids = p.choose(z, policy, 2)
        assert ids.tolist() == sorted(set(ids.tolist()))
        assert ids.numel() == 2
        assert torch.equal(ids, p.choose(z, policy, 2))
        a = torch.nn.functional.silu(torch.nn.functional.linear(z, gp.dense()))
        a = a * torch.nn.functional.linear(z, u.dense())
        mask = torch.zeros(256, dtype=torch.bool)
        mask[channel_ids(ids)] = True
        expected = torch.nn.functional.linear(a.masked_fill(~mask, 0.), d.dense())
        torch.testing.assert_close(compact_oracle(z, pair, d, ids), expected,
                                   rtol=2e-5, atol=2e-5)
    dense = compact_oracle(z, pair, d, torch.arange(4))
    certified = compact_oracle(z, pair, d, p.certified_active)
    torch.testing.assert_close(dense, certified, rtol=2e-5, atol=2e-5)


def test_conditional_tied_decode_same_mask_replay_and_dense_control():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import FusedDecoder, regroup
    from mechinterp.bpd.experiments.dg_sass01.conditional import (
        ConditionalDecoder, build_policies, compact_oracle, exact_gate,
        run_trace, run_trace_baseline, weight_work,
    )
    g = torch.Generator().manual_seed(502)
    shapes = geometry(width=64, vocab=64, heads=4, kv=2, core_ff=128,
                      shell_ff=128, blocks=3, core_start=1, core_end=2)
    weights = {}
    for key, shape in shapes.items():
        if len(shape) == 1:
            weights[key] = torch.ones(shape)
        else:
            w = torch.randn(shape, generator=g)*.1
            p, s = pack(w.numpy())
            weights[key] = PackedMatrix(torch.from_numpy(p), torch.from_numpy(s))
    visits = (0, 1, 1, 2)
    groups = regroup(weights, visits)
    policies = build_policies(weights, visits, 17, 32, 2)
    kwargs = dict(heads=4, kv=2, visits=visits, arm="grouped")
    def active(p, s, dp, ds, x, ids, compact, out, rows, tile, warps):
        out.copy_(compact_oracle(x, PackedMatrix(p, s), PackedMatrix(dp, ds), ids))
    baseline = FusedDecoder(weights, groups, **kwargs)
    tokens = torch.tensor([[1, 2, 3, 4, 5]])
    pre, dense_trace, _ = run_trace_baseline(baseline, tokens, 3)
    for policy, frac in (("all", 1.), ("certified", 1.), ("sketch", .5)):
        shadow = ConditionalDecoder(weights, groups, policies, policy=policy, fraction=frac,
                                    mode="masked_dense", **kwargs)
        candidate = ConditionalDecoder(weights, groups, policies, policy=policy, fraction=frac,
                                       mode="compact", active_kernel=active, **kwargs)
        p1, a, frozen = run_trace(shadow, tokens, 3, capture_masks=True)
        p2, b, _ = run_trace(candidate, tokens, 3, replay=frozen)
        exact_gate(p1, pre)
        exact_gate(p2, pre)
        assert len(frozen) == 2*len(visits)
        for x, y in zip(a, b):
            exact_gate(x, y)
        if policy in ("all", "certified"):
            for x, y in zip(b, dense_trace):
                exact_gate(x, y)
        work = weight_work(visits, weights, policies, policy, frac)
        assert work["fraction_active"] == frac


def test_learned_routing_weighted_ridge_visit_vs_pooled():
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import fit_policies
    x = torch.tensor([[-2.], [-1.], [1.], [2.]])
    y = torch.cat((x, -x), dim=1)
    fits, donors = fit_policies([(x,y),(x,-y)], (1,1), .001, 12, ["a","a","b","c"])
    assert set(donors) == {"a","b","c"}
    assert all(k != v for k,v in donors.items())
    a = fits["learned_visit"][0].scores(torch.tensor([2.]))
    b = fits["learned_visit"][1].scores(torch.tensor([2.]))
    assert a.argmax().item() == 0 and b.argmax().item() == 1
    pooled = fits["learned_physical"][1].scores(torch.tensor([2.]))
    torch.testing.assert_close(pooled, torch.zeros_like(pooled), atol=1e-6, rtol=0)


def test_learned_routing_gram_matches_explicit_local_residual():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import (
        group_gram, contribution_energy, targets,
    )
    g = torch.Generator().manual_seed(91)
    p,s = pack(torch.randn(11,128,generator=g).numpy())
    down = PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    a = torch.randn(128,generator=g)
    gram = group_gram(down,chunk=3)
    expected = torch.stack([(down.dense()[:,i:i+64]@a[i:i+64]).square().sum()
                            for i in (0,64)])
    got = contribution_energy(a,gram)
    torch.testing.assert_close(got,expected,rtol=2e-5,atol=2e-5)
    assert abs(float(targets(got).mean())) < 1e-6


def test_learned_routing_split_and_frontier_contract(tmp_path):
    import hashlib
    import json
    import pytest
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import (
        load_tasks, disjoint, descriptive_frontier, paired_summary,
    )
    tokenizer = "b"*64
    def manifest(name,split,root,family,prompt):
        row = dict(split=split,root_id=root,family_id=family,prompt_ids=prompt,
                   choice_ids=[6,7],answer_id=6,verification_ref="fixture",
                   tokenizer_sha256=tokenizer)
        p=tmp_path/name
        p.write_text(json.dumps(row)+"\n")
        return load_tasks(p,hashlib.sha256(p.read_bytes()).hexdigest(),tokenizer,split,
                          min_families=1,vocab=64)
    a=manifest("a","calibration","a","a",[1,2,3])
    b=manifest("b","development","b","b",[1,2,4])
    disjoint(a,b)
    c=manifest("c","development","c","a",[1,2,5])
    with pytest.raises(ValueError,match="family"):
        disjoint(a,c)
    with pytest.raises(ValueError,match="only exposed"):
        load_tasks(tmp_path/"a","a"*64,tokenizer,"confirmation")
    assert descriptive_frontier({"a":dict(correct=.8,choice_nll=.3,host_us=10),
        "b":dict(correct=.7,choice_nll=.4,host_us=11),
        "c":dict(correct=.6,choice_nll=.5,host_us=5)}) == ["a","c"]
    assert paired_summary([],[]) is None


def test_learned_routing_calibration_and_live_replay():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import regroup,FusedDecoder
    from mechinterp.bpd.experiments.dg_sass01.conditional import build_policies,compact_oracle,exact_gate
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import (
        Task, CalibrationDecoder, LearnedDecoder, group_gram, decision, prepare_prefix,fit_policies,
    )
    g=torch.Generator().manual_seed(92)
    shapes=geometry(width=64,vocab=64,heads=4,kv=2,core_ff=128,
                    shell_ff=128,blocks=3,core_start=1,core_end=2)
    weights={}
    for key,shape in shapes.items():
        if len(shape)==1:
            weights[key]=torch.ones(shape)
        else:
            p,s=pack((torch.randn(shape,generator=g)*.1).numpy())
            weights[key]=PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    visits=(0,1,1,2)
    groups=regroup(weights,visits)
    structural=build_policies(weights,visits,21,8,2)
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in set(visits)}
    kwargs=dict(heads=4,kv=2,visits=visits,arm="grouped")
    teacher=CalibrationDecoder(weights,groups,structural,grams,**kwargs)
    xs=[[] for _ in visits];ys=[[] for _ in visits]
    for i in range(3):
        task=Task(str(i),str(i),(1,2,3+i),(10,11),10,"fixture")
        _,_,samples,_,_=decision(teacher,task,"cpu")
        assert len(samples)==len(visits)
        for j,(x,y) in enumerate(samples):
            xs[j].append(x);ys[j].append(y)
    fitted,_=fit_policies([(torch.stack(x),torch.stack(y)) for x,y in zip(xs,ys)],visits,.1,12)
    def active(p,s,dp,ds,x,ids,compact,out,rows,tile,warps):
        out.copy_(compact_oracle(x,PackedMatrix(p,s),PackedMatrix(dp,ds),ids))
    live=LearnedDecoder(weights,groups,structural,fitted,selector="learned_visit",
                        fraction=.5,mode="compact",active_kernel=active,**kwargs)
    shadow=LearnedDecoder(weights,groups,structural,fitted,selector="learned_visit",
                          fraction=.5,mode="masked_dense",**kwargs)
    base=FusedDecoder(weights,groups,**kwargs)
    task=Task("dev","dev",(1,2,9),(10,11),10,"fixture")
    pref=prepare_prefix(base,task,"cpu")
    before=[(k[:,:,:pref.n].clone(),v[:,:,:pref.n].clone()) for k,v in pref.cache]
    a,masks,_,_,_=decision(live,task,"cpu",capture=True,prepared=pref)
    b,_,_,_,_=decision(shadow,task,"cpu",replay=masks,prepared=pref)
    exact_gate(a,b)
    assert len(masks)==len(visits)
    for (k,v),(bk,bv) in zip(pref.cache,before):
        torch.testing.assert_close(k[:,:,:pref.n],bk,rtol=0,atol=0)
        torch.testing.assert_close(v[:,:,:pref.n],bv,rtol=0,atol=0)


def test_task_loss_pair_design_and_family_weighted_fit():
    import pytest
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import (
        FEATURE_NAMES, sample_pairs, pair_design, fit_loss, coverage, fit_task_policies,
    )
    pairs=sample_pairs(8,2,8,9)
    assert pairs==sample_pairs(8,2,8,9)
    assert all(len(a)==len(b)==2 and not set(a)&set(b) for a,b in pairs)
    with pytest.raises(ValueError):
        sample_pairs(3,2,1,1)
    g=torch.Generator().manual_seed(79)
    rows=[]
    beta=torch.tensor([.2,-.4,.1,.3])
    for family in range(8):
        phi=torch.randn(4,len(FEATURE_NAMES),generator=g)
        for a,b in sample_pairs(4,1,6,family+1):
            f=pair_design(phi,a,b)
            y=float(torch.tensor(f)@beta)
            rows.append(dict(family_id=str(family),visit=0,physical=1,
                             drop_a=list(a),drop_b=list(b),feature_delta=f,target=y))
    fit=fit_loss(rows,4,1e-6,1e-6)
    torch.testing.assert_close(fit.coef,beta,atol=2e-4,rtol=0)
    torch.testing.assert_close(fit.bias,torch.zeros(4),atol=2e-4,rtol=0)
    duplicated=rows+[r for r in rows if r["family_id"]=="0"]
    other=fit_loss(duplicated,4,1e-6,1e-6)
    torch.testing.assert_close(fit.coef,other.coef,atol=1e-6,rtol=0)
    assert coverage(rows,4)["observed_groups"]==4
    fitset,signs,cov=fit_task_policies(rows,(1,),{1:4},.01,.1,17)
    assert sum(signs.values())==0
    assert set(fitset)=={"loss_visit","loss_physical","loss_intercept","loss_sign_sham"}
    assert torch.equal(fitset["loss_intercept"][0].coef,torch.zeros(4))
    assert cov["0"]["groups_with_at_least_two_families"]==4


def test_task_loss_suffix_matches_full_replay_at_every_logical_visit():
    from types import SimpleNamespace
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import regroup,FusedDecoder
    from mechinterp.bpd.experiments.dg_sass01.conditional import build_policies,compact_oracle,exact_gate
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import (
        Task, group_gram, prepare_prefix, decision,
    )
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import (
        CausalTeacher, LossDecoder, calibrate_root, fit_task_policies, label_audit,
        drop_activation, choice_loss,
    )
    g=torch.Generator().manual_seed(930)
    shapes=geometry(width=64,vocab=64,heads=4,kv=2,core_ff=128,
                    shell_ff=128,blocks=3,core_start=1,core_end=2)
    weights={}
    for key,shape in shapes.items():
        if len(shape)==1:
            weights[key]=torch.ones(shape)
        else:
            p,s=pack((torch.randn(shape,generator=g)*.1).numpy())
            weights[key]=PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    visits=(0,1,1,2)
    groups=regroup(weights,visits)
    structural=build_policies(weights,visits,21,8,2)
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in set(visits)}
    kwargs=dict(heads=4,kv=2,visits=visits,arm="grouped")
    teacher=CausalTeacher(weights,groups,structural,grams,**kwargs)
    base=FusedDecoder(weights,groups,**kwargs)
    task=Task("root","family",(1,2,9),(10,11),10,"fixture")
    pref=prepare_prefix(base,task,"cpu")
    old=[(k[:,:,:pref.n].clone(),v[:,:,:pref.n].clone()) for k,v in pref.cache]
    dense,snaps=teacher.capture_dense(pref)
    expected,*_=decision(base,task,"cpu",prepared=pref)
    exact_gate(dense,expected)
    for v in range(len(visits)):
        label_audit(teacher.suffix_drop(pref,snaps,v,()),dense,task)
        for ids in ((0,),(1,)):
            suffix=teacher.suffix_drop(pref,snaps,v,ids)
            full=teacher.full_drop(pref,v,ids)
            label_audit(suffix,full,task)
    assert torch.equal(drop_activation(torch.ones(128),(0,))[:64],torch.zeros(64))
    for (k,v),(bk,bv) in zip(pref.cache,old):
        torch.testing.assert_close(k[:,:,:pref.n],bk,atol=0,rtol=0)
        torch.testing.assert_close(v[:,:,:pref.n],bv,atol=0,rtol=0)
    args=SimpleNamespace(drop_groups=1,pairs=1,audit_visits=4,seed=9)
    _,rows,audits,_=calibrate_root(teacher,task,pref,0,args)
    assert len(rows)==len(visits) and len(audits)==3*len(visits)
    for row in rows:
        assert abs(row["target"]-(row["loss_a"]-row["loss_b"]))<1e-12
    task2=Task("root2","family2",(1,3,9),(10,11),11,"fixture")
    pref2=prepare_prefix(base,task2,"cpu")
    _,rs,_,_=calibrate_root(teacher,task2,pref2,1,args)
    fits,_,_=fit_task_policies(rows+rs,visits,{b:2 for b in set(visits)},.01,.1,7)
    def active(p,s,dp,ds,x,ids,compact,out,rows,tile,warps):
        out.copy_(compact_oracle(x,PackedMatrix(p,s),PackedMatrix(dp,ds),ids))
    live=LossDecoder(weights,groups,structural,fits,selector="loss_visit",
                     fraction=.5,mode="compact",active_kernel=active,**kwargs)
    shadow=LossDecoder(weights,groups,structural,fits,selector="loss_visit",
                       fraction=.5,mode="masked_dense",**kwargs)
    a,masks,*_=decision(live,task2,"cpu",capture=True,prepared=pref2)
    b,*_=decision(shadow,task2,"cpu",replay=masks,prepared=pref2)
    exact_gate(a,b)
    assert len(masks)==len(visits)
    assert all(ids.numel()==1 for _,ids in masks)


def test_task_loss_diagnostics_count_families_and_exclude_numerical_ties():
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import diagnostic_summary
    rows=[
        {"family_id":"a","target":.02,"predictions":{"loss":.01,"energy":-.01}},
        {"family_id":"a","target":.03,"predictions":{"loss":.01,"energy":-.01}},
        {"family_id":"b","target":-.02,"predictions":{"loss":.01,"energy":-.01}},
        {"family_id":"c","target":.00001,"predictions":{"loss":.01,"energy":.01}},
    ]
    got=diagnostic_summary(rows)
    assert got["n_families"]==3 and got["resolved_families"]==2
    assert got["resolved_pairs"]==3
    assert got["family_mean_sign_accuracy"]=={"loss":.5,"energy":.5}


def test_interaction_cross_design_and_weighted_ridge():
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import (
        DIM, UPPER, augment, cross_design, fit_interaction, matrix_from_vector,
    )
    g=torch.Generator().manual_seed(311)
    theta=torch.randn(len(UPPER),generator=g)*.15
    matrix=matrix_from_vector(theta)
    rows=[]
    for f in range(8):
        for _ in range(8):
            phi=torch.randn(4,DIM-1,generator=g)
            a,b=(0,2),(1,3)
            psi=augment(phi)
            want=sum(float(psi[i]@matrix@psi[j]) for i in a for j in b)/4
            design=cross_design(phi,a,b)
            assert abs(float(design@theta)-want)<1e-6
            rows.append({"family_id":str(f),"cross_features":design.tolist(),
                         "interaction_target":want})
    got=fit_interaction(rows,1e-7)
    torch.testing.assert_close(got,matrix,atol=1e-5,rtol=0)
    dup=rows+[r for r in rows if r["family_id"]=="0"]
    torch.testing.assert_close(got,fit_interaction(dup,1e-7),atol=1e-6,rtol=0)


def test_interaction_optimizer_exact_dose_and_monotone_objective():
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import (
        DIM, augment, complement, interaction_select, removal_objective,
    )
    from mechinterp.bpd.experiments.dg_sass01.conditional import select_top
    cost=torch.tensor([0.,.1,.2])
    phi=torch.zeros(3,DIM-1)
    phi[:,0]=torch.tensor([1.,1.,-1.])
    matrix=torch.zeros(DIM,DIM)
    matrix[1,1]=1.
    add=select_top(cost,1)
    keep=interaction_select(cost,phi,matrix,1)
    assert add.tolist()==[2] and keep.tolist()==[1]
    assert torch.equal(interaction_select(cost,phi,torch.zeros_like(matrix),1),add)
    g=torch.Generator().manual_seed(312)
    for n in (3,8,17):
        cost=torch.randn(n,generator=g)
        phi=torch.randn(n,DIM-1,generator=g)
        m=torch.randn(DIM,DIM,generator=g)
        m=(m+m.T)/2
        for count in (1,n//2,n):
            add=select_top(cost,count)
            keep=interaction_select(cost,phi,m,count,3)
            assert keep.numel()==count and keep.tolist()==sorted(set(keep.tolist()))
            assert torch.equal(interaction_select(cost,phi,torch.zeros_like(m),count),add)
            if count<n:
                d=complement(keep,n,n-count)
                psi=augment(phi)
                explicit=sum(float(cost[i]) for i in d)+sum(
                    float(psi[d[i]]@m@psi[d[j]]) for i in range(len(d)) for j in range(i+1,len(d)))
                got=float(removal_objective(cost,psi,m,d))
                assert abs(got-explicit)<1e-3
                assert got <= float(removal_objective(cost,psi,m,complement(add,n,n-count)))+1e-5


def test_interaction_joint_suffix_and_live_routing():
    from types import SimpleNamespace
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import regroup,FusedDecoder
    from mechinterp.bpd.experiments.dg_sass01.conditional import build_policies,compact_oracle,exact_gate
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import Task,group_gram,prepare_prefix,decision
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import CausalTeacher,fit_task_policies
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import (
        collect_root,fit_interactions,diagnose,InteractionDecoder,
    )
    g=torch.Generator().manual_seed(313)
    shapes=geometry(width=64,vocab=64,heads=4,kv=2,core_ff=256,
                    shell_ff=256,blocks=2,core_start=1,core_end=2)
    weights={}
    for key,shape in shapes.items():
        if len(shape)==1:
            weights[key]=torch.ones(shape)
        else:
            p,s=pack((torch.randn(shape,generator=g)*.1).numpy())
            weights[key]=PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    visits=(0,1,1)
    groups=regroup(weights,visits)
    structural=build_policies(weights,visits,21,8,2)
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in set(visits)}
    kw=dict(heads=4,kv=2,visits=visits,arm="grouped")
    teacher=CausalTeacher(weights,groups,structural,grams,**kw)
    base=FusedDecoder(weights,groups,**kw)
    args=SimpleNamespace(audit_visits=3,drop_groups=1,pairs=1,
                         diagnostic_doses=[1,2],dev_pairs=1,seed=9)
    rows=[]
    for i in range(2):
        task=Task(f"r{i}",f"f{i}",(1,2+i,9),(10,11),10+i,"fixture")
        pref=prepare_prefix(teacher,task,"cpu")
        _,rs,audits=collect_root(teacher,task,pref,i,args)
        assert len(rs)==len(visits)
        assert len([a for a in audits if a["kind"]=="ab"])==len(visits)
        for row in rs:
            assert abs(row["interaction"]-(row["loss_ab"]-row["loss_a"]-row["loss_b"]+row["dense_loss"]))<1e-12
        rows.extend(rs)
    add,signs,_=fit_task_policies(rows,visits,{b:4 for b in set(visits)},.01,.1,7)
    interactions=fit_interactions(rows,visits,.1,signs)
    task=Task("dev","dev",(1,4,9),(10,11),11,"fixture")
    pref=prepare_prefix(base,task,"cpu")
    _,diag,_=collect_root(teacher,task,pref,0,args,development=True)
    report=diagnose(diag,interactions)
    assert set(report["doses"])=={"1","2"}
    assert all(x["n_pairs"]==len(visits) for x in report["doses"].values())
    def active(p,s,dp,ds,x,ids,compact,out,rows,tile,warps):
        out.copy_(compact_oracle(x,PackedMatrix(p,s),PackedMatrix(dp,ds),ids))
    live=InteractionDecoder(weights,groups,structural,add["loss_visit"],interactions,
                            selector="interaction_visit",fraction=.5,mode="compact",active_kernel=active,**kw)
    shadow=InteractionDecoder(weights,groups,structural,add["loss_visit"],interactions,
                              selector="interaction_visit",fraction=.5,mode="masked_dense",**kw)
    a,masks,*_=decision(live,task,"cpu",capture=True,prepared=pref)
    b,*_=decision(shadow,task,"cpu",replay=masks,prepared=pref)
    exact_gate(a,b)
    assert len(masks)==len(visits) and all(ids.numel()==2 for _,ids in masks)


def test_cross_visit_directional_design_and_residualized_fit():
    from mechinterp.bpd.experiments.dg_sass01.cross_visit_routing import (
        DIM, CrossFit, design, fit_cross, repeated_edges, cross_samples,
        residualize, history, correction,
    )
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import LossFit
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import VISITS
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import augment
    assert repeated_edges(VISITS)==tuple((i,i+10) for i in range(1,11))
    assert repeated_edges((0,1,1,2,1))==((1,2),(2,4))
    pairs=cross_samples(8,2,6,23)
    assert pairs==cross_samples(8,2,6,23)
    assert all(a==b and len(a)==2 and not set(a)&set(c) for a,b,c in pairs)
    g=torch.Generator().manual_seed(415)
    truth=CrossFit(torch.randn(DIM,DIM,generator=g)*.1,torch.tensor([.22]))
    coef=torch.randn(DIM-1,generator=g)*.1
    add={2:LossFit(torch.zeros(8),coef)}
    within={2:torch.zeros(DIM,DIM)}
    rows=[]
    for f in range(8):
        for i in range(16):
            ea=torch.randn(1,DIM-1,generator=g)
            dense=torch.randn(1,DIM-1,generator=g)
            live=torch.randn(1,DIM-1,generator=g)
            row=dict(family_id=str(f),early=1,late=2,dose=1,drop_a=[0],
                     drop_b=[0 if i%2 else 1],early_phi=ea.tolist(),
                     late_dense_phi=dense.tolist(),late_cond_phi=live.tolist())
            shift=float((live-dense).flatten()@coef)
            row["raw_interaction"]=truth.predict(row)+shift
            row["raw_target"]=row["raw_interaction"]
            rows.append(row)
    residualize(rows,add,within)
    for row in rows:
        assert abs(row["target"]-truth.predict(row))<2e-6
        assert design(row).numel()==DIM*DIM+1
    fitted=fit_cross(rows,1e-7)
    torch.testing.assert_close(fitted.matrix,truth.matrix,rtol=0,atol=2e-5)
    torch.testing.assert_close(fitted.overlap,truth.overlap,rtol=0,atol=2e-5)
    dup=rows+[r for r in rows if r["family_id"]=="0"]
    torch.testing.assert_close(fit_cross(dup,1e-7).matrix,fitted.matrix,rtol=0,atol=2e-6)
    phi=torch.randn(8,DIM-1,generator=g)
    late=torch.randn(8,DIM-1,generator=g)
    keep=torch.tensor([0,2,4,5,6,7])
    hist=history(phi,keep,6)
    got=correction(late,hist,truth)
    psi,pl=augment(phi),augment(late)
    ref=torch.stack([sum(psi[i]@truth.matrix@pl[j] for i in (1,3))
                     +truth.overlap[0]*int(j in (1,3)) for j in range(8)])
    torch.testing.assert_close(got,ref,rtol=1e-6,atol=1e-6)
    wrong=history(phi,keep,6,wrong=True)
    assert wrong[1].nonzero().flatten().tolist()==[2,4]
    assert history(phi,torch.arange(8),8)[0].abs().sum()==0


def test_cross_visit_joint_replay_and_online_history_control():
    from types import SimpleNamespace
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import regroup,FusedDecoder
    from mechinterp.bpd.experiments.dg_sass01.conditional import build_policies,compact_oracle,exact_gate
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import Task,group_gram,prepare_prefix,decision
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import LossFit,label_audit
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import DIM,InteractionDecoder
    from mechinterp.bpd.experiments.dg_sass01.cross_visit_routing import (
        CrossTeacher, CrossDecoder, CrossFit, collect_cross, residualize, fit_crosses, diagnose,
    )
    g=torch.Generator().manual_seed(416)
    shapes=geometry(width=64,vocab=64,heads=4,kv=2,core_ff=256,
                    shell_ff=256,blocks=3,core_start=1,core_end=2)
    weights={}
    for key,shape in shapes.items():
        if len(shape)==1:
            weights[key]=torch.ones(shape)
        else:
            p,s=pack((torch.randn(shape,generator=g)*.1).numpy())
            weights[key]=PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    visits=(0,1,2,1)
    groups=regroup(weights,visits)
    structural=build_policies(weights,visits,21,8,2)
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in set(visits)}
    kw=dict(heads=4,kv=2,visits=visits,arm="grouped")
    teacher=CrossTeacher(weights,groups,structural,grams,**kw)
    base=FusedDecoder(weights,groups,**kw)
    task=Task("root","family",(1,2,9),(10,11),10,"fixture")
    pref=prepare_prefix(base,task,"cpu")
    old=[(k[:,:,:pref.n].clone(),v[:,:,:pref.n].clone()) for k,v in pref.cache]
    dense,snaps=teacher.capture_dense(pref)
    early,late=1,3
    la,cond=teacher.early_suffix(pref,snaps,early,late,(0,))
    label_audit(la,teacher.full_cross(pref,early,late,(0,),()),task)
    label_audit(la,teacher.late_suffix(pref,cond,late,()),task)
    for b in ((0,),(1,)):
        label_audit(teacher.late_suffix(pref,cond,late,b),
                    teacher.full_cross(pref,early,late,(0,),b),task)
    for (k,v),(bk,bv) in zip(pref.cache,old):
        torch.testing.assert_close(k[:,:,:pref.n],bk,rtol=0,atol=0)
        torch.testing.assert_close(v[:,:,:pref.n],bv,rtol=0,atol=0)
    args=SimpleNamespace(audit_edges=1,cross_dose=1,cross_pairs=1,
                         diagnostic_doses=[1,2],dev_cross_pairs=1,seed=9)
    rows,audits=collect_cross(teacher,task,pref,0,args)
    assert len(rows)==2 and {r["relation"] for r in rows}=={"same","disjoint"}
    assert {a["kind"] for a in audits}=={"early_full","conditional_no_drop","joint_same","joint_disjoint"}
    task2=Task("root2","family2",(1,3,9),(10,11),11,"fixture")
    pref2=prepare_prefix(base,task2,"cpu")
    other,_=collect_cross(teacher,task2,pref2,1,args)
    rows+=other
    additive={j:LossFit(torch.arange(4,dtype=torch.float32)*.1,torch.zeros(DIM-1))
              for j in range(len(visits))}
    within={j:torch.zeros(DIM,DIM) for j in range(len(visits))}
    residualize(rows,additive,within)
    cross=fit_crosses(rows,visits,.1,{"family":1,"family2":-1})
    dev,_=collect_cross(teacher,task2,pref2,1,args,development=True)
    residualize(dev,additive,within)
    assert set(diagnose(dev,cross)["cells"])=={"1/same","1/disjoint","2/same","2/disjoint"}
    def active(p,s,dp,ds,x,ids,compact,out,rows,tile,warps):
        out.copy_(compact_oracle(x,PackedMatrix(p,s),PackedMatrix(dp,ds),ids))
    common=dict(fraction=.5,mode="compact",active_kernel=active,**kw)
    k=InteractionDecoder(weights,groups,structural,additive,{"interaction_visit":within},
                         selector="interaction_visit",**common)
    z=CrossDecoder(weights,groups,structural,additive,within,cross,
                   selector="cross_zero",**common)
    a,km,*_=decision(k,task2,"cpu",capture=True,prepared=pref2)
    b,zm,*_=decision(z,task2,"cpu",capture=True,prepared=pref2)
    exact_gate(a,b)
    assert all(torch.equal(x[1],y[1]) for x,y in zip(km,zm))
    live=CrossDecoder(weights,groups,structural,additive,within,cross,
                      selector="cross_visit",**common)
    shadow=CrossDecoder(weights,groups,structural,additive,within,cross,
                        selector="cross_visit",**{**common,"mode":"masked_dense"})
    a,masks,*_=decision(live,task2,"cpu",capture=True,prepared=pref2)
    b,*_=decision(shadow,task2,"cpu",replay=masks,prepared=pref2)
    exact_gate(a,b)
    again,masks2,*_=decision(live,task2,"cpu",capture=True,prepared=pref2)
    exact_gate(again,a)
    assert len(masks)==len(visits) and all(torch.equal(x[1],y[1]) for x,y in zip(masks,masks2))


def test_global_budget_anchors_and_cost_curve():
    from mechinterp.bpd.experiments.dg_sass01.global_budget import anchored_offsets,cost_curve
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import LossFit
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import DIM,augment
    g=torch.Generator().manual_seed(517)
    fits={v:LossFit(torch.randn(5,generator=g),torch.randn(DIM-1,generator=g)) for v in range(2)}
    phi=[torch.randn(5,DIM-1,generator=g) for _ in range(2)]
    rows=[]
    for v in range(2):
        for f in ("a","b","c"):
            cost=fits[v].scores(phi[v])
            rows.append(dict(visit=v,family_id=f,drop_a=[1],drop_b=[3],
                             phi_a=phi[v][1].tolist(),phi_b=phi[v][3].tolist(),
                             delta_a=float(cost[1])+v+.25,delta_b=float(cost[3])+v+.25))
    anchors=anchored_offsets(rows,fits,(0,1))
    assert abs(anchors[0]-.25)<1e-6 and abs(anchors[1]-1.25)<1e-6
    m=torch.randn(DIM,DIM,generator=g)
    m=(m+m.T)/2
    cost=fits[0].scores(phi[0])+anchors[0]
    order=torch.argsort(cost,stable=True)
    psi=augment(phi[0]).double()
    matrix=m.double()
    for kind in (None,m):
        curve=cost_curve(cost,phi[0],kind)
        for k in range(6):
            drop=order[:5-k].tolist()
            want=sum(float(cost[i]) for i in drop)
            if kind is not None:
                want+=sum(float(psi[i]@matrix@psi[j])
                          for a,i in enumerate(drop) for j in drop[a+1:])
            assert abs(float(curve[k])-want)<1e-8


def test_global_budget_dp_matches_exhaustive_and_online_expected():
    from itertools import product
    from mechinterp.bpd.experiments.dg_sass01.global_budget import make_plan,RuntimePlan
    capacities=(6,7,6,9)
    curves=tuple(torch.tensor([(n-k)**2*(v+1)+.13*k for k in range(n+1)],
                              dtype=torch.float64) for v,n in enumerate(capacities))
    p=make_plan(curves,capacities,.6,2,.25,21)
    feasible=[ks for ks in product(*p.allowed) if sum(ks)==p.budget]
    want=min(feasible,key=lambda ks:(sum(float(c[k]) for c,k in zip(curves,ks)),ks))
    assert p.static==want
    assert sum(p.static)==sum(p.shuffled)==sum(p.uniform)==p.budget
    assert all(k in ks for k,ks in zip(p.shuffled,p.allowed))
    rt=RuntimePlan(p,"cpu")
    for expected in (True,False):
        rem=p.budget
        counts=[]
        for v,c in enumerate(curves):
            live=c if expected else c*(1+v)
            k=rt.choose(v,rem,live,expected)
            counts.append(k)
            rem-=k
        assert rem==0
        if expected:
            assert tuple(counts)==p.static


def test_global_budget_calibration_replay_and_actual_work():
    from types import SimpleNamespace
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import regroup,FusedDecoder
    from mechinterp.bpd.experiments.dg_sass01.conditional import build_policies,compact_oracle,exact_gate
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import Task,group_gram,prepare_prefix,decision
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import CausalTeacher,fit_task_policies
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import fit_interactions
    from mechinterp.bpd.experiments.dg_sass01.global_budget import (
        ARMS,BudgetDecoder,RuntimePlan,collect_budget_root,anchored_offsets,
        expected_curves,make_plan,mask_work,timing_audit,
    )
    g=torch.Generator().manual_seed(518)
    shapes=geometry(width=64,vocab=64,heads=4,kv=2,core_ff=384,
                    shell_ff=256,blocks=2,core_start=1,core_end=2)
    weights={}
    for key,shape in shapes.items():
        if len(shape)==1:
            weights[key]=torch.ones(shape)
        else:
            p,s=pack((torch.randn(shape,generator=g)*.1).numpy())
            weights[key]=PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    visits=(0,1,1)
    groups=regroup(weights,visits)
    structural=build_policies(weights,visits,21,8,2)
    grams={b:group_gram(weights[f"blocks.{b}.down.weight"]) for b in set(visits)}
    kw=dict(heads=4,kv=2,visits=visits,arm="grouped")
    teacher=CausalTeacher(weights,groups,structural,grams,**kw)
    base=FusedDecoder(weights,groups,**kw)
    args=SimpleNamespace(audit_visits=3,drop_groups=1,pairs=1,seed=9,structural=structural)
    rows,phis=[],[[] for _ in visits]
    for i in range(2):
        task=Task(f"r{i}",f"f{i}",(1,2+i,9),(10,11),10+i,"fixture")
        pref=prepare_prefix(teacher,task,"cpu")
        rs,audits,features=collect_budget_root(teacher,task,pref,i,args)
        assert len(rs)==len(visits)
        assert all("phi_a" in r and "phi_b" in r for r in rs)
        rows.extend(rs)
        for v,phi in enumerate(features):
            phis[v].append(phi)
    fits,signs,_=fit_task_policies(rows,visits,{b:p.groups for b,p in structural.items()},.01,.1,7)
    add=fits["loss_visit"]
    within=fit_interactions(rows,visits,.1,signs)["interaction_visit"]
    anchors=anchored_offsets(rows,add,visits)
    curves=expected_curves(phis,["f0","f1"],add,within,anchors)
    capacities=tuple(structural[b].groups for b in visits)
    plans={(kind,.5):make_plan(cs,capacities,.5,1,.25,13) for kind,cs in curves.items()}
    args.plans=plans
    runtime={key:RuntimePlan(p,"cpu") for key,p in plans.items()}
    task=Task("dev","dev",(1,4,9),(10,11),11,"fixture")
    pref=prepare_prefix(base,task,"cpu")
    def active(p,s,dp,ds,x,ids,compact,out,rows,tile,warps):
        out.copy_(compact_oracle(x,PackedMatrix(p,s),PackedMatrix(dp,ds),ids))
    captured={}
    for arm,(kind,_,_) in ARMS.items():
        common=dict(fraction=.5,active_kernel=active,selector=arm,**kw)
        live=BudgetDecoder(weights,groups,structural,add,within,anchors,runtime[kind,.5],
                           mode="compact",**common)
        shadow=BudgetDecoder(weights,groups,structural,add,within,anchors,runtime[kind,.5],
                             mode="masked_dense",**common)
        a,masks,*_=decision(live,task,"cpu",capture=True,prepared=pref)
        b,*_=decision(shadow,task,"cpu",replay=masks,prepared=pref)
        exact_gate(a,b)
        work=mask_work(base,arm,.5,masks,args)
        assert work["active_groups"]==sum(plans[kind,.5].uniform)
        again,*_=decision(live,task,"cpu",prepared=pref)
        exact_gate(a,again)
        timing_audit(live,masks)
        captured[arm]=masks
    for kind in ("loss","quad"):
        assert all(torch.equal(a[1],b[1]) for a,b in
                   zip(captured["static_"+kind],captured["online_expected_"+kind]))


def test_history_budget_expected_moments_and_forecast_dp():
    from itertools import product
    from mechinterp.bpd.experiments.dg_sass01.history_budget import (
        expected_moments,expected_correction,ForecastRuntime,
    )
    from mechinterp.bpd.experiments.dg_sass01.cross_visit_routing import CrossFit,history,correction
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import DIM
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import LossFit
    from mechinterp.bpd.experiments.dg_sass01.global_budget import make_plan
    g=torch.Generator().manual_seed(621)
    visits=(0,1,0,1)
    n=4
    phis=[[torch.randn(n,DIM-1,generator=g) for _ in range(3)] for v in visits]
    add={v:LossFit(torch.randn(n,generator=g),torch.randn(DIM-1,generator=g)) for v in range(4)}
    moments=expected_moments(phis,["a","a","b"],add,visits)
    fit=CrossFit(torch.randn(DIM,DIM,generator=g)*.1,torch.tensor([.2]))
    h=history(phis[0][0],torch.tensor([0,2]),2)
    adj=expected_correction(moments[2],h,fit)
    for k in range(n+1):
        values=[]
        for phi in phis[2]:
            drop=torch.argsort(add[2].scores(phi),stable=True)[:n-k]
            values.append(float(correction(phi,h,fit)[drop].sum()))
        want=.25*values[0]+.25*values[1]+.5*values[2]
        assert abs(float(adj[k])-want)<2e-6
        assert abs(float(moments[2].inclusion[k].sum())-(n-k))<1e-12
    curves=tuple(torch.tensor([(n-k)**2*(v+1)*.1 for k in range(n+1)],dtype=torch.float64)
                 for v in visits)
    plan=make_plan(curves,(n,)*4,.5,1,.25,11)
    rt=ForecastRuntime(plan,"cpu",moments)
    parent={2:0,3:1}
    models={2:fit,3:fit}
    # At visit 1 only history from visit 0 exists. Visit 3 must not
    # receive a counterfactual correction from the not-yet-chosen visit 1.
    tail=rt.future_value(1,parent,{0:h},models)
    for b in range(plan.budget+1):
        feasible=[float(curves[2][k]+adj[k]+curves[3][l])
                  for k,l in product(*plan.allowed[2:]) if k+l==b]
        if feasible:
            assert abs(float(tail[b])-min(feasible))<1e-10
        else:
            assert torch.isinf(tail[b])
    zero=CrossFit(torch.zeros(DIM,DIM),torch.zeros(1))
    torch.testing.assert_close(rt.future_value(1,parent,{0:h},{2:zero,3:zero}),
                               plan.future[2],rtol=0,atol=0)
    assert rt.choose_forecast(1,6,curves[1],parent,{0:h},{2:zero,3:zero})==rt.choose(1,6,curves[1])


def test_history_budget_tied_live_and_frozen_replay():
    from types import SimpleNamespace
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from mechinterp.bpd.experiments.dg_sass01.q4_decode import PackedMatrix
    from mechinterp.bpd.experiments.dg_sass01.fusion import regroup,FusedDecoder
    from mechinterp.bpd.experiments.dg_sass01.conditional import build_policies,compact_oracle,exact_gate
    from mechinterp.bpd.experiments.dg_sass01.learned_routing import Task,prepare_prefix,decision
    from mechinterp.bpd.experiments.dg_sass01.task_loss_routing import LossFit
    from mechinterp.bpd.experiments.dg_sass01.interaction_routing import DIM
    from mechinterp.bpd.experiments.dg_sass01.cross_visit_routing import CrossFit
    from mechinterp.bpd.experiments.dg_sass01.global_budget import BudgetDecoder,make_plan,timing_audit
    from mechinterp.bpd.experiments.dg_sass01.history_budget import (
        HistoryBudgetDecoder,ForecastRuntime,expected_moments,work_audit,HISTORY_ARMS,
    )
    g=torch.Generator().manual_seed(622)
    shapes=geometry(width=64,vocab=64,heads=4,kv=2,core_ff=256,
                    shell_ff=256,blocks=2,core_start=1,core_end=2)
    weights={}
    for key,shape in shapes.items():
        if len(shape)==1:
            weights[key]=torch.ones(shape)
        else:
            p,s=pack((torch.randn(shape,generator=g)*.1).numpy())
            weights[key]=PackedMatrix(torch.from_numpy(p),torch.from_numpy(s))
    visits=(0,1,0,1)
    groups=regroup(weights,visits)
    structural=build_policies(weights,visits,21,8,2)
    kw=dict(heads=4,kv=2,visits=visits,arm="grouped")
    base=FusedDecoder(weights,groups,**kw)
    add={v:LossFit(torch.arange(4,dtype=torch.float32)*.1,torch.zeros(DIM-1)) for v in range(4)}
    within={v:torch.zeros(DIM,DIM) for v in range(4)}
    anchors={v:0. for v in range(4)}
    phis=[[torch.randn(4,DIM-1,generator=g) for _ in range(2)] for v in visits]
    moments=expected_moments(phis,["a","b"],add,visits)
    curves=tuple(torch.tensor([(4-k)**2*(v+1)*.1 for k in range(5)],dtype=torch.float64)
                 for v in visits)
    plan=make_plan(curves,(4,)*4,.5,1,.25,21)
    rt=ForecastRuntime(plan,"cpu",moments)
    args=SimpleNamespace(structural=structural,plans={("quad",.5):plan})
    cross={kind:{v:CrossFit(torch.zeros(DIM,DIM),torch.tensor([overlap])) for v in (2,3)}
           for kind,overlap in (("cross_visit",.25),("cross_zero",0.),("cross_sign_sham",-.25))}
    def active(p,s,dp,ds,x,ids,compact,out,rows,tile,warps):
        out.copy_(compact_oracle(x,PackedMatrix(p,s),PackedMatrix(dp,ds),ids))
    task=Task("dev","dev",(1,4,9),(10,11),11,"fixture")
    pref=prepare_prefix(base,task,"cpu")
    common=dict(fraction=.5,mode="compact",active_kernel=active,**kw)
    m=BudgetDecoder(weights,groups,structural,add,within,anchors,rt,selector="online_quad",**common)
    a,baseline,*_=decision(m,task,"cpu",capture=True,prepared=pref)
    for arm in HISTORY_ARMS:
        live=HistoryBudgetDecoder(weights,groups,structural,add,within,anchors,rt,cross,
                                  selector=arm,**common)
        shadow=HistoryBudgetDecoder(weights,groups,structural,add,within,anchors,rt,cross,
                                    selector=arm,**{**common,"mode":"masked_dense"})
        b,masks,*_=decision(live,task,"cpu",capture=True,prepared=pref)
        ref,*_=decision(shadow,task,"cpu",replay=masks,prepared=pref)
        exact_gate(b,ref)
        work=work_audit(base,arm,.5,masks,args)
        assert work["active_groups"]==plan.budget
        again,*_=decision(live,task,"cpu",prepared=pref)
        exact_gate(again,b)
        timing_audit(live,masks)
        if arm.endswith("_zero"):
            exact_gate(a,b)
            assert all(torch.equal(x[1],y[1]) for x,y in zip(baseline,masks))
