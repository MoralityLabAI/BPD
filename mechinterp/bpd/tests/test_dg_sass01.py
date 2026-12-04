"""CPU-only contract checks; no external binary, model or GPU."""
import numpy as np
import pytest

from mechinterp.bpd.experiments.dg_sass01.bench import (
    checked_cubin, fixture, oracle, relative_effect, summarize, verify,
)


def test_exact_and_reproducible():
    a, x = fixture(71, n=32)
    b, z = fixture(71, n=32)
    assert np.array_equal(a, b) and np.array_equal(x, z)
    assert verify(a @ x, oracle(a, x), True) == 0


def test_verifier_rejects_wrong_nonfinite_and_shape():
    ref = np.array([1., 2.])
    for bad in ([1., 3.], [1., np.nan], [1.]):
        with pytest.raises(ValueError):
            verify(bad, ref, True)
    assert verify([1., 2.0001], ref, False) < .001


def test_no_unpinned_binary(tmp_path):
    p = tmp_path / "test.cubin"
    p.write_bytes(b"not a reviewed binary")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_cubin(p)


def test_timing_and_effect():
    assert summarize([4, 1, 3, 2, 5]) == {
        "n": 5, "min_us": 1, "median_us": 3, "p95_us": 5}
    assert relative_effect(10, 8) == .2
    assert relative_effect(8, 10) == -.2
    for rows in ([], [0], [float("nan")]):
        with pytest.raises(ValueError):
            summarize(rows)


def test_q4_pack_layout_and_zero():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    w = np.zeros((2, 64), dtype=np.float32)
    w[0, :4] = [7, -7, -1, 1]
    p, s = pack(w)
    assert p[0, 0] == 0x1F
    assert p[0, 1] == 0x97
    assert np.all(p[1] == 0x88)
    assert np.array_equal(unpack(p, s), w)


def test_q4_fixture_oracle_and_shape():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import (
        fixture, oracle, unpack, verify, SHAPES,
    )
    p, s, x = fixture(17, 128, 2026, chunk=5)
    q, t, z = fixture(17, 128, 2026, chunk=5)
    assert np.array_equal(p, q) and np.array_equal(s, t) and np.array_equal(x, z)
    ref = oracle(p, s, x, chunk=3)
    assert verify(unpack(p, s) @ x, ref) < 2e-5
    assert SHAPES["core_down"] == (2048, 8960)
    with pytest.raises(ValueError):
        verify(ref + 1, ref)


def test_q4_rejects_bad_geometry():
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack, unpack
    with pytest.raises(ValueError):
        pack(np.zeros((2, 63), dtype=np.float32))
    with pytest.raises(ValueError):
        pack(np.full((2, 64), np.inf, dtype=np.float32))
    with pytest.raises(ValueError):
        unpack(np.zeros((2, 32), dtype=np.uint8), np.zeros((2, 2), dtype=np.float16))


def test_aleph_geometry_and_visit_identity():
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import (
        geometry, PARAMETERS, PROJECTION_KEYS, VISITS,
    )
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import SHAPES
    import math
    shapes = geometry()
    assert len(shapes) == 128
    assert sum(math.prod(x) for x in shapes.values()) == PARAMETERS
    assert VISITS == (0, *range(1, 11), *range(1, 11), 11, 12, 13)
    for shape, keys in PROJECTION_KEYS.items():
        assert all(shapes[k] == SHAPES[shape] for k in keys)


def test_checkpoint_digest_schema_and_streaming(tmp_path):
    from mechinterp.bpd.experiments.dg_sass01.checkpoint import (
        open_checkpoint, validate, pack_projection, verified_path,
    )
    from mechinterp.bpd.experiments.dg_sass01.bench import digest
    from mechinterp.bpd.experiments.dg_sass01.q4_projection import pack
    from safetensors.numpy import save_file
    w = np.random.default_rng(5).standard_normal((7, 64), dtype=np.float32)
    p = tmp_path / "native.safetensors"
    save_file({"w": w}, str(p))
    sha = digest(p)
    with pytest.raises(ValueError):
        verified_path(p, "0"*64)
    with open_checkpoint(p, sha) as reader:
        validate(reader, {"w": (7, 64)})
        with pytest.raises(ValueError):
            validate(reader, {"w": (8, 64)})
        with pytest.raises(ValueError):
            validate(reader, {"z": (7, 64)})
        a, b, x = pack_projection(reader, "w", 1, chunk=3)
    c, d = pack(w)
    assert np.array_equal(a, c) and np.array_equal(b, d)
    assert x.shape == (64,)


def test_fixed_qualification_plan_and_receipt_gate():
    from types import SimpleNamespace
    import pytest
    from mechinterp.bpd.experiments.dg_sass01.qualify import KEYS,plan,gate
    args=SimpleNamespace(graph=True,compare_original=False,context=128,steps=2,
                         fraction=.75,pairs=1,cross_pairs=1,max_roots=8,through="N",
                         sha256="a"*64)
    stages=plan(args)
    assert [s.name for s in stages]==["C","D","E","F_projection","F","G","H","I","J","K","L","M","N"]
    assert "--fixed-byte-paired" in stages[0].flags
    assert "--graph" in stages[1].flags
    assert all(s.policy for s in stages[7:])
    assert "--dev-cross-pairs" in stages[10].flags
    arms=("resident_fp32","resident_fp32_sham","materialize_q4","byte_paired_r4_t256_w4")
    rows=[dict(shape=k,seed=0,arm=a) for k in KEYS for a in arms]
    r=dict(experiment="DG-SASS-01-C",evidence="real_weight_synthetic_activation_development_only",
           checkpoint_sha256=args.sha256,source_sha256="b"*64,fixed_byte_paired=True,
           checks=rows,timings=[{}],failed_arms=[])
    gate(stages[0],r,args,"b"*64)
    with pytest.raises(ValueError,match="coverage"):
        gate(stages[0],{**r,"checks":rows[:-1]},args,"b"*64)
    with pytest.raises(ValueError,match="recorded failures"):
        gate(stages[0],{**r,"failed_arms":[{"error":"compile"}]},args,"b"*64)
    with pytest.raises(ValueError,match="identity"):
        gate(stages[0],r,args,"c"*64)
    args.through="H"
    assert len(plan(args))==7


def test_qualification_rejects_partial_graph_and_routing():
    from types import SimpleNamespace
    import pytest
    from mechinterp.bpd.experiments.dg_sass01.qualify import Stage,gate,expected_jobs
    a=SimpleNamespace(graph=True,context=128,steps=1,fraction=.75,sha256="a"*64,
                      calibration_sha="b"*64,development_sha="c"*64,tokenizer_sha="d"*64)
    source="e"*64
    r=dict(experiment="DG-SASS-01-E",evidence="packed_only_greedy_development",
           checkpoint_sha256=a.sha256,source_sha256=source,timings=[{}],
           receipts=[dict(arm=x,context=128,seed=0,status="qualified")
                     for x in ("sliced_eager","fixed_eager")],parity=[])
    with pytest.raises(ValueError,match="coverage"):
        gate(Stage("E","graph_decode",()),r,a,source)
    jobs=[dict(arm=arm,fraction=f) for arm,f in expected_jobs("N",a.fraction)]
    roots={f"r{i}":f"f{i}" for i in range(8)}
    r=dict(experiment="DG-SASS-01-N",evidence="exposed_development_only",
           checkpoint_sha256=a.sha256,source_sha256=source,calibration_sha256=a.calibration_sha,
           development_sha256=a.development_sha,tokenizer_sha256=a.tokenizer_sha,
           controls_complete=True,confirmation_authorized=False,development_roots=8,
           jobs=jobs,summary={f"{j['arm']}/{j['fraction']:g}":{"correct":.5} for j in jobs},
           rows=[dict(root_id=root,family_id=family,**j) for j in jobs for root,family in roots.items()],
           complete_campaign=True,zero_audit={"passed":True},policy_sha256="f"*64)
    gate(Stage("N","history_budget",(),True),r,a,source,roots_expected=roots)
    with pytest.raises(ValueError,match="jobs"):
        gate(Stage("N","history_budget",(),True),{**r,"jobs":jobs[:-1]},a,source)
    with pytest.raises(ValueError,match="zero_audit"):
        gate(Stage("N","history_budget",(),True),{**r,"zero_audit":{"passed":False}},a,source)
    with pytest.raises(ValueError,match="incomplete development roots"):
        gate(Stage("N","history_budget",(),True),{**r,"rows":[row for row in r["rows"] if row["root_id"]!="r7"]},a,source)


def test_smoke_tasks_are_disjoint_and_choice_continuation_checked():
    import hashlib
    from types import SimpleNamespace
    import pytest
    from mechinterp.bpd.experiments.dg_sass01.smoke_tasks import encode_rows
    class Fake:
        def encode(self,text,add_special_tokens=False):
            label=None
            if text[-2:] in (" A"," B"," C"," D"):
                label=text[-1]
                text=text[:-2]
            h=hashlib.sha256(text.encode()).digest()
            # Keep both digest bytes without exceeding the real vocabulary bound.
            ids=[1,256+h[0],256+h[1],2]
            return SimpleNamespace(ids=ids+([ord(label)] if label else []))
    rows=encode_rows(Fake(),"a"*64,"b"*64)
    cal,dev=rows["calibration"],rows["development"]
    assert len(cal)==len(dev)==8
    assert not {r["family_id"] for r in cal}&{r["family_id"] for r in dev}
    assert all(r["answer_id"] in r["choice_ids"] and r["evidence"]=="exposed_procedural_smoke_only"
               for r in cal+dev)
    class Broken(Fake):
        def encode(self,text,add_special_tokens=False):
            obj=super().encode(text,add_special_tokens)
            if text[-2:] in (" A"," B"," C"," D"):
                obj.ids.append(3)
            return obj
    with pytest.raises(ValueError,match="one token"):
        encode_rows(Broken(),"a"*64,"b"*64)
