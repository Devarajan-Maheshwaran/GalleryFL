"""Stage 2 math, isolation and execution-backed reproduction; not phone tests."""
import csv
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from experiments.bofl_benchmark import (ARMS, CACHE, CACHE_SHA256, ROOT, Config, admission_gate,
    clipped_gradients, cross_term, inject_attacks, lag_weight, load_data, make_schedule,
    rng_for, run_arm, evaluate, sha256, softmax, train_local, write_results)
from experiments.bofl_plots import markdown_table, read_bundle


def real_rows():
    with np.load(CACHE, allow_pickle=False) as data:
        indices = np.concatenate([np.flatnonzero(data["labels"] == c)[:2] for c in range(7)])
        x, y = data["features"][indices, :8].astype(np.float64), data["labels"][indices]
    return (x-x.mean(axis=0))/x.std(axis=0).clip(1e-3), y


def test_feature_split_is_disjoint_stratified_and_partition_complete():
    config=Config()
    _,y,warm,val,test,partitions,metadata=load_data(config)
    train=np.asarray(metadata["train_indices"])
    assert sha256(CACHE)==CACHE_SHA256
    assert len(set(train)&set(val))==len(set(train)&set(test))==len(set(val)&set(test))==0
    assert set(train)|set(val)|set(test)==set(range(4952))
    for rows in (train,val,test,warm): assert np.all(np.bincount(y[rows],minlength=7)>0)
    flattened=np.concatenate(partitions)
    assert len(set(flattened))==len(flattened)
    assert not set(flattened)&set(warm)
    assert set(flattened)|set(warm)==set(train)
    assert metadata["exact_duplicate_features"]==0
    assert len(partitions)==config.clients


@pytest.mark.parametrize("options", [{"rounds":0},{"rank":7},{"clients":1},{"clip":0},
    {"epsilon_per_job":0},{"attack_fraction":.5},{"cosine_min":2},{"clip_ema":float("nan")}])
def test_invalid_benchmark_config_fails_explicitly(options):
    with pytest.raises(ValueError): Config(**options)


def test_joint_low_rank_gradients_on_real_features_match_finite_difference():
    x,y=real_rows()
    rng=rng_for(7,20)
    w0=rng.normal(0,.01,(7,8)); bias=np.zeros(7)
    b=rng.normal(0,.1,(7,2)); a=rng.normal(0,.1,(2,8))
    gb,ga,_=clipped_gradients(x,y,w0,bias,b,a,1e9,True)
    def loss():
        p=softmax(x@(w0+b@a).T+bias)
        return -np.log(p[np.arange(len(y)),y]).mean()
    for tensor,gradient,index in ((b,gb,(2,1)),(a,ga,(1,5))):
        old=tensor[index]; step=1e-5
        tensor[index]=old+step; plus=loss()
        tensor[index]=old-step; minus=loss()
        tensor[index]=old
        assert gradient[index]==pytest.approx((plus-minus)/(2*step),abs=1e-8)
    clipped_b,clipped_a,fraction=clipped_gradients(x,y,w0,bias,b,a,.01,True)
    assert np.sqrt(np.sum(clipped_b**2)+np.sum(clipped_a**2))<=.01+1e-12
    assert fraction>0


def test_cross_term_matches_explicit_operator_and_common_basis_identity():
    # Tiny algebra-only factor fixtures, never an accuracy/vision experiment.
    rng=rng_for(5,21)
    b=rng.normal(size=(7,2)); a=rng.normal(size=(2,8))
    dbs=[rng.normal(size=b.shape) for _ in range(4)]
    das=[rng.normal(size=a.shape) for _ in range(4)]
    weights=[1,.5,.25,0]
    error,mean_b,mean_a=cross_term(b,a,dbs,das,weights)
    explicit=np.mean([(b+w*db)@(a+w*da) for db,da,w in zip(dbs,das,weights)],axis=0)
    assert error==pytest.approx(np.linalg.norm(explicit-mean_b@mean_a))
    frozen,_,frozen_a=cross_term(b,a,dbs,[np.zeros_like(a)]*4,weights)
    assert frozen<1e-12
    np.testing.assert_array_equal(frozen_a,a)
    # Actual unbuffered operator: equally average server and one stale client.
    db,da=dbs[0],das[0]
    pair_gap,pair_b,pair_a=cross_term(b,a,[np.zeros_like(b),db],[np.zeros_like(a),da],[1,1])
    np.testing.assert_allclose(pair_b,b+.5*db)
    np.testing.assert_allclose(pair_a,a+.5*da)
    assert pair_gap==pytest.approx(np.linalg.norm(.25*db@da))


def test_seeded_gaussian_training_repeats_without_moving_frozen_A():
    x,y=real_rows(); config=Config(rank=2)
    w0=np.zeros((7,8)); bias=np.zeros(7)
    b=np.zeros((7,2)); a=rng_for(2,22).normal(0,.1,(2,8))
    first=train_local(x,y,w0,bias,b,a,1,False,9,config)
    second=train_local(x,y,w0,bias,b,a,1,False,9,config)
    for left,right in zip(first[:2],second[:2]): np.testing.assert_array_equal(left,right)
    assert first[2]==second[2]
    assert not np.any(first[1])
    assert sum(d["effective_noise_squared_frobenius"] for d in first[2])>0


@pytest.mark.parametrize("arm", ARMS[:2])
def test_unbuffered_baselines_average_each_actual_stale_endpoint_on_arrival(arm):
    # Protocol unit check on real cached feature rows, not published accuracy.
    x,y=real_rows()
    config=Config(rank=2,clients=2,rounds=1,buffer_size=2,attack_fraction=0)
    partitions=[np.arange(7),np.arange(7,14)]
    w0=np.zeros((7,8)); bias=np.zeros(7)
    a0=rng_for(3,23).normal(0,.1,(2,8)); b0=np.zeros((7,2))
    schedule=[{"job_id":i,"client_id":i,"dispatch_tick":0,"arrival_tick":i+1,"attack":"honest"} for i in range(2)]
    result=run_arm(arm,config,x,y,np.arange(14),np.arange(14),partitions,w0,bias,a0,schedule)
    expected_b,expected_a=b0.copy(),a0.copy()
    for i,point in enumerate(result["rounds"]):
        # Both clients dispatched at version zero, BEFORE either arrival.
        batch=rng_for(config.seed,5,i).choice(partitions[i],7,replace=False)
        db,da,_=train_local(x[batch],y[batch],w0,bias,b0,a0,1,arm==ARMS[0],i,config)
        local_b,local_a=b0+db,a0+da
        dense_mean=(expected_b@expected_a+local_b@local_a)/2
        expected_b=(expected_b+local_b)/2
        expected_a=(expected_a+local_a)/2
        assert point["cross_term_error_frobenius"]==pytest.approx(np.linalg.norm(dense_mean-expected_b@expected_a),abs=1e-12)
        expected=evaluate(x,y,w0+expected_b@expected_a,bias)
        assert point["validation"]["loss"]==pytest.approx(expected["loss"],abs=1e-12)
        assert point["aggregation_size"]==1 and point["arrivals_processed"]==i+1
        assert result["events"][i]["buffer_wait_ticks"]==0
    assert [e["staleness"] for e in result["events"]]==[0,1]


def test_attack_injector_uses_real_peer_statistics_and_frozen_basis_stays_fixed():
    # Attack-construction unit fixture, not a measured rejection/accuracy result.
    packets=[]
    for kind,value in (("honest",1),("honest",3),("alie",5),("scaling",2),("sign_flip",2)):
        packets.append({"job":{"attack":kind},"db":np.full((7,2),float(value)),"da":np.zeros((2,8))})
    inject_attacks(packets,Config())
    np.testing.assert_array_equal(packets[2]["db"],np.full((7,2),3.0)) # mean 2 + 1*std 1
    np.testing.assert_array_equal(packets[3]["db"],np.full((7,2),16.0))
    np.testing.assert_array_equal(packets[4]["db"],np.full((7,2),-16.0))
    assert all(not np.any(p["da"]) for p in packets)
    # Admission has no oracle attack labels or test-set argument.
    signature=inspect.signature(admission_gate)
    assert not any("attack" in p or "test" in p for p in signature.parameters)


def test_schedule_is_fixed_one_job_per_client_in_flight_and_has_all_attacks():
    config=Config()
    schedule=make_schedule(config)
    assert schedule==make_schedule(config)
    assert len(schedule)==config.rounds*config.buffer_size
    for cid in range(config.clients):
        jobs=[j for j in schedule if j["client_id"]==cid]
        assert all(a["arrival_tick"]<b["dispatch_tick"] for a,b in zip(jobs,jobs[1:]))
    assert {j["attack"] for j in schedule}=={"honest","alie","scaling","sign_flip"}
    assert lag_weight(0,1)==1 and lag_weight(3,1)==.25
    with pytest.raises(ValueError): lag_weight(-1,1)


@pytest.mark.parametrize("directory", ["server", "server/models", "android/app/src/main/assets/models"])
def test_benchmark_results_cannot_overwrite_stage1(directory):
    with pytest.raises(ValueError,match="Stage 1"):
        write_results({"arms":[]},ROOT/directory)


def test_default_cli_reproduces_committed_csv_and_generates_trace_based_figures(tmp_path):
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,"-m","experiments.bofl_benchmark","--output-dir",str(tmp_path/"results"),
                    "--plots-dir",str(tmp_path/"assets")],cwd=ROOT,env=env,capture_output=True,text=True,check=True,timeout=120)
    actual,trace=read_bundle(tmp_path/"results/bofl_ablation_metrics.csv",tmp_path/"results/bofl_trace.json")
    expected,_=read_bundle(ROOT/"results/bofl_ablation_metrics.csv",ROOT/"results/bofl_trace.json")
    assert [r["arm"] for r in actual]==list(ARMS)
    for a,b in zip(actual,expected):
        for key in a:
            if key in {"arm","seed"}: assert a[key]==b[key]
            elif key=="cross_term_error_frobenius" and a["arm"]!=ARMS[0]:
                assert abs(float(a[key]))<1e-12 and abs(float(b[key]))<1e-12
            else: assert float(a[key])==pytest.approx(float(b[key]),rel=5.1e-6,abs=1e-10)
    assert trace["dataset"]["cache_sha256"]==CACHE_SHA256
    assert trace["model"]["android_model_weights_used"] is False
    assert len(trace["schedule"])==96
    assert [len(arm["rounds"]) for arm in trace["arms"]]==[96,96,24]
    for arm in trace["arms"]:
        events=arm["events"]
        attacks=[e for e in events if e["attack"]!="honest"]
        honest=[e for e in events if e["attack"]=="honest"]
        assert arm["metrics"]["attack_rejection_rate_tpr"]==sum(not e["accepted"] for e in attacks)/len(attacks)
        assert arm["metrics"]["honest_false_rejection_rate_fpr"]==sum(not e["accepted"] for e in honest)/len(honest)
        assert arm["rounds"][-1]["arrivals_processed"]==96
        arrival_order=sorted(trace["schedule"],key=lambda j:(j["arrival_tick"],j["job_id"]))
        seen_honest=[]
        for event,job in zip(events,arrival_order):
            assert event["job_id"]==job["job_id"]
            assert event["staleness"]==event["server_round"]-1-event["base_server_step"]
            expected_weight=lag_weight(event["staleness"],1) if arm["arm"]==ARMS[2] else 1
            assert event["staleness_weight"]==expected_weight
            if arm["arm"]!=ARMS[2]:
                assert event["buffer_wait_ticks"]==0
                assert event["aggregation_tick"]==event["arrival_tick"]
                assert event["aggregation_size"]==1
                assert event["effective_aggregation_coefficient"]==.5
            if event["attack"]=="alie":
                assert event["alie_reference_job_ids"]==(seen_honest[-8:] or [job["job_id"]])
            if event["attack"]=="honest":
                seen_honest.append(job["job_id"])
        if arm["arm"]==ARMS[2]:
            assert any(e["buffer_wait_ticks"]>0 for e in events)
            assert all(e["aggregation_size"]==4 for e in events)
        if arm["arm"]==ARMS[2]:
            for point in arm["rounds"]:
                admitted=[e for e in events if e["server_round"]==point["round"] and e["accepted"]]
                expected_clip=point["clip_before"]
                if admitted:
                    norms=[e["diagnostics"]["norm"]/(.1*2) for e in admitted]
                    expected_clip=float(np.clip(.8*expected_clip+.2*np.quantile(norms,.75),.25,4))
                assert point["clip_after"]==pytest.approx(expected_clip)
    for name in ("bofl_convergence_and_crossterm.svg","bofl_gate_diagnostics.svg"):
        path=tmp_path/"assets"/name
        ET.parse(path)
        assert "GalleryFL" in path.read_text()


def test_readme_ablation_table_is_generated_from_csv_not_retyped():
    with (ROOT/"results/bofl_ablation_metrics.csv").open() as handle:
        rows=list(csv.DictReader(handle))
    text=(ROOT/"README.md").read_text()
    assert markdown_table(rows) in text


def test_recorded_trace_matches_implementation_and_calibration():
    from experiments.privacy_reference import gaussian_sigma
    trace=json.loads((ROOT/"results/bofl_trace.json").read_text())
    for name,digest in trace["source_sha256"].items():
        assert sha256(ROOT/name)==digest
    for arm in trace["arms"]:
        for event in arm["events"]:
            expected=gaussian_sigma(3,1e-5,event["launch_clip_bound"],event["num_samples"],2)
            assert all(step["sigma_per_coordinate"]==expected for step in event["dp_steps"])
            assert event["num_samples"]<=96


def test_linux_launcher_stops_on_install_failure(tmp_path):
    import shutil
    directory=tmp_path/"server"
    (directory/"venv/bin").mkdir(parents=True)
    shutil.copy2(ROOT/"server/run_server.sh",directory/"run_server.sh")
    executable=directory/"venv/bin/python"
    executable.write_text('#!/bin/sh\nif [ "$1" = "-m" ]; then exit 23; fi\ntouch server-was-started\n')
    executable.chmod(0o755)
    (directory/"venv/bin/activate").write_text(f'export PATH="{executable.parent}:$PATH"\n')
    result=subprocess.run(["bash",str(directory/"run_server.sh")],capture_output=True,text=True,timeout=10)
    assert result.returncode!=0 and "Dependency installation failed" in result.stderr
    assert not (directory/"server-was-started").exists()


def test_powershell_launcher_has_explicit_native_exit_checks():
    # Source guard only: a PowerShell/Windows execution is NOT claimed here.
    text=(ROOT/"server/START_GALLERYFL_SERVER.ps1").read_text()
    assert text.count('if ($LASTEXITCODE -ne 0)')==3
    assert 'Dependency installation failed' in text and 'Could not create the Python environment' in text


def test_checked_in_figures_identify_their_measured_inputs():
    import hashlib
    description=("Measured inputs: CSV SHA256="+hashlib.sha256((ROOT/"results/bofl_ablation_metrics.csv").read_bytes()).hexdigest()
                 +"; trace SHA256="+hashlib.sha256((ROOT/"results/bofl_trace.json").read_bytes()).hexdigest())
    for name in ("bofl_convergence_and_crossterm.svg","bofl_gate_diagnostics.svg"):
        svg=(ROOT/"docs/assets"/name).read_text()
        assert description in svg
        assert all(line==line.rstrip() for line in svg.splitlines())
