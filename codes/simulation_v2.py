"""Paired signed-network experiments. Requires Python 3.14, NumPy and Windows csc."""
import base64
import csv
import itertools
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WORK = ROOT / "work"
FIG = ROOT / "outputs" / "figures"
SIZES = (40, 80, 160)
PROPORTIONS = (0, 15, 30, 45)
DENSITY_PROPORTIONS = (5, 10, 20, 25, 35, 40)
WORKERS = int(os.environ.get("DYN_WORKERS", "6"))
SWEEPS = 400
MASTER = 847221
CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def seed(*keys):
    return int(np.random.SeedSequence([MASTER, *keys]).generate_state(1)[0] % 2147483647)


def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Empty table {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def out(name):
    return OUT / (name + "_v2.csv")


def engine():
    WORK.mkdir(exist_ok=True)
    src = ROOT / "codes" / "Engine_v2.cs"
    exe = WORK / "engine.exe"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        subprocess.run([compiler, "/nologo", "/optimize+", "/out:" + str(exe), src], check=True)
    return exe


def network(n, rng):
    # Start from a random relabelling of a degree-six ring. Mix with 50M valid switches.
    # Reject disconnected final graphs. This finite switch chain is a sampling convention.
    while True:
        perm = rng.permutation(n)
        edges = [tuple(sorted((int(perm[i]), int(perm[(i+d) % n]))))
                 for i in range(n) for d in (1, 2, 3)]
        edge_set = set(edges)
        m = len(edges)
        done = 0
        while done < 50*m:
            candidates = rng.integers(m, size=(m, 2))
            flips = rng.integers(2, size=m)
            for (i, j), flip in zip(candidates, flips):
                a,b = edges[i]
                c,d = edges[j]
                if len({a,b,c,d}) < 4:
                    continue
                if flip:
                    c,d = d,c
                e1,e2 = tuple(sorted((a,c))),tuple(sorted((b,d)))
                if e1 in edge_set or e2 in edge_set:
                    continue
                edge_set.difference_update((edges[i],edges[j]))
                edges[i],edges[j] = e1,e2
                edge_set.update((e1,e2))
                done += 1
                if done == 50*m:
                    break
        nbr = [set() for _ in range(n)]
        for a,b in edges:
            nbr[a].add(b)
            nbr[b].add(a)
        seen = {0}
        todo = [0]
        while todo:
            new = nbr[todo.pop()] - seen
            seen.update(new)
            todo.extend(new)
        if len(seen) == n:
            return np.asarray(sorted(edge_set), dtype=int)


def random_graph(n, rng):
    """Sample a connected Erdős–Rényi graph with expected degree near six."""
    p = 6 / (n - 1)
    upper_i, upper_j = np.triu_indices(n, k=1)
    while True:
        keep = rng.random(len(upper_i)) < p
        edges = np.column_stack((upper_i[keep], upper_j[keep]))
        neighbors = [set() for _ in range(n)]
        for left, right in edges:
            neighbors[left].add(right)
            neighbors[right].add(left)
        seen = {0}
        pending = [0]
        while pending:
            fresh = neighbors[pending.pop()] - seen
            seen.update(fresh)
            pending.extend(fresh)
        if len(seen) == n:
            return edges


def unpack(row):
    n,t = int(row["n"]),int(row["sweeps"])+1
    buf = np.frombuffer(base64.b64decode(row["states"], validate=True), dtype=np.uint8)
    return np.unpackbits(buf.reshape(t,-1), axis=1, bitorder="little")[:, :n]


def measure(x, edges, signs):
    # Encode time along the bit axis to compute all pairwise Hamming distances.
    t,n = x.shape
    bits = np.packbits(x.T, axis=1, bitorder="little")
    bits = np.pad(bits, ((0,0),(0,(-bits.shape[1])%8))).copy().view(np.uint64)
    i,j = np.triu_indices(n,1)
    dist = np.bitwise_count(bits[i]^bits[j]).sum(axis=1)
    e,f = edges.T
    mismatch = np.bitwise_count(bits[e]^bits[f]).sum(axis=1).astype(int)
    u = np.where(signs>0,mismatch,t-mismatch).sum() / (len(e)*t)
    return dict(opposite=float(np.mean(dist*10>=9*t)),same=float(np.mean(dist*10<=t)),
                adoption=float(x.mean()),unsatisfied=float(u))


def triangle():
    rows=[]
    for kind,sg in [("balanced",[-1,-1,1]),("frustrated",[1,1,-1])]:
        for x in itertools.product((-1,1),repeat=3):
            edges=[(0,1),(1,2),(0,2)]
            terms=[s*x[i]*x[j] for s,(i,j) in zip(sg,edges)]
            H=-sum(terms)
            U=terms.count(-1)
            assert H==2*U-3
            for node in range(3):
                ell=sum(s*x[j if i==node else i] for s,(i,j) in zip(sg,edges) if node in (i,j))
                p=1/(1+math.exp(-ell))
                energies=[]
                for state in (-1,1):
                    y=list(x);y[node]=state
                    energies.append(-sum(s*y[i]*y[j] for s,(i,j) in zip(sg,edges)))
                assert abs(p-1/(1+math.exp(.5*(energies[1]-energies[0]))))<1e-14
                rows.append(dict(triangle=kind,spins=" ".join(map(str,x)),node=node,H=H,U=U,field=ell,p_plus=p))
    assert [min(r['U'] for r in rows if r['triangle']==k) for k in ('balanced','frustrated')]==[0,1]
    write(out("triangle"),rows)


def paths(phase,n,r,part):
    folder=OUT / phase
    folder.mkdir(parents=True,exist_ok=True)
    return {k:folder/f"n{n}_r{r:02d}_{part}_{k}_v2.csv" for k in ("states","bounds","metrics","network","timing")}


MATCHED_BETA={"matched025":0.25,"matched045":0.45,"matched048":0.48,"matched055":0.55,"matched100":1.0}

def conduct(job):
    phase,n,r,part,krange,s_count,sweeps=job
    files=paths(phase,n,r,part)
    if files["timing"].exists() and all(p.exists() for p in files.values()):
        return read(files["timing"])[0]
    start=time.perf_counter()
    phase_ids = {"pilot": 1, "extended": 1, "smoke": 1, "slow": 1,
                 "main": 2, "sensitivity": 2, "beta025": 4,
                 "beta100": 5, "random_graph": 6, "density": 2}
    phase_id = 2 if phase in MATCHED_BETA or phase=="scan" else phase_ids[phase]
    graph_seed=seed(phase_id,n,r,1)
    graph_rng = np.random.default_rng(graph_seed)
    graph_type = "erdos_renyi_mean_degree_6" if phase == "random_graph" else "connected_degree_6_rewired"
    if phase in ("density","scan") or phase in MATCHED_BETA:
        source = next((paths("main", n, r, part)["network"]
                       for part in ("first", "full", "extra")
                       if paths("main", n, r, part)["network"].exists()), None)
        if source is None:
            raise FileNotFoundError(f"Main network metadata is missing for N={n}, network={r}")
        source_rows = read(source)
        graph_seed = int(source_rows[0]["graph_seed"])
        graph_type = source_rows[0].get("graph_type", "connected_degree_6_rewired")
        edges = np.asarray([tuple(map(int, item.split("-")))
                            for item in source_rows[0]["edges"].split()], dtype=int)
    else:
        edges=(random_graph(n,graph_rng) if phase == "random_graph"
               else network(n,graph_rng))
    net_s=time.perf_counter()-start
    m=len(edges)
    cfgs={}
    phase_proportions = DENSITY_PROPORTIONS if phase in ("density","scan") else PROPORTIONS
    for pct in phase_proportions:
        for s in range(s_count if pct else 1):
            if phase=="smoke" and (pct,s)!=(30,0):continue
            if phase=="slow" and (pct,s)!=(45,0):continue
            key=f"{pct}_{s}"
            sg=np.ones(m,dtype=np.int8)
            sign_seed=seed(phase_id,n,r,2,pct,s)
            sg[np.random.default_rng(sign_seed).choice(m,m*pct//100,replace=False)]=-1
            cfgs[key]=(pct,s,sg,sign_seed)
    fields=np.zeros(n)
    if phase=="sensitivity":
        fields=np.random.default_rng(seed(2,n,r,4)).choice([-.5,.5],size=n)
    beta = {"beta025": 0.25, "beta100": 1.0, **MATCHED_BETA}.get(phase, 0.5)
    dyn_seeds=[seed(phase_id,n,r,3,k) for k in krange]
    prefix=f"{phase}_{n}_{r}_{part}"
    scratch=WORK/(prefix+".in")
    lines=[" ".join(map(str,[n,m,sweeps,120000,400,beta])),*[" ".join(map(str,col)) for col in edges.T],
           " ".join(map(str,fields))," ".join(map(str,dyn_seeds))]
    prior = paths("main",n,r,"first")["bounds"] if phase=="main" and part=="extra" else None
    if phase=="scan":
        prior=paths("density",n,r,"full")["bounds"]
        if not prior.exists(): raise FileNotFoundError(prior)
    if phase in MATCHED_BETA:
        prior=paths("main",n,r,"first")["bounds"]
        if not prior.exists(): raise FileNotFoundError(prior)
    cached = {v['config']:v for v in read(prior)} if prior and prior.exists() else {}
    if phase in MATCHED_BETA: assert set(cached)==set(cfgs)
    for key,(pct,s,sg,ss) in cfgs.items():
        line=key+" "+str(ss)+" "+"".join(np.where(sg>0,"+","-"))
        if key in cached:
            q=cached[key]
            line+=" "+" ".join([q["lower"],q["upper"],q["witness"]])
        lines.append(line)
    scratch.write_text("\n".join(lines)+"\n")
    tmp_states=files["states"].with_suffix(".part")
    tmp_bounds=files["bounds"].with_suffix(".part")
    subprocess.run([WORK/"engine.exe",scratch,tmp_states,tmp_bounds],check=True,creationflags=CREATE_FLAGS)
    tmp_states.replace(files["states"])
    tmp_bounds.replace(files["bounds"])
    scratch.unlink()
    bounds=read(files['bounds'])
    for v in bounds:
        pct,s,sg,ss=cfgs[v['config']]
        w=np.array([1 if c=='1' else -1 for c in v['witness']])
        assert int((sg*w[edges[:,0]]*w[edges[:,1]]<0).sum())==int(v['upper'])
    t0=time.perf_counter()
    rows=[]
    with files["states"].open(newline="") as f:
        for row in csv.DictReader(f):
            key=row["config"];pct,s,sg,_=cfgs[key]
            x=unpack(row)
            k=krange[int(row["replicate"])]
            tail=x[sweeps//2+1:]
            data=measure(tail,edges,sg)
            if phase in ("pilot","extended","smoke"):
                mid=len(tail)//2
                data.update(first_half=measure(tail[:mid],edges,sg)["opposite"],last_half=measure(tail[mid:],edges,sg)["opposite"])
            rows.append(dict(n=n,network=r,pct=pct,config=s,replicate=k,seed=row["seed"],**data))
    write(files["metrics"],rows)
    write(files["network"],[dict(n=n,network=r,graph_seed=graph_seed,graph_type=graph_type,
        mean_degree=2*m/n,beta=beta,edge_order="lexicographic_zero_based",
        edges=" ".join(f"{i}-{j}" for i,j in edges),field=" ".join(map(str,fields)),config=key,
        sign_seed=ss,negative_indices=" ".join(map(str,np.flatnonzero(sg<0)))) for key,(_,_,sg,ss) in cfgs.items()])
    timing=dict(phase=phase,n=n,network=r,part=part,count=len(rows),graph_s=net_s,
                solver_s=sum(float(q["solver_s"]) for q in bounds),dynamics_s=sum(float(q["dynamics_s"]) for q in bounds),
                encoding_io_s=sum(float(q["encoding_io_s"]) for q in bounds),metric_io_s=time.perf_counter()-t0,
                peak_engine_mib=max(float(q["peak_process_mib"]) for q in bounds),wall_s=time.perf_counter()-start)
    write(files["timing"],[timing])
    return timing


def batch(jobs):
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results=list(pool.map(conduct,jobs))
    return results,time.perf_counter()-start


def pilot():
    start=time.perf_counter()
    triangle();engine()
    conduct(("smoke",80,0,"one",range(1),1,SWEEPS))
    import matplotlib.pyplot as plt
    smoke=read(paths("smoke",80,0,"one")["states"])[0]
    fig,ax=plt.subplots();ax.plot(unpack(smoke).mean(axis=1));fig.savefig(WORK/"smoke.pdf");plt.close(fig)
    times,wall=batch([("pilot",n,r,"first",range(3),3,SWEEPS) for r in range(2) for n in SIZES])
    times2,extra=batch([("slow",160,1,"repeat",range(1),1,SWEEPS)])
    elapsed=time.perf_counter()-start
    write(out("pilot_batch_timing"),[dict(part="180_primary",wall_s=wall),dict(part="slow_repeat",wall_s=extra),dict(part="all_pilot",wall_s=elapsed)])
    # Conservative extrapolation from full concurrent pilot wall, split into shared and per-trajectory work.
    # Calibration includes stragglers. Allow 25 percent timing margin and 30 minutes for analysis and QA.
    shared=sum(float(t["solver_s"])+float(t["graph_s"]) for t in times)
    total=sum(float(t["wall_s"]) for t in times)
    candidates=[]
    for R in range(10,51):
        for K in range(5,11):
            N=93*R*K
            pred=elapsed+1800+1.25*wall*(shared/total*31*R/(10*2)+(1-shared/total)*N/180)
            candidates.append(dict(R=R,S=10,K=K,trajectories=N,estimated_total_s=pred,workers=WORKERS,window=SWEEPS))
    feasible=[c for c in candidates if c["estimated_total_s"]<=36000]
    chosen=candidates[-1]  # Recreate the archived sample even on slower hardware.
    write(out("pilot_selection"),[dict(role=k,**v) for k,v in zip(("minimum","selected","maximum"),(candidates[0],chosen,candidates[-1]))])
    return chosen


def main_run():
    engine()
    c=next(v for v in read(out("pilot_selection")) if v["role"]=="selected")
    R,K=50,10  # Fixed design, independent of pilot machine speed.
    clock=time.perf_counter()
    prior_log=read(out("main_batches")) if out("main_batches").exists() else []
    seen={v["batch"] for v in prior_log}
    groups=[("minimum",[("main",n,r,"first",range(5),10,SWEEPS) for r in range(10) for n in SIZES])]
    if K>5:
        groups.append(("paired_extra",[("main",n,r,"extra",range(5,K),10,SWEEPS) for r in range(10) for n in SIZES]))
    for r in range(10,R,2):
        groups.append((f"networks_{r}",[("main",n,i,"full",range(K),10,SWEEPS) for i in range(r,min(r+2,R)) for n in SIZES]))
    for label,jobs in groups:
        files_complete=all(all(f.exists() for f in paths(job[0],job[1],job[2],job[3]).values()) for job in jobs)
        if label in seen and files_complete:continue
        prior_log=[entry for entry in prior_log if entry['batch']!=label]
        rows,w=batch(jobs)
        prior_log.append(dict(batch=label,trajectories=sum(int(q["count"]) for q in rows),wall_s=w))
        write(out("main_batches"),prior_log)
        print(label,prior_log[-1],flush=True)
        done=sum(int(q["trajectories"]) for q in prior_log)
        elapsed=sum(float(q["wall_s"]) for q in prior_log)+float(read(out("pilot_batch_timing"))[-1]["wall_s"])

    consumed=sum(float(q["wall_s"]) for q in prior_log)
    if R>=5:
        rows,w=batch([("sensitivity",n,r,"field",range(3),3,SWEEPS) for r in range(5) for n in SIZES])
        write(out("sensitivity_timing"),[dict(trajectories=sum(int(q["count"]) for q in rows),wall_s=w)])


def sensitivity_run():
    """Run bounded temperature and topology checks, with resumable checkpoints."""
    engine()
    summaries = []
    for phase in ("beta025", "beta100", "random_graph"):
        jobs = [(phase, n, r, "full", range(5), 10, SWEEPS)
                for r in range(10) for n in SIZES]
        results, wall_s = batch(jobs)
        trajectories = sum(int(item["count"]) for item in results)
        if trajectories != 4650:
            raise ValueError(f"{phase} produced {trajectories} trajectories, expected 4,650")
        summaries.append({"condition": phase, "trajectories": trajectories,
                          "networks_per_size": 10, "sign_configurations": 10,
                          "repeats": 5, "wall_s": wall_s})
        write(out("sensitivity_suite_timing"), summaries)
        print(f"{phase}   {summaries[-1]}", flush=True)
    return summaries


def density_run():
    """Add six sign fractions on the archived main graphs with matched update draws."""
    engine()
    jobs = [("density", n, r, "full", range(2), 2, SWEEPS)
            for r in range(50) for n in SIZES]
    started = time.perf_counter()
    records, wall_s = batch(jobs)
    trajectories = sum(int(item["count"]) for item in records)
    if trajectories != 3600:
        raise ValueError(f"Density scan produced {trajectories} trajectories, expected 3,600")
    write(out("density_timing"), [{
        "phase": "density", "trajectories": trajectories,
        "negative_tie_fractions": "5,10,20,25,35,40",
        "networks_per_size": 50, "sign_configurations": 2,
        "repeats_per_configuration": 2, "sweeps": SWEEPS,
        "parallel_wall_s": wall_s, "end_to_end_s": time.perf_counter() - started,
        "workers": WORKERS,
    }])
    return trajectories


def density_pilot():
    """Time a matched sample from every size and from low and high network IDs."""
    engine()
    jobs = [("density", n, r, "full", range(2), 2, SWEEPS)
            for n in SIZES for r in (0, 49)]
    started = time.perf_counter()
    records, wall_s = batch(jobs)
    trajectories = sum(int(item["count"]) for item in records)
    if trajectories != len(jobs) * len(DENSITY_PROPORTIONS) * 2 * 2:
        raise ValueError("Density pilot did not produce all requested matched paths")
    full_jobs = 50 * len(SIZES)
    conservative_wall_s = (full_jobs / len(jobs)) * wall_s * 1.35
    write(out("density_pilot_timing"), [{
        "sample_networks": len(jobs), "trajectories": trajectories,
        "networks_full_design": full_jobs, "estimated_full_wall_s": conservative_wall_s,
        "sample_wall_s": wall_s, "end_to_end_s": time.perf_counter() - started,
        "workers": WORKERS, "sweeps": SWEEPS,
    }])
    return records

