"""Archive replay and independent small-network checks. Run via run_all_v2.py."""
import base64
import csv
import itertools
import math
import subprocess
from collections import Counter
from pathlib import Path
import numpy as np
from simulation_v2 import OUT, ROOT, WORK, SIZES, PROPORTIONS, read, write, out, unpack, measure, engine, CREATE_FLAGS

def archive(rebuild=False):
    evidence=[];design=Counter()
    from simulation_v2 import MATCHED_BETA
    phases = ("scan",*MATCHED_BETA,"main", "density", "pilot", "extended", "sensitivity", "smoke", "slow",
              "beta025", "beta100", "random_graph")
    coverage=[]
    for phase in phases:
        total=0
        for f in sorted((OUT/phase).glob("*_states_v2.csv")):
            metrics_path=f.with_name(f.name.replace("_states_","_metrics_"))
            n,r,part=f.name.split("_")[:3];n=int(n[1:]);r=int(r[1:])
            if not rebuild and (r or part=="extra"): continue
            raw_net=read(f.with_name(f.name.replace("_states_","_network_")))
            edges=np.array([list(map(int,e.split("-"))) for e in raw_net[0]["edges"].split()])
            degrees = np.bincount(edges.ravel(), minlength=n)
            assert len(set(map(tuple,edges)))==len(edges)
            if phase == "random_graph":
                assert degrees.min() > 0 and 5.0 <= degrees.mean() <= 7.0
                visited={0}; pending=[0]
                neighbors=[set() for _ in range(n)]
                for left,right in edges:
                    neighbors[left].add(right); neighbors[right].add(left)
                while pending:
                    for neighbor in neighbors[pending.pop()] - visited:
                        visited.add(neighbor); pending.append(neighbor)
                assert len(visited)==n
            else:
                assert len(edges)==3*n and np.all(degrees==6)
            configs={}
            for z in raw_net:
                s=np.ones(len(edges),dtype=int)
                s[list(map(int,z["negative_indices"].split()))]=-1
                assert np.sum(s<0)==int(z["config"].split("_")[0])*len(edges)//100
                configs[z["config"]]=s
            for cert in read(f.with_name(f.name.replace("_states_","_bounds_"))):
                witness=2*np.array(list(cert["witness"]),dtype=int)-1
                assert len(witness)==n
                u=int((configs[cert["config"]]*witness[edges[:,0]]*witness[edges[:,1]]<0).sum())
                assert 0<=int(cert["lower"])<=u==int(cert["upper"])
            if phase in ("main","density","scan",*MATCHED_BETA):
                assert len(configs)=={'density':12,'scan':60}.get(phase,31)
                assert all(float(q)==0 for q in raw_net[0]["field"].split())
                assert all(float(e.get("beta",.5))==MATCHED_BETA.get(phase,.5) for e in raw_net)
                if phase!="main" or part=="extra":
                    base="first" if r<10 else "full"
                    matched_net=read(OUT/"main"/f"n{n}_r{r:02d}_{base}_network_v2.csv")
                    assert raw_net[0]["edges"]==matched_net[0]["edges"]
                    if part=="extra" or phase in MATCHED_BETA:
                        assert [(v["config"],v["negative_indices"]) for v in raw_net]==[(v["config"],v["negative_indices"]) for v in matched_net]
            old={(v["config"],v["pct"],v["seed"]):v for v in read(metrics_path)} if metrics_path.exists() else {}
            fresh=[]; starts={}
            with f.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    pct,sg=row["config"].split("_")
                    if not rebuild and (int(sg) or int(row["replicate"])):continue
                    x=unpack(row)
                    if row["replicate"] not in starts:starts[row["replicate"]]=x[0]
                    assert np.array_equal(x[0],starts[row["replicate"]])
                    t=int(row["sweeps"]); tail=x[t//2+1:]
                    s=configs[row["config"]]
                    met=measure(tail,edges,s)
                    k=int(row["replicate"])+(5 if part=="extra" else 0)
                    common=dict(n=n,network=r,pct=pct,config=sg,replicate=k,seed=row["seed"])
                    if phase in ("extended","pilot","smoke"):
                        h=len(tail)//2
                        met.update(first_half=measure(tail[:h],edges,s)["opposite"],last_half=measure(tail[h:],edges,s)["opposite"])
                    if int(sg)==0 and k==0 and r==0:
                        spins=2*tail.astype(np.int8)-1
                        terms=spins[:,edges[:,0]]*spins[:,edges[:,1]]*s
                        unsat=(terms<0).sum(axis=1)
                        assert np.array_equal(-terms.sum(axis=1),2*unsat-len(s))
                        i,j=np.triu_indices(n,1)
                        distances=(tail[:,i]!=tail[:,j]).sum(axis=0)
                        alt=np.mean(10*distances>=9*len(tail))
                        assert abs(met["opposite"]-alt)<1e-14 and abs(met["unsatisfied"]-unsat.mean()/len(s))<1e-14
                        evidence.append(dict(phase=phase,n=n,pct=pct,seed=row["seed"],rounds=len(tail),pairs=len(i),opposite_pairs=int(sum(10*distances>=9*len(tail))),
                            disagreement=alt,mean_energy=-terms.sum(axis=1).mean(),unmet_edges=unsat.mean()))
                    if old:
                        ref=old[sg,pct,row["seed"]]
                        assert int(ref["replicate"])==k and all(abs(float(ref[key])-val)<1e-13 for key,val in met.items())
                    fresh.append(dict(**common,**met))
                    if phase=="main":design[n,r,int(pct),int(sg),k]+=1
            if rebuild:
                if not old:write(metrics_path,fresh)
                else:assert len(fresh)==len(old)
                total+=len(fresh)
        if rebuild:
            coverage.append(dict(phase=phase,batches=len(list((OUT/phase).glob("*_states_v2.csv"))),checked_paths=total))
            print("Checked",phase,total,flush=True)
    if rebuild:write(out('archive_coverage'),coverage)
    matched = []
    extension_checks = []
    for states_path in sorted((OUT / "extended").glob("*_long_states_v2.csv")):
        n = int(states_path.name.split("_")[0][1:])
        network_id = int(states_path.name.split("_")[1][1:])
        long_network_path = states_path.with_name(states_path.name.replace("_states_", "_network_"))
        long_network = {row["config"]: row for row in read(long_network_path)}
        for row in read(states_path):
            repeat = int(row["replicate"])
            part = "first" if network_id < 10 and repeat < 5 else "extra" if network_id < 10 else "full"
            source_path = OUT / "main" / f"n{n}_r{network_id:02d}_{part}_states_v2.csv"
            source_network_path = OUT / "main" / f"n{n}_r{network_id:02d}_{part}_network_v2.csv"
            source_rows = {
                (item["config"], str(int(item["replicate"]) + (5 if part == "extra" else 0))): item
                for item in read(source_path)
            }
            source_network = {item["config"]: item for item in read(source_network_path)}
            key = (row["config"], str(repeat))
            source = source_rows[key]
            assert row["seed"] == source["seed"]
            assert int(row["sweeps"]) == 800
            assert int(row["network"]) == network_id
            assert long_network[row["config"]]["edges"] == source_network[row["config"]]["edges"]
            assert long_network[row["config"]]["negative_indices"] == source_network[row["config"]]["negative_indices"]
            stride = (n + 7) // 8
            source_prefix = np.frombuffer(base64.b64decode(source["states"]), dtype=np.uint8)
            long_prefix = np.frombuffer(base64.b64decode(row["states"]), dtype=np.uint8)[:401 * stride]
            assert np.array_equal(source_prefix, long_prefix)
            matched.append((n, network_id, key))
            extension_checks.append({
                "n": n, "network": network_id, "config": row["config"],
                "replicate": repeat, "seed_matches": 1,
                "network_and_signs_match": 1, "prefix_0_400_matches": 1,
                "sweeps": int(row["sweeps"]),
            })
    expected_networks = set((n, r) for n in SIZES for r in (0, 10, 20, 30, 40))
    assert len(matched) == 120
    assert {(n, r) for n, r, _ in matched} == expected_networks
    assert len(set(matched)) == 120
    if rebuild:
        c=next(r for r in read(out("pilot_selection")) if r["role"]=="selected")
        R=1+max(i[1] for i in design); K=1+max(i[-1] for i in design)
        assert len(design)==46500 and R==50 and K==10 and sum(design.values())==93*R*K
        assert set(design.values())=={1} and len(set(x[0] for x in design))==3
    write(out("archive_checks"),evidence)
    write(out("extension_checks"), extension_checks)

class IndependentRNG:
    def __init__(self,seed): self.state=seed
    def uniform(self):
        mask=(1<<64)-1
        self.state=(self.state+0x9E3779B97F4A7C15)&mask
        z=self.state
        z=((z^(z>>30))*0xBF58476D1CE4E5B9)&mask
        z=((z^(z>>27))*0x94D049BB133111EB)&mask
        return ((z^(z>>31))>>11)*2**-53

def native_check():
    exe=engine()
    topologies=[]
    topologies.append(("triangle",3,list(itertools.combinations(range(3),2))))
    topologies.append(("square_cycle",4,[(0,1),(1,2),(2,3),(3,0)]))
    topologies.append(("complete_four",4,list(itertools.combinations(range(4),2))))
    topologies.append(("pentagon_cycle",5,[(i,(i+1)%5) for i in range(5)]))
    topologies.append(("prism_six",6,[(0,1),(1,2),(2,0),(3,4),(4,5),(5,3),(0,3),(1,4),(2,5)]))
    topologies.append(("cycle_eight",8,[(i,(i+1)%8) for i in range(8)]))
    topologies.append(("complete_bipartite_4_4",8,[(i,j) for i in range(4) for j in range(4,8)]))
    topologies.append(("complete_eight",8,list(itertools.combinations(range(8),2))))
    detail=[];summary=[]
    for graph_index,(label,n,edges) in enumerate(topologies):
        e=np.asarray(edges,dtype=int)
        rng=np.random.default_rng(849+n+graph_index)
        if len(edges)<=6:
            sign_rows=list(itertools.product((-1,1),repeat=len(edges)))
        else:
            sign_rows=[tuple([1]*len(edges))]
            sign_rows.append(tuple([-1]*len(edges)))
            sign_rows.extend(tuple(rng.choice([-1,1],len(edges))) for _ in range(30))
        cfg=WORK/"optimizer_check.in"; states=WORK/"optimizer_check.states";bounds=WORK/"optimizer_check.bounds"
        lines=[f"{n} {len(e)} 6 120000 400 0.5"," ".join(map(str,e[:,0]))," ".join(map(str,e[:,1]))," ".join(["0"]*n),"3907"]
        lines.extend(f"{i} 72301 "+''.join('+' if v>0 else '-' for v in signs) for i,signs in enumerate(sign_rows))
        cfg.write_text("\n".join(lines),encoding="ascii")
        subprocess.run([exe,cfg,states,bounds],check=True,creationflags=CREATE_FLAGS)
        spin_rows=np.array(list(itertools.product((-1,1),repeat=n)),dtype=np.int8)
        exact_count=0;max_width=0
        for raw,b,sign_values in zip(read(states),read(bounds),sign_rows):
            signs=np.asarray(sign_values,dtype=np.int8)
            energy_costs=(signs[None,:]*spin_rows[:,e[:,0]]*spin_rows[:,e[:,1]])<0
            optimum=int(energy_costs.sum(axis=1).min())
            lower,upper=int(b["lower"]),int(b["upper"])
            assert lower<=optimum<=upper
            assert int(energy_costs[np.flatnonzero(np.all(spin_rows==np.array([1 if v=="1" else -1 for v in b["witness"]]),axis=1))[0]].sum())==upper
            assert lower==upper==optimum
            exact_count+=int(lower==upper)
            max_width=max(max_width,upper-lower)
            prng=IndependentRNG(3907)
            spin=[-1 if prng.uniform()<.5 else 1 for _ in range(n)]
            perm=list(range(n));history=[spin.copy()]
            for _ in range(6):
                for j in range(n-1,0,-1):
                    k=int(prng.uniform()*(j+1));perm[j],perm[k]=perm[k],perm[j]
                for i in perm:
                    field=sum(signs[ind]*spin[v if u==i else u]
                              for ind,(u,v) in enumerate(edges) if i==u or i==v)
                    probability=1/(1+math.exp(-field))
                    spin[i]=1 if prng.uniform()<probability else -1
                history.append(spin.copy())
            assert np.array_equal(np.asarray(history)>0,unpack(raw))
            detail.append({"topology":label,"n":n,"edges":len(edges),"config":b["config"],
                           "exact_optimum":optimum,"lower":lower,"upper":upper,
                           "exact_match":int(lower==upper==optimum),"matching_sweeps":6})
        summary.append({"topology":label,"n":n,"edges":len(edges),
                        "sign_configurations":len(sign_rows),"exact_matches":exact_count,
                        "exact_match_rate":exact_count/len(sign_rows),"maximum_bound_width":max_width})
        for f in (cfg,states,bounds):f.unlink(missing_ok=True)
    write(out("native_checks"),detail)
    write(out("optimizer_validation_summary"),summary)

