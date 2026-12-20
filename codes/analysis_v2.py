"""Network-level estimates, cluster intervals and certified signs for interval-valued frustration."""
import csv
from collections import defaultdict
import numpy as np
from simulation_v2 import (
    OUT, SIZES, PROPORTIONS, DENSITY_PROPORTIONS,
    out, read, write, unpack, measure,
)

METRICS=("opposite","same","adoption","unsatisfied","majority")


def configurations(phase):
    trajectories=defaultdict(list)
    bounds={}
    edge_counts={}
    parity={}
    for path in sorted((OUT/phase).glob("*_metrics_v2.csv")):
        tag=path.name.split("_")
        n,network=int(tag[0][1:]),int(tag[1][1:])
        network_path=path.with_name(path.name.replace("_metrics_","_network_"))
        edges=read(network_path)[0]["edges"].split()
        degree=np.bincount([int(i) for e in edges for i in e.split('-')],minlength=n)
        parity[n,network]=bool(np.all(degree%2==0))
        edge_counts[(n,network)]=len(edges)
        for r in read(path):
            key=tuple(int(r[col]) for col in ("n","network","pct","config"))
            trajectories[key].append([float(r[col]) for col in METRICS[:-1]]+[max(float(r["adoption"]),1-float(r["adoption"]))])
        for r in read(path.with_name(path.name.replace("_metrics_","_bounds_"))):
            pct,s=map(int,r["config"].split("_"))
            key=(int(tag[0][1:]),int(tag[1][1:]),pct,s)
            lo,hi=int(r["lower"]),int(r["upper"])
            if key in bounds:
                lo=max(lo,bounds[key][0]); hi=min(hi,bounds[key][1])
            assert lo<=hi
            bounds[key]=(lo,hi)
    rows=[]
    for (n,r,p,s),obs in sorted(trajectories.items()):
        lo,hi=bounds[n,r,p,s]
        metric=dict(zip(METRICS,np.mean(obs,axis=0)))
        m=edge_counts[(n,r)]
        # Every cut of an even-degree graph has even size. U and m_minus have
        # equal parity in every state, irrespective of the spin trajectories.
        rawlo=lo
        if parity[n,r]:
            negative=m*p//100
            assert (hi-negative)%2==0
            lo+=(negative-lo)%2
            assert lo<=hi
        rows.append(dict(phase=phase,n=n,network=r,pct=p,config=s,edge_count=m,trajectories=len(obs),
                         even_degrees=int(parity[n,r]),raw_lower=rawlo,lower=lo,upper=hi,
                         f_low=lo/m,f_high=hi/m,f_mid=(lo+hi)/(2*m),exact=int(lo==hi),
                         excess_low=metric["unsatisfied"]-hi/m,excess_high=metric["unsatisfied"]-lo/m,**metric))
    return rows


def refresh_main_metrics():
    """Recalculate the prespecified sweep 201-400 metrics from saved histories."""
    for states_path in sorted((OUT / "main").glob("*_states_v2.csv")):
        rows = read(states_path)
        if not rows:
            continue
        first = rows[0]
        n = int(first["n"])
        network_id = int(states_path.name.split("_")[1][1:])
        network_path = states_path.with_name(states_path.name.replace("_states_", "_network_"))
        replicate_offset = 5 if "_extra_" in states_path.name else 0
        metadata = read(network_path)
        edge_text = metadata[0]["edges"].split()
        edges = np.asarray([tuple(map(int, item.split("-"))) for item in edge_text], dtype=int)
        signs = {}
        for config in metadata:
            negative = set(map(int, config["negative_indices"].split())) if config["negative_indices"].strip() else set()
            sign = np.ones(len(edges), dtype=np.int8)
            if negative:
                sign[list(negative)] = -1
            signs[config["config"]] = sign
        metrics = []
        for row in rows:
            history = unpack(row)
            if history.shape[0] != 401:
                raise ValueError(f"Expected 401 states in {states_path.name}")
            outcome = measure(history[201:401], edges, signs[row["config"]])
            metrics.append({
                "n": row["n"], "network": network_id,
                "pct": row["config"].split("_")[0],
                "config": row["config"].split("_")[1],
                "replicate": int(row["replicate"]) + replicate_offset,
                "seed": row["seed"], **outcome
            })
        write(states_path.with_name(states_path.name.replace("_states_", "_metrics_")), metrics)

def analysis():
    estimates=[]; slopes=[]; cell_bounds=[]; windows=[]; scatter=[]; graphmeans=[]
    from simulation_v2 import MATCHED_BETA
    phases = ("scan", *MATCHED_BETA, "pilot", "main", "density", "sensitivity", "beta025", "beta100", "random_graph")
    for phase in phases:
        rows=configurations(phase)
        if not rows:continue
        write(out(phase+"_configurations"), rows)
        phase_proportions = DENSITY_PROPORTIONS if phase in ("density","scan") else PROPORTIONS
        for n in SIZES:
            # Same bootstrap graph indices for every sign fraction, outcome and bound.
            rng=np.random.default_rng(381017+n)
            for p in phase_proportions:
                g=defaultdict(list)
                for v in rows:
                    if (v["n"],v["pct"])==(n,p):
                        g[v["network"]].append(v)
                ids=sorted(g)
                idx=np.random.default_rng(381017+n).integers(len(ids),size=(2000,len(ids)))
                info=dict(phase=phase,n=n,pct=p,networks=len(ids))
                for col in (*METRICS,"excess_low","excess_high","f_low","f_high","f_mid"):
                    z=np.array([np.mean([v[col] for v in g[i]]) for i in ids])
                    q=np.quantile(z[idx].mean(axis=1),[.025,.975])
                    estimates.append(dict(**info,metric=col,mean=z.mean(),lo=q[0],hi=q[1],graph_q025=np.quantile(z,.025),graph_q975=np.quantile(z,.975)))
                    graphmeans.extend(dict(phase=phase,n=n,pct=p,network=i,metric=col,value=v) for i,v in zip(ids,z))
                vs=sum((g[i] for i in ids),[])
                w=np.array([v["f_high"]-v["f_low"] for v in vs])
                cell_bounds.append(dict(**info,configs=len(vs),exact=sum(v["exact"] for v in vs),zero=sum(v["upper"]==0 for v in vs),
                                        width_mean=w.mean(),width_max=w.max(),min_lower=min(v["f_low"] for v in vs),max_upper=max(v["f_high"] for v in vs),
                                        min_mid=min(v["f_mid"] for v in vs),max_mid=max(v["f_mid"] for v in vs)))
                if not p:continue
                for col in ("opposite","unsatisfied"):
                    stats=[]; xs=[]; ys=[]
                    for i in ids:
                        lo=np.array([v["f_low"] for v in g[i]])
                        hi=np.array([v["f_high"] for v in g[i]])
                        cost2=np.array([int(v["lower"])+int(v["upper"]) for v in g[i]],dtype=int)
                        x=cost2/(2*g[i][0]["edge_count"])
                        x=x-x.mean() if np.ptp(cost2)>0 else np.zeros_like(x)
                        y=np.array([v[col] for v in g[i]]);y=y-y.mean() if np.ptp(y)>0 else np.zeros_like(y)
                        xs.extend(x);ys.extend(y)
                        stats.append([x@y,x@x,np.minimum(lo*y,hi*y).sum(),np.maximum(lo*y,hi*y).sum()])
                    a=np.array(stats)
                    def ratio(b):
                        return np.divide(b[...,0],b[...,1],out=np.full(b.shape[:-1],np.nan),where=b[...,1]>0)
                    point=ratio(a.sum(axis=0))
                    boot=ratio(a[idx].sum(axis=1))
                    informative=int((a[:,1]>0).sum())
                    undefined=int((~np.isfinite(boot)).sum())
                    q=np.nanquantile(boot,[.025,.975]) if informative>1 else [np.nan,np.nan]
                    low,high=a[:,2:].sum(axis=0)
                    # An exact zero is distinct from an interval spanning zero.
                    # Certify it only when all optima are known and a contrast exists.
                    fully_solved=all(v['lower']==v['upper'] for i in ids for v in g[i])
                    direction=('not_estimable' if not informative else
                               'zero' if fully_solved and low==high==0 and point==0 else
                               'negative' if high<0 else 'positive' if low>0 else 'unresolved')
                    slopes.append(dict(**info,informative=informative,undefined_draws=undefined,outcome=col,midpoint_slope=point,lo=q[0],hi=q[1],numerator_low=low,numerator_high=high,
                                       sign=direction))
                    # Tie-preserving bins for the descriptive centered association.
                    xs,ys=np.round(xs,14),np.array(ys)
                    edges=np.unique(np.quantile(xs,[.2,.4,.6,.8]))
                    bins=np.searchsorted(edges,xs,side="left")
                    for j in np.unique(bins):
                        take=bins==j
                        scatter.append(dict(**info,outcome=col,bin=j,x=xs[take].mean(),y=ys[take].mean(),configs=take.sum()))
    long_windows=[]
    for n in SIZES:
        for states_path in sorted((OUT / "extended").glob(f"n{n}_*_states_v2.csv")):
            network_path = states_path.with_name(states_path.name.replace("_states_", "_network_"))
            metadata = read(network_path)
            edges = np.asarray([tuple(map(int, item.split("-")))
                                for item in metadata[0]["edges"].split()], dtype=int)
            signs = {}
            for record in metadata:
                sign = np.ones(len(edges), dtype=np.int8)
                negative = record["negative_indices"].strip()
                if negative:
                    sign[list(map(int, negative.split()))] = -1
                signs[record["config"]] = sign
            for record in read(states_path):
                history = unpack(record)
                if history.shape[0] != 801:
                    raise ValueError(f"Expected 0-800 history in {states_path.name}")
                pct, config = map(int, record["config"].split("_"))
                before = measure(history[201:401], edges, signs[record["config"]])["opposite"]
                after = measure(history[601:801], edges, signs[record["config"]])["opposite"]
                long_windows.append(dict(n=n, network=int(record["network"]), pct=pct, config=config,
                                         replicate=int(record["replicate"]),
                                         trajectory_id=(f"N{n}_R{int(record['network']):02d}_"
                                                        f"P{pct}_C{config}_K{int(record['replicate']):02d}"),
                                         window201_400=before, window601_800=after,
                                         window_change=after-before))
        for f in sorted((OUT/"pilot").glob(f"n{n}_*metrics*")):
            for v in read(f):
                windows.append(dict(n=n,network=v["network"],pct=v["pct"],config=v["config"],replicate=v["replicate"],
                         window201_300=v["first_half"],window301_400=v["last_half"],
                                    window201_400=v["opposite"],window601_800="",window_change=""))
    for name,rec in (("network_means",graphmeans),("estimates",estimates),("slopes",slopes),("bound_coverage",cell_bounds),("centered_bins",scatter),("windows",windows),("long_windows",long_windows)):
        write(out(name),rec)
    write(out("scan_slopes"),[row for row in slopes if row["phase"]=="scan" and row["outcome"]=="opposite"])
    write(out("density_slopes"), [
        row for row in slopes
        if row["phase"] == "density" and row["outcome"] == "opposite"
    ])

