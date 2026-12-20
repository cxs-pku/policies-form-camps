"""Build three complete policy histories and conditional randomization benchmarks."""
from collections import Counter
import numpy as np
from simulation_v2 import ROOT, read, write, out

SOURCES = {
    "smoke": ("WHO_MPOWER_P_source_v2.csv", {"5": 1, "4": 0, "3": 0, "2": 0}),
    "tax": ("WHO_SSB_CCS_source_v2.csv", {"Yes": 1, "No": 0}),
}
DRAWS = 4999
BASE_SEED = 453981


def source_panels():
    """Read WHO files and the World Bank WBL Q1 historical workbook."""
    panels = {}
    audits, source_counts = [], []
    coded=ROOT/"data"/"coded_policy_sources_v2.csv"
    needed=[ROOT/'data'/spec[0] for spec in SOURCES.values()]+[ROOT/'data'/'wbl_2024_history_v2.xlsx']
    if not any(p.exists() for p in needed) and coded.is_file():
        # A deposit copy can reproduce all data transformations from the recorded responses.
        audits=read(coded)
        for key in ('smoke','tax','parenthood'):
            block=[v for v in audits if v['policy']==key]
            enc=SOURCES[key][1] if key in SOURCES else {'Yes':1,'No':0}
            d={(v['country'],int(v['year'])):v['source_value'] for v in block}
            assert len(d)==len(block)
            years=sorted({y for c,y in d})
            panels[key]={c:{y:enc.get(d.get((c,y),'')) for y in years} for c in sorted({c for c,y in d})}
            for (y,raw),count in sorted(Counter((y,val) for (_,y),val in d.items()).items()):
                source_counts.append(dict(policy=key,year=y,source_value=raw,count=count))
            for v in block:
                assert str(enc.get(v['source_value'],''))==v['state']
        print('Using archived policy response codes.',flush=True)
        return panels,audits,source_counts
    if not all(p.exists() for p in needed):raise FileNotFoundError('Incomplete raw inputs. Supply both WHO tables and the historical workbook.')
    for policy, (filename, encoding) in SOURCES.items():
        source = read(ROOT / "data" / filename)
        values = {}
        for row in source:
            if row["SpatialDimType"] != "COUNTRY":
                continue
            country, year, raw = row["SpatialDim"], int(row["TimeDim"]), row["Value"].strip()
            key = country, year
            if key in values:
                raise ValueError(f"Duplicate {policy} record {key}")
            values[key] = raw
        years = sorted({year for _, year in values})
        countries = sorted({country for country, _ in values})
        panels[policy] = {
            country: {year: encoding.get(values.get((country, year), "")) for year in years}
            for country in countries
        }
        for (country, year), raw in sorted(values.items()):
            audits.append(dict(policy=policy, country=country, year=year, source_value=raw,
                               state=encoding.get(raw, ""), valid=int(raw in encoding),
                               country_name="", iso3=""))
        for (year, raw), count in sorted(Counter((y, v) for (_, y), v in values.items()).items()):
            source_counts.append(dict(policy=policy, year=year, source_value=raw, count=count))

    import openpyxl
    workbook_path = ROOT / "data" / "wbl_2024_history_v2.xlsx"
    workbook = openpyxl.load_workbook(workbook_path, read_only=True, data_only=True)
    sheet = workbook["Parenthood"]
    rows = sheet.iter_rows(min_row=2, values_only=True)
    parenthood = {}
    metadata = {}
    for row in rows:
        country, iso, year, value = row[0], row[2], int(row[5]), str(row[7]).strip()
        code = iso or country
        if (code, year) in parenthood:
            raise ValueError(f"Duplicate WBL Q1 record {(code, year)}")
        parenthood[code, year] = value
        metadata[code] = (country, iso)
    workbook.close()
    for (year, raw), count in sorted(Counter((y, value) for (_, y), value in parenthood.items()).items()):
        source_counts.append(dict(policy="parenthood", year=year, source_value=raw, count=count))
    years = sorted({year for _, year in parenthood})
    encoding = {"Yes": 1, "No": 0}
    panels["parenthood"] = {
        country: {year: encoding.get(parenthood.get((country, year), "")) for year in years}
        for country in sorted(metadata)
    }
    for (country, year), raw in sorted(parenthood.items()):
        label, iso = metadata[country]
        audits.append(dict(policy="parenthood", country=country, year=year, source_value=raw,
                           state=encoding.get(raw, ""), valid=int(raw in encoding),
                           country_name=label, iso3=iso))
    write(coded,audits)
    return panels, audits, source_counts


def conditional_randomizations(x, draws, seed):
    """Return pair-distance distributions under two conditional histories."""
    t, n = x.shape
    a, b = np.triu_indices(n, 1)
    required_opposite = (9 * t + 9) // 10
    bit_weights = 2 ** np.arange(t, dtype=np.uint64)

    def statistics(matrix):
        packed = bit_weights @ matrix.astype(np.uint64)
        distances = np.bitwise_count(packed[a] ^ packed[b])
        return int(np.sum(distances >= required_opposite)), squared_sum(distances,t)

    entries = [int(np.sum((old == 0) & (new == 1))) for old, new in zip(x[:-1], x[1:])]
    exits = [int(np.sum((old == 1) & (new == 0))) for old, new in zip(x[:-1], x[1:])]
    result,order = {},{}
    for model, model_seed in (("wave_margins", seed),
                              ("prior_state_transition_counts", seed + 1)):
        rng = np.random.default_rng(model_seed)
        values = np.empty(draws, dtype=np.int64)
        numerators = np.empty(draws, dtype=np.int64)
        for d in range(draws):
            if model == "wave_margins":
                y = np.stack([rng.permutation(row) for row in x])
            else:
                y = x.copy()
                for wave in range(1, t):
                    previous = y[wave - 1]
                    y[wave] = previous
                    for origin, count in ((0, entries[wave - 1]), (1, exits[wave - 1])):
                        candidates = np.flatnonzero(previous == origin)
                        if count:
                            chosen = rng.choice(candidates, count, replace=False)
                            y[wave, chosen] = 1 - origin
            if d == 0:
                if not np.array_equal(y.sum(axis=1), x.sum(axis=1)):
                    raise AssertionError(f"Margins not preserved by {model} null")
                if model == "prior_state_transition_counts":
                    for old, new, enter, leave in zip(y[:-1], y[1:], entries, exits):
                        if np.sum((old == 0) & (new == 1)) != enter:
                            raise AssertionError("Entry count not preserved")
                        if np.sum((old == 1) & (new == 0)) != leave:
                            raise AssertionError("Exit count not preserved")
            values[d],numerators[d] = statistics(y)
        result[model] = values
        order[model] = numerators
    return result, required_opposite, order


def squared_sum(distances,t):
    # Signed integer arithmetic keeps ties exact even in the three-wave panel.
    u=t-2*distances.astype(np.int64)
    return int(u@u)


def conditional_randomizations_for_rule(
    x, draws, seed, *, threshold_count=None, interval_years=None
):
    """Apply the same history generators to a wave or duration threshold."""
    t, n = x.shape
    a, b = np.triu_indices(n, 1)

    def qualifying_pairs(matrix):
        if interval_years is None:
            distances = np.sum(matrix[:, a] != matrix[:, b], axis=0)
            threshold = (9 * t + 9) // 10 if threshold_count is None else threshold_count
            return int(np.sum(distances >= threshold))
        durations = np.asarray(interval_years, dtype=np.int64)
        interval_disagreement = matrix[:-1, a] != matrix[:-1, b]
        disagreement_years = durations @ interval_disagreement
        return int(np.sum(10 * disagreement_years >= 9 * durations.sum()))

    entries = [int(np.sum((old == 0) & (new == 1))) for old, new in zip(x[:-1], x[1:])]
    exits = [int(np.sum((old == 1) & (new == 0))) for old, new in zip(x[:-1], x[1:])]
    result = {}
    for model, model_seed in (("wave_margins", seed),
                              ("prior_state_transition_counts", seed + 1)):
        rng = np.random.default_rng(model_seed)
        values = np.empty(draws, dtype=np.int64)
        for draw in range(draws):
            if model == "wave_margins":
                randomized = np.stack([rng.permutation(row) for row in x])
            else:
                randomized = x.copy()
                for wave in range(1, t):
                    previous = randomized[wave - 1]
                    randomized[wave] = previous
                    for origin, count in ((0, entries[wave - 1]), (1, exits[wave - 1])):
                        candidates = np.flatnonzero(previous == origin)
                        if count:
                            changed = rng.choice(candidates, count, replace=False)
                            randomized[wave, changed] = 1 - origin
            if draw == 0:
                if not np.array_equal(randomized.sum(axis=1), x.sum(axis=1)):
                    raise AssertionError(f"Wave totals not preserved by {model}")
                if model == "prior_state_transition_counts":
                    for old, new, enter, leave in zip(
                        randomized[:-1], randomized[1:], entries, exits
                    ):
                        if np.sum((old == 0) & (new == 1)) != enter:
                            raise AssertionError("Entry count not preserved")
                        if np.sum((old == 1) & (new == 0)) != leave:
                            raise AssertionError("Exit count not preserved")
            values[draw] = qualifying_pairs(randomized)
        result[model] = values
    return result


def empirical():
    raw_panels, audit, source_counts = source_panels()
    panel, transitions, totals, hist, draws, summaries = [], [], [], [], [], []
    sensitivity_draws, sensitivity_summaries = [], []
    order_draws, order_summaries = [], []
    for case_index, (policy, country_panel) in enumerate(raw_panels.items()):
        years = sorted({year for values in country_panel.values() for year in values})
        # A common balanced cohort gives the pair statistic one unambiguous
        # denominator across all waves in each case. Missing stays missing.
        countries = sorted(country for country, values in country_panel.items()
                           if len(years) >= 3 and all(values.get(year) in (0, 1) for year in years))
        if not countries:
            raise ValueError(f"No complete >=3-wave cohort for {policy}")
        x = np.array([[country_panel[country][year] for country in countries]
                      for year in years], dtype=np.uint8)
        t, n = x.shape
        if t < 3:
            raise ValueError(f"{policy} has fewer than three waves")
        for country, values in country_panel.items():
            for year in years:
                value = values.get(year)
                panel.append(dict(policy=policy, country=country, year=year,
                                  state="" if value is None else value,
                                  valid=int(value in (0, 1)),
                                  included_complete_cohort=int(country in countries)))
        a, b = np.triu_indices(n, 1)
        weights = 2 ** np.arange(t, dtype=np.uint64)
        encoded = weights @ x.astype(np.uint64)
        pair_distance = np.bitwise_count(encoded[a] ^ encoded[b])
        counts = np.bincount(pair_distance, minlength=t + 1)
        for distance, count in enumerate(counts):
            hist.append(dict(policy=policy, waves_opposite=distance, pairs=int(count),
                             share=float(count / len(a))))
        for index, year in enumerate(years):
            totals.append(dict(policy=policy, year=year, observed_countries=n,
                               adopters=int(x[index].sum()), all_source_countries=len(country_panel),
                               valid_country_years=int(sum(country_panel[c].get(year) in (0, 1)
                                                           for c in country_panel))))
            if index:
                for origin in (0, 1):
                    for destination in (0, 1):
                        transitions.append(dict(policy=policy, start=years[index - 1], end=year,
                                                origin=origin, destination=destination,
                                                countries=int(np.sum((x[index - 1] == origin) &
                                                                     (x[index] == destination)))))
        case_seed = BASE_SEED + 10 * case_index
        nulls, threshold, orders = conditional_randomizations(x, DRAWS, case_seed)
        observed_pairs = int(np.sum(pair_distance >= threshold))
        denominator = len(a)*t**2
        observed_order = squared_sum(pair_distance,t)
        spin = 2*x.astype(np.int64)-1
        assert observed_order == int(((spin.T@spin)[a,b]**2).sum())
        k=x.sum(1,dtype=np.int64)
        inst=k*(n-k)/len(a)
        independent=(1-2*inst.mean())**2+4*np.sum(inst*(1-inst))/t**2
        for model, values in nulls.items():
            seed = case_seed + int(model == "prior_state_transition_counts")
            raw=orders[model]
            order_draws.extend(dict(policy=policy,model=model,seed=seed,draw=d,
                                    numerator=int(z),denominator=denominator,Q=float(z/denominator))
                               for d,z in enumerate(raw,1))
            low,high=np.quantile(raw,[.025,.975])/denominator
            order_summaries.append(dict(policy=policy,model=model,T=t,N=n,draws=DRAWS,
                Q=observed_order/denominator,mean=float(raw.mean()/denominator),lo=low,hi=high,
                upper_tail=(1+int((raw>=observed_order).sum()))/(DRAWS+1),
                exact_independent=independent if model=="wave_margins" else ''))
            for draw, count in enumerate(values, 1):
                draws.append(dict(policy=policy, model=model, seed=seed, draw=draw,
                                  threshold_rule="90_percent_of_waves",
                                  pairs=int(count), share=float(count / len(a))))
            summaries.append(dict(policy=policy, model=model, countries=n, waves=t,
                                  first_year=years[0], last_year=years[-1],
                                  threshold_rule="90_percent_of_waves",
                                  threshold=threshold,
                                  pairs=len(a), observed_pairs=observed_pairs,
                                  observed=observed_pairs / len(a), mean=float(values.mean() / len(a)),
                                  lo=float(np.quantile(values, .025) / len(a)),
                                  hi=float(np.quantile(values, .975) / len(a)),
                                  upper_tail=float((1 + np.sum(values >= observed_pairs)) / (DRAWS + 1)),
                                  lower_tail=float((1 + np.sum(values <= observed_pairs)) / (DRAWS + 1)),
                                  draws=DRAWS))

        if policy == "smoke":
            durations = np.diff(np.asarray(years, dtype=np.int64))
            weighted_nulls = conditional_randomizations_for_rule(
                x, DRAWS, case_seed + 100, interval_years=durations
            )
            interval_opposition_years = durations @ (
                x[:-1, a] != x[:-1, b]
            )
            weighted_observed_pairs = int(
                np.sum(10 * interval_opposition_years >= 9 * durations.sum())
            )
            rule = "90_percent_of_elapsed_years"
            duration_total = int(durations.sum())
            threshold_value = 0.9 * duration_total
            observed_value = weighted_observed_pairs / len(a)
            sensitivity_name = "smoke_time_weighted"
            for model, values in weighted_nulls.items():
                model_seed = case_seed + 100 + int(
                    model == "prior_state_transition_counts"
                )
                for draw, count in enumerate(values, 1):
                    sensitivity_draws.append(dict(
                        analysis=sensitivity_name, policy=policy, model=model,
                        seed=model_seed, draw=draw, threshold_rule=rule,
                        threshold=threshold_value, duration_years=duration_total,
                        pairs=int(count), share=float(count / len(a)),
                    ))
                sensitivity_summaries.append(dict(
                    analysis=sensitivity_name, policy=policy, model=model,
                    countries=n, waves=t, first_year=years[0], last_year=years[-1],
                    threshold_rule=rule, threshold=threshold_value,
                    duration_years=duration_total, pairs=len(a),
                    observed_pairs=weighted_observed_pairs, observed=observed_value,
                    mean=float(values.mean() / len(a)),
                    lo=float(np.quantile(values, .025) / len(a)),
                    hi=float(np.quantile(values, .975) / len(a)),
                    upper_tail=float((1 + np.sum(values >= weighted_observed_pairs)) /
                                     (DRAWS + 1)),
                    draws=DRAWS,
                ))

        if policy == "tax":
            rule = "at_least_2_of_3_waves"
            threshold_value = 2
            tax_nulls = conditional_randomizations_for_rule(
                x, DRAWS, case_seed, threshold_count=threshold_value
            )
            tax_observed_pairs = int(np.sum(pair_distance >= threshold_value))
            observed_value = tax_observed_pairs / len(a)
            for model, values in tax_nulls.items():
                model_seed = case_seed + int(
                    model == "prior_state_transition_counts"
                )
                for draw, count in enumerate(values, 1):
                    sensitivity_draws.append(dict(
                        analysis="tax_threshold_2_of_3", policy=policy,
                        model=model, seed=model_seed, draw=draw,
                        threshold_rule=rule, threshold=threshold_value,
                        duration_years="", pairs=int(count),
                        share=float(count / len(a)),
                    ))
                sensitivity_summaries.append(dict(
                    analysis="tax_threshold_2_of_3", policy=policy,
                    model=model, countries=n, waves=t, first_year=years[0],
                    last_year=years[-1], threshold_rule=rule,
                    threshold=threshold_value, duration_years="", pairs=len(a),
                    observed_pairs=tax_observed_pairs, observed=observed_value,
                    mean=float(values.mean() / len(a)),
                    lo=float(np.quantile(values, .025) / len(a)),
                    hi=float(np.quantile(values, .975) / len(a)),
                    upper_tail=float((1 + np.sum(values >= tax_observed_pairs)) /
                                     (DRAWS + 1)),
                    draws=DRAWS,
                ))
    for name, rows in (("panel", panel), ("transitions", transitions), ("source_counts", source_counts),
                       ("source_records", audit),
                       ("uptake", totals), ("distances", hist), ("draws", draws), ("summary", summaries)):
        write(out("case_" + name), rows)
    write(out("case_sensitivity_draws"), sensitivity_draws)
    write(out("case_sensitivity_summary"), sensitivity_summaries)
    write(out("case_order_draws"), order_draws)
    write(out("case_order"), order_summaries)
    return summaries
