"""Stage 90_robustness. Thin entry point; logic lives in hansard_sec.robustness.

    python 05_SRC/scripts/90_robustness.py --check month_fe_sim   # Appendix G simulation (light; runs on the Mac)
    python 05_SRC/scripts/90_robustness.py --check power_sim      # Appendix G power simulations (~20 min on the Mac)
    python 05_SRC/scripts/90_robustness.py --check power_sim_calibrated  # same, calibrated to stage-27 counts and the real group split
    python 05_SRC/scripts/90_robustness.py --check power_sim_mi   # calibrated Granger simulation: interpolation vs multiple imputation (D1, D2)
    python 05_SRC/scripts/90_robustness.py --check power_sim_mi_pairwise  # same for the two-group VARs (real split)
    python 05_SRC/scripts/90_robustness.py --check amelia_check   # Python multiple imputation against R Amelia (Mac; needs R + Amelia)
"""
import argparse
import dataclasses
import logging

from hansard_sec.config import load_params, load_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=["month_fe_sim", "power_sim", "power_sim_calibrated", "power_sim_mi", "power_sim_mi_pairwise", "amelia_check"], default=None,
                    help="run one self-contained check that needs no corpus data")
    ap.add_argument("--reps", type=int, default=None, help="override replications (quick test)")
    ap.add_argument("--shard", type=int, default=None, help="shard index, e.g. SLURM_ARRAY_TASK_ID")
    ap.add_argument("--sample", action="store_true", help="run on the small local slice")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    params, paths = load_params(), load_paths()

    if args.check == "month_fe_sim":
        # Simulated data only, so it is light enough for the Mac and does not need --sample.
        from hansard_sec.robustness.month_fe_sim import SimDesign, run

        design = SimDesign() if args.reps is None else dataclasses.replace(SimDesign(), reps=args.reps)
        reps, summary = run(params, design)
        out = paths["outputs"] / "Tables"
        out.mkdir(parents=True, exist_ok=True)
        reps.to_csv(out / "sim_month_fe_reps.csv", index=False)
        summary.to_csv(out / "sim_month_fe.csv", index=False)
        logging.info("wrote %s and %s", out / "sim_month_fe.csv", out / "sim_month_fe_reps.csv")
        print(summary[["scenario", "specification", "mean_gamma", "sd_gamma", "mean_se",
                       "reject_rate", "mean_beta1"]].to_string(index=False))
        return

    if args.check == "power_sim_mi":
        # Same counts as power_sim_calibrated; chooses the combining rule (decision log 2026-12-08).
        import pandas as pd

        from hansard_sec.robustness.power_sim import real_counts, run_granger_mi

        out = paths["outputs"] / "Tables"
        monthly = pd.read_csv(out / "feasibility_monthly.csv")
        real = real_counts(monthly, pd.read_csv(out / "roles_china_monthly_by_group.csv"))
        reps = args.reps or 1000
        runs = [run_granger_mi(params, monthly, reps=reps, real=real, seed_tag=817),
                run_granger_mi(params, monthly, reps=reps, seed_tag=818)]   # assumed splits
        r, summary = (pd.concat([x[i] for x in runs], ignore_index=True) for i in (0, 1))
        r.to_csv(out / "sim_power_cal_granger_mi_reps.csv", index=False)
        summary.to_csv(out / "sim_power_cal_granger_mi.csv", index=False)
        print(summary.to_string(index=False))
        return

    if args.check == "power_sim_mi_pairwise":
        # The two-group VARs (robustness check) with the same gap-filling methods, real split.
        import pandas as pd

        from hansard_sec.robustness.power_sim import real_counts, run_granger_mi_pairwise

        out = paths["outputs"] / "Tables"
        monthly = pd.read_csv(out / "feasibility_monthly.csv")
        real = real_counts(monthly, pd.read_csv(out / "roles_china_monthly_by_group.csv"))
        r, summary = run_granger_mi_pairwise(params, monthly, real, reps=args.reps or 1000)
        r.to_csv(out / "sim_power_cal_granger_mi_pairwise_reps.csv", index=False)
        summary.to_csv(out / "sim_power_cal_granger_mi_pairwise.csv", index=False)
        print(summary.to_string(index=False))
        return

    if args.check == "amelia_check":
        # Simulated data only; checks hansard_sec.timeseries.impute against R Amelia (decision log 2026-12-08).
        from hansard_sec.robustness.amelia_check import run as amelia_run

        out = paths["outputs"] / "Tables"
        out.mkdir(parents=True, exist_ok=True)
        cells, summary = amelia_run(params, m=args.reps or 500)
        cells.to_csv(out / "mi_amelia_check_cells.csv", index=False)
        summary.to_csv(out / "mi_amelia_check.csv", index=False)
        logging.info("wrote %s and %s", out / "mi_amelia_check.csv", out / "mi_amelia_check_cells.csv")
        print(summary.to_string(index=False))
        return

    if args.check == "power_sim":
        # Simulated data only, with assumed sparsity; rerun once the real counts are known.
        from hansard_sec.robustness.power_sim import GrangerDesign, LeadDesign, run_granger, run_leadscore

        out = paths["outputs"] / "Tables"
        out.mkdir(parents=True, exist_ok=True)
        gd = GrangerDesign() if args.reps is None else dataclasses.replace(GrangerDesign(), reps=args.reps)
        ld = LeadDesign() if args.reps is None else dataclasses.replace(LeadDesign(), reps=args.reps)
        g_reps, g_sum = run_granger(params, gd)
        g_reps.to_csv(out / "sim_power_granger_reps.csv", index=False)
        g_sum.to_csv(out / "sim_power_granger.csv", index=False)
        print(g_sum.to_string(index=False))
        l_reps, l_sum = run_leadscore(params, ld)
        l_reps.to_csv(out / "sim_power_leadscore_reps.csv", index=False)
        l_sum.to_csv(out / "sim_power_leadscore.csv", index=False)
        print(l_sum.to_string(index=False))
        return

    if args.check == "power_sim_calibrated":
        # Uses the stage-27 feasibility tables (counts only, no stance), copied to 06_Outputs/Tables.
        import pandas as pd

        from hansard_sec.robustness.power_sim import run_granger_calibrated, run_leadscore_calibrated

        out = paths["outputs"] / "Tables"
        monthly = pd.read_csv(out / "feasibility_monthly.csv")
        summ = pd.read_csv(out / "feasibility_summary.csv").set_index("measure")["value"]
        from hansard_sec.robustness.power_sim import real_counts

        # The real split of China entries across groups, from the roles stage (22_roles summary),
        # run under its own seed tags and appended, so the assumed-split rows are unchanged.
        real = real_counts(monthly, pd.read_csv(out / "roles_china_monthly_by_group.csv"))
        reps_g = args.reps or 1000   # 1,000 per scenario (decision log 2026-12-08; was 200)
        runs = [run_granger_calibrated(params, monthly, reps=reps_g),
                run_granger_calibrated(params, monthly, reps=reps_g, real=real, seed_tag=812)]
        g_reps, g_sum = (pd.concat([r[i] for r in runs], ignore_index=True) for i in (0, 1))
        g_reps.to_csv(out / "sim_power_cal_granger_reps.csv", index=False)
        g_sum.to_csv(out / "sim_power_cal_granger.csv", index=False)
        print(g_sum.to_string(index=False))
        from hansard_sec.robustness.power_sim import run_granger_options

        runs = [run_granger_options(params, monthly, reps=reps_g),
                run_granger_options(params, monthly, reps=reps_g, real=real, seed_tag=813),
                # two-group VARs with short gaps interpolated (decision log 2026-11-28)
                run_granger_options(params, monthly, reps=reps_g, seed_tag=814, methods=("pairwise_interp",)),
                run_granger_options(params, monthly, reps=reps_g, real=real, seed_tag=815,
                                    methods=("pairwise_interp",))]
        o_reps, o_sum = (pd.concat([r[i] for r in runs], ignore_index=True) for i in (0, 1))
        o_reps.to_csv(out / "sim_power_cal_granger_options_reps.csv", index=False)
        o_sum.to_csv(out / "sim_power_cal_granger_options.csv", index=False)
        print(o_sum.to_string(index=False))
        from hansard_sec.robustness.power_sim import LeadDesign

        share = float(summ["mp_china_month_share_mean"])
        wcb = params["leadscore"]["wild_bootstrap"]   # wild cluster bootstrap on the same simulated data
        runs = [run_leadscore_calibrated(params, monthly, share, reps=args.reps or 1000, bootstrap=wcb),
                # a select-committee-sized role group (two committees of 11), own seed tag
                run_leadscore_calibrated(params, monthly, share, reps=args.reps or 1000,
                                         d=LeadDesign(n_roles=22), seed_tag=853, bootstrap=wcb)]
        l_reps, l_sum = (pd.concat([r[i] for r in runs], ignore_index=True) for i in (0, 1))
        l_reps.to_csv(out / "sim_power_cal_leadscore_reps.csv", index=False)
        l_sum.to_csv(out / "sim_power_cal_leadscore.csv", index=False)
        print(l_sum.to_string(index=False))
        return

    raise NotImplementedError("Implement hansard_sec.robustness and call it here.")


if __name__ == "__main__":
    main()
