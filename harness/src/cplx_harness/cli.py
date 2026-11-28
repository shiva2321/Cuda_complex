from __future__ import annotations

import argparse
from pathlib import Path

from cplx_harness.codec import DTYPES
from cplx_harness.flags import FLAG_PROFILES, FLAG_PROFILE_FUNCS, render_flags_markdown, run_flag_profile
from cplx_harness.functions import FUNCS
from cplx_harness.impls import run_scorecard
from cplx_harness.report import render_markdown, write_run
from cplx_harness.runner import SUITES, run_sampled
from cplx_harness.runtime import REPO_ROOT, UnsupportedImpl
from cplx_harness.special_values import generate_special_table, run_special_matrix
from cplx_harness.thresholds import check, check_targets, freeze_from_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cplx_harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_spec = sub.add_parser("specials", help="Run Annex G special-value matrix")
    p_spec.add_argument("--impl", required=True)
    p_spec.add_argument("--func", required=True)
    p_spec.add_argument("--dtype", default="f32", choices=DTYPES)

    p_gen = sub.add_parser("gen-special-table", help="Generate tests/unit/generated/special_values.inc")
    p_gen.add_argument("--out", default=str(REPO_ROOT / "tests" / "unit" / "generated" / "special_values.inc"))

    p_run = sub.add_parser("run", help="Run sampled accuracy suite")
    p_run.add_argument("--suite", default="smoke", choices=tuple(SUITES.keys()))
    p_run.add_argument("--impl", default="cplx")
    p_run.add_argument("--funcs", default="")
    p_run.add_argument("--dtypes", default=",".join(DTYPES))
    p_run.add_argument("--flags", default="")
    p_run.add_argument("--out", required=True)

    p_chk = sub.add_parser("check", help="Check run JSON against ceilings and targets")
    p_chk.add_argument("--run", required=True)
    p_chk.add_argument("--ceilings", default=str(REPO_ROOT / "thresholds" / "ceilings.json"))
    p_chk.add_argument("--targets", default=str(REPO_ROOT / "thresholds" / "targets.json"))
    p_chk.add_argument("--deviations", default=str(REPO_ROOT / "docs" / "known_deviations.md"))

    p_frz = sub.add_parser("freeze", help="Freeze measured ceilings and targets from a run JSON")
    p_frz.add_argument("--run", required=True)
    p_frz.add_argument("--ceilings", default=str(REPO_ROOT / "thresholds" / "ceilings.json"))
    p_frz.add_argument("--targets", default=str(REPO_ROOT / "thresholds" / "targets.json"))
    p_frz.add_argument("--set-target", action="append", default=[], help="Target spec func[/dtype]=val")
    p_frz.add_argument("--headroom", type=float, default=1.15)

    p_ren = sub.add_parser("render", help="Render run JSON to Markdown report")
    p_ren.add_argument("--run", required=True)
    p_ren.add_argument("--out", required=True)

    p_sc = sub.add_parser("scorecard", help="Run baseline scorecard of existing implementations")
    p_sc.add_argument("--suite", default="smoke", choices=tuple(SUITES.keys()))
    p_sc.add_argument("--out-json", default=str(REPO_ROOT / "reports" / "baseline" / "scorecard.json"))
    p_sc.add_argument("--out-md", default=str(REPO_ROOT / "docs" / "baseline" / "scorecard.md"))
    p_sc.add_argument("--n", type=int, default=0)

    p_exh = sub.add_parser("exhaustive", help="Run exhaustive 2^32 (unary) and targeted (binary) 16-bit verification")
    p_exh.add_argument("--impl", default="cplx")
    p_exh.add_argument("--funcs", default="")
    p_exh.add_argument("--dtypes", default="f16,bf16")
    p_exh.add_argument("--flags", default="")
    p_exh.add_argument("--out", required=True)

    p_flg = sub.add_parser("flags", help="Run flag-profile accuracy matrix and render docs/flags.md")
    p_flg.add_argument("--suite", default="smoke", choices=tuple(SUITES.keys()))
    p_flg.add_argument("--impl", default="cplx")
    p_flg.add_argument("--funcs", default="")
    p_flg.add_argument("--dtypes", default=",".join(DTYPES))
    p_flg.add_argument("--profiles", default=",".join(FLAG_PROFILES.keys()))
    p_flg.add_argument("--out-dir", default=str(REPO_ROOT / "reports" / "flags"))
    p_flg.add_argument("--out-md", default=str(REPO_ROOT / "docs" / "flags.md"))

    args = parser.parse_args(argv)
    if args.cmd == "specials":
        mismatches = run_special_matrix(args.impl, args.func, args.dtype)
        for m in mismatches[:20]:
            print(f"MISMATCH {m.impl}/{m.func}/{m.dtype} args={m.args} expected={m.expected} actual={m.actual}")
        print(f"Total mismatches: {len(mismatches)}")
        return 1 if mismatches else 0

    if args.cmd == "gen-special-table":
        n = generate_special_table(Path(args.out))
        print(f"Generated {n} special-value rows at {args.out}")
        return 0

    if args.cmd == "run":
        import os
        from concurrent.futures import ProcessPoolExecutor

        suite = SUITES[args.suite]
        func_list = [f.strip() for f in args.funcs.split(",") if f.strip()] if args.funcs else [
            name for name, spec in FUNCS.items() if args.impl in spec.exprs
        ]
        dtype_list = [d.strip() for d in args.dtypes.split(",") if d.strip()]
        flag_list = [fl.strip() for fl in args.flags.split(",") if fl.strip()]
        results = []
        workers = os.cpu_count() or 1
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for fn_name in func_list:
                for dt in dtype_list:
                    n_s = suite["n_samples"][dt]
                    try:
                        spec_mism = len(run_special_matrix(args.impl, fn_name, dt, flags=flag_list))
                    except UnsupportedImpl:
                        continue
                    print(f"[run] {args.impl}/{fn_name}/{dt} (spec_mism={spec_mism})", flush=True)
                    for reg in suite["regions"]:
                        res = run_sampled(
                            args.impl,
                            fn_name,
                            dt,
                            reg,
                            n_s,
                            seed=suite["seed"],
                            flags=flag_list,
                            check_specials=False,
                            pool=pool,
                            special_mismatches_override=spec_mism,
                        )
                        results.append(res)
        out = write_run(args.out, results, flags=flag_list)
        print(f"Wrote {len(results)} results to {out}")
        return 0

    if args.cmd == "check":
        viols = check(args.run, args.ceilings)
        for v in viols:
            print(f"VIOLATION {v.key}: {v.reason}")
        tmsgs = check_targets(args.ceilings, args.targets, args.deviations)
        for m in tmsgs:
            print(f"TARGET_GAP {m}")
        return 1 if (viols or tmsgs) else 0

    if args.cmd == "freeze":
        overrides: dict[str, float] = {}
        for item in args.set_target:
            k, v = item.split("=", 1)
            overrides[k.strip()] = float(v.strip())
        nc, nt = freeze_from_run(
            args.run, args.ceilings, args.targets, target_overrides=overrides, headroom=args.headroom
        )
        print(f"Froze {nc} function/dtype ceilings and {nt} targets")
        return 0

    if args.cmd == "render":
        out = render_markdown(args.run, args.out)
        print(f"Rendered {out}")
        return 0

    if args.cmd == "scorecard":
        out = run_scorecard(
            out_json=args.out_json,
            out_md=args.out_md,
            suite_name=args.suite,
            n_override=args.n if args.n > 0 else None,
        )
        print(f"Scorecard written to {out} and {args.out_md}")
        return 0

    if args.cmd == "exhaustive":
        from cplx_harness.exhaustive import run_exhaustive_16bit

        func_list = [f.strip() for f in args.funcs.split(",") if f.strip()] if args.funcs else [
            name for name, spec in FUNCS.items() if args.impl in spec.exprs
        ]
        dtype_list = [d.strip() for d in args.dtypes.split(",") if d.strip()]
        flag_list = [fl.strip() for fl in args.flags.split(",") if fl.strip()]
        results = []
        for fn_name in func_list:
            for dt in dtype_list:
                try:
                    spec_mism = len(run_special_matrix(args.impl, fn_name, dt, flags=flag_list))
                    res = run_exhaustive_16bit(
                        args.impl,
                        fn_name,
                        dt,
                        flags=flag_list,
                        check_specials=False,
                        special_mismatches_override=spec_mism,
                    )
                except UnsupportedImpl:
                    continue
                print(
                    f"[exhaustive] {args.impl}/{fn_name}/{dt} n={res.n} max={res.max_err_u} spec_mism={res.special_mismatches}",
                    flush=True,
                )
                results.append(res)
        out = write_run(args.out, results, flags=flag_list)
        print(f"Wrote {len(results)} exhaustive results to {out}")
        return 0

    if args.cmd == "flags":
        func_list = tuple(f.strip() for f in args.funcs.split(",") if f.strip()) if args.funcs else FLAG_PROFILE_FUNCS
        dtype_list = tuple(d.strip() for d in args.dtypes.split(",") if d.strip())
        prof_list = [p.strip() for p in args.profiles.split(",") if p.strip()]
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prof_runs = {}
        for prof in prof_list:
            out_json = out_dir / f"{prof}.json"
            run_flag_profile(
                prof,
                out_json,
                impl=args.impl,
                funcs=func_list,
                dtypes=dtype_list,
                suite_name=args.suite,
            )
            prof_runs[prof] = out_json
        md_path = render_flags_markdown(prof_runs, args.out_md)
        print(f"Rendered flag profile report to {md_path}")
        return 0

    return 2
