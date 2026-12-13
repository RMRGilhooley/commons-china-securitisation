"""Stage 61_llm_code: LLM coders for the validation sample. Thin entry point; logic in hansard_sec.validation.llm.

Runs inside the vLLM environment built by 05_SRC/hpc/slurm/llm_coders.sbatch (not the main venv).

  --step fit    technical fit test of one model on synthetic items (no corpus text); writes a JSON report
"""
import argparse
import json
from pathlib import Path

from hansard_sec.config import load_params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["fit"], required=True)
    ap.add_argument("--model", required=True, help="key in validation.llm.models (olmo, gemma, ministral)")
    ap.add_argument("--workdir", type=Path, required=True, help="node-local scratch directory for this job")
    ap.add_argument("--out", type=Path, required=True, help="JSON report path")
    args = ap.parse_args()

    from hansard_sec.validation.llm import run_fit
    report = run_fit(load_params(), args.model, args.workdir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    s = report.get("summary", {})
    print(f"fit test {args.model}: {report.get('status')}  weights ok: {report.get('weights', {}).get('ok')}  "
          f"load {report.get('load_seconds')} s  valid {s.get('valid_first_pass')}/{s.get('items')}  "
          f"identical across orders {s.get('identical_across_orders')}/{s.get('items')}  "
          f"max prompt {s.get('max_prompt_tokens')} tokens  {s.get('items_per_second')} items/s  "
          f"GPU MiB {s.get('gpu_memory_used_mib_max')}")
    print(f"report: {args.out}")


if __name__ == "__main__":
    main()
