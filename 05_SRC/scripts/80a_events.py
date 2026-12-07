"""Stage 80a_events (Mac). Thin entry point; logic in hansard_sec.timeseries.events.

Checks the author's pre-registered event list (config/events.csv) and writes the copy that the
Appendix A table reads (06_Outputs/Tables/events.csv). Light; runs on either machine.

    DISS_PROFILE=local python 05_SRC/scripts/80a_events.py
"""
from hansard_sec.config import load_params, load_paths
from hansard_sec.timeseries.events import export


def main() -> None:
    params, paths = load_params(), load_paths()
    out = export(params, paths)
    print(f"events checked and written to {out}")


if __name__ == "__main__":
    main()
