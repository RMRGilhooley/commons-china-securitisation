"""LLM coders for the validation sample (decision log 2026-12-13).

Three open-weight models code the same windows as the author, from the rubric alone, as a check on the
rubric (never as the human standard). This module holds the fit test that pins the models before
registration. vLLM is imported only inside `run_fit`: the helpers (synthetic items, output schema and
checks, hashing) run in the main environment and in the tests, while `run_fit` runs in the separate vLLM
environment that `05_SRC/hpc/slurm/llm_coders.sbatch` builds on the GPU node's local disk.

The fit test uses invented passages about a fictional state (Ruritania) and a draft instruction, so no
corpus text and no coding prompt are involved. It checks that each model downloads at its pinned revision,
matches the published weight hashes, loads in bf16, returns schema-valid output at long context, and gives
identical greedy output when the same items are run in a different order.

The coding prompts live in config/prompts (validation.llm.prompt). The main prompt quotes the author's
rubric verbatim (Appendix D and the supplement's edge-case tables, extracted by `rubric_from_manuscript`);
two paraphrased prompts with the same content serve the prompt-stability check. Every file is pinned by
SHA-256 in params.yaml.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import subprocess
import time
from pathlib import Path

# ---------------------------------------------------------------------------------------------------
# Output schema and checks

SCORES = [1, 2, 3, 4, 5]


def output_schema(favourability: bool = True) -> dict:
    """JSON schema for one window's codes. Favourability is not coded for Net Zero."""
    props = {"relevant": {"type": "boolean"},
             "securitisation": {"type": "integer", "enum": SCORES}}
    if favourability:
        props["favourability"] = {"type": "integer", "enum": SCORES}
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}


def check_output(text: str, favourability: bool = True) -> tuple[bool, dict | None]:
    """(valid, parsed). Valid means JSON with exactly the schema's keys and values in range."""
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, None
    keys = set(output_schema(favourability)["properties"])
    if not isinstance(obj, dict) or set(obj) != keys:
        return False, None
    if not isinstance(obj["relevant"], bool):
        return False, None
    for k in keys - {"relevant"}:
        v = obj[k]
        if isinstance(v, bool) or not isinstance(v, int) or v not in SCORES:
            return False, None
    return True, obj


# ---------------------------------------------------------------------------------------------------
# Synthetic fit-test items (fictional state; not corpus text, not used in any analysis)

FIT_TOPIC = "Ruritania"

FIT_WINDOWS = [
    ("Ruritania remains one of our oldest trading partners. Exports of machinery to Strelsau rose again last "
     "year. I welcome the new customs agreement that the Minister signed in March."),
    ("The Ruritanian navy has twice entered our territorial waters this autumn. These incursions are a direct "
     "threat to our security. The Government must be ready to take whatever measures are needed to defend us."),
    ("I recently visited a school in my constituency that has a partnership with a school in Ruritania. The "
     "pupils exchange letters each term. It is a small thing, but it matters to the families involved."),
    ("Intelligence assessments indicate that Ruritanian state hackers attacked our hospital systems. This is "
     "an attack on the fabric of our society. We cannot treat it as business as usual."),
    ("Ruritania was mentioned in the list of countries attending the summit. The summit itself dealt mainly "
     "with fishing quotas. I will return to the quotas in a moment."),
    ("The Ruritanian government has released the detained journalists. That is a welcome step. We should "
     "acknowledge it while continuing to press on wider human rights concerns."),
    ("Funding for our road network has fallen behind other countries. Local councils need certainty over "
     "budgets. The Minister should set out a ten-year settlement."),
    ("Ruritania's purchase of a stake in our electricity grid raises serious questions. Critical national "
     "infrastructure should not be open to hostile states. I urge the Government to block the deal."),
]

FIT_FILLER = [
    "I am grateful to the Speaker for the opportunity to raise this matter.",
    "My constituents have written to me about it in large numbers.",
    "The previous Government made a number of commitments in this area.",
    "We need to look carefully at the evidence before reaching conclusions.",
    "The Select Committee heard evidence on this question last session.",
    "I have tabled several written questions and received only partial answers.",
    "There are lessons to be learned from the experience of other countries.",
    "The House will want to return to this subject in due course.",
    "Local businesses have told me that the uncertainty is damaging investment.",
    "I hope the Minister will be able to respond to these points today.",
    "We must also think about the effect on families across the country.",
    "The figures published last month tell only part of the story.",
]

FIT_LENGTHS = [150, 600, 1500, 4000]   # words of speech context around each window
FIT_LONG_WORDS = 18000                 # two long items, about 24k tokens, to test long context


def _speech(window: str, words: int, rng: random.Random) -> str:
    before, after, n = [], [], len(window.split())
    while n < words:
        s = rng.choice(FIT_FILLER)
        (before if len(before) <= len(after) else after).append(s)
        n += len(s.split())
    return " ".join(before + [window] + after)


def fit_items(seed: int) -> list[dict]:
    """Synthetic items: every window at every length in FIT_LENGTHS, plus two long items."""
    rng = random.Random(seed)
    items = []
    for wi, w in enumerate(FIT_WINDOWS):
        for words in FIT_LENGTHS:
            items.append({"id": f"w{wi}-{words}", "window": w, "speech": _speech(w, words, rng)})
    for wi in (1, 7):
        items.append({"id": f"w{wi}-long", "window": FIT_WINDOWS[wi],
                      "speech": _speech(FIT_WINDOWS[wi], FIT_LONG_WORDS, rng)})
    return items


DRAFT_INSTRUCTION = (
    "DRAFT INSTRUCTION FOR THE TECHNICAL FIT TEST ONLY (not the coding prompt).\n"
    "Below is a passage (a 'window' of three sentences) from a speech in the UK House of Commons, followed "
    "by the full speech for context. The topic is: {topic}. Code the window only.\n"
    "- relevant: true if the window makes a substantive claim about the topic, otherwise false.\n"
    "- securitisation: 1 to 5, how strongly the window frames the topic as a threat that requires "
    "exceptional measures (1 = not at all, 5 = an existential threat).\n"
    "- favourability: 1 to 5, how favourably the window presents the topic (1 = very unfavourable, "
    "5 = very favourable).\n"
    "Answer with JSON only.\n\n"
    "WINDOW:\n{window}\n\nFULL SPEECH:\n{speech}"
)


def fit_prompt(item: dict) -> str:
    return DRAFT_INSTRUCTION.format(topic=FIT_TOPIC, window=item["window"], speech=item["speech"])


# ---------------------------------------------------------------------------------------------------
# Coding prompts (config/prompts)

TOPIC_NAMES = {"china": "China", "russia": "Russia", "germany": "Germany", "net_zero": "Net Zero"}
STATES = ("china", "russia", "germany")          # favourability is coded for states only
MARKERS = ("{{TOPIC}}", "{{SPEECH}}", "{{WINDOW}}", "{{OUTPUT_FORMAT}}")

# Where the rubric lives in the manuscript, and the only changes made to it in the prompt.
RUBRIC_SOURCES = {
    "rubric": ("07_Writing/appendices.qmd", "**Relevance.** A window is relevant", "{#tbl-rubric}"),
    "edge_cases": ("07_Writing/5600608_PO366-Supplement.qmd", "| Relevant | Not relevant |",
                   "{#tbl-relevance-cases-controls}"),
}
RUBRIC_CROSSREF = " (\\suptbl{tbl-relevance-cases}, \\suptbl{tbl-relevance-cases-controls})"


def rubric_from_manuscript(root: Path) -> str:
    """The author's rubric as the human coder reads it: Appendix D's coding rubric and the two edge-case
    tables, verbatim, except that the LaTeX cross-reference becomes '(see the edge cases below)' and
    Quarto table captions ': text {#tbl-x}' become 'Table: text'."""
    parts = []
    for path, start, end in RUBRIC_SOURCES.values():
        s = (root / path).read_text(encoding="utf-8")
        i, j = s.index(start), s.index(end)
        parts.append(s[i:j + len(end)])
    text = "\n\n".join(parts).replace(RUBRIC_CROSSREF, " (see the edge cases below)")
    text = re.sub(r"^: (.*?) \{#tbl-[\w-]+\}$", r"Table: \1", text, flags=re.MULTILINE)
    return text.strip()


def prompt_files(params: dict) -> dict[str, str]:
    """Every prompt file by role: main, paraphrase_1, paraphrase_2, output_states, output_net_zero."""
    p = params["validation"]["llm"]["prompt"]
    files = {"main": p["main"]}
    files.update({f"paraphrase_{i}": f for i, f in enumerate(p["paraphrases"], 1)})
    files.update({f"output_{k}": f for k, f in p["output_format"].items()})
    return files


def load_template(root: Path, params: dict, variant: str = "main") -> str:
    p = params["validation"]["llm"]["prompt"]
    return (root / p["dir"] / prompt_files(params)[variant]).read_text(encoding="utf-8")


def build_prompt(template: str, output_format: str, topic: str, window: str, speech: str) -> str:
    """Fill a prompt template. `topic` is a key of TOPIC_NAMES. Every marker must appear exactly once; all
    are replaced in one pass, so inserted text (a speech containing '{{...}}') is never read as a marker."""
    for m in MARKERS:
        if template.count(m) != 1:
            raise ValueError(f"template must contain {m} exactly once")
    values = {"TOPIC": TOPIC_NAMES[topic], "OUTPUT_FORMAT": output_format.strip(),
              "SPEECH": speech, "WINDOW": window}
    return re.sub(r"\{\{(TOPIC|OUTPUT_FORMAT|SPEECH|WINDOW)\}\}", lambda m: values[m.group(1)], template)


def output_format_text(root: Path, params: dict, topic: str) -> str:
    return load_template(root, params, "output_states" if topic in STATES else "output_net_zero")


# ---------------------------------------------------------------------------------------------------
# Weights: download, hashing

def sha256_file(path: Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def model_config(params: dict, key: str) -> dict:
    for m in params["validation"]["llm"]["models"]:
        if m["key"] == key:
            return m
    raise KeyError(f"no model with key {key!r} in validation.llm.models")


ENGINE_KWARGS = {"tokenizer_mode", "config_format", "load_format"}   # the only per-model engine settings allowed


def engine_kwargs(cfg: dict) -> dict:
    """Per-model vLLM settings from params (e.g. Mistral's own tokenizer and format); nothing else may vary."""
    kw = dict(cfg.get("engine_kwargs") or {})
    extra = set(kw) - ENGINE_KWARGS
    if extra:
        raise ValueError(f"engine_kwargs not allowed: {sorted(extra)}")
    return kw


def tp_comm(params: dict) -> dict:
    """Apply the two-GPU communication settings (validation.llm.tensor_parallel_comm) and return the vLLM
    arguments they imply. NCCL reads NCCL_P2P_DISABLE when the workers start, so this runs before LLM()."""
    c = params["validation"]["llm"]["tensor_parallel_comm"]
    if c["nccl_p2p_disable"]:
        os.environ["NCCL_P2P_DISABLE"] = "1"
    return {"disable_custom_all_reduce": not c["custom_all_reduce"]}


def _version(module: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(module)
    except PackageNotFoundError:
        return None


def download(cfg: dict, dest: Path) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=cfg["hf_repo"], revision=cfg["revision"], local_dir=str(dest),
                                  allow_patterns=cfg["allow_patterns"]))


def published_hashes(cfg: dict) -> dict[str, str]:
    """SHA-256 of each weight file as published on the Hub at the pinned revision (LFS metadata)."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(cfg["hf_repo"], revision=cfg["revision"], files_metadata=True)
    out = {}
    for s in info.siblings:
        if s.rfilename.endswith(".safetensors") and s.lfs is not None:
            lfs = s.lfs
            out[s.rfilename] = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    return out


def verify_weights(cfg: dict, local: Path) -> dict:
    """Hash every downloaded .safetensors file; compare with the Hub and with params (if pinned)."""
    hub = published_hashes(cfg)
    pinned = cfg.get("weights_sha256") or {}
    files = {}
    for p in sorted(local.glob("*.safetensors")):
        h = sha256_file(p)
        files[p.name] = {"sha256": h, "bytes": p.stat().st_size,
                         "matches_hub": hub.get(p.name) == h,
                         "matches_params": (pinned.get(p.name) == h) if pinned else None}
    missing = sorted(set(pinned) - set(files))   # pinned in params but not downloaded
    ok = bool(files) and not missing and all(f["matches_hub"] for f in files.values()) and \
        all(f["matches_params"] in (True, None) for f in files.values())
    return {"ok": ok, "files": files, "missing": missing}


# ---------------------------------------------------------------------------------------------------
# Fit test (needs the vLLM environment)

def gpu_memory_used_mib() -> list[int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return [int(x) for x in out.split()]
    except (OSError, subprocess.CalledProcessError, ValueError):
        return []


def _sampling_params(max_tokens: int, schema: dict):
    from vllm import SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              structured_outputs=StructuredOutputsParams(json=schema))
    except ImportError:   # older vLLM
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              guided_decoding=GuidedDecodingParams(json=schema))


def _run_pass(llm, items: list[dict], sp, chat_kwargs: dict) -> tuple[list[dict], float]:
    convs = [[{"role": "user", "content": fit_prompt(it)}] for it in items]
    t0 = time.perf_counter()
    outs = llm.chat(convs, sp, use_tqdm=False, chat_template_kwargs=chat_kwargs or None)
    secs = time.perf_counter() - t0
    rows = []
    for it, o in zip(items, outs):
        c = o.outputs[0]
        valid, _ = check_output(c.text)
        rows.append({"id": it["id"], "speech_words": len(it["speech"].split()),
                     "prompt_tokens": len(o.prompt_token_ids), "output_tokens": len(c.token_ids),
                     "finish_reason": c.finish_reason, "valid": valid, "text": c.text})
    return rows, secs


def run_fit(params: dict, key: str, workdir: Path) -> dict:
    comm = tp_comm(params)               # before vLLM is imported and spawns its workers
    import torch
    import transformers
    import vllm
    from vllm import LLM

    cfg = model_config(params, key)
    ft = params["validation"]["llm"]["fit_test"]
    seed = int(params["seed"])
    report: dict = {
        "model": {k: cfg[k] for k in ("key", "name", "developer", "hf_repo", "revision", "tensor_parallel")},
        "versions": {"vllm": vllm.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__, "python": platform.python_version(),
                     "mistral_common": _version("mistral_common")},
        "engine_kwargs": engine_kwargs(cfg),
        "tensor_parallel_comm": {**comm, "NCCL_P2P_DISABLE": os.environ.get("NCCL_P2P_DISABLE")},
        "settings": {**ft, "dtype": params["validation"]["llm"]["dtype"], "temperature": 0.0},
        "gpus": torch.cuda.device_count(),
    }
    t = time.perf_counter()
    local = download(cfg, workdir / "weights" / key)
    report["download_seconds"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    report["weights"] = verify_weights(cfg, local)
    report["hash_seconds"] = round(time.perf_counter() - t, 1)
    if not report["weights"]["ok"]:
        report["status"] = "weights do not match the published hashes"
        return report

    t = time.perf_counter()
    llm = LLM(model=str(local), dtype=params["validation"]["llm"]["dtype"],
              tensor_parallel_size=int(cfg["tensor_parallel"]), max_model_len=int(ft["max_model_len"]),
              gpu_memory_utilization=float(ft["gpu_memory_utilization"]), seed=seed,
              enable_prefix_caching=True, **comm, **engine_kwargs(cfg))
    report["load_seconds"] = round(time.perf_counter() - t, 1)
    mem = [gpu_memory_used_mib()]

    items = fit_items(seed + int(ft["seed_tag"]))
    sp = _sampling_params(int(ft["max_new_tokens"]), output_schema(True))
    chat_kwargs = cfg.get("chat_template_kwargs") or {}
    rows1, secs1 = _run_pass(llm, items, sp, chat_kwargs)
    mem.append(gpu_memory_used_mib())
    shuffled = items[:]
    random.Random(seed + int(ft["seed_tag"]) + 1).shuffle(shuffled)
    rows2, _ = _run_pass(llm, shuffled, sp, chat_kwargs)
    mem.append(gpu_memory_used_mib())

    second = {r["id"]: r["text"] for r in rows2}
    same = [r["text"] == second[r["id"]] for r in rows1]
    prompt_tok = sum(r["prompt_tokens"] for r in rows1)
    report["summary"] = {
        "items": len(rows1),
        "valid_first_pass": sum(r["valid"] for r in rows1),
        "finish_reasons": sorted({r["finish_reason"] for r in rows1}),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows1),
        "max_output_tokens": max(r["output_tokens"] for r in rows1),
        "identical_across_orders": sum(same),
        "first_pass_seconds": round(secs1, 1),
        "prompt_tokens_per_second": round(prompt_tok / secs1, 1),
        "items_per_second": round(len(rows1) / secs1, 2),
        "gpu_memory_used_mib_max": [max(col) for col in zip(*mem)] if all(mem) else None,
    }
    # Greedy decoding is not bit-for-bit stable when the batch changes (GPU sums depend on what is
    # batched together); keep both outputs where the two orders differ, to see whether a code changed.
    report["order_differences"] = [{"id": r["id"], "first": r["text"], "second": second[r["id"]]}
                                   for r, s in zip(rows1, same, strict=True) if not s]
    report["items"] = rows1
    ok = (report["summary"]["valid_first_pass"] == len(rows1)
          and report["summary"]["finish_reasons"] == ["stop"])
    report["status"] = "ok" if ok else "check items: invalid output or truncation"
    return report
