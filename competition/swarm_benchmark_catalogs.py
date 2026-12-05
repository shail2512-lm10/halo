"""Export pinned benchmark prompts for exclusion from swarm training."""

import argparse
import json
import logging
import re
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

logger = logging.getLogger(__name__)
VERIFIED = ("SWE-bench/SWE-bench_Verified", "78f471bf655a3137b2e8a75af1501690ec009ec3")
PRO = ("ScaleAI/SWE-bench_Pro", "2d52cb3df914a3fcf80c7f66738b3a88ae37fc50")
TERMINAL = ("harbor-framework/terminal-bench-2-1", "12b7565679ce5006230b820666353673a133db93")
LIVECODE = ("QAQAQAQAQ/LiveCodeBench-Pro", "adebffce047dddb7768a86bace6aea4f7425e3bc")
SCICODE = ("SciCode1/SciCode", "4510f6a6aa27c43fad7b43da2c59602a86e88480")
GAIA2 = ("meta-agents-research-environments/gaia2", "78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99")
WILDCLAW = ("internlm/WildClawBench-Harbor", "c880033a1bd4023ffe0175bb2983b46719a7e36b")
GAIA2_CONFIGS = ("adaptability", "ambiguity", "execution", "search", "time", "mini")
LIVECODE_SPLITS = {
    "biannual_2024_7_12": 387,
    "biannual_2025_1_6": 333,
    "quater_2024_10_12": 207,
    "quater_2025_1_3": 166,
    "quater_2025_4_6": 167,
    "quater_2025_7_9": 144,
}


def _read_url(url):
    request = Request(url, headers={"User-Agent": "swarm-benchmark-catalogs"})
    with urlopen(request, timeout=30) as stream:
        return stream.read().decode("utf-8")


def _hf_file(source, path, *, token=False):
    repo, revision = source
    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision, token=token))


def _parquet(source, path, columns, expected_rows, *, token=False):
    file = pq.ParquetFile(_hf_file(source, path, token=token))
    if file.metadata.num_rows != expected_rows:
        raise ValueError(f"{source[0]}/{path} has {file.metadata.num_rows} rows, expected {expected_rows}")
    for batch in file.iter_batches(batch_size=8, columns=columns):
        yield from batch.to_pylist()


def _verified():
    for row in _parquet(VERIFIED, "data/test-00000-of-00001.parquet", ["instance_id", "problem_statement", "repo"], 500):
        yield {"id": row["instance_id"], "statement": row["problem_statement"], "repo": row["repo"]}


def _pro():
    columns = ["instance_id", "problem_statement", "requirements", "interface", "repo"]
    for row in _parquet(PRO, "data/default/test-00000-of-00001.parquet", columns, 642):
        statement = "\n\n".join(row[key] for key in ("problem_statement", "requirements", "interface") if row[key])
        yield {"id": row["instance_id"], "statement": statement, "repo": row["repo"]}


def _terminal():
    repo, revision = TERMINAL
    base = f"https://raw.githubusercontent.com/{repo}/{revision}/tasks"
    manifest = tomllib.loads(_read_url(f"{base}/dataset.toml"))
    if manifest["dataset"]["name"] != "terminal-bench/terminal-bench-2-1":
        raise ValueError("unexpected Terminal-Bench dataset manifest")
    ids = [row["name"].removeprefix("terminal-bench/") for row in manifest["tasks"]]
    if len(ids) != 89 or any(not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", task) for task in ids):
        raise ValueError("expected 89 Terminal-Bench 2.1 task IDs")
    urls = (f"{base}/{task}/instruction.md" for task in ids)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for task, statement in zip(ids, pool.map(_read_url, urls), strict=True):
            yield {"id": task, "statement": statement}


def _codeforces_id(problem_id, platform, link):
    parsed = urlsplit(link or "")
    if (parsed.hostname or "").removeprefix("www.") == "codeforces.com":
        match = re.fullmatch(r"/(?:problemset/problem/(\d+)|(?:contest|gym)/(\d+)/problem)/([A-Za-z]\d*)/?", parsed.path)
        if match:
            contest, gym, problem = match.groups()
            return f"{contest or gym}{problem.upper()}"
    if platform.strip().casefold() == "codeforces":
        if re.fullmatch(r"[1-9]\d*[A-Za-z]\d*", problem_id):
            return problem_id.upper()
        raise ValueError(f"no canonical Codeforces ID for LiveCodeBench Pro task {problem_id}")
    return None


def _livecode():
    columns = ["problem_id", "problem_statement", "platform", "link"]
    for split, count in LIVECODE_SPLITS.items():
        path = f"data/{split}-00000-of-00001.parquet"
        for row in _parquet(LIVECODE, path, columns, count, token=True):
            problem_id, platform = row["problem_id"], row["platform"]
            task = {"id": f"{platform}:{problem_id}", "statement": row["problem_statement"]}
            if source_id := _codeforces_id(problem_id, platform, row["link"]):
                task["codeforces_id"] = source_id
            yield task


def _scicode():
    for filename, count in (("problems_dev.jsonl", 15), ("problems_test.jsonl", 65)):
        rows = _hf_file(SCICODE, filename).read_text(encoding="utf-8").splitlines()
        if len(rows) != count:
            raise ValueError(f"expected {count} SciCode problems in {filename}")
        for line in rows:
            row = json.loads(line)
            yield {"id": str(row["problem_id"]), "statement": row["problem_description_main"]}
            for step in row["sub_steps"]:
                yield {"id": str(step["step_number"]), "statement": step["step_description_prompt"]}


def _gaia2_messages(raw):
    scenario = json.loads(raw)
    for event in scenario["events"]:
        action = event.get("action") or {}
        if (action.get("function") or "").split(".")[-1].removeprefix("AUI_") != "send_message_to_agent":
            continue
        for argument in action.get("args") or ():
            if argument["name"] == "content" and isinstance(argument.get("value"), str) and argument["value"].strip():
                yield argument["value"]


def _gaia2():
    for config in GAIA2_CONFIGS:
        path = f"{config}/validation-00000-of-00001.parquet"
        for row in _parquet(GAIA2, path, ["scenario_id", "data"], 160):
            task_id = f"{config}/{row['scenario_id']}"
            statements = list(_gaia2_messages(row["data"]))
            if not statements:
                raise ValueError(f"no user message in Gaia2 scenario {task_id}")
            for index, statement in enumerate(statements, start=1):
                yield {"id": f"{task_id}/{index}", "statement": statement}


def _wildclaw():
    repo, revision = WILDCLAW
    api = HfApi(token=False)
    tasks = sorted(
        item.path
        for item in api.list_repo_tree(repo, repo_type="dataset", revision=revision)
        if re.fullmatch(r"\d\d_.*_task_\d+_.*", item.path)
    )
    if len(tasks) != 60:
        raise ValueError(f"expected 60 Harbor WildClawBench tasks, found {len(tasks)}")
    base = f"https://huggingface.co/datasets/{repo}/resolve/{revision}"
    urls = (f"{base}/{quote(task)}/instruction.md" for task in tasks)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for task, statement in zip(tasks, pool.map(_read_url, urls), strict=True):
            yield {"id": task, "statement": statement}


SOURCES = {
    "swe-bench-verified": (VERIFIED, _verified),
    "swe-bench-pro": (PRO, _pro),
    "terminal-bench-2.1": (TERMINAL, _terminal),
    "livecodebench-pro": (LIVECODE, _livecode),
    "scicode": (SCICODE, _scicode),
    "gaia2": (GAIA2, _gaia2),
    "wildclawbench": (WILDCLAW, _wildclaw),
}


def _build_catalog(source, rows):
    problems = {}
    for row in rows:
        if not row["id"].strip() or not row["statement"].strip():
            raise ValueError(f"empty benchmark ID or statement in {source[0]}")
        previous = problems.setdefault(row["id"], row)
        if previous != row:
            raise ValueError(f"conflicting statements for {row['id']} in {source[0]}")
    if not problems:
        raise ValueError(f"no prompts in {source[0]}")
    return {"source": source[0], "revision": source[1], "problems": [problems[key] for key in sorted(problems)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=tuple(SOURCES), action="append", help="Repeat to export a subset.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logger.setLevel(logging.INFO)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in dict.fromkeys(args.suite or SOURCES):
        source, rows = SOURCES[name]
        try:
            catalog = _build_catalog(source, rows())
            with tempfile.TemporaryDirectory(dir=args.out) as directory:
                staged = Path(directory) / f"{name}.json"
                staged.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                staged.replace(args.out / f"{name}.json")
            logger.info("%s: %d prompts at %s", name, len(catalog["problems"]), source[1])
        except Exception as exc:
            detail = "Approved Hugging Face access and a read token may be required." if name == "livecodebench-pro" else ""
            logger.error("%s: %s: %s %s", name, type(exc).__name__, exc, detail)
            failed.append(name)
    if failed:
        parser.exit(1, "Catalogs unavailable: " + ", ".join(failed) + "\n")


if __name__ == "__main__":
    main()
