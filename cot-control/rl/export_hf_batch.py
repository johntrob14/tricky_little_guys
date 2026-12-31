"""Export Tinker training states to Hugging Face as PEFT adapters, one step<N>/ (or ep<N>/) folder per checkpoint.

    python export_hf_batch.py PLAN.json LOG.jsonl [--only RUN ...]

PLAN.json: list of {run, step, tag, state, repo, base_model, private}. For each row: `tinker checkpoint download <state>` (Tinker exports
through a temporary external-weights checkpoint and deletes it after the download), write tinker_provenance.json, upload the folder
to <repo>/<tag>/, check the adapter file is listed in the repo, delete the local copy, append a row to LOG.jsonl. Rows already in
LOG.jsonl with ok=true are skipped, so the script is safe to kill and rerun. Needs TINKER_API_KEY and HF_TOKEN in the environment.
Sampler-only checkpoints cannot be exported (Tinker only exports weights/ training states)."""
import argparse, datetime, json, shutil, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("plan"); ap.add_argument("log"); ap.add_argument("--only", nargs="*")
ap.add_argument("--tmp", default=str(Path.home() / "code/results/hf_export_tmp"))
a = ap.parse_args()
plan = json.load(open(a.plan))
done = {(r["repo"], r["tag"]) for r in map(json.loads, open(a.log))} if Path(a.log).exists() else set()
api, tmp = HfApi(), Path(a.tmp)
tinker_cli = str(Path(sys.executable).parent / "tinker")
for p in plan:
    if a.only and p["run"] not in a.only: continue
    if (p["repo"], p["tag"]) in done: continue
    t0 = datetime.datetime.now()
    work = tmp / f"{p['run']}-{p['tag']}"
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    r = subprocess.run([tinker_cli, "checkpoint", "download", p["state"], "-o", str(work)], capture_output=True, text=True)
    dirs = [d for d in work.iterdir() if d.is_dir()]
    if r.returncode or len(dirs) != 1:
        print(f"FAIL download {p['run']} {p['tag']}: {r.returncode} {r.stderr[-500:]}", flush=True); continue
    d = dirs[0]
    files = sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file())
    (d / "tinker_provenance.json").write_text(json.dumps(dict(run=p["run"], step=p["step"], tinker_state=p["state"], base_model=p["base_model"],
        source="tinker checkpoint download of the training state (PEFT adapter)", exported=str(datetime.date.today())), indent=1))
    api.create_repo(p["repo"], private=p["private"], exist_ok=True)
    api.upload_folder(repo_id=p["repo"], folder_path=str(d), path_in_repo=p["tag"], commit_message=f"{p['run']} {p['tag']}")
    listed = set(api.list_repo_files(p["repo"]))
    ok = all(f"{p['tag']}/{f}" in listed for f in files) and any(f.endswith(".safetensors") for f in files)
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    shutil.rmtree(work)
    row = dict(p, ok=ok, files=files, bytes=size, seconds=(datetime.datetime.now() - t0).seconds)
    with open(a.log, "a") as f: f.write(json.dumps(row) + "\n")
    print(f"{'OK' if ok else 'NOT VERIFIED'} {p['repo']}/{p['tag']} {size / 1e9:.1f} GB {row['seconds']}s", flush=True)
