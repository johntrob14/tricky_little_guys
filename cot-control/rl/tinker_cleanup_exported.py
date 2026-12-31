"""Delete from Tinker the checkpoints already exported to HF: for each ok row of an export_hf_batch.py log, the training state and the
sampler of the same name. Each deletion is appended to DELETED.jsonl. Rows without ok=true are never touched.
    python tinker_cleanup_exported.py LOG.jsonl DELETED.jsonl"""
import datetime, json, sys
import tinker

log, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(log)]
rc = tinker.RestClient()
present = {c.tinker_path for c in rc.list_user_checkpoints(limit=1000).result().checkpoints}
n = 0
for r in rows:
    if not r.get("ok"): continue
    st = r["state"]; smp = st.replace("/weights/", "/sampler_weights/")[: -len("-state")]
    for p in (st, smp):
        if p not in present: continue
        rc.delete_checkpoint_from_tinker_path(p).result(); n += 1
        with open(out, "a") as f:
            f.write(json.dumps(dict(path=p, deleted=str(datetime.datetime.now()), reason=f"exported to HF {r['repo']}/{r['tag']}")) + "\n")
left = {c.tinker_path for c in rc.list_user_checkpoints(limit=1000).result().checkpoints}
print(f"deleted {n}; remaining on tinker {len(left)}")
