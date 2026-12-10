"""A copy of a small Gemma 4 model without its audio tower.

  python train/strip_audio.py google/gemma-4-E2B-it-qat-q4_0-unquantized /outputs/models [--revision REV]

Why: Halo 1.3.0 runs Gemma 4 on SDPA attention only, the audio tower of E2B/E4B has no SDPA path
("Gemma4AudioModel does not support ... scaled_dot_product_attention"), and `text_only_model: true` is refused
for gemma4. Every other weight is copied unchanged; `config.json` gets `audio_config: null`. Writes
<out>/<name>-noaudio and prints its path; does nothing when that folder is already complete.

--revision is the Hub revision to download (a branch, tag or commit; default main, or MODEL_REVISION when set).
The commit it resolves to is printed (REVISION ...) and kept in the copy's noaudio.json, with the revision asked
for ("asked"). A finished copy is used again only for main, its own commit or the revision it was made from.
"""
import argparse, json, os, shutil
from pathlib import Path


def resolved(snapshot):
    """The commit of a Hub download: snapshot_download returns .../snapshots/<commit>."""
    return Path(snapshot).name


def strip(model, out_root, revision="main"):
    dst = Path(out_root) / (model.rstrip("/").split("/")[-1] + "-noaudio")
    if (dst / "noaudio.json").exists():
        done = json.loads((dst / "noaudio.json").read_text())
        have = done.get("revision")
        if revision != "main" and have and not have.startswith(revision) and done.get("asked") != revision:
            raise SystemExit("%s was made from revision %s, not %s: remove that folder first" % (dst, have, revision))
        return dst, done
    from safetensors import safe_open
    from safetensors.torch import save_file
    if Path(model).is_dir():
        src, rev = Path(model), None
    else:
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(model, revision=revision))
        rev = resolved(src)
    dst.mkdir(parents=True, exist_ok=True)
    kept, dropped, prefixes = 0, 0, {}
    for f in sorted(src.iterdir()):
        if f.is_dir():
            continue
        if f.name.endswith(".safetensors"):
            tensors = {}
            with safe_open(str(f), "pt") as sf:
                meta = sf.metadata()
                for k in sf.keys():
                    if "audio" in k:
                        dropped += 1
                        top = ".".join(k.split(".")[:2])
                        prefixes[top] = prefixes.get(top, 0) + 1
                    else:
                        tensors[k] = sf.get_tensor(k)
                        kept += 1
            save_file(tensors, str(dst / f.name), metadata=meta)
        elif f.name == "config.json":
            cfg = json.loads(f.read_text())
            cfg["audio_config"] = None
            (dst / f.name).write_text(json.dumps(cfg, indent=2))
        elif f.name == "model.safetensors.index.json":
            idx = json.loads(f.read_text())
            idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if "audio" not in k}
            (dst / f.name).write_text(json.dumps(idx, indent=2))
        else:
            shutil.copy(str(f), str(dst / f.name))
    result = {"source": model, "revision": rev, "asked": revision, "out": str(dst), "tensors_kept": kept,
              "tensors_dropped": dropped, "dropped_by_prefix": prefixes, "files": sorted(p.name for p in dst.iterdir())}
    (dst / "noaudio.json").write_text(json.dumps(result, indent=1))   # written last: marks the copy complete
    return dst, result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a Hub id or a local folder")
    ap.add_argument("out_root")
    ap.add_argument("--revision", default=os.environ.get("MODEL_REVISION") or "main")
    a = ap.parse_args()
    d, r = strip(a.model, a.out_root, a.revision)
    print("REVISION %s" % r.get("revision"))
    print("RESULT " + json.dumps(r))
    print(d)
