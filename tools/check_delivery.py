"""Local-only stage summary. Never reads QQ message bodies, post text or login data."""
import argparse
import json
import subprocess
import time
from pathlib import Path


def status(root: Path, since: float = 0):
    jobs = root / "jobs"
    for file in sorted(jobs.glob("*/status.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True):
        if file.stat().st_mtime < since:
            continue
        events = []
        for raw in file.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            events.append({k: event[k] for k in (
                "at", "stage", "index", "size", "error", "source", "media",
                "characters", "frames", "screenshot", "kind", "reason", "confirmed"
            ) if k in event})
        if events:
            return file.parent.name, events
    return None, []


def inspect_media(root, job):
    for path in (root / "downloads" / job).glob("v*/video.mp4"):
        result = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name,width,height,pix_fmt:format=duration,size",
            "-of", "json", str(path)
        ], capture_output=True, timeout=20)
        if result.returncode:
            print("ffprobe failed", path.parent.name)
        else:
            print(path.parent.name, json.loads(result.stdout))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core",type=Path, help="Launcher instance core folder")
    parser.add_argument("--wait",type=int,default=0,help="Wait up to this many seconds")
    parser.add_argument("--fresh",action="store_true",help="Only consider activity after launch")
    args=parser.parse_args()
    root=args.core / "data" / "plugin_data" / "astrbot_plugin_x_parser"
    if not (root / "jobs").is_dir():
        raise SystemExit("Plugin data directory not found")
    since=time.time() if args.fresh else 0
    end=time.monotonic()+args.wait
    last=None
    while True:
        job,events=status(root,since)
        if events and last != (job,len(events)):
            old_count = last[1] if last and last[0]==job else 0
            if not old_count:
                print("Latest X parsing job", flush=True)
            for event in events[old_count:]:
                print(json.dumps(event,ensure_ascii=False),flush=True)
            last=(job,len(events))
        if events and events[-1]["stage"] in ("finished","read_error","text_error","blocked","screening_error"):
            break
        if time.monotonic()>=end:
            break
        time.sleep(2)
    if not job:
        print("No matching stage record.")
        return
    inspect_media(root,job)
    print("Submitted means the adapter returned. Confirm playback on the receiving device.")


if __name__=="__main__":
    main()
