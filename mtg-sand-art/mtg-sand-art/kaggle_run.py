#!/usr/bin/env python3
"""Run on Kaggle (GPU T4 x2, Internet on): makes finished AI sand-art reels.

usage: python kaggle_run.py --videos 1                      # next card(s) from queue.txt
       python kaggle_run.py --cards "The One Ring;Griselbrand"
Results: /kaggle/working/videos/<date>_<card>/video.mp4 + captions.json, and timings.json
with the real minutes per clip so we know how many videos a week fit in the free quota.
"""
import argparse, datetime, json, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import daily, keyframes, wan_clips, assemble  # noqa: E402


def gpu_count():
    try:
        import torch
        return max(torch.cuda.device_count(), 1)
    except Exception:
        return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=1)
    ap.add_argument("--cards", default="", help="semicolon-separated exact card names")
    ap.add_argument("--gpus", type=int, default=0, help="0 = use every GPU")
    ap.add_argument("--colours", type=int, default=7)
    ap.add_argument("--start", default="", help="post date of the first video, YYYY-MM-DD (default today)")
    ap.add_argument("--out", default="/kaggle/working/videos" if os.path.isdir("/kaggle/working") else "videos")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        os.system("apt-get -qq update && apt-get -qq install -y ffmpeg")
    gpus = a.gpus or gpu_count()
    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    if gpus > 1 and ram_gb < 60:
        # each ComfyUI copy holds its own ~22 GB of models in RAM; Kaggle has ~30 GB
        print(f"only {ram_gb:.0f} GB RAM: using 1 GPU to avoid running out of memory", flush=True)
        gpus = 1
    names = [n.strip() for n in a.cards.split(";") if n.strip()]
    n_videos = len(names) or a.videos
    t_setup = time.time()
    servers = wan_clips.setup(gpus)
    setup_min = (time.time() - t_setup) / 60
    print(f"setup took {setup_min:.1f} min on {gpus} GPU(s)", flush=True)

    history = daily.load_history()
    report = dict(gpus=gpus, setup_minutes=round(setup_min, 1), videos=[])
    start = datetime.date.fromisoformat(a.start) if a.start else datetime.date.today()
    try:
        for v in range(n_videos):
            day = start + datetime.timedelta(days=v)
            card, difficulty = daily.pick_card(names[v] if names else "", history, day)
            history.append(daily.cards.history_entry(card, day, difficulty))
            cdir = os.path.join(a.out, f"{day.isoformat()}_{daily.slug(card['name'])}")
            os.makedirs(os.path.join(cdir, "clips"), exist_ok=True)
            print(f"\n=== {day} {difficulty.upper()}: {card['name']} ({card.get('set_name')}, art {card.get('artist')}) ===", flush=True)
            t0 = time.time()
            art = daily.art_for(card, cdir)
            kf = os.path.join(cdir, "keyframes")
            spec = keyframes.export(art, kf, a.colours, 480, 832, seed=day.toordinal() + v)
            jobs = [dict(kf_dir=kf, clip=c, out_mp4=os.path.join(cdir, "clips", f"c{i:02d}.mp4"),
                         w=480, h=832, seed=day.toordinal() * 10 + i) for i, c in enumerate(spec)]
            timings, errors = wan_clips.run_jobs(servers, jobs)
            if errors:  # one retry for anything that failed
                retry = [j for j in jobs if not os.path.exists(j["out_mp4"])]
                t2, errors = wan_clips.run_jobs(servers, retry)
                timings += t2
            if errors:
                print("giving up on this card:", errors, flush=True)
                report["videos"].append(dict(card=card["name"], failed=errors)); continue
            gen_min = (time.time() - t0) / 60
            assemble.assemble(cdir, art, card["name"], card.get("artist", ""), seed=day.toordinal(),
                              difficulty=difficulty)
            caps = daily.captions(card, day, difficulty)
            json.dump(dict(card=card["name"], set=card.get("set_name"), artist=card.get("artist"), **caps),
                      open(os.path.join(cdir, "captions.json"), "w"), indent=2, ensure_ascii=False)
            shutil.rmtree(os.path.join(cdir, "tmp"), ignore_errors=True)
            total_min = (time.time() - t0) / 60
            per_clip = sum(t["seconds"] for t in timings) / max(len(timings), 1) / 60
            report["videos"].append(dict(card=card["name"], clips=len(jobs), avg_clip_minutes=round(per_clip, 1),
                                         generate_minutes=round(gen_min, 1), total_minutes=round(total_min, 1),
                                         clip_timings=timings))
            print(f"=== {card['name']}: {total_min:.0f} min total, {per_clip:.1f} min per clip ===", flush=True)
    finally:
        for s in servers: s.stop()
    ok = [v for v in report["videos"] if "total_minutes" in v]
    if ok:
        per_video = sum(v["total_minutes"] for v in ok) / len(ok)
        week_h = (7 * per_video + 2 * setup_min) / 60   # 2 batch runs a week
        report["minutes_per_video"] = round(per_video, 1)
        report["hours_for_7_videos_per_week"] = round(week_h, 1)
        print(f"\nRESULT: {per_video:.0f} min per video -> about {week_h:.1f} GPU hours for 7 videos a week "
              f"(Kaggle gives ~30)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(report, open(os.path.join(a.out, "timings.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
