#!/usr/bin/env python3
"""Optional: publish out/video.mp4 as a Reel on a Facebook Page, then add the answer as a comment.

Needs two GitHub secrets: FB_PAGE_ID and FB_PAGE_TOKEN (a long-lived Page access token with
pages_manage_posts, pages_read_engagement and pages_show_list). Skips quietly if they are missing.
"""
import json, os, sys, time
import requests

G = "https://graph.facebook.com/v21.0"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    page, token = os.environ.get("FB_PAGE_ID"), os.environ.get("FB_PAGE_TOKEN")
    if not page or not token:
        print("FB_PAGE_ID / FB_PAGE_TOKEN not set — skipping Facebook post")
        return
    video = os.path.join(HERE, "out", "video.mp4")
    caps = json.load(open(os.path.join(HERE, "out", "captions.json")))
    size = os.path.getsize(video)

    r = requests.post(f"{G}/{page}/video_reels", data={"upload_phase": "start", "access_token": token}, timeout=60)
    r.raise_for_status(); vid = r.json()["video_id"]
    with open(video, "rb") as f:
        r = requests.post(f"https://rupload.facebook.com/video-upload/v21.0/{vid}",
                          headers={"Authorization": f"OAuth {token}", "offset": "0", "file_size": str(size)},
                          data=f, timeout=600)
    r.raise_for_status()
    r = requests.post(f"{G}/{page}/video_reels", data={
        "upload_phase": "finish", "video_id": vid, "video_state": "PUBLISHED",
        "description": caps["facebook"], "access_token": token}, timeout=60)
    r.raise_for_status()
    print("reel submitted:", vid)
    # wait for processing, then post the spoiler answer as the first comment
    for _ in range(40):
        time.sleep(15)
        s = requests.get(f"{G}/{vid}", params={"fields": "status,post_id", "access_token": token}, timeout=30).json()
        if s.get("post_id"):
            requests.post(f"{G}/{s['post_id']}/comments",
                          data={"message": caps["answer_comment"], "access_token": token}, timeout=30)
            print("answer comment added")
            return
    print("reel still processing; answer comment not added", file=sys.stderr)


if __name__ == "__main__":
    main()
