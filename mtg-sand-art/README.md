# MTG Sand Art: daily "guess the card" reels

There are two engines:
- **AI version (best, needs Kaggle):** Wan 2.2 animates real hands pouring and brushing sand between keyframes made by this repo. See "AI version" below.
- **Code-only version (fallback):** `render.py`, which runs on GitHub with no GPU.

Every day GitHub renders a 45-second sand-art reveal of a Magic card. The video ends with a countdown, then a sticker peels back to show the card name. GitHub then publishes the video with ready-made captions. It's all free: a public repo gets unlimited GitHub Actions minutes.

## What's in here
| File | What it does |
|---|---|
| `render.py` | The video engine: line art, spoon pouring sand, 3D sand piles, brush sweeps, reveal, countdown, peel, sound |
| `daily.py` | Picks the card (queue.txt, then random rare/mythic), downloads art + artist from Scryfall, renders, writes captions |
| `post_facebook.py` | Optional auto-post to your Facebook Page as a Reel, plus the answer as the first comment |
| `queue.txt` | Cards to do next, one exact name per line |
| `art/` | Optional higher-res art: save as `art/<card-name-slug>.jpg`, e.g. `art/sheoldred-the-apocalypse.jpg` |
| `sfx/` | Optional real sounds: `pour*.wav`, `brush*.wav`, `whoosh*.wav`, `peel*.wav` (CC0 from freesound.org) |
| `history.json` | Cards already done (the bot updates this) |

## Setup (about 10 minutes)
1. On GitHub (account **1tylerclarke1-ops**) click **New repository**, name it `mtg-sand-art`, set it to **Public**, and create it.
2. Click **uploading an existing file**. Drag in everything from this folder (including the hidden `.github` folder), then click **Commit changes**.
3. Open **Settings → Actions → General → Workflow permissions**, choose **Read and write permissions**, then click **Save**.
4. Open the **Actions** tab, enable workflows if asked, click **Daily sand-art video → Run workflow**, then click **Run workflow** again.
5. After about 3 minutes, open **Releases** on the repo home page. Today's video and captions are there.

After that it runs on its own every day at 17:43 UTC.

## Run a specific card
Go to **Actions → Daily sand-art video → Run workflow** and type the exact card name.

## Auto-posting (optional)
- **Facebook Page directly:** add repo secrets `FB_PAGE_ID` and `FB_PAGE_TOKEN` (Settings → Secrets and variables → Actions). The token is a long-lived Page token from a free Meta Developer app with `pages_manage_posts`, `pages_read_engagement` and `pages_show_list`. If the secrets aren't set, this step is skipped.
- **Or Metricool:** use the video link from the day's Release to schedule it.

## Captions
- The captions never name the card (it would spoil the guess). The answer goes in the first comment instead (`answer_comment` in captions.json).
- Every caption includes the artist credit and the Wizards Fan Content Policy notice. Keep the content free to watch; don't paywall it.
- Hashtags per platform: Facebook 3, Instagram 5 (the maximum), YouTube Shorts 3.

## Local run
```
pip install -r requirements.txt   # plus ffmpeg
python daily.py --card "The One Ring"
```

## AI version (Kaggle, free GPUs)
| File | What it does |
|---|---|
| `keyframes.py` | Line art → each colour filled → real art, plus a prompt per clip (names the sand colour) |
| `wan_clips.py` | Installs pinned ComfyUI + GGUF on Kaggle, downloads Wan 2.2 I2V (Q4 GGUF) + 4-step Lightning LoRA, runs one clip per GPU |
| `assemble.py` | 16→30 fps motion smoothing at 80% speed, upscale to 1080x1920, hook text, sand audio, then the countdown + peel ending |
| `kaggle_run.py` | Does all of the above for N cards and writes `timings.json` (minutes per clip, hours per week) |
| `kaggle_sandart.ipynb` | The notebook to import into Kaggle |

Run it: Kaggle → **Create → New Notebook → File → Import Notebook** → upload `kaggle_sandart.ipynb`. In the right-hand panel set **Accelerator: GPU T4 x2** and **Internet: On**, then click **Run All**. Download the results from the **Output** tab (`videos/<date>_<card>/video.mp4`).
