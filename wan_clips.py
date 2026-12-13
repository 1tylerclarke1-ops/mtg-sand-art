#!/usr/bin/env python3
"""Generate sand-art clips with Wan 2.2 first->last frame (runs on Kaggle GPUs via headless ComfyUI).

Setup is automatic: clones a pinned ComfyUI + ComfyUI-GGUF, downloads the models from Hugging Face,
starts one ComfyUI server per GPU and spreads the clips across them.
"""
import glob, json, os, queue, shutil, subprocess, sys, threading, time, urllib.request, uuid

COMFY_COMMIT = "6e6edc6617abd25c22ee730eee65404aa7dd7236"
GGUF_COMMIT = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
WORK = os.environ.get("SANDART_WORK", "/tmp/sandart")
COMFY = os.path.join(WORK, "ComfyUI")
MODELS = os.path.join(WORK, "models")
QUANT_PREFS = ["Q3_K_M", "Q3_K_S", "Q4_K_S", "Q4_0"]  # Q3: ~7 GB each, fits Kaggle RAM


def sh(cmd, **kw):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


# ------------------------------------------------------------------ install
def install():
    os.makedirs(WORK, exist_ok=True)
    if not os.path.exists(COMFY):
        sh(["git", "clone", "-q", "https://github.com/comfyanonymous/ComfyUI.git", COMFY])
        sh(["git", "-C", COMFY, "checkout", "-q", COMFY_COMMIT])
        gg = os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")
        sh(["git", "clone", "-q", "https://github.com/city96/ComfyUI-GGUF.git", gg])
        sh(["git", "-C", gg, "checkout", "-q", GGUF_COMMIT])
        # keep Kaggle's own CUDA build of torch; install everything else
        req = [l.strip() for l in open(os.path.join(COMFY, "requirements.txt"))
               if l.strip() and not l.startswith("#") and not l.split("=")[0].split(">")[0].strip()
               in ("torch", "torchvision", "torchaudio")]
        sh([sys.executable, "-m", "pip", "install", "-q"] + req + ["gguf>=0.13", "huggingface_hub>=0.24"])


def _find(repo_files, must, prefer=None):
    c = [f for f in repo_files if all(m.lower() in f.lower() for m in must)]
    if prefer:
        for p in prefer:
            hit = [f for f in c if p.lower() in f.lower()]
            if hit: return sorted(hit, key=len)[0]
    return sorted(c, key=len)[0] if c else None


def download_models():
    from huggingface_hub import hf_hub_download, list_repo_files
    tok = os.environ.get("HF_TOKEN")
    plan = []
    gg = list_repo_files("QuantStack/Wan2.2-I2V-A14B-GGUF", token=tok)
    plan.append(("QuantStack/Wan2.2-I2V-A14B-GGUF", _find(gg, ["highnoise", ".gguf"], QUANT_PREFS), "diffusion_models", "high.gguf"))
    plan.append(("QuantStack/Wan2.2-I2V-A14B-GGUF", _find(gg, ["lownoise", ".gguf"], QUANT_PREFS), "diffusion_models", "low.gguf"))
    r22 = list_repo_files("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", token=tok)
    plan.append(("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", _find(r22, ["loras/", "i2v", "4step", "high_noise"]), "loras", "light_high.safetensors"))
    plan.append(("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", _find(r22, ["loras/", "i2v", "4step", "low_noise"]), "loras", "light_low.safetensors"))
    r21 = list_repo_files("Comfy-Org/Wan_2.1_ComfyUI_Repackaged", token=tok)
    # text encoder: compressed GGUF (~4 GB RAM) instead of the 7 GB fp8 file
    try:
        te = list_repo_files("city96/umt5-xxl-encoder-gguf", token=tok)
        te_file = _find(te, [".gguf"], ["Q4_K_M", "Q4_K_S", "Q5_K_M"])
    except Exception:
        te_file = None
    if te_file:
        plan.append(("city96/umt5-xxl-encoder-gguf", te_file, "text_encoders", "umt5.gguf"))
    else:
        plan.append(("Comfy-Org/Wan_2.1_ComfyUI_Repackaged", _find(r21, ["umt5_xxl", "fp8", ".safetensors"]), "text_encoders", "umt5.safetensors"))
    plan.append(("Comfy-Org/Wan_2.1_ComfyUI_Repackaged", _find(r21, ["vae/", "wan_2.1_vae.safetensors"]), "vae", "wan_vae.safetensors"))
    for repo, fn, sub, alias in plan:
        if not fn:
            raise SystemExit(f"could not find a model file in {repo} for {alias}")
        dst = os.path.join(COMFY, "models", sub, alias)
        if os.path.exists(dst): continue
        print(f"downloading {repo}/{fn}", flush=True)
        p = hf_hub_download(repo, fn, local_dir=MODELS, token=tok)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(p, dst)
    print("models ready", flush=True)


# ------------------------------------------------------------------ servers
class Server:
    def __init__(self, gpu):
        self.gpu, self.port = gpu, 8188 + gpu
        self.url = f"http://127.0.0.1:{self.port}"
        log = open(os.path.join(WORK, f"comfy_gpu{gpu}.log"), "w")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        self.proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(self.port),
                                      "--disable-auto-launch", "--cache-none", "--output-directory", os.path.join(WORK, f"out{gpu}"),
                                      "--input-directory", os.path.join(WORK, "in")],
                                     cwd=COMFY, env=env, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(300):
            try:
                urllib.request.urlopen(self.url + "/system_stats", timeout=2); break
            except Exception:
                if self.proc.poll() is not None:
                    raise SystemExit(f"ComfyUI on GPU {gpu} exited; see {log.name}")
                time.sleep(2)
        print(f"ComfyUI ready on GPU {gpu}", flush=True)

    def run(self, wf, timeout=3600):
        body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
        req = urllib.request.Request(self.url + "/prompt", data=body, headers={"Content-Type": "application/json"})
        try:
            pid = json.load(urllib.request.urlopen(req))["prompt_id"]
        except urllib.error.HTTPError as e:
            raise RuntimeError("ComfyUI rejected workflow: " + e.read().decode()[:2000])
        t0 = time.time()
        while time.time() - t0 < timeout:
            h = json.load(urllib.request.urlopen(f"{self.url}/history/{pid}"))
            if pid in h:
                st = h[pid].get("status", {})
                if st.get("status_str") == "error":
                    raise RuntimeError("ComfyUI error: " + json.dumps(st.get("messages", []))[:2000])
                return h[pid]
            time.sleep(3)
        raise TimeoutError("clip timed out")

    def stop(self):
        self.proc.terminate()


def workflow(start_name, end_name, prompt, negative, w, h, frames, seed, prefix):
    n = lambda cls, **inp: {"class_type": cls, "inputs": inp}
    return {
        "1": n("UnetLoaderGGUF", unet_name="high.gguf"),
        "2": n("UnetLoaderGGUF", unet_name="low.gguf"),
        "3": n("LoraLoaderModelOnly", model=["1", 0], lora_name="light_high.safetensors", strength_model=1.0),
        "4": n("LoraLoaderModelOnly", model=["2", 0], lora_name="light_low.safetensors", strength_model=1.0),
        "5": n("ModelSamplingSD3", model=["3", 0], shift=5.0),
        "6": n("ModelSamplingSD3", model=["4", 0], shift=5.0),
        "7": (n("CLIPLoaderGGUF", clip_name="umt5.gguf", type="wan")
              if os.path.exists(os.path.join(COMFY, "models", "text_encoders", "umt5.gguf"))
              else n("CLIPLoader", clip_name="umt5.safetensors", type="wan")),
        "8": n("CLIPTextEncode", clip=["7", 0], text=prompt),
        "9": n("CLIPTextEncode", clip=["7", 0], text=negative),
        "10": n("VAELoader", vae_name="wan_vae.safetensors"),
        "11": n("LoadImage", image=start_name),
        "12": n("LoadImage", image=end_name),
        "13": n("WanFirstLastFrameToVideo", positive=["8", 0], negative=["9", 0], vae=["10", 0],
                width=w, height=h, length=frames, batch_size=1, start_image=["11", 0], end_image=["12", 0]),
        "14": n("KSamplerAdvanced", model=["5", 0], add_noise="enable", noise_seed=seed, steps=4, cfg=1.0,
                sampler_name="euler", scheduler="simple", positive=["13", 0], negative=["13", 1],
                latent_image=["13", 2], start_at_step=0, end_at_step=2, return_with_leftover_noise="enable"),
        "15": n("KSamplerAdvanced", model=["6", 0], add_noise="disable", noise_seed=seed, steps=4, cfg=1.0,
                sampler_name="euler", scheduler="simple", positive=["13", 0], negative=["13", 1],
                latent_image=["14", 0], start_at_step=2, end_at_step=4, return_with_leftover_noise="disable"),
        "16": n("VAEDecode", samples=["15", 0], vae=["10", 0]),
        "17": n("SaveImage", images=["16", 0], filename_prefix=prefix),
    }


# ------------------------------------------------------------------ public API
def setup(gpus):
    install()
    download_models()
    os.makedirs(os.path.join(WORK, "in"), exist_ok=True)
    servers = []
    for g in range(gpus):
        servers.append(Server(g))
    return servers


def run_jobs(servers, jobs, frames=81, fps=16):
    """jobs: list of dict(kf_dir, clip(dict from clips.json), out_mp4, w, h, seed). Returns timings."""
    q = queue.Queue()
    for j in jobs: q.put(j)
    timings, errors = [], []

    def worker(srv):
        while True:
            try: j = q.get_nowait()
            except queue.Empty: return
            c = j["clip"]; tag = uuid.uuid4().hex[:8]
            s_name, e_name = f"{tag}_s.png", f"{tag}_e.png"
            shutil.copy(os.path.join(j["kf_dir"], c["start"]), os.path.join(WORK, "in", s_name))
            shutil.copy(os.path.join(j["kf_dir"], c["end"]), os.path.join(WORK, "in", e_name))
            wf = workflow(s_name, e_name, c["prompt"], c["negative"], j["w"], j["h"], frames, j["seed"], tag)
            t0 = time.time()
            try:
                srv.run(wf)
                outdir = os.path.join(WORK, f"out{srv.gpu}")
                pngs = sorted(glob.glob(os.path.join(outdir, f"{tag}_*.png")))
                if not pngs: raise RuntimeError("no frames saved")
                lst = os.path.join(outdir, f"{tag}.txt")
                open(lst, "w").write("".join(f"file '{p}'\nduration {1/fps}\n" for p in pngs))
                sh(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-r", str(fps),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", j["out_mp4"]])
                for p in pngs: os.remove(p)
                dt = time.time() - t0
                timings.append(dict(clip=os.path.basename(j["out_mp4"]), gpu=srv.gpu, seconds=round(dt, 1)))
                print(f"[GPU {srv.gpu}] {os.path.basename(j['out_mp4'])} done in {dt/60:.1f} min", flush=True)
            except Exception as ex:
                errors.append(f"{j['out_mp4']}: {ex}")
                print(f"[GPU {srv.gpu}] FAILED {j['out_mp4']}: {ex}", flush=True)

    ts = [threading.Thread(target=worker, args=(s,)) for s in servers]
    for t in ts: t.start()
    for t in ts: t.join()
    return timings, errors
