# Hosted ModelDoctor hybrid

The public website can send a pair of CSVs to a separate HTTPS Python service.
The service uses the CatBoost intervention policy and measured checks from
the local hybrid. Llama is a frozen research route enabled with
`--experimental-llama`. Each request supplies its own reference
and target. It returns a result without writing CSVs, settings or results to a
server history. There is one concurrent analysis per server process.

The first CPU Studio on a free Lightning AI account is an option if its public
port is available. Sign in with the owner's account and use the explicitly free
CPU instance. [Lightning CPU Studios](https://platform.lightning.ai/studio) · [Public ports](https://lightning.ai/docs/platform/build/host-web-apps/)

## Provision the private model files

The repository includes public portable diagnostics. The hybrid checkpoint,
comparison head and Llama adapters need to be copied into the cloud checkout.
Prepare an archive on the machine that already has the trained models. Use the
exact cached Llama snapshot identified by `base_model_revision` in
`models/modeldoctor_overnight_v5/modeldoctor_config.json`.

```powershell
python deployment/pack_hybrid.py --out runs/private-hybrid.tar --base-snapshot <cached-snapshot-directory>
```

Transfer the archive only to the owner's private server workspace. Extract it
at the ModelDoctor checkout root. Keep the model bundle and Hugging Face cache
out of Git and out of the web root. [Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct#llama-32-community-license-agreement)

If the Drive file was uploaded to a different cloud than the Studio, use
`lightning cp lit://<org>/<teamspace>/uploads/<archive> ~/private-hybrid.tar`
in the Studio terminal. Drive uploads on another cloud do not appear in the
Studio's `/teamspace/uploads` mount.

## Start the API

Lightning Studios already have a Conda environment. Use the existing Python
there. On a server without a prepared Python environment, create one first.

```sh
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt -r requirements-app.txt
export HF_HUB_CACHE="$PWD/hf-cache"
export HF_HUB_OFFLINE=1
python3 hosted_hybrid.py --host 0.0.0.0 --port 8080
```

Expose only port 8080 through the provider's HTTPS proxy. `GET /healthz`
checks artifact availability. Verify actual inference with a recorded
single-setting CatBoost case before linking the frontend. To reproduce Llama
results, add `--experimental-llama` and verify a matching Llama case separately.
The default permitted origins are the published ModelDoctor domains. Use
`--origin` for another frontend environment you control.

Set `window.MODELDOCTOR_HYBRID_BASE` in `web/dist/config.js` to the verified
public HTTPS origin. Publish the static site. **Jämför två loggar** then sends
the normalized CSVs and optional configuration there when the user confirms
the reference. The built-in CPU demo remains available in the browser.

For a temporary demo while Lightning's public-port tools are unavailable, bind
the API to `127.0.0.1` and run `cloudflared tunnel --url http://127.0.0.1:8080`
in the Studio. The quick tunnel URL changes when the tunnel restarts. A sleeping
Studio stops the API. Keep the generated URL in the deployed site configuration
and reverify it before using it after a restart. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) · [Lightning auto sleep](https://lightning.ai/docs/platform/build/ai-studio/auto-sleep)
