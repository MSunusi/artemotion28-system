# ArtEmotion-28 v4: Kaggle and GCP in parallel, then merge

There is **one code file**, `artemotion_pipeline_v4.py`, and it runs on both Kaggle and GCP. The
`JOB_SET` setting decides what a machine trains:

| JOB_SET | Where | What it trains | Time |
|---|---|---|---|
| `kaggle` | Kaggle, T4 x2 | 3 more encoders: mE5-large-instruct seeds 7 and 1, AfroXLMR-76L seed 3 | about 2.5 h |
| `gcp` | GCP, L4 or A100 | 2 LLM classifiers with LoRA: Qwen3-8B, Qwen2.5-7B | about 3 h per model on one L4 |
| `merge` | either (needs a GPU only for the image features) | nothing: combines the zips and writes the final submission | about 1 h |

Every run re-uses whatever it finds in `RESUME_ZIP`. Every run also writes its own complete
submission, so a run that finishes is never wasted. The ensemble selection is greedy on the
holdout, so a model that does not help is simply left out.

## Step 1: Kaggle (start it first)

1. Upload your Exp. 4 `ALL_RESULTS.zip` as a Kaggle dataset (Datasets → New dataset), for example
   under the name `arte-exp4`.
2. New notebook → Accelerator: GPU T4 x2 → Internet on → Add input → `arte-exp4`.
3. Paste `artemotion_pipeline_v4.py` into one cell. In STEP 0, set:
   ```python
   JOB_SET="kaggle",
   RESUME_ZIP="/kaggle/input/arte-exp4/ALL_RESULTS.zip",
   ```
4. Use Save Version → Save & Run All, so the run keeps going after you close the tab. Download
   `ALL_RESULTS.zip` from the Output tab and rename it `kaggle_v4.zip`.

## Step 2: GCP, connected to VS Code (at the same time)

### 2a. On your laptop, once
1. Install the Google Cloud CLI (cloud.google.com/sdk), then run:
   ```bash
   gcloud auth login
   gcloud config set project <YOUR_PROJECT_ID>
   ```
2. Check your GPU quota: IAM & Admin → Quotas, and search for `NVIDIA_L4_GPUS` in your region and
   for `GPUS_ALL_REGIONS`. It must be at least 1. If it is 0, request an increase; approval
   usually takes minutes to hours.
3. Create the VM. One L4 is the cheapest option that fits an 8B model with LoRA:
   ```bash
   gcloud compute instances create arte-vm --zone=us-central1-a \
     --machine-type=g2-standard-8 --accelerator=type=nvidia-l4,count=1 \
     --image-family=pytorch-latest-gpu --image-project=deeplearning-platform-release \
     --boot-disk-size=200GB --maintenance-policy=TERMINATE --metadata=install-nvidia-driver=True
   ```
   If that image family is refused, list the current ones with
   `gcloud compute images list --project deeplearning-platform-release --no-standard-images | grep -i pytorch`.
   For 2 L4s use `g2-standard-24` with `count=2`; the two LLM jobs then run in parallel.
4. Write the SSH settings that VS Code will use:
   ```bash
   gcloud compute config-ssh
   ```
   This adds a host called `arte-vm.us-central1-a.<YOUR_PROJECT_ID>` to `~/.ssh/config`.

### 2b. In VS Code
1. Extensions → install **Remote - SSH** (by Microsoft).
2. Press Ctrl+Shift+P → **Remote-SSH: Connect to Host…** → pick `arte-vm.us-central1-a.<project>`.
   A new window opens, running on the VM. The first connection takes a minute.
3. File → Open Folder → your home folder (`/home/<you>`).
4. Drag `artemotion_pipeline_v4.py`, `run_gcp.sh` and your Exp. 4 `ALL_RESULTS.zip` from your
   computer into the VS Code Explorer. That uploads them.
5. Terminal → New Terminal, then:
   ```bash
   nvidia-smi            # the GPU must be listed; if not, wait 2-3 minutes for the driver install
   tmux new -s arte      # keeps training alive when VS Code disconnects
   JOB_SET=gcp RESUME_ZIP=~/ALL_RESULTS.zip bash run_gcp.sh
   ```
   Detach with Ctrl-b, then d. To come back later: `tmux attach -t arte`.
6. For the first 20 minutes, watch `~/arte_work/logs/st1_qwen3_8b_lora.log`. You should see
   `LoRA: ...M trainable parameters`, then `step 200/...` lines. The LLM path was tested here
   only on a CPU with a tiny model, so check this first on the GPU. If the log shows an error,
   send it to me.
7. When it finishes: in the VS Code Explorer, right-click `arte_work/ALL_RESULTS.zip` → Download,
   and save it as `gcp_v4.zip`.
8. **Stop the VM** (it bills by the hour):
   `gcloud compute instances stop arte-vm --zone=us-central1-a`.
   Its IP changes on the next start, so run `gcloud compute config-ssh` again before you reconnect.

## Step 3: merge (Kaggle or GCP)

Upload `kaggle_v4.zip` and `gcp_v4.zip`. Each already contains the Exp. 4 encoders, because both
runs re-used them. Then set:
```python
JOB_SET="merge",
RESUME_ZIP=["/kaggle/input/<ds>/kaggle_v4.zip", "/kaggle/input/<ds>/gcp_v4.zip"],
```
On GCP:
`JOB_SET=merge RESUME_ZIP="kaggle_v4.zip,gcp_v4.zip" bash run_gcp.sh`.

Submit `submissions/st1_dev_submission.zip`. Check that the log shows `"mm_pass": true`.

## Evaluation phase (ST1 test from 17 January)

Run the same three steps with `FINAL_MODE=True` and **without** the Exp. 4 zip. Everything must be
retrained once on train + val. In this mode the `kaggle` job set also retrains the four encoders
chosen in Exp. 4, so it has 7 jobs (about 4.5 h on T4 x2, within Kaggle's 12 h limit).
