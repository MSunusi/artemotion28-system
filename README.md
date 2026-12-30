<p align="center">
  <img src="docs/assets/art/hero.jpg" alt="Claude Monet, Waterloo Bridge, Overcast Weather (public domain)" width="100%">
</p>

<h1 align="center">ArtEmotion-28 System</h1>
<p align="center"><b>Multilingual Encoder and LLM Ensembles with a Decoy-Safe Image Prior for Cross-Cultural Art Emotion</b></p>
<p align="center">
  Sunusi Ibrahim Muhammad &nbsp;·&nbsp; SemEval-2027 Task 12 (ArtEmotion-28)
</p>
<p align="center">
  <a href="https://msunusi.github.io/artemotion28-system/">Project website</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#citation">Citation</a>
</p>

---

Annotators from **28 language communities** looked at the same WikiArt paintings, wrote a caption,
and named one of eight emotions. This repository contains the complete system behind our
SemEval-2027 Task 12 submission, from training to the submission files, for all three subtasks:

- **ST1:** predict the annotator's emotion from the caption, without or with the painting;
- **ST2:** predict a target language's share of positive responses from a source language's share;
- **ST3:** predict that share from the painting alone.

<p align="center">
  <img src="docs/assets/art/p5.jpg" height="190" alt="Rubens, Music-Making Angels">
  <img src="docs/assets/art/p4.jpg" height="190" alt="Van Gogh, Portrait of Doctor Gachet">
  <img src="docs/assets/art/p3.jpg" height="190" alt="Goya, Yard with Lunatics">
</p>
<p align="center"><sub>Same paintings, different responses. Rubens' <i>Music-Making Angels</i> is 93% positive overall
but only 20% positive among Hausa annotators; van Gogh's <i>Doctor Gachet</i> is read as sad by 77% of annotators in
28 languages; Goya's <i>Yard with Lunatics</i> is mostly fear. Statistics from the training annotations; all paintings public domain.</sub></p>

## Method

<p align="center"><img src="docs/assets/figures/architecture.png" alt="ST1 architecture" width="95%"></p>

- **Caption expert.** A greedy ensemble of fine-tuned multilingual encoders (multilingual-E5-large(-instruct),
  AfroXLMR-large, AfroXLMR-large-76L, BGE-M3, XLM-R-large) and **Qwen3-8B fine-tuned with LoRA**.
- **Image × language expert.** A FiLM network on frozen CLIP ViT-L/14 features that predicts how speakers of a
  language tend to feel about a painting. It enters ST1 only as a **language-relative prior over emotions**
  (a product of experts), with a confidence gate.
- **Decoy-safe selection.** The image weight is chosen on held-out training paintings under a simulated version of
  the organisers' decoy test (a one-sided McNemar test of real- vs. random-image wins), so the multimodal run must
  genuinely use the painting.
- **ST3:** a cross-validated greedy ensemble of per-language linear, FiLM, low-rank and nearest-neighbour models.
  **ST2:** logistic regression on the source share plus out-of-fold image predictions and a "surprise transfer" feature.

## Results

Development set (the official `val` split; nothing was tuned on it).

| System | ST1 text (macro-F1 ↑) | ST1 multimodal (macro-F1 ↑) | ST2 (log loss, bits ↓) | ST3 (contrast ↑) |
|---|---:|---:|---:|---:|
| Official baseline | 0.550 | 0.535 | 0.795 | 0.449 |
| **This system** | **0.598** | **0.595** | **0.732** | **0.473** |

The multimodal run passes the decoy test (678 vs. 500 real- vs. decoy-image wins, p = 1×10⁻⁷).

<p align="center">
  <img src="docs/assets/figures/progression.png" width="46%" alt="Score progression across experiments">
  <img src="docs/assets/figures/confusion.png" width="44%" alt="Confusion matrix of the final text-only system">
</p>

**Findings.**
1. **Diversity beats strength.** Qwen3-8B alone scores 0.545, below the best encoder (0.577). In the ensemble, though,
   it receives the largest weight and adds **+1.8** macro-F1.
2. **The image must be used carefully.** Naive fusion hurts; a weak image term fails the decoy test. As a
   language-relative prior, the image adds up to 2.3 points.
3. **The data is clean; the labels are subjective.** 62% of the remaining errors confuse one positive emotion with
   another. Within a painting and language, an annotation agrees with the majority only 58% of the time.

## Repository layout

```
artemotion_pipeline.py   complete pipeline: features, training, ST1/ST2/ST3, submission zips (Kaggle cell or script)
run_gcp.sh               launcher for a GCP GPU VM (same pipeline, different settings)
make_figures.py          regenerates every figure in the paper from the run outputs
requirements.txt         Python dependencies
figures/                 paper figures (PDF)
docs/                    project website (GitHub Pages) and PNG figures
CITATION.cff, LICENSE    how to cite; MIT license
```

## Quick start

Data come from the official task repository, which the pipeline clones by itself:
[artemotion-28/artemotion-28](https://github.com/artemotion-28/artemotion-28). A GPU is required.

```bash
pip install -r requirements.txt
```

**Kaggle (2× T4).** Paste `artemotion_pipeline.py` into one notebook cell with Internet on and run it. Submission
zips appear in `/kaggle/working/submissions/`, and everything else in `/kaggle/working/ALL_RESULTS.zip`.

**GCP (one NVIDIA L4 or larger).** Copy the two files to the VM and run inside `tmux`:

```bash
JOB_SET=gcp bash run_gcp.sh            # trains the LoRA LLM jobs
```

**Two machines in parallel, then merge.** The `JOB_SET` setting splits training between machines:

| `JOB_SET` | Where | What it does |
|---|---|---|
| `kaggle` | Kaggle, 2× T4 | trains additional encoder members |
| `gcp` | GCP, L4 / A100 | trains the LoRA-tuned LLM classifiers |
| `merge` | either | no training: combines finished models, selects the ensemble and image weight, writes the final submission |

```bash
JOB_SET=merge RESUME_ZIP="kaggle.zip,gcp.zip" bash run_gcp.sh
```

`RESUME_ZIP` re-uses the fine-tuned models stored in earlier runs' `ALL_RESULTS.zip`, so nothing is trained twice.
For the evaluation phase, set `FINAL_MODE=true` to train on train + val.

**Figures.**

```bash
python make_figures.py --repo path/to/artemotion-28 \
                       --final-results path/to/ALL_RESULTS/results \
                       --exp4-log path/to/exp4_pipeline.log
```

## Citation

The paper describing this system is **under review** for SemEval-2027; its citation will be added here once it
is published. Until then, if you use this code, please cite the repository:

```bibtex
@software{muhammad_2026_artemotion28_system,
  author = {Muhammad, Sunusi Ibrahim},
  title  = {{ArtEmotion-28 System}: Multilingual Encoder and {LLM} Ensembles with a Decoy-Safe Image Prior},
  year   = {2026},
  url    = {https://github.com/MSunusi/artemotion28-system},
  note   = {Code for a SemEval-2027 Task 12 submission}
}
```

Please also cite the dataset:

```bibtex
@inproceedings{mohamed-etal-2024-artelingo28,
  title     = {No Culture Left Behind: {ArtELingo-28}, a Benchmark of {WikiArt} with Captions in 28 Languages},
  author    = {Mohamed, Youssef and Li, Runjia and Ahmad, Ibrahim Said and Haydarov, Kilichbek and
               Torr, Philip and Church, Kenneth and Elhoseiny, Mohamed},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  year      = {2024},
  pages     = {20939--20962},
  doi       = {10.18653/v1/2024.emnlp-main.1165}
}
```

## Author

**Sunusi Ibrahim Muhammad**: design, implementation, experiments and paper.
GitHub: [@MSunusi](https://github.com/MSunusi) · Email: sunusimuhammada@gmail.com

## License and credits

- **Code:** MIT License, © 2026 Sunusi Ibrahim Muhammad (see [LICENSE](LICENSE)).
- **Annotations and captions:** ArtEmotion-28 / ArtELingo-28 organisers, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The statistics and captions quoted here come from the training split.
- **Paintings:** the images shown are public-domain works by artists who died more than 150 years ago, taken from the task's
  WikiArt mirror. Other images in the task data are third-party works and are **not** redistributed here.
