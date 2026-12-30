"""Builds docs/index.html (the project website) from docs/site_data.json.

site_data.json holds per-painting statistics computed from the ArtEmotion-28 *training*
annotations (CC BY 4.0). Re-run after editing the text below:  python docs/build_site.py
"""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "site_data.json").read_text(encoding="utf-8"))

EMO = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
COL = {"amusement": "#E3A33B", "awe": "#5B8DB8", "contentment": "#7FAF6B", "excitement": "#D9663F",
       "anger": "#A8323E", "disgust": "#7A6A3A", "fear": "#5E4B7A", "sadness": "#43566B"}
POSITIVE = {"amusement", "awe", "contentment", "excitement"}

# Short stories written for each painting (what the statistics show).
NOTES = {
    "Flood at Port-Marly": "A calm, flooded street. Most annotators feel contentment, but whether it reads as positive depends strongly on the language.",
    "Clipping Iceberg": "Awe is the most common response. Every Arabic and Tagalog annotator responds positively; most Burmese annotators do not.",
    "Yard with Lunatics": "Fear dominates. Only 28% of all responses are positive, and no Swahili, Malay or Vietnamese annotator responds positively.",
    "Portrait of Doctor Gachet": "Sadness is near-unanimous (77% of 118 annotations in 28 languages): an image that nearly everyone reads the same way.",
    "Music-Making Angels": "93% positive overall, yet only 1 in 5 Hausa annotators responds positively. All five Hausa captions comment on the lack of clothing.",
    "Two Views of Souliot Costumes": "Amusement leads, with 83% positive overall. Korean annotators, by contrast, give no positive response.",
}


def bar(dist):
    segs = []
    for e in EMO:
        v = dist.get(e, 0)
        if v <= 0:
            continue
        segs.append(f'<span style="width:{v*100:.1f}%;background:{COL[e]}" title="{e}: {v*100:.0f}%"></span>')
    return '<div class="dist">' + "".join(segs) + "</div>"


def langs(items):
    return ", ".join(f"{html.escape(l)} {v*100:.0f}%" for l, v in items)


cards = []
for c in D["cards"]:
    cap = ""
    if c.get("en"):
        cap += f'<blockquote><span class="lang">English</span> &ldquo;{html.escape(c["en"])}&rdquo;</blockquote>'
    if c.get("ha"):
        txt, emo = c["ha"]
        cap += (f'<blockquote><span class="lang">Hausa</span> &ldquo;{html.escape(txt)}&rdquo; '
                f'<span class="tag" style="background:{COL[emo]}">{emo}</span></blockquote>')
    cards.append(f"""
    <article class="card">
      <figure><img src="{c['file']}" alt="{html.escape(c['title'])} by {html.escape(c['artist'])}" loading="lazy"></figure>
      <div class="body">
        <h3>{html.escape(c['title'])}</h3>
        <p class="meta">{html.escape(c['artist'])}, {html.escape(c['year'])} &middot; {c['n']} annotations in {c['langs']} languages</p>
        {bar(c['dist'])}
        <p class="stat"><span class="tag" style="background:{COL[c['top']]}">{c['top']}</span>
           {c['dist'][c['top']]*100:.0f}% &middot; positive overall {c['pos']*100:.0f}%</p>
        <p class="note">{html.escape(NOTES.get(c['title'], ''))}</p>
        <p class="langs"><b>Most positive:</b> {langs(c['most_pos'])}<br><b>Least positive:</b> {langs(c['least_pos'])}</p>
        {cap}
      </div>
    </article>""")

legend = "".join(f'<span><i style="background:{COL[e]}"></i>{e}</span>' for e in EMO)
hero = D["hero"]

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ArtEmotion-28 System &middot; Sunusi Ibrahim Muhammad</title>
<meta name="description" content="A multilingual encoder and LLM ensemble with a decoy-safe image prior for cross-cultural art emotion (SemEval-2027 Task 12). By Sunusi Ibrahim Muhammad.">
<meta name="author" content="Sunusi Ibrahim Muhammad">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {{ --ink:#1d1b18; --muted:#6b645a; --paper:#f7f3ec; --card:#fffdf9; --line:#e4ddd0; --accent:#8c3b2a; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:Inter,system-ui,sans-serif; color:var(--ink); background:var(--paper); line-height:1.6; }}
a {{ color:var(--accent); }}
.hero {{ position:relative; min-height:78vh; display:flex; align-items:flex-end; color:#fff;
        background:linear-gradient(180deg,rgba(20,18,15,.15),rgba(20,18,15,.82)), url('{hero['file']}') center/cover; }}
.hero .inner {{ max-width:1080px; margin:0 auto; padding:64px 24px 56px; width:100%; }}
.kicker {{ letter-spacing:.14em; text-transform:uppercase; font-size:.78rem; opacity:.85; }}
h1 {{ font-family:Fraunces,Georgia,serif; font-weight:600; font-size:clamp(2.2rem,5vw,3.6rem); line-height:1.1; margin:.3em 0 .35em; }}
.sub {{ font-size:1.1rem; max-width:720px; opacity:.95; }}
.author {{ margin-top:22px; font-size:1rem; }}
.author b {{ font-weight:600; }}
.btns {{ margin-top:22px; display:flex; gap:10px; flex-wrap:wrap; }}
.btn {{ padding:9px 16px; border:1px solid rgba(255,255,255,.7); color:#fff; text-decoration:none; border-radius:999px; font-size:.92rem; }}
.btn.solid {{ background:#fff; color:var(--ink); border-color:#fff; }}
.credit {{ position:absolute; right:16px; bottom:10px; font-size:.72rem; opacity:.7; }}
main {{ max-width:1080px; margin:0 auto; padding:0 24px; }}
section {{ padding:56px 0 8px; }}
h2 {{ font-family:Fraunces,Georgia,serif; font-weight:600; font-size:1.9rem; margin:0 0 .4em; }}
.lead {{ color:var(--muted); max-width:760px; }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin-top:22px; }}
.stats div {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }}
.stats b {{ display:block; font-family:Fraunces,Georgia,serif; font-size:1.8rem; }}
.stats span {{ color:var(--muted); font-size:.88rem; }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:.85rem; color:var(--muted); margin:18px 0 6px; }}
.legend i {{ display:inline-block; width:11px; height:11px; border-radius:2px; margin-right:6px; vertical-align:-1px; }}
.gallery {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:22px; margin-top:18px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; overflow:hidden; display:flex; flex-direction:column; }}
.card figure {{ margin:0; background:#ece6da; height:270px; display:flex; align-items:center; justify-content:center; }}
.card img {{ width:100%; height:270px; object-fit:contain; display:block; }}
.card .body {{ padding:16px 18px 18px; }}
.card h3 {{ font-family:Fraunces,Georgia,serif; font-weight:600; margin:0; font-size:1.2rem; }}
.meta {{ color:var(--muted); font-size:.85rem; margin:.2em 0 .7em; }}
.dist {{ display:flex; height:12px; border-radius:6px; overflow:hidden; margin-bottom:8px; }}
.dist span {{ display:block; height:100%; }}
.stat {{ font-size:.9rem; margin:.3em 0; }}
.tag {{ color:#fff; font-size:.75rem; padding:2px 8px; border-radius:999px; font-weight:500; }}
.note {{ font-size:.93rem; margin:.6em 0; }}
.langs {{ font-size:.83rem; color:var(--muted); }}
blockquote {{ margin:10px 0 0; padding:8px 12px; border-left:3px solid var(--line); font-size:.88rem; font-style:italic; color:#3d3830; }}
blockquote .lang {{ font-style:normal; font-size:.72rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); margin-right:6px; }}
.fig {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; margin-top:18px; }}
.fig img {{ width:100%; height:auto; display:block; }}
.fig p {{ color:var(--muted); font-size:.88rem; margin:.6em 0 0; }}
.two {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px; }}
table {{ border-collapse:collapse; width:100%; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; font-size:.92rem; }}
th,td {{ padding:9px 12px; border-bottom:1px solid var(--line); text-align:left; }}
th {{ background:#efe8dc; font-weight:600; }}
td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
tr.best td {{ font-weight:600; }}
pre {{ background:#26231f; color:#f1ece2; padding:16px; border-radius:12px; overflow:auto; font-size:.83rem; }}
footer {{ margin-top:64px; padding:28px 24px 40px; border-top:1px solid var(--line); color:var(--muted); font-size:.85rem; }}
footer .inner {{ max-width:1080px; margin:0 auto; }}
</style>
</head>
<body>

<header class="hero">
  <div class="inner">
    <div class="kicker">SemEval-2027 Task 12 &middot; ArtEmotion-28</div>
    <h1>One painting,<br>twenty-eight ways of feeling it</h1>
    <p class="sub">A multilingual encoder and LLM ensemble with a decoy-safe image prior for predicting how speakers of 28 languages respond emotionally to the same artworks.</p>
    <p class="author">by <b>Sunusi Ibrahim Muhammad</b></p>
    <div class="btns">
      <a class="btn solid" href="https://github.com/MSunusi/artemotion28-system">Code on GitHub</a>
      <a class="btn" href="#results">Results</a>
      <a class="btn" href="#citation">Cite</a>
    </div>
  </div>
  <div class="credit">{html.escape(hero['artist'])}, <i>{html.escape(hero['title'])}</i> ({html.escape(hero['year'])}), public domain</div>
</header>

<main>

<section id="task">
  <h2>The task</h2>
  <p class="lead">Annotators from 28 language communities looked at the same WikiArt paintings, wrote a caption, and named one of eight emotions. The task asks three questions: can we predict a person's emotion from their caption (ST1), from another community's response (ST2), and from the painting alone (ST3)?</p>
  <div class="stats">
    <div><b>28</b><span>languages, many African and Asian</span></div>
    <div><b>1,658</b><span>paintings</span></div>
    <div><b>160,504</b><span>emotion-labelled captions</span></div>
    <div><b>0.598</b><span>dev macro-F1 (ST1 text-only); baseline 0.550</span></div>
  </div>
</section>

<section id="gallery">
  <h2>Same painting, different responses</h2>
  <p class="lead">Six public-domain paintings from the training data. The bar shows how all annotators' emotions are distributed. The most and least positive languages are those with at least five annotators for the painting.</p>
  <div class="legend">{legend}</div>
  <div class="gallery">{''.join(cards)}
  </div>
</section>

<section id="method">
  <h2>How the system works</h2>
  <p class="lead">Two experts that never see each other's input. A caption expert (fine-tuned multilingual encoders plus a LoRA-tuned Qwen3-8B) reads the caption. An image expert (a language-conditioned network on frozen CLIP features) predicts how speakers of that language tend to feel about that painting. The image enters only as a prior over emotions, and its weight is chosen under a simulated version of the organisers' decoy test, so the multimodal run must genuinely use the painting.</p>
  <div class="fig"><img src="assets/figures/architecture.png" alt="System architecture"><p>ST1 architecture. Dashed border: frozen. The text-only run omits the lower path.</p></div>
</section>

<section id="results">
  <h2>Results</h2>
  <p class="lead">Development set, language-averaged macro-F1 (ST1), log loss in bits (ST2, lower is better) and within-painting contrast (ST3, higher is better).</p>
  <table>
    <tr><th>System</th><th class="num">ST1 text</th><th class="num">ST1 multimodal</th><th class="num">ST2</th><th class="num">ST3</th></tr>
    <tr><td>Official baseline</td><td class="num">0.550</td><td class="num">0.535</td><td class="num">0.795</td><td class="num">0.449</td></tr>
    <tr class="best"><td>This system (final)</td><td class="num">0.598</td><td class="num">0.595</td><td class="num">0.732</td><td class="num">0.473</td></tr>
  </table>
  <div class="two">
    <div class="fig"><img src="assets/figures/progression.png" alt="Score progression"><p>Every experiment raised the dev score; the LoRA-tuned LLM gave the largest single gain (+1.8).</p></div>
    <div class="fig"><img src="assets/figures/confusion.png" alt="Confusion matrix"><p>Most remaining errors confuse one positive emotion with another, reflecting genuinely subjective labels.</p></div>
  </div>
  <div class="two">
    <div class="fig"><img src="assets/figures/per_language_final.png" alt="Per-language results"><p>Per-language effect of the image prior in the final system.</p></div>
    <div class="fig"><img src="assets/figures/holdout_grid.png" alt="Holdout grid"><p>Holdout selection of the image weight &beta; and gate &gamma;; every setting passes the simulated decoy test.</p></div>
  </div>
</section>

<section id="findings">
  <h2>What we learned</h2>
  <ul>
    <li><b>The image must be used carefully.</b> A naive fusion hurts, and a weak image term fails the decoy test. As a language-relative prior, the image adds up to 2.3 points.</li>
    <li><b>Diversity beats strength.</b> Qwen3-8B with LoRA scores below the best encoder on its own, yet it receives the largest ensemble weight and adds 1.8 points.</li>
    <li><b>The data is clean; the labels are subjective.</b> An annotation agrees with its painting-and-language majority only 58% of the time, and anger has a median of five dev examples per language.</li>
  </ul>
</section>

<section id="citation">
  <h2>Citation</h2>
  <p class="lead">The paper describing this system is under review for SemEval-2027; its citation will appear here once it is published. Until then, please cite the code:</p>
  <pre>@software{{muhammad_2026_artemotion28_system,
  author = {{Muhammad, Sunusi Ibrahim}},
  title  = {{{{ArtEmotion-28 System}}: Multilingual Encoder and {{LLM}} Ensembles with a Decoy-Safe Image Prior}},
  year   = {{2026}},
  url    = {{https://github.com/MSunusi/artemotion28-system}},
  note   = {{Code for a SemEval-2027 Task 12 submission}}
}}</pre>
</section>

</main>

<footer><div class="inner">
  &copy; 2026&ndash;2027 Sunusi Ibrahim Muhammad. Code under the MIT License.
  Annotations and captions: ArtEmotion-28 / ArtELingo-28 organisers, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>; statistics computed from the training split.
  Paintings shown are public-domain works (artists died more than 150 years ago), reproduced from the task's WikiArt mirror.
</div></footer>

</body>
</html>
"""
(HERE / "index.html").write_text(page, encoding="utf-8")
print("wrote", HERE / "index.html")
