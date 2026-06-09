# pipette-angle

A command-line tool that estimates the angle between a pipette and a tube in
lab images and video, and reports it as CSV. Built for the transfyr.ai
pipette-angle challenge (original brief preserved at the bottom of this file).

```
pipette-angle frame_2.png                          # -> CSV on stdout
pipette-angle clip_1.mp4 -o results.csv            # -> CSV file, one row per frame
pipette-angle clip_1.mp4 --use-vision -o out.csv   # -> adds Claude-vision-assisted localization
```

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # installs the `pipette-angle` command (optional --
                          # `python -m pipette_angle <input>` works too)
```

Everything above runs fully offline. `--use-vision` additionally needs:

```
pip install anthropic
export ANTHROPIC_API_KEY=...
```

## Output

| input  | columns                              |
|--------|--------------------------------------|
| image  | `filename, angle, confidence`        |
| video  | `filename, frame, angle, confidence` |

- **`angle`**: the acute angle, in degrees (0-90), between the pipette's
  shaft axis and a horizontal reference line at the tube opening -- matching
  the convention shown in `assets/angle.png` (two rays from a vertex at the
  tube rim: one horizontal, one along the pipette). Empty when no
  measurement could be produced for that frame.
- **`confidence`**: in [0, 1], how much to trust that row's `angle`. This is
  the "observability" signal -- see [Confidence](#confidence-the-observability-column)
  below for exactly what it folds in.

The tool reads file *contents* (via OpenCV) rather than trusting file
extensions to decide image-vs-video, so it doesn't need to guess at the
holdout set's naming conventions.

## Approach

### The angle is simpler than it looks

Looking closely at `assets/angle.png`: the two rays forming the angle meet at
a single vertex at **the tube's opening**, and one of them is simply
**horizontal**. The tube's own axis is not one of the two rays -- the tube
only matters for placing the vertex. That's good news geometrically: the
entire problem reduces to finding *one* line (the pipette's shaft axis) and
reporting its tilt from horizontal. There's no need to also fit the tube's
axis, which would be a much harder sub-problem (tubes are small, often
gloved-hand-occluded, and low-contrast against their racks).

### Two halves of the problem, two different tools

Splitting "where is the pipette" from "what's its precise angle" turned out
to be the key design decision, because the two questions have almost opposite
characters:

- **Where is it** is an open-set *semantic* question. Lab benches are full of
  long, straight, rectangular things -- tip-box lids, equipment housings,
  tube-rack grids, table and shelf edges -- that all "look geometric" in
  exactly the way a pipette does. Telling them apart requires recognizing
  *what the object is*, not just *what shape it has*.
- **What's its precise angle** is a *deterministic geometry* question, once
  you know where to look. Given a clean, tightly-cropped silhouette, fitting
  a line to it and reading off an angle is exactly the kind of thing
  classical computer vision is good at, fast at, and -- critically --
  debuggable and reproducible at.

So the pipeline is **localize → measure**, where each stage uses the tool
suited to its actual character:

```
frame -> [localize: classical heuristic, or --use-vision Claude-vision] -> bbox
      -> [measure: Canny edges -> PCA line fit -> angle]                 -> (angle, fit quality)
      -> [pipeline: blend with localization confidence / VLM agreement]  -> (angle, confidence)
```

`measure.py` is **always classical**, regardless of which localizer produced
the box -- this is deliberate. Asking a vision-language model to read off a
precise numeric angle from pixel coordinates plays to its weaknesses (it's
not a measurement instrument); asking it to recognize *what's a pipette in
this cluttered scene* plays to its strengths. Keeping the final number
deterministic also means it's reproducible, debuggable, and free to compute.

### Measurement: Canny -> PCA, not Hough

Within a localized crop, `measure.py` runs Canny edge detection and then
fits the dominant axis of the resulting edge-point cloud via **PCA**, rather
than `HoughLines` peak-picking. Two reasons:

1. PCA is more numerically stable for a single elongated object -- there's no
   bin-width/peak-picking sensitivity to tune, and it degrades gracefully
   (a noisy crop just produces a less anisotropic point cloud).
2. It hands us a **fit-quality score for free**: the fraction of variance
   explained by the dominant axis. A clean, straight cylinder silhouette
   produces a highly elongated point cloud (quality near 1.0); noise or an
   empty crop produces a roughly isotropic one (quality near 0). That score
   becomes the backbone of `confidence`.

The angle is reported as the unsigned acute angle between that axis and
horizontal, in [0, 90] -- a line has no inherent direction (PCA's leading
eigenvector is only defined up to sign), and the diagram's convention is the
acute angle anyway.

### Localization: what was tried, and why it's hard

`localize.py`'s module docstring documents this in more detail, but briefly
-- two classical heuristics were implemented and evaluated against the
provided stills before concluding that classical localization alone is
fundamentally limited here:

1. **Brightness/texture segmentation** ("pipettes are smooth light-colored
   cylinders"): Otsu-thresholded the frame for bright, low-texture blobs and
   picked the most elongated one. Failure mode: white tip-box lids, equipment
   housings, and tabletops are *also* bright, low-texture, and often larger
   and more prominent than the pipette -- the heuristic reliably locked onto
   those instead.

2. **Parallel-edge-pair detection** ("a cylinder's silhouette is two long,
   straight, parallel edges a constant small distance apart"): detected long
   Hough line segments and searched for the best-matching close, overlapping,
   parallel pair, with a bonus for off-axis orientation (the working theory:
   a hand-held pipette is actively angled, while static furniture tends to be
   axis-aligned in frame). This is geometrically more *specific* than blob
   detection, and is what ships as the default. It still isn't reliable on
   this dataset -- it just as happily latches onto box edges, equipment
   panel seams, or glove folds that happen to form a tight parallel pair.

Both failures have the same root cause: **the missing ingredient is
recognizing what the object *is*, not refining what shape signature to look
for.** No amount of additional shape heuristics closes that gap -- it's an
open-set object recognition problem, which is precisely the class of problem
vision-language models are good at and hand-tuned geometric heuristics
structurally are not.

(I'd be doing the same kind of "what does the tool actually need" analysis at
Transfyr -- recognizing when a problem has shifted from "tune the heuristic
harder" to "this needs a different kind of model" feels like exactly the
instinct an AI-observability-for-science product depends on.)

The shipped classical heuristic (#2) remains the **default**, because the
tool has to run with zero setup on a holdout set, and "occasionally wrong"
beats "doesn't run." But its limitations are real, which is exactly the
motivation for:

### `--use-vision`: closing the localization gap with Claude

When enabled, `vision_client.py` sends the frame to Claude (vision) with a
narrow, structured request: *"return a tight pixel bounding box around the
pipette -- not a stand, rack, box, or equipment -- as JSON, or `{"found":
false}`."* Nothing more. That bounding box is then handed to the exact same
classical `measure_angle` pipeline as the classical localizer's box would be
-- so the only thing vision changes is *where we look*; the number itself is
still produced deterministically.

This plays to each tool's strength: a VLM for open-set "what and where"
recognition (where it has a real, demonstrable edge over hand-tuned
heuristics on this dataset -- see above), classical CV for precise, fast,
reproducible "how much" measurement (where a VLM would be the weaker choice).

It's opt-in rather than the default for entirely operational reasons: it
needs the `anthropic` package, network access, and an API key -- none of
which can be assumed for a tool being run cold on a holdout set in a 20-minute
window. `cli.py` detects a missing package or key and falls back to
classical-only with a clear warning rather than failing the run.

### Video: sampling vision sparingly

A 2-second/30fps clip is roughly 60 frames. Calling a vision API on every one
would be slow, costly, and a real rate-limit risk -- and mostly redundant,
since a hand-held pipette doesn't teleport between adjacent frames.
`video.py` uses the standard **detect-periodically, track-cheaply-in-between**
pattern: every 15 frames (≈ twice a second at 30fps) it runs the full hybrid
pipeline to (re-)anchor a verified region; in between, it tracks that region
classically via `localize.locate_near` (a classical search constrained to a
neighborhood of the last known position -- which is also *more* reliable than
a cold full-frame search, since there's far less competing clutter in a small
window). Tracked frames' confidence is discounted by how many frames have
elapsed since the last verified anchor, an explicit "this is extrapolated,
trust it a little less" signal. Net effect: a 60-frame clip costs roughly 4
vision calls, not 60.

### Confidence: the "observability" column

`confidence` (always present, in [0, 1]) is meant to do real work for a
reviewer deciding which rows to trust -- not just be a vague quality dial.
What it folds in depends on the mode:

- **Classical-only (default)**: a blend of the line fit's quality (PCA
  variance ratio -- "how cleanly do these edges form one straight line") and
  the localizer's own "how rod-shaped is this region" score. Worth being
  honest about its ceiling: this answers *"how clean is the geometry we
  measured"*, not *"did we find the right object"* -- a purely classical
  pipeline has no independent way to check the latter. A perfectly clean line
  fit to the edge of a tip-box lid still produces a high fit-quality score.

- **`--use-vision`**: this is where confidence becomes a genuinely stronger
  signal. We run the classical pipeline as a second, *independent* opinion
  alongside the vision-assisted one and compare their angles. Two
  independently-derived measurements agreeing is much stronger evidence of
  correctness than either one's internal fit quality -- it's the closest
  thing to a correctness check available without ground-truth labels. A large
  disagreement pulls confidence down (via an exponential agreement term,
  e-folding scale ≈ 12°) *even when both fits individually look clean*,
  surfacing exactly the frames a human reviewer should look at twice. That's
  the "fold delta into confidence" design: rather than exposing the raw
  vision/classical delta as its own column (which would vary in meaning
  depending on whether vision ran that frame), it's baked directly into the
  one number that's always present and always means the same thing.

Concretely, in `pipeline.py`: `measure_frame` returns the vision-assisted
angle when available, with confidence = `(line-fit quality) × (localizer
score) × exp(-|Δ| / 12°)`; it caps confidence at 0.6 ("uncorroborated")
whenever it has to fall back to a single, unverified measurement (vision
found nothing, or there's no classical cross-check that frame).

## Honest limitations / what I'd improve with more time

- **The classical localizer is the weakest link**, by a wide margin -- see
  above. With more time I'd look at a small, fast, locally-run object
  detector (e.g., a YOLO model fine-tuned on a few hundred labeled pipette
  frames) as a third option: no per-call API cost or latency, but with the
  semantic recognition that hand-tuned shape heuristics lack. That's the
  natural "production" answer to the localization gap; the VLM path is the
  right choice for *this* assessment (zero training data, "how do you use AI"
  is an explicit prompt) but wouldn't be how I'd ship this at scale.
- **Tracking is purely classical and purely positional** -- it re-runs the
  shape heuristic in a constrained window rather than using true visual
  tracking (e.g., optical flow / correlation filters). That's a reasonable
  first cut, but a fast-moving pipette between sample points could drift the
  anchor.
- **No temporal smoothing of the reported angle** -- each frame's angle is
  reported independently (correctly, per spec -- "a separate row for each
  frame"), but a light smoothing pass purely for *diagnostics* (e.g., flag
  frames whose angle jumps implausibly from their neighbors) would be a
  natural, low-risk "observability" addition.
- **No automated tests** -- given the time box, validation was done by
  running the tool against the provided stills/clips and visually inspecting
  intermediate crops (`localize.classical_locate` outputs) rather than
  writing a unit-test suite. I'd add fixture-based tests around `measure.py`
  (synthetic line images at known angles -- cheap, deterministic, and would
  catch regressions in the core geometry) before extending this further.

## How AI was used in building this

- **Design partner for architecture decisions**: talked through
  classical-vs-vision-vs-hybrid tradeoffs, the localize/measure split, and
  the confidence design before writing code -- including being argued out of
  an initial "pure classical" framing once the actual stakes (an
  AI-observability-for-science product evaluating this) were factored in.
- **The product feature itself**: `--use-vision` is a real, working
  integration with Claude's vision API for open-set object localization --
  not a token gesture. `vision_client.py` documents exactly what it is and
  isn't asked to do, and why.
- **Validation loop**: classical localizer candidates were tested against the
  real sample frames, with intermediate crops visually inspected to diagnose
  *why* a heuristic was failing (mis-locking onto box edges, equipment,
  glove folds) rather than just observing that it was. That diagnostic loop
  is what turned "pure classical CV should be fine" into "this is a genuine
  open-set recognition problem" -- the finding that motivates the whole
  hybrid design, backed by evidence rather than assertion.

---

# Original challenge brief

# Welcome to the transfyr.ai pipette angle challenge!

Your goal is to predict the relative angle between a pipette and a tube from the provided individual frames and videos. Below is a reference of the angle we are looking to predict.

![picture](https://upload.wikimedia.org/wikipedia/commons/thumb/3/32/Pipette_tip_over_tube.jpg/128px-Pipette_tip_over_tube.jpg)

![angle](./assets/angle.png)

## Input:

This repo provides 5 still images and 2 short video clips from Transfyr's Observatory. The videos are each 2 seconds long at 30 fps with a resolution of 1920x1080. Your challenge is to write a software tool that estimates the angle between the pipette and the tube in each example. We (Transfyr) should be able to run your tool via the command line (and we will also assess it on a holdout set we haven't shared).

## Output:

Your tool should take a single-frame image as input, and provide output in CSV format:
```
Filename, angle
```

For the videos, your software should output a CSV with a separate row for each frame showing the angle in that frame with the following data:
```
Filename, frame, angle
```

Please include all appropriate dependencies to run your code, a README.md that describes your approach, how you use AI in the assessment, and implement other coding best-practices as you see fit.

## Getting Started

Please clone this repo, and then create a new private repo within your GitHub user. Replace the remote of your local repo with the newly created private repo's remote. Share that private repo with a few members of our technical team (GitHub usernames: @kathryn-transfyrai and @ari-transfyr).

Additionally, please record a short video 5-10min that walks through your solution and explains your thought process. Loom or similar services are a great way to record this video! If you have any questions, please don't hesitate to reach out to the Transfyr technical team.

If we move forward with your candidacy, we will schedule a follow-up call during which we will ask you to run a holdout dataset through your approach. You can expect to receive the holdout dataset at least 10min before our follow-up call and our expectation is that the evaluation should be able to be run within 20 minutes.

P.S. If you're stumbling upon this repo and you haven't had a screening call, shoot us an email at recruiting [at] transfyr.ai with your solution! You are awesome and we want to get to know you!
