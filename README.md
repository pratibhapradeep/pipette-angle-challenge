# pipette-angle

A command-line tool that estimates the angle a pipette makes when someone is pipetting into a tube in a lab. Give it an image or video, it gives back a CSV with the angle.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

For the AI-assisted mode:

```bash
pip install anthropic
export ANTHROPIC_API_KEY=your_key_here
```

---

## How to run it

By default, results print to the terminal. Use `-o` to save to a CSV file instead.

```bash
# prints to terminal
python -m pipette_angle frame_1.png

# saves to a CSV file
python -m pipette_angle frame_1.png -o results.csv
python -m pipette_angle clip_1.mp4 -o results.csv

# with AI-assisted localization (more accurate, requires API key)
python -m pipette_angle frame_1.png --use-vision -o results.csv
python -m pipette_angle clip_1.mp4 --use-vision -o results.csv
```

---

## Output

**Still images** — one row with the angle for that image:

```
filename, angle, confidence
frame_1.png, 86.56, 0.67
```

**Videos** — one row per frame, so you get the full angle over time:

```
filename, frame, angle, confidence
clip_1.mp4, 0, 72.3, 0.45
clip_1.mp4, 1, 71.8, 0.48
clip_1.mp4, 2, 71.2, 0.51
```

---

**Angle** - Based on the reference diagram, the angle is between the pipette shaft and a flat horizontal line at the point it enters the tube. That simplifies the whole problem to finding one line (the pipette shaft).

## How it works

The problem splits into two parts that need different tools. The code keeps them completely separate — if something goes wrong it's easy to tell which step failed.

**Part 1 — Find the pipette (`localize.py`, `vision_client.py`)**

A lab bench is full of things that look like a pipette to a computer — tip box lids, rack edges, cables, shelf edges. They're all long, thin, straight objects. There are two approaches to finding the pipette:

1. The classical approach:

Without AI (`localize.py`): the classical approach uses Hough line detection to find all the long straight edges in the frame, then searches for a pair of lines that are parallel, close together, and overlapping along their length — because a cylinder's silhouette has exactly that shape. It also gives a small bonus to pairs that aren't perfectly horizontal or vertical, since lab furniture tends to be axis-aligned while a hand-held pipette usually isn't. This works okay but can still be fooled by box edges or equipment panels that happen to form a similar pair.

2. Using a vision model:

With AI (`vision_client.py`): the frame gets sent to Claude with a prompt that says "find the pipette and give a bounding box around it." Claude returns a JSON object with pixel coordinates. Classical shape matching can't tell a pipette from a box edge; Claude can, because it actually recognizes what a pipette is.

**Part 2 — Measure the angle (`measure.py`)**

Once there's a bounding box, the angle measurement is the same regardless of how the box was found. The cropped region gets run through:

1. Canny edge detection — finds the sharp brightness boundaries in the image and outputs a black-and-white outline of whatever's in the box.
2. PCA (principal component analysis) — takes all those edge pixels and finds the single direction most of them are lined up along. That direction is the pipette's shaft axis. The angle it makes with horizontal is the reported angle.

PCA is used here instead of Hough lines because it's more stable for a single elongated object — it finds the dominant direction across all the edge points at once rather than needing to pick a peak from a histogram, so it doesn't require tuning and degrades more gracefully when the crop is imperfect. It also gives the confidence signal for free: how elongated the point cloud is. A clean rod silhouette gives a very elongated cloud (high confidence); noise or the wrong object gives a roughly round cloud (low confidence).

**For videos (`video.py`)**

Still images just run Parts 1 and 2 once. Videos loop through every frame, but calling the AI on every frame would be slow and expensive — a 2-second clip at 30fps is 60 frames. Instead, the full pipeline (including AI if enabled) runs every 15 frames to anchor a verified region. In between, the tool tracks the pipette cheaply using `localize.py` constrained to a small window around the last known position. Frames that are tracked rather than freshly verified get a small confidence penalty that grows the longer it coasts, as an honest signal that the measurement is extrapolated.

**Confidence (`pipeline.py`)**

In default mode (no `--use-vision`), the confidence score is based on the classical approach:

1. How clean is the line fit? (85% of the score)
After edge detection runs on the cropped region, PCA finds the main direction of all the edge pixels. If most edge pixels line up along one direction — like a clean rod — the score is near 1. If they're scattered randomly — like background noise — the score is near 0.
2. How many edges were found? (15% of the score)
A sanity check. If the crop had barely any edges at all, even a "clean" fit shouldn't be trusted. This term maxes out at about 3% edge coverage — anything above that gets full marks.

The  problem with this: It identifies how clean the geometry was — not whether it found the right object. A tip-box lid has very clean edges and will score high confidence even though it's the wrong thing.

In `--use-vision` mode (AI-assisted localization), confidence score is based on both the classical approach and AI approach:

`pipeline.py` runs both the vision-localized (`vision_client.py`) and the classical path (`localize.py`) on every frame and compares their angles. If they agree, confidence goes up. If they disagree significantly, confidence drops — even if both individually looked clean. That disagreement is the strongest signal available that something went wrong, since two completely independent methods landing on the same number is hard to fake by accident.

---


## The approach and what was tried

**First attempt — look for bright smooth blobs.** Pipettes are light-colored and smooth. Find the most elongated bright blob. Failed immediately — tip box lids and equipment are also bright and smooth and bigger than the pipette.

**Second attempt — look for two parallel lines close together.** A cylinder's silhouette has two parallel edges. This is more specific. But box edges, rack edges, and glove folds also form parallel lines. The tool kept finding the wrong thing.

**The core problem.** Both approaches failed for the same reason — shape alone can't identify a pipette in a cluttered lab scene That's an object recognition problem, not a shape matching problem.

**The solution — use Claude vision to find it.** Claude can look at a messy lab scene and say "that's the pipette." So in `--use-vision` mode, Claude finds the pipette and returns a bounding box, then classical math measures the angle inside that box. Each tool does what it's better at. The AI part is opt-in with --use-vision. Without it, the tool falls back to the classical shape-matching localizer so it can run completely offline with no API key.

**An experiment that didn't work.** I tried asking Claude for two specific points on the pipette shaft and computing the angle directly from those coordinates. It seemed smarter — skip the bounding box entirely. In practice, the point placement varied too much: the same image sent three times gave 50°, 52°, 40°. Small placement errors got amplified by the math into big angle errors. I went back to the bounding box approach.

---

## How accurate is it?

There are no ground-truth labels to compare against, so I used Claude as an independent judge — run the tool, then ask Claude "does this angle look right for what you see in this image?" (`evaluate.py`). Results across all 7 sample files:

| File        | Without AI | Angle | With AI | Angle |
| clip_1.mp4  | wrong      | 0.1°  | wrong   | 0.9°  |
| clip_2.mp4  | plausible  | 51.9° | wrong   | 29.3° |
| frame_1.png | plausible  | 86.6° | plausible | 89.6° |
| frame_2.png | plausible  | 68.6° | correct  | 87.8° |
| frame_3.png | wrong      | 6.3°  | wrong    | 6.3°  |
| frame_4.png | plausible  | 67.1° | plausible | 81.9° |
| frame_5.jpg | wrong      | 32.1° | plausible | 87.9° |

The evaluator Claude and the localizer Claude are doing different things. The evaluator never sees the bounding box or the crop — just the final angle and the original image. It's asking a judgment question, not a measurement question. It catches obviously wrong answers but might miss subtle errors.

---

## What I'd do with more time

The real fix for localization is a dedicated pipette detector — an AI model trained specifically on thousands of labeled lab images showing pipettes in different labs, lighting conditions, and camera angles. There's a pre-trained pipette detection model on Roboflow that would be worth exploring. The current tool is limited by having only 7 source files to work with, which isn't enough to train anything that generalizes.

---

## How AI was used & Time Spent

- Planned the architecture before writing any code — deciding when to use AI vs classical math
- Built the `--use-vision` feature using Claude's API
- Used Claude as a judge to evaluate results since there are no ground-truth labels
- Tried a different AI-based approach (asking for two shaft points instead of a bounding box), measured that it made things worse, and reverted
- Claude Code helped write and iterate on the implementation throughout
- Time spent: 2 days