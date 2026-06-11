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

Further explanation on the codebase and approaches can be found in APPROACH.md
---


