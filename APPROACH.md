# Approach notes: the full story of how this tool got built

This document is the narrative behind `README.md`. The README describes the
tool as it ships — what it does, how to run it, what its pieces are. This
document is for anyone who wants to know *how it got that way*: what we tried
first, what broke, what we learned from the breakage, and why we ended up
where we ended up. If you're a reviewer trying to gauge engineering judgment
rather than just check whether the thing runs, this is the document for you.

It's written as a story, roughly in the order things actually happened,
because the order matters — several "obvious in hindsight" decisions only
became obvious *after* something else was tried and failed for an
instructive reason.

## 1. The problem, and why it's harder than it sounds

The brief is simple to state: look at a photo or video of someone using a
pipette over a tube, and report the angle between the pipette and the tube.
Sounds like classic "measure an angle in an image" computer vision — the kind
of thing OpenCV has had tools for since forever (edge detection, line
fitting, basic trigonometry).

The catch is that before you can measure the angle of *the pipette*, you have
to first find *the pipette* — and that turns out to be the hard part. These
are real lab benches, not clean studio shots. They're full of things that, to
a computer staring at edges and shapes, look a lot like a pipette: white
tip-box lids with long straight rims, equipment housings, tube-rack grids
with their own regular patterns of parallel lines, table edges, shelf edges,
charging cables, glove folds. A pipette itself is just a slim cylinder —
geometrically, "a long thin rod" — and a lab bench has *many* long thin
rod-like things on it that are not pipettes. So "find the long straight
rod-shaped thing in this image" is not a useful instruction; there are
several candidates, and only one of them is the instrument we care about.

That distinction — "this rod-shaped thing is the pipette" vs. "that
rod-shaped thing is a tip-box lid" — is not a *geometry* question. It's a
*recognition* question: you have to know what a pipette looks like, as an
object, in order to tell it apart from things that share its rough shape.
That single observation ended up driving almost every architectural decision
in this project, so it's worth sitting with it before going further.

## 2. Reading the angle diagram carefully — and why it simplifies everything

Before writing any measurement code, we looked closely at `assets/angle.png`,
the diagram the brief points to as the definition of "the angle." It would
have been easy to assume the angle is between the pipette's axis and the
tube's axis (that's what "angle between a pipette and a tube" sounds like at
first read). But the diagram shows something different and, happily, much
simpler:

- The angle is formed by **two rays meeting at a single point** — the vertex
  — which sits **at the tube's opening**, where the pipette tip touches or
  enters the tube.
- One ray is simply **horizontal** — a flat reference line, not anything
  belonging to the tube.
- The other ray runs **along the pipette's shaft**.

In other words: the tube's *axis* never appears in the diagram at all. The
tube only matters for one thing — telling you *where* the vertex is. The
angle itself is just "how far is the pipette tilted from flat, measured at
the point where it meets the tube."

This is a meaningfully easier problem than "angle between two physical
objects' axes" would have been, for a concrete reason: tubes in these images
are small, often held in a gloved hand, low-contrast against their racks, and
genuinely hard to find a clean axis for. If the spec had required us to also
fit a line to the tube, we'd have inherited a *second* hard localization-and-
measurement problem on top of the first. Instead, the whole task collapses to
finding **one line** — the pipette's shaft — and reporting how far it leans
from horizontal. We confirmed this reading with a person before committing
real engineering time to it, specifically because getting the convention
wrong would have made every downstream number wrong in a way that might not
be obvious from the output alone.

## 3. The architectural fork in the road: split "where" from "how much"

Once the angle convention was nailed down, the natural next question was:
how do we structure the actual measurement code? The decision that shaped
everything downstream was to explicitly **split the problem into two
different questions, and recognize that they have almost opposite
characters**:

1. **"Where is the pipette in this frame?"** — This is an *open-set semantic
   recognition* question. As described in §1, the bench is full of things
   that share the pipette's rough shape; telling them apart requires knowing
   *what the object is*, not just *what shape it has*. That's a perception
   problem.

2. **"Given that we know roughly where it is, what's its precise tilt?"** —
   This is a *deterministic geometry* question. Hand a clean, tightly-cropped
   silhouette of a rod to classical computer vision (edge detection, line
   fitting) and reading off its angle is exactly the kind of thing it's fast,
   precise, debuggable, and reproducible at.

Treating these as one undifferentiated "find the angle" problem would have
meant picking one tool and asking it to be good at two very different things.
Splitting them meant we could pick **the right tool for each half** — and,
just as importantly, **build, test, and debug them independently**. When a
result looked wrong, we could ask "was the localization wrong, or was the
measurement wrong, given that crop?" as two separate, answerable questions,
rather than staring at one black box wondering which part broke. That
debuggability paid for itself many times over during the investigation
described later in this document.

The resulting pipeline shape is:

```
frame -> [localize: "where is the pipette?"]   -> a bounding box
      -> [measure:  "what's its tilt, given that box?"] -> an angle + a fit-quality score
      -> [pipeline: combine with how much we trust the box and the fit] -> (angle, confidence)
```

`measure.py` — the second half — is **always classical**, no matter which
localizer produced the box. That's deliberate, and it stays true throughout
everything described below: asking a vision-language model to read off a
precise numeric angle from pixel coordinates plays to its weaknesses (it's
not a measurement instrument, and its answers to "what's the angle" turned
out — see §8 — to carry real, hard-to-quantify error of their own); asking it
to recognize *what's a pipette in this cluttered scene* plays to its
strengths. Keeping the actual number deterministic also means it's
reproducible and free to compute — you can run it a thousand times on the
same crop and get the same answer, which matters enormously for an
"observability" tool whose entire point is to be *trustable*.

For the measurement step itself, we use Canny edge detection followed by
**PCA** (principal component analysis) over the resulting edge-point cloud,
rather than the more obvious `HoughLines`-style peak picking. PCA is more
numerically stable for a single elongated object — there's no bin-width or
peak-picking knob to tune, and it degrades gracefully (a noisy crop just
produces a less elongated point cloud rather than a wild spurious peak). It
also hands us a fit-quality number for free: the fraction of the cloud's
variance that lies along its dominant axis. A clean rod silhouette produces a
highly elongated cloud (quality near 1.0); noise or an empty crop produces a
roughly round one (quality near 0). That score becomes the backbone of the
tool's `confidence` column.

## 4. Trying to solve "where is it" with classical computer vision — twice

With the split decided, the obvious first move was to try to solve "where is
the pipette" with the same kind of classical, deterministic technique used
for measurement — no API calls, no dependencies, no network, runs anywhere.
We tried two different heuristics, in sequence, and both failed in
illuminating ways.

### Attempt 1: "pipettes are smooth, light-colored cylinders"

The first idea: pipettes in these images tend to be light-colored, smooth
plastic against a more textured background, so threshold the image for
bright, low-texture regions and pick the most elongated blob.

This failed for a simple reason once you actually look at the frames: **lots
of things on a lab bench are also bright and low-texture** — white tip-box
lids, equipment housings, tabletops, paper. Several of them are *larger and
more visually prominent* than the pipette itself. The heuristic reliably
locked onto those instead of the actual instrument. The signature
("brightness + low texture") just wasn't specific enough to single out a
pipette from its surroundings — it described a whole category of bench
objects, of which the pipette was only one, and often not the most visually
dominant one.

### Attempt 2: "a cylinder's silhouette is two parallel edges a fixed distance apart"

The second idea was more geometrically specific: a rigid cylinder's outline,
seen from the side, is bounded by two long, straight, mutually parallel edges
held a small, roughly constant distance apart (the barrel's diameter). That's
a much more precise shape signature than "looks like a blob" — very few
things produce *exactly* that pattern at a long length scale. Tube-rack grids
produce many *short* parallel edges in a regular array (wrong scale, wrong
multiplicity); table and shelf edges are typically single long edges, not a
close *pair*; equipment housings produce rectangles — pairs of parallel edges
at right angles to *each other*, not an isolated pair on their own.

So we built a detector that finds long line segments (Hough transform),
groups them by orientation, and searches for the best-matching close,
overlapping, parallel pair — with a small bonus for orientations that aren't
axis-aligned (the working theory being that a hand-held pipette is actively
tilted while static lab furniture tends to sit parallel to the frame's edges,
a soft, generalizable prior that doesn't assume any *particular* angle).

This is meaningfully better — geometrically sharper, and it's what shipped as
the tool's classical default, because the tool needs to run somewhere even
with zero setup. But it still isn't *reliable*: it just as happily locks onto
a pair of box edges, an equipment panel seam, or a fold in a glove that
happens to form a sufficiently tight, sufficiently parallel pair. The
debug images we generated while diagnosing later failures (see §8) show this
starkly — for instance, on one clip, the classical localizer confidently
boxes a **white tip-box lid** sitting on the bench, with a beautifully clean
fit-quality score, nowhere near the actual pipette.

### The pattern underneath both failures

Both heuristics failed for *the same underlying reason*, just expressed at
different levels of geometric specificity: **the missing ingredient is
recognizing what the object actually *is*, not refining what shape signature
to search for.** Brightness was too coarse a signature; parallel-edge-pairs
is a sharper signature that still isn't *unique* to pipettes on a busy lab
bench. You could keep inventing increasingly elaborate shape rules — and
we're confident a third, fourth, or fifth heuristic would hit the same wall,
because the wall isn't "we haven't found the right shape rule yet," it's
"shape alone doesn't determine identity in a scene this cluttered."

This is the moment the problem reframed itself, from "tune the geometry
heuristic harder" to "this needs something that actually knows what a
pipette looks like as an object" — i.e., an **open-set object recognition**
problem. That's a fundamentally different kind of problem than "fit a line to
some edges," and it called for a fundamentally different kind of tool.

## 5. Why this called for a vision-language model — and what role it should play

Open-set recognition — "is this particular blob of pixels a pipette, or a
tip-box lid, or a rack, given that I've never specifically been trained to
distinguish *these* objects on *this* bench?" — is exactly the kind of broad,
flexible, common-sense visual judgment that vision-language models are good
at, and that hand-tuned geometric heuristics are structurally not. A VLM
doesn't need a bespoke "pipette signature"; it can draw on a general
understanding of what lab equipment looks like and just... recognize the
thing.

But recognizing this is not the same as deciding "therefore, ask the VLM for
the angle." That would throw away the very advantage classical CV has — being
fast, deterministic, and precise at *measurement* — in exchange for asking a
language model to do arithmetic on pixels, which is exactly the kind of task
it's least suited to and least reliable at (more on this in §8, where we
measured just how unreliable). The right move was narrower and more
disciplined: **keep the split from §3, and just swap in a better tool for the
"where" half** — let the VLM do what it's good at (recognize the object and
say roughly where it is), and keep the deterministic measurement step
completely unchanged on the other side of that boundary.

So `--use-vision` mode works like this: send the frame to Claude with a
narrow, structured request — *"find the pipette (not a stand, rack, tip box,
or other equipment) and return a tight pixel bounding box around it, as
JSON, or `{"found": false}` if there isn't one."* Nothing more. That box is
then handed to **the exact same** `measure.measure_angle` step the classical
localizer's box would be handed to. The only thing that changes between
`--use-vision` on and off is *which region gets measured* — the actual number
is produced identically, deterministically, either way. This is the same
"two halves, two suited tools" idea from §3, just realized concretely: a VLM
for open-set "what and where" (where it has a real, demonstrable edge — see
the debug images in §8), classical CV for precise, fast, reproducible "how
much" (where a VLM would be the weaker choice, by a wide margin).

It's opt-in rather than the default purely for *operational* reasons: it
needs the `anthropic` package, network access, and an API key — none of which
can be assumed for a tool that has to run cold, with zero setup, on someone
else's machine in a short window. `cli.py` detects a missing package or key
and degrades to classical-only with a clear warning rather than failing the
whole run. (Video adds one more practical wrinkle: a 2-second clip is ~60
frames, and calling a vision API on every one would be slow, costly, and
mostly redundant — a hand-held pipette doesn't teleport between adjacent
frames. `video.py` calls vision roughly every half-second to (re-)anchor a
verified region, and tracks classically, cheaply, in between — see that
module's docstring for the detect-periodically/track-cheaply pattern.)

## 6. Putting it to the test: an LLM-as-judge evaluation harness

Once both modes existed, the natural next question was: does any of this
actually work, and does the vision-assisted mode genuinely help? We don't
have ground-truth angle labels for these files — nobody measured the "true"
angle with a protractor — so a normal accuracy metric (compare to the right
answer) wasn't available.

What we built instead is `evaluate.py`: it runs the tool's own pipeline (in
either mode) to produce a predicted angle, then shows the original frame
*and* that prediction to Claude (vision) **independently**, and asks it to
judge the prediction as `correct`, `plausible`, or `wrong`, with a short
written reason. This is the "LLM-as-judge" pattern — useful here specifically
*because* we lack ground truth: a second, independent visual opinion is the
closest thing to a check we can get without hand-labeling the whole dataset
ourselves.

Running it against all 7 sample files in both modes gave us this:

| file | classical verdict | classical angle | vision verdict | vision angle |
|---|---|---|---|---|
| clip_1.mp4  | **wrong**    | 0.11°  | **wrong**    | 0.88°  |
| clip_2.mp4  | plausible    | 51.91° | **wrong**    | 29.32° |
| frame_1.png | plausible    | 86.56° | plausible    | 89.64° |
| frame_2.png | plausible    | 68.56° | correct      | 87.78° |
| frame_3.png | **wrong**    | 6.28°  | **wrong**    | 6.28°  |
| frame_4.png | plausible    | 67.05° | plausible    | 81.90° |
| frame_5.jpg | **wrong**    | 32.11° | plausible    | 87.85° |

Net: classical scored 4-of-7 plausible-or-better, and so did vision — but
they didn't agree on *which* four. Vision rescued `frame_5` (which classical
badly mis-measured) but newly broke `clip_2` (which classical had gotten
roughly right). That's a genuinely interesting result — "a second opinion
that sometimes helps and sometimes hurts" is itself a diagnosable signal
worth digging into, not just noise to shrug off, especially given that the
brief specifically asks for creative thinking about *how* AI gets used. So we
dug in.

## 7. What the debug images actually showed: it's a localization problem, and it's everywhere

We built a small visualization step that draws each localizer's bounding box
directly on the actual frame, for both modes, and looked at them side by
side. What we found was more fundamental than "a couple of edge cases are
hard": **the boxes were landing on the wrong region across the board** — not
just on the three files the judge happened to flag as "wrong". Concretely:

- **`clip_1`, classical mode:** the localizer locks onto a **white tip-box
  lid** — a grid of rectangular cutouts that reads, to an edge detector, as a
  beautifully clean pair of horizontal lines (fit-quality score: 0.77!) —
  sitting on the bench nowhere near the actual pipette. Worse, that
  confidently-clean-but-wrong measurement is *also* the one that gets picked
  as the clip's single "representative" frame for evaluation (the pipeline
  picks whichever frame it's most confident about) — so one bad localization
  compounds into the headline number for the whole clip.
- **`clip_1`, vision mode:** Claude's box *does* roughly contain the pipette
  this time — an improvement! — but loosely. And that loose crop *also*
  contains the long, sharp, high-contrast edges of that same tip-box lid and
  a branded equipment rack, both running diagonally right through the crop's
  center, right alongside the thin, motion-blurred pipette shaft.
- **`clip_2`, vision mode:** a similar story — the returned box spans the
  pipette's body *and* a length of charging cable, a fold in a glove, and a
  table edge, all roughly comparable in visual prominence.
- **`frame_3`:** the classical localizer locks onto an unrelated **green tube
  rack** in a corner of the frame; Claude's vision call returned `{"found":
  false}` — "no pipette here." We initially took that at face value and
  nearly wrote it up as "this frame genuinely has no visible pipette." That
  was wrong, and a person looking over our shoulder caught it: there *is* a
  pipette tip in `frame_3` — small, motion-blurred, mostly hidden by gloved
  fingers, entering a tube near the frame's right-center. We pinned down its
  exact location with a numbered coordinate-grid overlay and direct
  human confirmation. It's a genuinely hard target — small, occluded,
  low-contrast — not an empty scene. (We also note, separately, that this
  was a useful lesson in not trusting our own quick visual read of a hard
  image over a second pair of eyes — more on the role people played
  throughout this in §11.)

## 8. The investigation: could the *measurement* step be made robust enough to save a bad crop?

Before concluding "this is purely a localization problem," we asked a fair
question: is it possible the *measurement* stage — `measure.py`'s Canny →
PCA-over-all-edge-points step — could be made smart enough to find the right
line even inside an imperfect crop? Specifically: what if we weighted edge
points by their distance from the crop's center (a "trust the middle of the
box more" prior), so that competing structure near the crop's margins gets
suppressed and the pipette's own edges — presumably more central — dominate?

We tested this directly on the `clip_1` vision-mode crop (raw PCA reports
11.97°; the judge's independent visual estimate of the true angle is roughly
60-80°), at five different weighting strengths:

| weighting | reported angle | fit quality |
|---|---|---|
| none (current) | 11.97° | 0.787 |
| Gaussian σ = 0.50×diagonal | 12.06° | 0.784 |
| Gaussian σ = 0.35×diagonal | 12.14° | 0.781 |
| Gaussian σ = 0.25×diagonal | 12.20° | 0.774 |
| Gaussian σ = 0.18×diagonal | 11.86° | 0.759 |
| Gaussian σ = 0.12×diagonal |  6.95° | 0.701 |

**No meaningful change at any setting** — and looking at the crop itself
explains why: the competing tip-box-lid edge doesn't sit conveniently at the
crop's corners or margins, where centrality weighting could suppress it. It
runs **diagonally straight through the crop's center**, spatially overlapping
the pipette itself. A purely statistical reweighting of an undifferentiated
cloud of edge points has no way to know "these pixels belong to the pipette,
those belong to the lid" when the two literally occupy the same
neighborhood. That's not a tunable-knob problem; it's an *information*
problem — the crop, as given, doesn't contain enough to disambiguate, no
matter how cleverly you weight what's in it.

**Conclusion: this is a localization-precision problem, not a measurement
problem.** No amount of tuning `measure.py` would fix it; the crop handed to
it simply contains too much of the wrong thing, and weighting tricks can't
manufacture information that isn't there.

## 9. Three options for fixing localization — and the one we picked

With that root cause pinned down, we laid out three concrete ways forward,
and ranked them honestly on three axes: how much they'd actually move
accuracy, how long they'd take, and — critically, since the brief explicitly
mentions a holdout set — whether they'd hold up on data we haven't seen.

**Option 1 — ask the VLM for two specific points instead of a box.** Stop
asking "where, roughly, is the pipette" and hoping classical CV finds one
clean line inside that region. Instead, ask directly for two pixel
coordinates — the tip/tube contact point (which doubles as the angle's vertex
per the diagram) and a second point further up the visible shaft — and
compute the angle deterministically via `arctan2` on those two points. No
crop, no edge detection, no PCA, nothing for competing clutter to corrupt.
*On paper*, this looked like the strongest option: it removes the *exact*
corruption mechanism we'd just proven in §8 — there's no longer a
crop-and-refit stage for clutter to poison. It also seemed to sharpen, not
abandon, the existing "VLM for perception, deterministic math for geometry"
philosophy: arctan2 on two points is about as deterministic as arithmetic
gets.

**Option 2 — keep the box, push harder on the prompt.** Tighter wording
("draw it as tightly as possible," "exclude overlapping equipment even where
the pipette crosses it"), same architecture. Cheapest option by far — an
afternoon of rewording and re-running — but it doesn't touch the *structural*
issue: a thin, motion-blurred object photographed against high-contrast
equipment is hard to bound *tightly* from a single still no matter how the
request is worded, and there will likely still be comparable competing
structure inside any honest box drawn around it. Low ceiling.

**Option 3 — train a small local object detector (e.g. YOLO).** The README
already names this as "the right production answer" in the abstract, and in
many ways it is — no per-call API cost, no network dependency, genuine
learned recognition. But for *this* assessment specifically, it's the wrong
call: we have 5 stills and 2 short clips to learn from, which is far too thin
to train anything that *generalizes* — a detector trained on this handful of
frames would almost certainly memorize *this lab's* specific bench, lighting,
camera angle, and equipment colors, and fall over on the holdout set, which
is exactly the kind of generalization failure the brief is implicitly testing
for. It also adds a heavy dependency (a deep-learning framework plus a
weights file) that cuts directly against "must run cold, with zero setup, in
a short window."

We also explicitly considered, and ruled out, **a third classical heuristic**
— more shape-rule tuning along the lines of §4 — for the reason already
established there: it's not that we haven't found the *right* rule yet, it's
that shape alone doesn't determine identity on a bench this cluttered. A
third rule would very likely hit the same wall the first two did, and
anything tuned to pass on these 7 specific files would, by construction, be
overfit to *this lab's* specific objects — the worst possible property for a
holdout-set tool.

**We went with Option 1.** It was the only option that structurally removed
the exact failure mode we'd traced and proven in §8, at a moderate
(not large) implementation cost, without abandoning the architecture's core
thesis — if anything it looked like it sharpened that thesis. Options 2 and
3 were ruled out primarily on the "will this hold up on data we've never
seen" axis: #2's ceiling was too low to be worth even its small cost, and
#3's overfitting risk on seven source files was disqualifying for a tool
whose entire job is to run, unmodified, on data it's never encountered.

## 10. We built it, measured it carefully — and it didn't pan out. Here's why that's actually the interesting part.

We implemented Option 1: a new prompt asking for exactly two landmark points,
a small parser, a deterministic `arctan2` angle computation, and a new
confidence signal (`baseline_quality` — how far apart the two returned points
are, the direct two-point analogue of the old approach's PCA fit-quality:
points close together imply a poorly-determined direction dominated by pixel
noise; points well-separated imply a numerically stable estimate). The
classical pipeline kept running unchanged in parallel as the independent
cross-check.

Early spot-checks looked genuinely promising — a couple of single calls on
individual frames landed close to where a person would say the pipette
actually was. But a full re-run of the evaluation harness across all 7 files
told a different, more honest story: **4 "wrong" verdicts versus the old
approach's 3**, and on the five still images specifically, 3-of-5 plausible
versus the old approach's 4-of-5. One file in particular — `frame_4` —
*regressed*: it had been "plausible" at 81.90° under the old approach, and
came back "wrong" at 47.64° under the new one. We caught this because we ran
the *full* comparison rather than trusting the spot-checks, and we said so
plainly rather than quietly moving on.

So why did a change that removed a *proven* failure mode make things worse,
not better? Digging into it surfaced something we hadn't fully appreciated
going in, and it's worth explaining carefully because it's the crux of the
whole detour:

**Asking for a precise point is a much less forgiving task than asking for a
loose region.** A bounding box is *forgiving* of small placement error — if
the model's idea of "where the pipette is" is off by twenty or thirty pixels
in any direction, the box's rough center and shape barely change, and the
crop handed downstream still mostly contains the right thing. A *single
pixel coordinate* has no such cushion: the same twenty-or-thirty-pixel wobble
*is* the entire error, with nothing absorbing it.

And then that error gets **amplified**, not averaged out, by the geometry of
the calculation. `arctan2(Δy, Δx)` turns the *ratio* of two point-to-point
distances into an angle — and in these frames, the visible segment of shaft
between the two requested points is often only on the order of 100-200
pixels long. A 20-30 pixel placement wobble on a baseline that short isn't a
small relative error; it's a large one, and trigonometry turns "large
relative error in where two points are" into "tens of degrees of error in
the resulting angle." We confirmed this wasn't a video-sampling artifact by
calling the *exact same still image* three times in a row: the same frame
produced angles of 50.42°, 52.22°, and 40.29° — a roughly 12° spread, from
sampling noise alone, with zero motion, zero compression differences, zero
anything except the model's own call-to-call variability in exactly where it
decided to place two dots.

There's a second layer to this that's even more humbling: when we personally
zoomed into `frame_4` and tried to estimate its angle by eye, our own guess
(roughly 65-75°) sat *between* the tool's new estimate (~40-52°) and the
judge's estimate (~75-85°) — neither extreme looked obviously "right" and
the others "wrong." That's when it became clear that **the judge itself is
just another VLM doing the same kind of rough visual angle-guessing** that
the entire architecture was designed to avoid asking of the *measurement*
step. "The judge says it's wrong" doesn't cleanly mean "the detector is
wrong" — it might just as easily mean "the judge's own estimate, which has
unknown and uncharacterized error of its own, happened to land somewhere
else this time." That undercuts "count of wrong verdicts" as a clean,
trustworthy way to compare the two approaches — which leads directly to the
next question we had to answer honestly before going any further.

## 11. Could more testing have settled it? We concluded: no — and explaining why is itself the useful finding.

At this point the natural instinct is "let's just run the evaluation a few
more times and see which approach comes out ahead more often." We thought
hard about whether that would actually produce a trustworthy answer, and
concluded it wouldn't — for reasons worth spelling out, because "knowing when
more data collection won't help" is its own kind of engineering judgment.

For repeated trials to tell you which of two things is *really* better, the
**true difference between them** has to be larger than the **noise** in each
individual measurement — otherwise you're not detecting a signal, you're
just sampling noise and mistaking some of those samples for signal. Here, the
noise floor we'd just measured was enormous relative to anything we could
plausibly call a "true difference": **10-30+ degrees of swing from a single
model's repeated calls on the identical input**. Any genuine accuracy gap
between the bbox approach and the two-point approach would have to be
*larger* than that swing for repeated trials to reliably detect it — and we
have no reason to believe the gap between two reasonably-designed approaches
on the same dataset is anywhere near that large. Three more evaluation runs
would give us three more noisy numbers per approach; with a noise floor that
size and only 5 stills plus 2 clips to average over, three rounds wouldn't
come close to separating "approach A is genuinely better" from "approach A
got lucky this round."

It's worse than that, even, for the reason surfaced at the end of §10: the
**yardstick is also noisy**. The judge produces its own rough visual angle
estimate, with its own uncharacterized error, and we have no way to take that
apart from the detector's error using only "agree / disagree" verdicts. More
rounds would mean averaging over *both* unknowns at once, with no way to
credit or blame either one specifically.

So: **no, we don't believe more empirical rounds would have produced a
reliable answer**, and spending more API budget chasing one would have been
spending real cost to manufacture the appearance of rigor rather than the
substance of it. The honest move was to stop trying to let the data decide
between two options whose difference sits below the data's noise floor, and
instead **pick on theoretical grounds and say so plainly** — which is what we
did.

## 12. Why we picked the bounding-box design — the actual deciding argument

Here's the part that surprised us a little: when we laid the two designs side
by side on pure theory, it wasn't a landslide either way. **Both approaches
have a structural weakness that's likely to bite on a dataset like this one**
— they're just different weaknesses:

- The bbox approach is structurally vulnerable when the localized region is
  even roughly right but loose, *and* the scene around the target is
  cluttered with comparably-prominent structure (proven directly in §8 — and
  cluttered scenes are the norm here, not the exception).
- The two-point approach is structurally vulnerable when the visible target
  segment is short *and* the task demands precise point placement (measured
  directly in §10 — and short, partially-occluded views of the pipette are
  also the norm here, not the exception).

Neither is a "fixable with a better prompt" problem; both are consequences of
*what kind of question you're asking a probabilistic model to answer*, given
*what this dataset actually looks like*. On pure theoretical accuracy
potential, we'd call this close to a wash.

The thing that actually tipped the decision was a quieter, structural
argument about **how the confidence signal is built**, and it's the same idea
that made the localize/measure split valuable in the first place (§3): when
you compare two things to build a trust signal, the comparison is only
meaningful if the two things were produced by *comparable means*. The
bbox design keeps that property intact — **both** the vision-assisted angle
and the classical cross-check angle are produced by running the *exact same*
deterministic algorithm (`measure.measure_angle`: Canny edges, PCA axis fit,
the same fit-quality math) on two independently-chosen crops. Same yardstick,
different inputs — a genuinely fair, apples-to-apples comparison, and
disagreement between them says something meaningful: "these two
independently-chosen *regions* disagree," not "two fundamentally different
*kinds* of estimate happen to disagree for reasons that may have nothing to
do with where either one looked." The two-point design would have broken that
symmetry — comparing a raw `arctan2` on two coordinates against a PCA line
fit on an edge cloud — which quietly undermines the very confidence signal
the whole architecture leans on as its strongest correctness check in the
absence of ground truth.

So we **reverted to the bounding-box design** — not because we proved it's
more accurate (we explicitly couldn't prove that either way, per §11), but
because, on balance: (a) its weaknesses and the alternative's weaknesses are
roughly comparable in severity and likelihood here, so accuracy potential
doesn't clearly favor either one; (b) it preserves the apples-to-apples
comparison that the confidence model's strongest signal depends on; and (c)
it's the already-built, already-tested, already-integrated path — reverting
to it is the lower-risk choice, rather than shipping a newer, less-vetted
code path on the strength of a theoretical argument alone. `vision_client.py`
and `pipeline.py` now reflect this design (and document, in their own
docstrings, both the two-point detour and why it didn't ship — pointing back
here for the full story).

One more thing worth saying plainly: the non-determinism we measured turned
out **not** to be unique to the two-point design. We saw comparable swings —
three runs of `--use-vision` on the same `clip_2` produced three different
"representative frame" choices and three different headline angles (51.91°,
29.32°, 41.43°) — under the *original* bbox-based design too. That's not a
flaw either design introduced; it's an inherent property of **any pipeline
that puts a sampling-based model in the loop**. We think that's worth
surfacing prominently rather than burying — see the next section.

## 13. Honest limitations, and what we'd do with more time

- **The classical localizer is the weakest link, by a wide margin.** Sections
  4, 7, and 8 lay this out concretely with real numbers and real debug
  images. With more time, the right production answer is a small, fast,
  *locally-run* learned detector (e.g., a YOLO-style model fine-tuned on a
  few hundred labeled pipette frames spanning multiple labs/lighting/angles)
  — genuine learned recognition, with no per-call API cost, latency, or
  network dependency. We didn't pursue that here (§9, Option 3) because
  seven source files is nowhere near enough to train something that
  generalizes, and the brief is explicitly testing how candidates *use* AI —
  but it's the honest "what I'd actually ship at scale" answer.
- **`--use-vision` mode is genuinely non-deterministic**, and that's now a
  documented, surfaced property rather than a hidden one: running it twice on
  the same input can legitimately produce different numbers, because the
  underlying model's sampling varies call to call (§10, §12). For a tool
  whose purpose is *observability* — letting someone trust and act on a
  number — that's worth knowing about up front, not discovering by accident.
  A natural next step would be to call the vision step multiple times per
  frame and report a spread or an agreement-based confidence penalty when
  those calls disagree with each other, the same way the tool already
  penalizes disagreement *between* the vision and classical paths.
- **The LLM-as-judge validation has a real ceiling**, and we found it:
  the judge is itself a VLM doing rough visual angle estimation — the same
  fundamentally-imprecise task the whole architecture is built to avoid
  asking of its *measurement* step. "Judge says wrong" conflates "the
  detector is wrong" with "the judge's own independent guess landed
  somewhere else this time," and we have no way to cleanly separate those
  with the tools at hand (§10, §11). A sturdier validation would need actual
  ground-truth angle labels — hand-measured, ideally with a protractor
  against a calibrated reference — which we don't have for this dataset and
  couldn't reasonably produce within the time box.
- **Tracking is purely classical and purely positional** — it re-runs the
  shape heuristic in a constrained search window rather than using true
  visual tracking (optical flow, correlation filters). Reasonable first cut;
  a fast-moving pipette between vision-anchor points could in principle drift
  the anchor.
- **No automated test suite.** Validation here was empirical — running the
  tool against the provided files and visually inspecting intermediate crops
  and boxes to diagnose *why* something failed, which is exactly the loop
  that produced every finding in this document. Before extending this
  further, the first thing we'd add is fixture-based tests around
  `measure.py` (synthetic line images at known angles — cheap, deterministic,
  and would catch regressions in the core geometry immediately).

## 14. How AI was used, start to finish

This is worth being explicit and complete about, because the brief asks for
it directly and because the honest answer is more interesting than "we used
an API":

- **Design partner, before any code was written.** The classical-vs-vision-
  vs-hybrid tradeoff, the localize/measure split, and the confidence design
  were all talked through — including being argued out of an initial "pure
  classical is probably fine" instinct once the actual stakes (an
  AI-observability-for-science company evaluating this submission) were
  weighed honestly.
- **The shipped feature itself.** `--use-vision` is a real, working
  integration with Claude's vision API for open-set object localization — not
  a token gesture bolted on to check a box. `vision_client.py` documents
  exactly what it's asked to do, what it's deliberately *not* asked to do,
  and why that boundary is where it is.
- **Diagnostic instrument.** Debug visualizations — drawing each localizer's
  box directly on the actual frames — turned "the numbers look kind of off"
  into "here is *exactly* which wrong object each path is locking onto, and
  why a generic shape rule can't tell it apart from the real thing." That
  diagnostic loop is what turned "pure classical CV should be basically fine"
  into "this is a genuine open-set recognition problem" — a finding backed by
  evidence (specific images, specific scores, specific competing objects)
  rather than assertion.
- **Independent judge for validation**, via `evaluate.py` — used precisely
  *because* we lack ground truth, as the closest available approximation to
  an independent check (with its own real, now-documented limitations — §10,
  §13).
- **Subject of its own root-cause investigation.** The centrality-weighted-
  PCA test (§8), the repeated-call non-determinism measurement (§10), and the
  statistical-power reasoning about whether more evaluation rounds would help
  (§11) are all examples of treating "how well is the AI component actually
  performing, and why" as a first-class engineering question — measuring it,
  not assuming it, and being willing to report an honest "this didn't pan out
  the way we expected, and here's precisely why" rather than a polished story
  that skips the parts that didn't go cleanly.
- **A live collaboration, with real course-corrections.** A person caught a
  misreading of `frame_3` (we initially concluded, wrongly, that it had no
  visible pipette — see §7) and pushed back on a premature "this fixed it"
  read of early spot-checks (§10) before the fuller evaluation run showed a
  regression. Both corrections happened *during* the work, not after, and
  both are reflected honestly above rather than smoothed over. We think
  that back-and-forth — being willing to be redirected, catching your own
  overconfident reads, and writing down the moments it happened — is exactly
  the kind of process this document is meant to make visible.
