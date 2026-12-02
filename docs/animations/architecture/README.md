# Architecture explainer animation (Manim CE)

A ~3 min, 3b1b-style explainer of the J1 hand decoder (`JointContactGET`) and how it combines KITE and GET.
Audience: the project team. Every technical claim is taken from `src/getkite/decoder/` and `docs/`. Illustrations that are
not code facts (the attention-bias pattern, the 1-D closed-loop model, the step-size curves) are labelled on screen.

| scene | content | sources |
|---|---|---|
| `S1Problem` | contacts on an object → wrist (R, t) + joints q, for any hand | `multifamily.py`, `robots.py`, configs |
| `S2Kite` | frozen ψ → z; KITE's decoder needs per-hand heads | `kite_release.py`, `intent.py` |
| `S3Get` | root / joint / surface tokens, Fourier features, graph-biased attention, residual heads | `get_scratch.py` |
| `S4J1` | z → contact-set predictor → pack → start-wrist frame → GET; joint losses and gradient paths; model sizes | `joint_contact_get.py`, `spatial_bridge.py`, `train_joint.py`, `cf3e_long_hf.json`, `cf3f_big_hf.json` |
| `S5ClosedLoop` | coda: gain, step cap, far-start tail (CF-3h) | `docs/closed_loop_sim.md`, `docs/cf3h_tail_finetune.md`, `docs/cf3i_proposal.md` |

## Render

Needs Manim Community Edition (tested 0.22.1), ffmpeg, a LaTeX install with `dvisvgm`, and the Lato font.

```bash
pip install manim            # plus: apt-get install libpango1.0-dev texlive-latex-extra dvisvgm fonts-lato
cd docs/animations/architecture
# preview (480p15)
manim -ql hand_decoder.py S1Problem S2Kite S3Get S4J1 S5ClosedLoop
# final (1080p60)
manim -qh hand_decoder.py S1Problem S2Kite S3Get S4J1 S5ClosedLoop
# join into one file
cd media/videos/hand_decoder/1080p60
printf "file '%s.mp4'\n" S1Problem S2Kite S3Get S4J1 S5ClosedLoop > list.txt
ffmpeg -f concat -safe 0 -i list.txt -c copy hand_decoder_explainer.mp4
```

Rendered MP4s are not committed (`media/` is git-ignored here).

## Short clips (concept level, no training details)

`short_clips.py` has two standalone scenes:

- `ProblemFormulation` (~30 s): contacts c, start state s₀ and hand description H go into f_θ, which returns the goal wrist
  (R, t) and joints q, for any hand.
- `Method` (~60 s): ψ (KITE, frozen) → intent z → explicit contact set → start-wrist frame → GET graph tokens →
  wrist and joint updates.

```bash
manim -qh short_clips.py ProblemFormulation Method
```

## Method diagram (light theme, for the white slide deck)

`method_diagram.py`: KITE's frozen part (contacts → ψ → z) and our trained decoder (contact-set predictor → exact map into the
start-wrist frame → GET tokens from the robot graph → graph transformer → wrist move + joint angles).

```bash
manim -qh method_diagram.py MethodDiagram       # animation (~25 s)
manim -qh -s method_diagram.py MethodDiagram    # final frame as a PNG
```
