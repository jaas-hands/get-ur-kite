# Final report

Edit `main.tex`; `main.pdf` is the current eight-page review draft. This folder is the working report source from now on. The Google Doc is a separate review copy and does not sync automatically.

- `references.bib`: research citations.
- `figures/`: architecture diagram and repeated-call plot.
- `corl_2024.sty` and `corlabbrvnat.bst`: course template files; keep unchanged.
- `REVIEW_NOTES.md`: remaining teammate confirmations and pending evaluations.
- `RESULT_SOURCES.md`: readouts for the RT1 and Shadow update.

## Build and review

Open `main.tex` in the local editor for a PDF preview. To refresh the PDF stored here, run from this folder with Tectonic installed:

```sh
tectonic -X compile main.tex --outdir . --keep-logs
```

Check the PDF before committing both source changes and the updated PDF. Keep the final submission within 4–8 pages and resolve the brown review notes. Overleaf is optional; no ZIP is needed for this workflow.

The current draft includes RT1 contact and task policy results, completed Shadow recorded intent runs, and the collision settings limitation. Additional hand policy evaluations and the proposed RT1 robustness training remain pending. Results were checked against the team readouts, and all eight PDF pages were inspected. The Google Doc contains the same report text and tables; its review highlighting and page layout differ from the submission PDF.
