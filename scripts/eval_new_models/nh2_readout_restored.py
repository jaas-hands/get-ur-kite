# NH2 record readout (Simon chose this 2026-12-04, docs/nh2_live_plan.md): runs nh2_readout.py unchanged, except that a done marker reading "rc=0 (marker restored 2026-12-02 22:05 ...)" is read as
# "rc=0" (the 10 Inspire runs the plan's 22:05 amendment counted as finished). Nothing on disk is changed.
import pathlib, runpy, sys
#   python scripts/eval_new_models/nh2_readout_restored.py scripts/eval_new_models/nh2_readout.py --out-root <NH2 out>/s11000000 --report <report.md>
_rt = pathlib.Path.read_text
def read_text(self, *a, **k):
    t = _rt(self, *a, **k)
    if self.name == "done" and t.startswith("rc=0 (marker restored 2026-12-02 22:05"):
        return "rc=0\n"
    return t
pathlib.Path.read_text = read_text
sys.argv = [sys.argv[1]] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
