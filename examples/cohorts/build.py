"""Build a standalone walkthrough with the bundled cohort records."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAGE = ROOT / "index.html"


def build():
    payload = (HERE / "examples.json").read_text(encoding="utf-8").replace("<", "\\u003c")
    adapter = "\n".join((HERE / f).read_text() for f in ("cohort-metrics.js", "query-adapter.js"))
    bootstrap = (f'<script type="application/json" id="cohort-examples">{payload}</script>\n'
                 f'<script>\n{adapter}\n</script>\n')
    html = PAGE.read_text()
    marker = "<script>\n   (function(){"
    if html.count(marker) != 1:
        raise ValueError("Cannot locate the walkthrough entry script")
    return html.replace(marker, bootstrap + marker)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "downloads/cohorts/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
