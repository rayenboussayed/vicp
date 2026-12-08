"""Plan and run a three-size conference splash screen as a batch render.

Builds one :class:`~vicp.core.batch_render.RenderJob` per screen size,
validates and plans them with :func:`~vicp.core.batch_render.plan_batch`,
prints the round-robin split from :func:`~vicp.core.batch_render.partition`,
renders every job on three workers with :func:`~vicp.core.batch_render.execute`
(each job draws its own SVG splash) and saves the plan and run summary with
:func:`~vicp.core.batch_render.summarize`.

Run from the repository root::

    python examples/splash.py
"""

from __future__ import annotations

import json
from pathlib import Path

from vicp.core.batch_render import RenderJob, execute, partition, plan_batch, resume, summarize
from vicp.core.svg_scene import SvgNode, circle, rect, render, svg, text

OUT_DIR = Path(__file__).resolve().parent / "out"
SIZES: dict[str, tuple[int, int]] = {
    "portrait": (1080, 1920),
    "landscape": (1920, 1080),
    "square": (1080, 1080),
}
TITLE = "VICP"
TAGLINE = "video in code, in person"
WHEN = "December 2026 - San Francisco"


def _jobs() -> list[dict[str, object]]:
    """One 2 s render job per splash size."""
    return [
        {
            "id": f"splash-{name}",
            "timeline_path": f"timelines/{name}.json",
            "output_path": f"splash_{width}x{height}.svg",
            "start_f": 0,
            "end_f": 60,
            "profile": name,
        }
        for name, (width, height) in SIZES.items()
    ]


def _splash(width: int, height: int) -> SvgNode:
    """A splash sized to its screen: ringed title, rule, tagline and date."""
    title_size = round(min(width, height) * 0.16)
    cx, cy = width / 2, height / 2
    return svg(
        width,
        height,
        [
            rect(0, 0, width, height, fill="#0f1220"),
            circle(cx, cy - title_size * 0.35, title_size * 0.95, fill="none", stroke="#ff5a36", stroke_width=5),
            text(cx, cy, TITLE, size=title_size, fill="#f5f7fa", anchor="middle"),
            rect(cx - width * 0.08, cy + title_size * 0.55, width * 0.16, 5, fill="#ff5a36"),
            text(cx, cy + title_size * 1.05, TAGLINE, size=round(title_size * 0.22), fill="#9aa4b2", anchor="middle"),
            text(cx, height * 0.88, WHEN, size=round(title_size * 0.16), fill="#ff5a36", anchor="middle"),
        ],
    )


def main(out_dir: Path | None = None) -> None:
    """Render the three splash sizes and write ``splash_plan.json``."""
    target = out_dir if out_dir is not None else OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    jobs = _jobs()
    plan = plan_batch(jobs)
    print(f"plan: {len(plan.jobs)} jobs, {plan.total_frames} frames, ~{plan.estimated_seconds:.1f}s")
    for worker, bucket in enumerate(partition(jobs, workers=2)):
        print(f"worker {worker}: {', '.join(str(job['id']) for job in bucket)}")

    def render_job(job: RenderJob) -> str:
        width, height = SIZES[job.profile]
        path = target / job.output_path
        path.write_text(render(_splash(width, height)), encoding="utf-8")
        return str(path)

    results = execute(plan, render_job, workers=3)
    for result in results:
        status = "ok" if result.ok else f"FAILED: {result.error}"
        print(f"{result.job_id}: {status} ({result.frames} frames) -> {result.output}")
    summary = summarize(results)
    left = resume(plan, results[:1])
    print(f"summary: {summary}")
    print(f"resume after one result: {len(left.jobs)} jobs, {left.total_frames} frames left")

    report = {
        "sizes": {name: list(size) for name, size in SIZES.items()},
        "total_frames": plan.total_frames,
        "estimated_seconds": plan.estimated_seconds,
        "summary": summary,
        "outputs": [result.output for result in results],
    }
    report_path = target / "splash_plan.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {report_path} and {len(results)} splash SVGs")


if __name__ == "__main__":
    main()
