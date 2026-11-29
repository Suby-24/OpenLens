"""Create a private, offline HTML directory from category prediction CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from .channels import read_channels
from .consumption import build_consumption, render_consumption


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"Missing required columns in {path}: {', '.join(sorted(required))}")
        return list(reader)


def build_directory(upper_path: Path, sub_paths: list[Path]) -> tuple[dict, int]:
    """Match lower predictions to upper predictions by video ID."""
    upper = read_rows(upper_path, {"video_id", "title", "watch_count", "category_label",
                                   "predicted_label", "review_status"})
    lower: dict[str, dict[str, str]] = {}
    for path in sub_paths:
        for row in read_rows(path, {"video_id", "parent_category", "primary_label",
                                    "predicted_primary_label", "review_status"}):
            video_id = row["video_id"].strip()
            if not video_id or video_id in lower:
                raise ValueError(f"Missing or duplicate subcategory video ID: {video_id}")
            lower[video_id] = row

    directory: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    seen: set[str] = set()
    skipped = 0
    for row in upper:
        video_id = row["video_id"].strip()
        if not video_id or video_id in seen:
            raise ValueError(f"Missing or duplicate upper-category video ID: {video_id}")
        seen.add(video_id)
        parent = row["category_label"].strip() or row["predicted_label"].strip() or "상위 미분류"
        child_row = lower.get(video_id)
        if child_row and child_row["parent_category"].strip() != parent:
            skipped += 1
            child_row = None
        child = (child_row["primary_label"].strip() or child_row["predicted_primary_label"].strip()) if child_row else "하위 미분류"
        directory[parent][child].append({
            "video_id": video_id, "title": row["title"], "watch_count": row["watch_count"],
            "upper_status": row["review_status"],
            "lower_status": child_row["review_status"] if child_row else "not_run",
            "secondary": child_row.get("secondary_labels", "") if child_row else "",
        })
    skipped += len(set(lower) - seen)
    return directory, skipped


def write_report(directory: dict, output: Path, skipped: int = 0, *,
                 overwrite: bool = False, source_note: str = "",
                 consumption: dict | None = None) -> Path:
    """Write a standalone tree; automatic reports explicitly allow replacement."""
    if output.exists() and not overwrite:
        raise FileExistsError(f"Report already exists: {output}")
    total = sum(len(videos) for children in directory.values() for videos in children.values())
    parts = []
    for parent, children in sorted(directory.items()):
        parent_count = sum(len(videos) for videos in children.values())
        child_parts = []
        for child, videos in sorted(children.items(), key=lambda item: (-len(item[1]), item[0])):
            items = []
            for video in sorted(videos, key=lambda item: (-int(item["watch_count"]), item["title"])):
                url = "https://www.youtube.com/watch?v=" + quote(video["video_id"], safe="")
                title = escape(video["title"] or video["video_id"])
                secondary = f" · 보조: {escape(video['secondary'])}" if video["secondary"] else ""
                items.append(
                    f'<li><a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
                    f'<span class="meta"> · {escape(video["watch_count"])}회'
                    f' · 상위 {escape(video["upper_status"])}'
                    f' · 하위 {escape(video["lower_status"])}{secondary}</span></li>'
                )
            child_parts.append(
                f'<details class="child"><summary>{escape(child)} <span>{len(videos):,}개</span></summary>'
                f'<ul>{"".join(items)}</ul></details>'
            )
        parts.append(
            f'<details class="parent"><summary>{escape(parent)} <span>{parent_count:,}개</span></summary>'
            f'<div class="children">{"".join(child_parts)}</div></details>'
        )
    warning = (f'<p class="warning">상위 결과와 맞지 않거나 없는 하위 결과 {skipped:,}건은 제외했습니다.</p>'
               if skipped else "")
    document = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenLens 카테고리 탐색</title>
<style>
body {{max-width:1100px;margin:32px auto;padding:0 20px;font:15px/1.6 system-ui,sans-serif;color:#202124;background:#fafafa}}
h1 {{font-size:1.6rem}} .note,.meta {{color:#60656b}} .warning {{color:#a34321}}
.parent,.child {{margin:8px 0;background:white;border:1px solid #ddd;border-radius:8px}}
summary {{cursor:pointer;padding:10px 14px;font-weight:600}} summary span {{float:right;color:#60656b;font-weight:400}}
.children {{padding:0 14px 12px 24px}} ul {{margin:0;padding:0 18px 12px 36px}} li {{padding:4px 0;overflow-wrap:anywhere}}
a {{color:#1759a5;text-decoration:none}} a:hover {{text-decoration:underline}}
@media(max-width:600px) {{body {{margin:16px auto;padding:0 12px}} .meta {{display:block}}}}
</style></head><body>
{render_consumption(consumption) if consumption is not None else '<h1>OpenLens 카테고리 탐색</h1>'}
<h2 class="library-heading">콘텐츠 보관함</h2>
<p class="note">상위 카테고리 {len(directory):,}개 · 영상 {total:,}개 · 카테고리를 펼쳐 개별 영상을 확인하세요.</p>
{warning}
<details class="source-details"><summary>분류 상태와 결과 출처</summary>
<p>{escape(source_note)}</p><p>예측 결과는 정답이 아니며 review_needed는 검토가 필요합니다.
ai_suggested는 제목 단서로 만든 제안입니다.</p></details>
<main>{''.join(parts)}</main>
</body></html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        atomic_write(output, document)
    else:
        with output.open("x", encoding="utf-8") as file:
            file.write(document)
    return output


def atomic_write(path: Path, text: str) -> None:
    """Replace a generated file only after its new content is fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as file:
            temporary = Path(file.name)
            file.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_channels(path: Path | None) -> dict[str, tuple[str, str]] | None:
    """Read the optional channel lookup; dashboards still work without it."""
    return read_channels(path) if path and path.exists() else None


def register_latest_results(upper: Path, subcategories: list[Path], *,
                            project_root: Path | None = None, records: Path | None = None,
                            timezone_name: str = "Asia/Dubai") -> Path:
    """Register explicit model outputs and rebuild the same current report."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    upper = upper.resolve()
    upper_rows = read_rows(upper, {"video_id", "category_label", "predicted_label"})
    expected: dict[str, set[str]] = defaultdict(set)
    for row in upper_rows:
        parent = row["category_label"].strip() or row["predicted_label"].strip()
        expected[parent].add(row["video_id"].strip())
    sources: dict[str, str] = {}
    for path in subcategories:
        path = path.resolve()
        rows = read_rows(path, {"parent_category", "video_id"})
        parents = {row["parent_category"].strip() for row in rows}
        if len(parents) != 1:
            raise ValueError(f"Latest subcategory result must contain one parent: {path}")
        parent = next(iter(parents))
        if parent in sources:
            raise ValueError(f"Duplicate latest subcategory result: {parent}")
        if {row["video_id"].strip() for row in rows} != expected.get(parent, set()):
            raise ValueError(f"{parent}: lower results do not match the current upper video list")
        sources[parent] = str(path)

    directory, skipped = build_directory(upper, [Path(p) for p in sources.values()])
    report = root / "artifacts/category-directory.html"
    note = f"최신 학습 결과 · 상위: {upper.name} · 하위: {', '.join(sorted(sources)) or '아직 없음'}. 브라우저를 새로고침하면 갱신된 보고서를 볼 수 있습니다."
    # All sources are validated before replacing the generated report or registry.
    records = records or root / "data/records/youtube-watch-events.csv"
    channels = load_channels(root / "data/records/youtube-video-channels.csv")
    consumption = build_consumption(directory, records, timezone_name, channels) if records.exists() else None
    write_report(directory, report, skipped, overwrite=True, source_note=note,
                 consumption=consumption)
    registry = root / "data/predictions/latest-results.json"
    atomic_write(registry, json.dumps({"upper": str(upper), "subcategories": sources,
                                       "records": str(records), "timezone": timezone_name},
                                      ensure_ascii=False, indent=2))
    return report


def report_after_training(prediction: Path, *, parent: str | None = None,
                          project_root: Path | None = None) -> Path | None:
    """Update the report after a successful CLI run without failing the training."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    try:
        if parent is None:
            # A new upper run invalidates older lower assignments.
            report = register_latest_results(prediction, [], project_root=root)
        else:
            registry = root / "data/predictions/latest-results.json"
            if not registry.exists():
                raise ValueError("Register an upper result with browse_categories --latest first")
            state = json.loads(registry.read_text(encoding="utf-8"))
            rows = read_rows(prediction, {"parent_category"})
            if not rows or any(row["parent_category"].strip() != parent for row in rows):
                raise ValueError(f"Prediction CSV does not belong to {parent}")
            sources = dict(state["subcategories"])
            sources[parent] = str(prediction.resolve())
            report = register_latest_results(Path(state["upper"]),
                                             [Path(p) for p in sources.values()], project_root=root,
                                             records=Path(state["records"]) if state.get("records") else None,
                                             timezone_name=state.get("timezone", "Asia/Dubai"))
        print(f"자동 갱신 보고서: {report}")
        return report
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"학습 결과는 저장됐지만 HTML 갱신에 실패했습니다: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Browse private category predictions as an HTML tree")
    parser.add_argument("upper", type=Path, help="Upper-category prediction CSV")
    parser.add_argument("--subcategory", type=Path, action="append", default=[],
                        help="Subcategory prediction CSV; repeat for multiple parents")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--records", type=Path, help="Personal watch-event CSV for consumption statistics")
    parser.add_argument("--channels", type=Path, help="Private video-to-channel CSV from openlens.channels")
    parser.add_argument("--timezone", default="Asia/Dubai", help="Timezone used for calendar months")
    parser.add_argument("--latest", action="store_true",
                        help="Register model results and update artifacts/category-directory.html")
    args = parser.parse_args()
    if args.latest and args.output:
        parser.error("--latest uses a fixed report path; do not combine it with --output")
    if not args.latest and args.output is None:
        parser.error("--output or --latest is required")
    try:
        if args.latest:
            output = register_latest_results(args.upper, args.subcategory, records=args.records,
                                             timezone_name=args.timezone)
        else:
            directory, skipped = build_directory(args.upper, args.subcategory)
            consumption = (build_consumption(directory, args.records, args.timezone, load_channels(args.channels))
                           if args.records else None)
            output = write_report(directory, args.output, skipped, consumption=consumption)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"로컬 보고서: {output}")
    print("개인 시청 제목이 포함되므로 GitHub에 올리거나 공유하지 마세요.")


if __name__ == "__main__":
    main()
