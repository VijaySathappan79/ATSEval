"""Interactive CLI for Resume Detection, Structure Rating, and 7-Axis ATS Evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from ats_api.services.analysis import analyze
from ats_api.services.file_extractor import extract_text_from_file

try:
    import spacy
except ImportError:
    spacy = None

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


def _load_spacy():
    if spacy is None:
        return None
    model_path = os.getenv("SPACY_MODEL_PATH", str(Path(__file__).resolve().parent / "ner_model"))
    try:
        return spacy.load(model_path)
    except Exception:
        return None


def _read_pasted_text() -> str:
    print("=" * 70)
    print("ATSEval Engineering Resume Evaluation CLI")
    print("Paste your OCR resume text below.")
    print("Type END on a new line and press Enter (or Ctrl+Z + Enter on Windows).")
    print("=" * 70)
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _print_report_rich(res: dict) -> None:
    console = Console()
    det = res["resume_detection"]

    # 1. Detection result
    if not det["is_resume"]:
        console.print(Panel(f"[bold red]{det['message']}[/bold red]\nReason: {det['reason']}", title="1. Resume Detection", expand=False))
        return

    det_msg = f"[bold green]{det['message']}[/bold green] ({det['reason']})"
    if det.get("warning"):
        det_msg = f"[bold yellow]WARNING: {det['warning']}[/bold yellow] ({det['reason']})"
    console.print(Panel(det_msg, title="1. Detection Result", expand=False))

    sa = res["structure_audit"]
    ocr = res["ocr_hygiene"]
    imp = res["impact_analysis"]

    # 2. Structure score and rating
    psb = res.get("projected_score_breakdown") or {}
    console.print(
        Panel(
            f"[bold cyan]Structure Score:[/bold cyan] {sa['structure_score']} / 100   "
            f"[bold green]Rating:[/bold green] {sa['structure_rating']}\n"
            f"[bold]Overall 7-Axis Score:[/bold] {res['overall_score']} / 100   "
            f"[bold]Projected:[/bold] {res['projected_score']} / 100 (+{psb.get('total_gain', 0)})",
            title="2. Structure Score & Rating",
            expand=False,
        )
    )

    ledger = res.get("score_ledger") or {}
    if ledger:
        ledger_table = Table(title="Overall Score Ledger")
        ledger_table.add_column("Dimension", style="cyan")
        ledger_table.add_column("Score", justify="right")
        ledger_table.add_column("Weight", justify="right")
        ledger_table.add_column("Weighted", justify="right")
        ledger_table.add_column("Status")
        for dim, entry in ledger.items():
            score_str = "not scored" if entry.get("score") is None else f"{entry['score']}"
            ledger_table.add_row(
                dim,
                score_str,
                f"{entry['weight']}",
                f"{entry['weighted_points']}",
                str(entry.get("confidence_or_status", "")),
            )
        console.print(ledger_table)

    if psb.get("per_suggestion_gains"):
        proj_lines = [
            f"- {c['category']}: +{c['estimated_gain']} ({c['next_step']})"
            for c in psb["per_suggestion_gains"]
        ]
        console.print(
            Panel(
                f"[bold]Overall:[/bold] {psb.get('overall_score')} -> [bold]Projected:[/bold] {psb.get('projected_score')} "
                f"(+{psb.get('total_gain')})\n"
                + "\n".join(proj_lines),
                title="Projected Score Breakdown",
                expand=False,
            )
        )

    # 3. Total words, words per section, bullet count, and page count
    sec_words = ", ".join(f"{k}={v['word_count']}" for k, v in sa["section_stats"].items())
    page_lbl = ocr.get("page_count_label", "estimated")
    console.print(
        Panel(
            f"[bold]Total Words:[/bold] {ocr['word_count']} (raw={ocr['raw_word_count']})\n"
            f"[bold]Words Per Section:[/bold] {sec_words}\n"
            f"[bold]Bullet Count:[/bold] {imp['bullet_quality']['bullet_count']}\n"
            f"[bold]Page Count:[/bold] {ocr['estimated_pages']} ({page_lbl})",
            title="3. Word, Bullet & Page Counts",
            expand=False,
        )
    )

    # 4. Section map showing order of sections found and any missing
    console.print(
        Panel(
            f"[bold]Section Order Found:[/bold] {' -> '.join(sa['section_order']) or 'None'}\n"
            f"[bold]Missing Sections:[/bold] {', '.join(sa['missing_sections']) or 'None'}",
            title="4. Section Map",
            expand=False,
        )
    )

    # 5. Points earned and lost for each rule, with the reason
    rule_table = Table(title="5. Structure Rule Breakdown")
    rule_table.add_column("Rule", style="cyan")
    rule_table.add_column("Category")
    rule_table.add_column("Earned", justify="right", style="green")
    rule_table.add_column("Lost", justify="right", style="red")
    rule_table.add_column("Reason")
    for r in sa["rule_breakdown"]:
        rule_table.add_row(r["rule"], r["category"], f"{r['earned']}/{r['max_points']}", f"{r['lost']}", r["reason"])
    console.print(rule_table)

    # 6. Top three fixes
    fixes_lines = [
        f"{idx}. [bold]{f['rule']}[/bold] (+{f['potential_points']} pts): {f['fix']} ({f['reason']})"
        for idx, f in enumerate(sa["top_three_fixes"], 1)
    ]
    console.print(Panel("\n".join(fixes_lines) or "No structure fixes needed.", title="6. Top Three Fixes", expand=False))

    # 7. Relevance Score (out of 10) & Evidence Table
    rel = res.get("evidence_consistency", {}).get("relevance_analysis")
    if rel:
        bd = rel["breakdown"]
        note_line = f"\n[yellow]{rel['note']}[/yellow]" if rel.get("note") else ""
        console.print(
            Panel(
                f"[bold cyan]Relevance Score:[/bold cyan] {rel['relevance_score_out_of_10']} / 10\n"
                f"Interests Backed={bd['interests_backed_points']}/4.0 | "
                f"Skills Used={bd['skills_used_points']} | "
                f"Work Fits={bd['work_fits_points']}/2.5{note_line}",
                title="7. Relevance Score",
                expand=False,
            )
        )
        if rel["interest_details"]:
            rel_table = Table(title="Areas of Interest Alignment")
            rel_table.add_column("Interest", style="cyan")
            rel_table.add_column("Skills")
            rel_table.add_column("Evidence (Exp/Projects)")
            rel_table.add_column("Link Type")
            rel_table.add_column("Status")
            for item in rel["interest_details"]:
                ev_list = item["supporting_experience"] + item["supporting_projects"]
                rel_table.add_row(
                    item["interest"],
                    ", ".join(item["supporting_skills"][:6]) or "-",
                    "; ".join(ev_list[:2]) or "-",
                    item.get("link_type", "-"),
                    item["status"],
                )
            console.print(rel_table)
        console.print(
            Panel(
                f"[bold]Skills With No Evidence:[/bold] {', '.join(rel['skills_with_no_evidence']) or 'None'}\n"
                f"[bold]Unlinked Projects:[/bold] {rel['unlinked_projects'] or 'None'}\n"
                f"[bold]Top Three Relevance Fixes:[/bold]\n" + "\n".join(f"- {f}" for f in rel["top_three_fixes"]),
                title="Relevance Gaps & Fixes",
                expand=False,
            )
        )

    # 8. AI Intelligence & Semantic Analysis
    ai = res.get("ai_intelligence")
    if ai:
        pstat = ai.get("provider_status", {})
        sem = ai.get("semantic_analysis", {})
        guid = ai.get("ai_guidance", {})
        ext = ai.get("structured_extraction", {})
        top_sem = ", ".join(
            f"{m['role']} ({m['semantic_score']})"
            for m in sem.get("role_competency_matches", [])[:3]
        ) or "None"
        from rich.markup import escape as rich_escape
        rw_lines = [
            f"- {rich_escape(rw['original_bullet'])}\n  -> [green]{rich_escape(rw['improved_rewrite'])}[/green]"
            for rw in guid.get("bullet_rewrites", [])[:2]
        ]
        prep_lines = [f"- {p}" for p in guid.get("interview_preparation", [])[:3]]
        console.print(
            Panel(
                f"[bold]AI Provider:[/bold] {pstat.get('provider')} (fallback_active={pstat.get('fallback_active')})\n"
                f"[bold]Verified Evidence:[/bold] {len(ext.get('skills_demonstrated', []))} demonstrated skills, "
                f"{len(ext.get('work_experience', []))} jobs, {len(ext.get('projects', []))} projects\n"
                f"[bold]Semantic Role Matches:[/bold] {top_sem}\n"
                f"[bold]RAG Guidance ({guid.get('career_stage', '')}):[/bold] {guid.get('rag_guidance_summary', '')}\n"
                + ("[bold]AI Bullet Rewrites:[/bold]\n" + "\n".join(rw_lines) + "\n" if rw_lines else "")
                + ("[bold]Interview Prep:[/bold]\n" + "\n".join(prep_lines) if prep_lines else ""),
                title="8. AI Intelligence & Semantic Analysis",
                expand=False,
            )
        )


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="ATSEval Resume Detection & Structure Evaluation CLI")
    parser.add_argument("--file", "-f", help="Path to a .txt, .docx, or .pdf resume file")
    parser.add_argument("--text", "-t", help="Resume text passed directly on command line")
    parser.add_argument("--jd", help="Optional job description text")
    parser.add_argument("--jd-file", help="Optional path to a job description text file")
    parser.add_argument("--role", "-r", help="Optional target role")
    parser.add_argument("--locale", help="Optional language/locale code (e.g. en, de, fr, es)")
    parser.add_argument("--region", help="Optional region code (e.g. US, IN, DE)")
    parser.add_argument("--json", action="store_true", help="Output raw JSON response")
    args = parser.parse_args(argv)

    actual_pages: Optional[int] = None
    if args.text is not None:
        resume_text = args.text
    elif args.file:
        resume_text, actual_pages = extract_text_from_file(args.file)
    elif not sys.stdin.isatty():
        resume_text = sys.stdin.read()
    else:
        resume_text = _read_pasted_text()

    if not resume_text.strip():
        print("This is not a resume.")
        print("Reason: Input is empty.")
        return 1

    jd_text = args.jd
    if not jd_text and args.jd_file:
        jd_text, _ = extract_text_from_file(args.jd_file)

    result = analyze(
        resume_text=resume_text,
        job_description=jd_text,
        nlp=_load_spacy(),
        target_role=args.role,
        locale=args.locale,
        region=args.region,
        actual_page_count=actual_pages,
    )

    if args.json or not HAS_RICH:
        if not args.json and not result["resume_detection"]["is_resume"]:
            print(result["resume_detection"]["message"])
            print(f"Reason: {result['resume_detection']['reason']}")
            return 1
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_report_rich(result)

    return 0 if result["resume_detection"]["is_resume"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
