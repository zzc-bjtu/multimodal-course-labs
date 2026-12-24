"""Command-line interface for the local-multimodal-agent."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from . import __version__
from .config import DEFAULT_INDEX_DIR, resolve_index_path
from .encoders import CLIPImageEncoder, CLIPMultilingualTextEncoder, E5TextEncoder
from .organizer import add_paper, index_images, index_papers, organize_papers
from .store import LibraryStore


class CliError(Exception):
    """A clean error message for the user (no traceback)."""


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _add_common_options(parser: argparse.ArgumentParser) -> None:
    """Allow --index-dir/--models-dir both before and after the command."""
    parser.add_argument("--index-dir", dest="index_dir", type=Path, default=argparse.SUPPRESS,
                        help="directory containing index.sqlite (default: .mma)")
    parser.add_argument("--models-dir", dest="models_dir", type=Path, default=argparse.SUPPRESS,
                        help="directory containing the downloaded ONNX models")
    parser.add_argument("--quiet", dest="quiet", action="store_true", default=argparse.SUPPRESS,
                        help="hide progress messages")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local multimodal paper & image helper: semantic search, topic filing, text-to-image.",
        epilog="Run 'python main.py <command> --help' for examples.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR,
                        help="directory containing index.sqlite (default: .mma)")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="directory containing the downloaded ONNX models")
    parser.add_argument("--quiet", action="store_true", help="hide progress messages")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("index_papers", aliases=["index-papers"], help="index PDFs under a directory")
    p.add_argument("directory", type=Path)
    p.add_argument("--force", action="store_true", help="re-index files even if unchanged")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_index_papers)

    p = sub.add_parser("index_images", aliases=["index-images"], help="index images under a directory")
    p.add_argument("directory", type=Path)
    p.add_argument("--force", action="store_true", help="re-index files even if unchanged")
    p.add_argument("--json", action="store_true")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_index_images)

    p = sub.add_parser("add_paper", aliases=["add-paper"], help="classify and move one PDF into a topic folder")
    p.add_argument("path", type=Path)
    p.add_argument("--topics", required=True,
                   help='comma-separated topic names, e.g. "Computer Vision,Natural Language Processing"')
    p.add_argument("--dry-run", action="store_true", help="classify but do not move the file")
    p.add_argument("--json", action="store_true")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_add_paper)

    p = sub.add_parser("organize_papers", aliases=["organize-papers"],
                       help="index and file every PDF under a directory by topic")
    p.add_argument("directory", type=Path)
    p.add_argument("--topics", required=True,
                   help='comma-separated topic names, e.g. "Computer Vision,Natural Language Processing"')
    p.add_argument("--dry-run", action="store_true", help="show the proposed filing without moving files")
    p.add_argument("--json", action="store_true")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_organize_papers)

    p = sub.add_parser("search_paper", aliases=["search-paper"], help="semantic search over indexed papers")
    p.add_argument("query", nargs="+", help="natural-language question")
    p.add_argument("--top-k", type=_positive_int, default=5)
    p.add_argument("--files-only", action="store_true", help="print only matching PDF paths")
    p.add_argument("--json", action="store_true")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_search_paper)

    p = sub.add_parser("search_image", aliases=["search-image"], help="text-to-image search over indexed images")
    p.add_argument("query", nargs="+", help="description of the wanted image")
    p.add_argument("--top-k", type=_positive_int, default=5)
    p.add_argument("--files-only", action="store_true", help="print only matching image paths")
    p.add_argument("--json", action="store_true")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_search_image)

    p = sub.add_parser("stats", help="show how many papers, chunks and images are indexed")
    p.add_argument("--json", action="store_true")
    _add_common_options(p)
    p.set_defaults(handler=_cmd_stats)
    return parser


def _logger(args: argparse.Namespace) -> Callable[[str], None]:
    if args.quiet:
        return lambda message: None
    stream = sys.stderr if args.json else sys.stdout

    def log(message: str) -> None:
        print(message, file=stream, flush=True)

    return log


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _index_path(args: argparse.Namespace) -> Path:
    return resolve_index_path(args.index_dir)


def _require_model_files(args: argparse.Namespace) -> None:
    from .config import MODEL_NAMES, model_is_ready

    missing = [name for name in MODEL_NAMES if not model_is_ready(name, args.models_dir)]
    if missing:
        raise CliError(
            "Missing model files: " + ", ".join(missing) + ". "
            "Run: python scripts/download_models.py"
        )


def _cmd_index_papers(args: argparse.Namespace) -> int:
    _require_model_files(args)
    report = index_papers(args.directory, _index_path(args), models_dir=str(args.models_dir) if args.models_dir else None,
                          force=args.force, log=_logger(args))
    if args.json:
        _print_json(report)
    else:
        print(f"Papers found: {report['found']} | newly indexed: {report['indexed']} | "
              f"unchanged: {report['skipped']} | new chunks: {report['chunks']}")
        for item in report["failures"]:
            print(f"  FAILED {item['path']}: {item['error']}")
        print(f"Index: {_index_path(args)}")
    return 1 if report["failures"] else 0


def _cmd_index_images(args: argparse.Namespace) -> int:
    _require_model_files(args)
    report = index_images(args.directory, _index_path(args), models_dir=str(args.models_dir) if args.models_dir else None,
                          force=args.force, log=_logger(args))
    if args.json:
        _print_json(report)
    else:
        print(f"Images found: {report['found']} | newly indexed: {report['indexed']} | unchanged: {report['skipped']}")
        for item in report["failures"]:
            print(f"  FAILED {item['path']}: {item['error']}")
        print(f"Index: {_index_path(args)}")
    return 1 if report["failures"] else 0


def _cmd_add_paper(args: argparse.Namespace) -> int:
    _require_model_files(args)
    result = add_paper(args.path, args.topics, _index_path(args),
                       models_dir=str(args.models_dir) if args.models_dir else None,
                       dry_run=args.dry_run, log=_logger(args))
    if args.json:
        _print_json(result)
    else:
        print("Topic ranking:")
        for item in result["scores"]:
            print(f"  {item['score']:.4f}  {item['topic']}")
        if result["moved"]:
            print(f"Moved to: {result['path']}")
        elif args.dry_run:
            print(f"Would move to: {result['path']}")
        else:
            print(f"Already in the chosen topic folder: {result['path']}")
    return 0


def _cmd_organize_papers(args: argparse.Namespace) -> int:
    _require_model_files(args)
    report = organize_papers(args.directory, args.topics, _index_path(args),
                             models_dir=str(args.models_dir) if args.models_dir else None,
                             dry_run=args.dry_run, log=_logger(args))
    if args.json:
        _print_json(report)
    else:
        index_report = report.get("index_report", {})
        print(f"Papers: {report['found']} | moved: {report['moved']} | already in place: {report['unchanged']} | "
              f"newly indexed: {index_report.get('indexed', 0)} | failures: {report['failed']}")
        for topic, count in report["counts"].items():
            print(f"  {topic}: {count}")
        for item in report["items"]:
            if "error" in item:
                print(f"  FAILED {item['source']}: {item['error']}")
        if args.dry_run:
            print("Dry run only: no files were moved.")
        print(f"Directory: {report['root']}")
    return 1 if report["failed"] else 0


def _cmd_search_paper(args: argparse.Namespace) -> int:
    _require_model_files(args)
    query = " ".join(args.query)
    encoder = E5TextEncoder(args.models_dir)
    query_vector = encoder.encode_queries([query])[0]
    with LibraryStore(_index_path(args)) as store:
        results = store.search_papers(query_vector, top_k=args.top_k, query=query)
    if args.json:
        payload = {"query": query, "results": results} if not args.files_only else \
            {"query": query, "files": [item["path"] for item in results]}
        _print_json(payload)
    elif args.files_only:
        for item in results:
            print(item["path"])
    elif not results:
        print("No results. Run 'python main.py index_papers <dir>' first or widen --top-k.")
    else:
        for number, item in enumerate(results, start=1):
            print(f"{number}. score={item['score']:.4f}  page {item['page']}/{item['page_count']}  {item['title']}")
            print(f"   {item['path']}")
            print(f"   {item['snippet']}")
    return 0


def _cmd_search_image(args: argparse.Namespace) -> int:
    _require_model_files(args)
    query = " ".join(args.query)
    encoder = CLIPMultilingualTextEncoder(args.models_dir)
    query_vector = encoder.encode_queries([query])[0]
    with LibraryStore(_index_path(args)) as store:
        results = store.search_images(query_vector, top_k=args.top_k)
    if args.json:
        payload = {"query": query, "results": results} if not args.files_only else \
            {"query": query, "files": [item["path"] for item in results]}
        _print_json(payload)
    elif args.files_only:
        for item in results:
            print(item["path"])
    elif not results:
        print("No results. Run 'python main.py index_images <dir>' first or widen --top-k.")
    else:
        for number, item in enumerate(results, start=1):
            print(f"{number}. score={item['score']:.4f}  {item['width']}x{item['height']}  {item['path']}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with LibraryStore(_index_path(args)) as store:
        stats = store.stats()
    if args.json:
        _print_json(stats)
    else:
        print(f"Papers: {stats['papers']} | chunks: {stats['chunks']} | images: {stats['images']} | "
              f"index size: {stats['db_bytes'] / (1024 * 1024):.2f} MiB")
        print(f"Index: {_index_path(args)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (CliError, FileNotFoundError, NotADirectoryError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
