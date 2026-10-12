import argparse
import sys
from src.document_ingestion import ingest_document


def main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("Academic PDF Translator - Project Foundation Initialized")

    parser = argparse.ArgumentParser(
        description="Academic PDF Translator - Document Ingestion (PDF & DOCX)."
    )
    parser.add_argument(
        "file_path",
        nargs="?",
        default=None,
        help="Path to the document file (PDF or DOCX) to extract text from.",
    )

    args = parser.parse_args()

    if args.file_path:
        result = ingest_document(args.file_path)

        if not result.get("success", False):
            print(f"Error: {result.get('error', 'Ingestion failed.')}", file=sys.stderr)
            sys.exit(1)

        source_fmt = result.get("source_format", "unknown")
        separator = "=" * 40

        if source_fmt == "pdf":
            print(f"\nExtracted {result['page_count']} page(s) from '{args.file_path}':\n")
            for page in result.get("pages", []):
                print(f"{separator}\nPage {page['page_number']}\n{separator}")
                if page.get("paragraphs"):
                    for para in page["paragraphs"]:
                        print(para["text"])
                else:
                    print("[No extractable text found on this page]")
                print()
        else:
            print(
                f"\nExtracted {result['paragraph_count']} paragraph(s) from '{args.file_path}' (format: {source_fmt.upper()}):\n"
            )
            for page in result.get("pages", []):
                for para in page.get("paragraphs", []):
                    print(f"{separator}\nParagraph {para['paragraph_id']}\n{separator}")
                    print(para["text"])
                    if para.get("footnotes"):
                        print("\nAssociated Footnotes:")
                        for fn in para["footnotes"]:
                            print(f"  [{fn['footnote_id']}] {fn['text']}")
                    print()


if __name__ == "__main__":
    main()

