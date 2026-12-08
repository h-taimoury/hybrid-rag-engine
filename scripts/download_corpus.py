from pathlib import Path
import subprocess
import pymupdf

CORPUS = [
    {
        "doc_id": "aws-apigw-private",
        "filename": "aws-apigw-private.pdf",
        "url": "https://docs.aws.amazon.com/pdfs/whitepapers/latest/best-practices-api-gateway-private-apis-integration/best-practices-api-gateway-private-apis-integration.pdf",
        "max_pages": None,
    },
    {
        "doc_id": "bosch-bme680",
        "filename": "bosch-bme680.pdf",
        "url": "https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bme680-ds001.pdf",
        "max_pages": None,
    },
    {
        "doc_id": "alphabet-10q",
        "filename": "alphabet-10q.pdf",
        "url": "https://s206.q4cdn.com/479360582/files/doc_financials/2026/q3/GOOG-10-Q-Q3-2026.pdf",
        "max_pages": 32,
    },
]


def download_file(url: str, dest: Path) -> None:
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "-A",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            url,
            "-o",
            str(dest),
        ],
        check=True,
    )
    if dest.read_bytes()[:5] != b"%PDF-":
        raise RuntimeError(f"Downloaded response from {url} is not a valid PDF.")


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in CORPUS:
        dest = out_dir / str(item["filename"])
        raw_path = out_dir / f".tmp_{item['filename']}"

        if dest.exists() and dest.stat().st_size > 0:
            raw_path.unlink(missing_ok=True)
            source_path = dest
            print(f"Using existing {dest.name}...")
        else:
            print(f"Downloading {item['doc_id']}...")
            download_file(str(item["url"]), raw_path)
            source_path = raw_path

        doc = pymupdf.open(source_path)
        max_pages = item["max_pages"]
        if isinstance(max_pages, int) and len(doc) > max_pages:
            trimmed = pymupdf.open()
            trimmed.insert_pdf(doc, from_page=0, to_page=max_pages - 1)
            doc.close()
            trimmed.save(dest)
            trimmed.close()
            raw_path.unlink(missing_ok=True)
            print(f"  Saved {dest.name} (trimmed to {max_pages} pages)")
        else:
            page_count = len(doc)
            doc.close()
            if source_path != dest:
                source_path.replace(dest)
            print(f"  Saved {dest.name} ({page_count} pages)")


if __name__ == "__main__":
    main()
