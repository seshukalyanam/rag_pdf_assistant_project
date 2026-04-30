from pathlib import Path

import fitz


def find_pdf_files(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"PDF folder not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir}. Add at least one PDF and run the build command again."
        )

    return pdf_files


def extract_text_from_pdf(pdf_path: Path) -> str:
    pages: list[str] = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"\n\n--- Source: {pdf_path.name}, Page {page_number} ---\n{text}")

    return "\n".join(pages)


def load_pdf_folder(data_dir: Path) -> str:
    combined_text: list[str] = []

    for pdf_path in find_pdf_files(data_dir):
        text = extract_text_from_pdf(pdf_path)
        if text:
            combined_text.append(text)

    full_text = "\n".join(combined_text).strip()
    if not full_text:
        raise ValueError("PDF files were found, but no readable text could be extracted.")

    return full_text
