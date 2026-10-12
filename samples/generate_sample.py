"""Script to programmatically generate samples/sample.pdf with proper Unicode font embedding."""

import os
import sys
import fitz


def get_system_unicode_font() -> str:
    """Locate a system TrueType font that contains Azerbaijani Latin glyphs."""
    windir = os.environ.get("WINDIR", "C:\\Windows")
    candidates = [
        os.path.join(windir, "Fonts", "segoeui.ttf"),
        os.path.join(windir, "Fonts", "calibri.ttf"),
        os.path.join(windir, "Fonts", "arial.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("No suitable Unicode font found on this system.")


def generate_sample_pdf(output_path: str = "samples/sample.pdf") -> str:
    """Generate a clean multi-page sample PDF containing Azerbaijani legal text."""
    font_path = get_system_unicode_font()
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_font(fontname="az_font", fontfile=font_path)
    p1.insert_text(
        (50, 72),
        "Maddə 1. Qanunun məqsədi və hüquqi əsasları.",
        fontname="az_font",
    )

    p2 = doc.new_page()
    p2.insert_font(fontname="az_font", fontfile=font_path)
    p2.insert_text(
        (50, 72),
        "Maddə 2. Əsas anlayışlar və təriflər.",
        fontname="az_font",
    )

    target_dir = os.path.dirname(output_path)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    doc.save(output_path)
    doc.close()
    return output_path


def generate_sample_docx(output_path: str = "samples/sample.docx") -> str:
    """Generate a clean sample DOCX containing Azerbaijani legal text."""
    import docx

    doc = docx.Document()
    doc.add_paragraph("Maddə 1. Qanunun məqsədi və hüquqi əsasları.")
    doc.add_paragraph("Maddə 2. Əsas anlayışlar və təriflər.")
    doc.add_paragraph("ə, Ə, ı, İ, ö, Ö, ü, Ü, ş, Ş, ç, Ç, ğ, Ğ")

    target_dir = os.path.dirname(output_path)
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    doc.save(output_path)
    return output_path


if __name__ == "__main__":
    pdf_out = generate_sample_pdf()
    print(f"Generated sample PDF at: {pdf_out}")
    docx_out = generate_sample_docx()
    print(f"Generated sample DOCX at: {docx_out}")

