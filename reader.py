import openpyxl
import pymupdf

from llm import ask_llm

DESCRIBE = "Write all the words you see in this picture. Then describe the picture in 2 sentences."


def open_file(path):
    # PyMuPDF opens PDF, Word, PowerPoint and photos; Excel and all other files are opened as plain text
    if path.suffix.lower() == ".xlsx":
        sheets = openpyxl.load_workbook(path, data_only=True)
        rows = [row for sheet in sheets for row in sheet.iter_rows(values_only=True)]
        text = "\n".join(" | ".join(str(cell) for cell in row if cell is not None) for row in rows)
        return pymupdf.open(stream=text.encode(), filetype="txt")
    try:
        return pymupdf.open(path)
    except Exception:
        return pymupdf.open(stream=path.read_text("utf-8").encode(), filetype="txt")


def get_picture(path, number):
    # Turn one page into a picture that the model and the user can look at
    with open_file(path) as file:
        page = file[number - 1]
        zoom = 1200 / max(page.rect.width, page.rect.height)
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("jpg")


def read_pages(path):
    # Return (page number, text) for every page; a page without much text is described by the model
    with open_file(path) as file:
        pages = [(n, page.get_text(), bool(page.get_images())) for n, page in enumerate(file, start=1)]
        is_photo = not file.is_pdf and len(pages) == 1 and not pages[0][1].strip()
    for number, text, has_photo in pages:
        if len(text.split()) < 20 and (has_photo or is_photo):
            text = f"Picture: {text} {ask_llm(DESCRIBE, get_picture(path, number))}"
        yield number, text.replace("\x00", "")