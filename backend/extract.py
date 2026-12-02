from io import BytesIO
from zipfile import ZipFile

import pymupdf
from docx import Document


def extract_text(data: bytes, suffix: str) -> str:
    if suffix == ".pdf":
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass or len(document) > 100:
                raise ValueError("Нужен PDF без пароля объёмом до 100 страниц.")
            text = "\n".join(page.get_text() for page in document)
    else:
        with ZipFile(BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 60 * 1024**2:
                raise ValueError("DOCX слишком велик после распаковки.")
        document = Document(BytesIO(data))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)

    if not text.strip():
        raise ValueError("В документе нет извлекаемого текста.")
    return text.strip()
