import os
import shutil
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import pymupdf


@dataclass(frozen=True)
class Fragment:
    page: int
    paragraph: int
    text: str


@dataclass(frozen=True)
class Source:
    pdf: bytes
    pages: int
    fragments: list[Fragment]


class ConversionUnavailable(Exception):
    pass


def convert_docx(data: bytes) -> bytes:
    try:
        with ZipFile(BytesIO(data)) as archive:
            if (
                "word/document.xml" not in archive.namelist()
                or any(name.lower().endswith("vbaproject.bin") for name in archive.namelist())
                or sum(item.file_size for item in archive.infolist()) > 60 * 1024**2
            ):
                raise ValueError("Недопустимый или слишком большой файл DOCX.")
    except BadZipFile as error:
        raise ValueError("Не удалось открыть DOCX. Проверьте файл.") from error

    installed = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "LibreOffice/program/soffice.com"
    executable = os.getenv("TEXTMIND_SOFFICE") or shutil.which("soffice")
    if not executable and installed.is_file():
        executable = str(installed)
    if not executable:
        raise ConversionUnavailable("Для документов DOCX нужен LibreOffice.")
    if os.name == "nt" and Path(executable).suffix.lower() == ".exe":
        console = Path(executable).with_suffix(".com")
        if console.is_file():
            executable = str(console)

    with TemporaryDirectory(prefix="textmind-") as directory:
        work = Path(directory)
        profile = work / "profile"
        (profile / "user").mkdir(parents=True)
        (profile / "user" / "registrymodifications.xcu").write_text(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item>'
            '<item oor:path="/org.openoffice.Office.Writer/Content/Update">'
            '<prop oor:name="Link" oor:op="fuse"><value>2</value></prop></item>'
            '</oor:items>',
            encoding="utf-8",
        )
        document = work / "document.docx"
        document.write_bytes(data)
        try:
            subprocess.run(
                [
                    executable, f"-env:UserInstallation={profile.as_uri()}",
                    "--headless", "--norestore", "--convert-to", "pdf:writer_pdf_Export",
                    "--outdir", str(work), str(document),
                ],
                check=True, capture_output=True, timeout=26,
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Преобразование DOCX заняло слишком много времени.") from error
        except OSError as error:
            raise ConversionUnavailable("Не удалось запустить LibreOffice.") from error
        except subprocess.CalledProcessError as error:
            raise ValueError("Не удалось преобразовать DOCX в PDF.") from error
        target = document.with_suffix(".pdf")
        if not target.is_file() or target.stat().st_size > 30 * 1024**2:
            raise ValueError("Не удалось подготовить PDF-копию допустимого размера.")
        return target.read_bytes()


def extract(data: bytes, suffix: str) -> Source:
    pdf = data if suffix == ".pdf" else convert_docx(data)
    try:
        with pymupdf.open(stream=pdf, filetype="pdf") as document:
            if not document.is_pdf or document.needs_pass or not 1 <= len(document) <= 100:
                raise ValueError("Нужен документ без пароля объёмом от 1 до 100 страниц.")
            fragments = []
            for number, page in enumerate(document, start=1):
                paragraph = 0
                for block in page.get_text("blocks", sort=True):
                    if block[6] != 0:
                        continue
                    text = " ".join(block[4].split())
                    if not text:
                        continue
                    paragraph += 1
                    while len(text) > 1400:
                        split = text.rfind(" ", 700, 1400)
                        split = split if split != -1 else 1400
                        fragments.append(Fragment(number, paragraph, text[:split]))
                        text = text[split:].lstrip()
                    fragments.append(Fragment(number, paragraph, text))
            if not fragments:
                raise ValueError("В документе нет текстового слоя. Сканирование и OCR не поддерживаются.")
            if sum(len(fragment.text) for fragment in fragments) > 900_000:
                raise ValueError("Документ содержит слишком много текста для локальной обработки.")
            # Copy page content without source actions, links, or embedded files.
            with pymupdf.open() as clean:
                for page in document:
                    copy = clean.new_page(width=page.rect.width, height=page.rect.height)
                    if page.get_contents():
                        copy.show_pdf_page(copy.rect, document, page.number, rotate=-page.rotation)
                clean_pdf = clean.tobytes(garbage=4, deflate=True)
            return Source(clean_pdf, len(document), fragments)
    except pymupdf.FileDataError as error:
        raise ValueError("Не удалось открыть PDF. Проверьте файл.") from error
