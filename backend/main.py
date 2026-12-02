from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import httpx
import pymupdf
from docx.opc.exceptions import PackageNotFoundError
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from lxml.etree import XMLSyntaxError
from pydantic import BaseModel

from backend.extract import extract_text
from backend.llm import ask_model, summarize


app = FastAPI(title="TextMind")
templates = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "frontend")
MAX_BYTES = 20 * 1024**2


class DocumentResult(BaseModel):
    filename: str
    result: str
    model_status: Literal["ollama", "fallback"]


def process_upload(file: UploadFile) -> DocumentResult:
    filename = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise HTTPException(415, "Выберите PDF или DOCX.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Максимальный размер файла — 20 МБ.")
    try:
        text = extract_text(data, suffix)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except (pymupdf.FileDataError, BadZipFile, PackageNotFoundError, XMLSyntaxError, KeyError, RuntimeError) as error:
        raise HTTPException(422, "Не удалось открыть документ. Проверьте файл.") from error
    result, status = summarize(text)
    return DocumentResult(filename=filename, result=result, model_status=status)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/", response_class=HTMLResponse)
def upload_page(request: Request, file: UploadFile = File(...)):
    try:
        result = process_upload(file)
    except HTTPException as error:
        return templates.TemplateResponse(
            request=request, name="index.html",
            context={"error": error.detail}, status_code=error.status_code,
        )
    return templates.TemplateResponse(
        request=request, name="index.html", context={"result": result},
    )


@app.post("/api/documents", response_model=DocumentResult)
def upload_document(file: UploadFile = File(...)):
    return process_upload(file)


@app.get("/api/model-check")
def model_check():
    try:
        return {"model_answer": ask_model("Ответь одним словом: ты работаешь?")}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(503, "Ollama или модель qwen2.5:3b недоступна.") from error
