import asyncio
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.extract import ConversionUnavailable, extract
from backend.llm import MODEL, NO_ANSWER, ModelUnavailable, Ollama
from backend.storage import ConcurrentQuestion, DocumentMissing, Store


LOG = logging.getLogger("uvicorn.error")
MAX_BYTES = 20 * 1024**2
COOKIE = "textmind_session"
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
templates = Jinja2Templates(directory=FRONTEND)


async def clean_up(store: Store):
    while True:
        await asyncio.sleep(15)
        try:
            await asyncio.to_thread(store.purge)
        except Exception:
            LOG.exception("Could not remove expired TextMind data")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = Store()
    await asyncio.to_thread(store.initialize)
    app.state.store = store
    app.state.model = Ollama()
    cleanup = asyncio.create_task(clean_up(store))
    try:
        yield
    finally:
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup
        await app.state.model.client.aclose()


app = FastAPI(title="TextMind", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=os.getenv("TEXTMIND_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(","),
)
app.mount("/static", StaticFiles(directory=FRONTEND / "static", check_dir=False), name="static")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def owner(request: Request) -> str:
    return request.cookies.get(COOKIE, "")


def document_page(request: Request, name: str, *, status: int = 200, **context):
    return templates.TemplateResponse(request=request, name=name, context=context, status_code=status)


@app.middleware("http")
async def private_responses(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(DocumentMissing)
async def missing(request: Request, error: DocumentMissing):
    detail = "Документ удалён, истёк срок хранения или нет доступа."
    if request.url.path.startswith("/api/"):
        return JSONResponse({"detail": detail}, status_code=404)
    if request.headers.get("HX-Request") == "true":
        return HTMLResponse(f'<p class="error" role="alert">{detail} <a href="/">Загрузить файл</a></p>')
    return document_page(request, "index.html", status=404, error=detail)


async def index_document(request: Request, file: UploadFile, session: str):
    started = time.time()
    filename = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise HTTPException(415, "Выберите PDF или DOCX.")
    if len(filename) > 250:
        raise HTTPException(422, "Имя файла слишком длинное.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Максимальный размер файла — 20 МБ.")
    try:
        async with asyncio.timeout(30):
            source = await asyncio.to_thread(extract, data, suffix)
            vectors = await request.app.state.model.embed([item.text for item in source.fragments])
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except ConversionUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except ModelUnavailable as error:
        raise HTTPException(503, "Ollama или модель BGE-M3 недоступна. Повторите загрузку.") from error
    except TimeoutError as error:
        raise HTTPException(504, "Обработка не завершилась за 30 секунд. Повторите загрузку.") from error
    doc_id = uuid4().hex
    expires = await asyncio.to_thread(
        request.app.state.store.add, doc_id, session, filename, source, vectors, started,
    )
    return {"id": doc_id, "filename": filename, "pages": source.pages, "expires_at": expires}


async def respond(request: Request, doc_id: str, question: str):
    question = question.strip()
    if not 1 <= len(question) <= 1000:
        raise HTTPException(422, "Введите вопрос длиной до 1000 символов.")
    store = request.app.state.store
    session = owner(request)
    fragments, vectors, history = await asyncio.to_thread(store.context, doc_id, session)
    try:
        async with asyncio.timeout(15):
            citations = await request.app.state.model.answer(question, history, fragments, vectors)
    except (TimeoutError, ModelUnavailable) as error:
        raise HTTPException(503, "Модель недоступна или не ответила за 15 секунд. Повторите запрос.") from error
    answer = "\n\n".join(item["text"] for item in citations) if citations else NO_ANSWER
    turn = {"question": question, "answer": answer, "citations": citations}
    try:
        await asyncio.to_thread(store.append, doc_id, session, turn, len(history))
    except ConcurrentQuestion as error:
        raise HTTPException(409, "Другой ответ уже добавлен. Обновите диалог и повторите вопрос.") from error
    return turn


def set_session(request: Request, response: Response, session: str):
    if not owner(request):
        response.set_cookie(
            COOKIE, session, httponly=True, samesite="strict", secure=request.url.scheme == "https",
        )
    return response


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return document_page(request, "index.html")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json", title="TextMind — API",
        swagger_js_url="/static/swagger-ui-bundle.js", swagger_css_url="/static/swagger-ui.css",
        swagger_favicon_url="data:,", swagger_ui_parameters={"validatorUrl": None},
    )


@app.post("/", response_class=HTMLResponse)
async def upload_page(request: Request, file: UploadFile = File(...)):
    session = owner(request) or secrets.token_urlsafe(32)
    try:
        document = await index_document(request, file, session)
    except HTTPException as error:
        return document_page(request, "index.html", status=error.status_code, error=error.detail)
    return set_session(request, RedirectResponse("/documents/" + document["id"], status_code=303), session)


@app.get("/documents/{doc_id}", response_class=HTMLResponse)
def chat_page(request: Request, doc_id: UUID):
    store = request.app.state.store
    document = store.metadata(doc_id.hex, owner(request))
    return document_page(request, "chat.html", document=document, turns=store.turns(doc_id.hex, owner(request)))


@app.get("/documents/{doc_id}/source")
def source_page(request: Request, doc_id: UUID):
    pdf = request.app.state.store.source(doc_id.hex, owner(request))
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": 'inline; filename="source.pdf"'})


@app.get("/documents/{doc_id}/text", response_class=PlainTextResponse)
def extracted_text(request: Request, doc_id: UUID):
    fragments = request.app.state.store.fragments(doc_id.hex, owner(request))
    return "\n\n".join(f"Стр. {item.page}, абз. {item.paragraph}\n{item.text}" for item in fragments)


@app.post("/documents/{doc_id}/ask", response_class=HTMLResponse)
async def ask_page(request: Request, doc_id: UUID, question: str = Form(..., max_length=1000)):
    model_error = None
    try:
        await respond(request, doc_id.hex, question)
    except HTTPException as error:
        model_error = error.detail
    store = request.app.state.store
    document = await asyncio.to_thread(store.metadata, doc_id.hex, owner(request))
    turns = await asyncio.to_thread(store.turns, doc_id.hex, owner(request))
    partial = request.headers.get("HX-Request") == "true"
    return document_page(
        request, "conversation.html" if partial else "chat.html",
        document=document, turns=turns, error=model_error, question=question if model_error else "",
    )


@app.post("/documents/{doc_id}/delete")
def delete_page(request: Request, doc_id: UUID):
    request.app.state.store.delete(doc_id.hex, owner(request))
    return RedirectResponse("/", status_code=303)


@app.post("/api/documents", status_code=201)
async def upload_document(request: Request, file: UploadFile = File(...)):
    session = owner(request) or secrets.token_urlsafe(32)
    document = await index_document(request, file, session)
    return set_session(request, JSONResponse(document, status_code=201), session)


@app.get("/api/documents/{doc_id}")
def read_document(request: Request, doc_id: UUID):
    store = request.app.state.store
    return {
        **store.metadata(doc_id.hex, owner(request)),
        "turns": store.turns(doc_id.hex, owner(request)),
        "source_url": f"/documents/{doc_id.hex}/source",
        "text_url": f"/documents/{doc_id.hex}/text",
    }


@app.post("/api/documents/{doc_id}/questions")
async def ask_document(request: Request, doc_id: UUID, body: Question):
    return await respond(request, doc_id.hex, body.question)


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(request: Request, doc_id: UUID):
    request.app.state.store.delete(doc_id.hex, owner(request))
    return Response(status_code=204)


@app.get("/api/model-check")
async def model_check(request: Request):
    try:
        async with asyncio.timeout(15):
            answer = await request.app.state.model.chat("Ты работаешь?", "Ответь одним словом.")
    except (TimeoutError, ModelUnavailable) as error:
        raise HTTPException(503, f"Локальная модель {MODEL} недоступна.") from error
    return {"model_answer": answer}
