# TextMind

TextMind — учебный веб-сервис для студентов, исследователей и специалистов, которые работают с объёмными документами. Скелет извлекает текст из PDF или DOCX и показывает результат обработки. В MVP запланированы вопросы по документу, точные цитаты с координатами и уточняющий диалог.

| Участник | Роль | GitHub |
|---|---|---|
| Марат Якубов | Владелец продукта, аналитик, риск-менеджер | [@Lo7al](https://github.com/Lo7al) |
| Марсель Гарипов | Технический лидер, UX-исследователь, методолог | [@aclean](https://github.com/aclean) |

Группа — РПО-24/1. [Доска проекта TextMind](https://ru.yougile.com/team/bd1ab422db30/TextMind)

## Запуск в Windows

Из корня репозитория в PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Откройте [форму загрузки](http://127.0.0.1:8000/) или [Swagger UI](http://127.0.0.1:8000/docs). Для демо выберите текстовый PDF или DOCX без конфиденциальных данных.

[Скриншот обработки учебного DOCX](docs/skeleton-demo.png)

Для реальной генерации установите [Ollama](https://ollama.com/download) и выполните `ollama pull qwen2.5:3b`. Проверьте, что Ollama запущена на `127.0.0.1:11434`.

## API

- `POST /api/documents` принимает multipart-поле `file`. Ответ содержит `filename`, `result` и `model_status` (`ollama` или `fallback`).
- `GET /api/model-check` отправляет тестовый запрос в Ollama и возвращает `model_answer`. Если модель недоступна, возвращает HTTP 503.

## Слои и ограничения скелета

- `backend/main.py` — API, HTTP-валидация и подготовка ответа страницы.
- `backend/extract.py` — PyMuPDF для PDF и python-docx для извлечения абзацев DOCX.
- `backend/llm.py` — запрос к Qwen2.5 через Ollama. Модель получает первые 6000 символов. При сбое отображается помеченный фрагмент текста.
- `frontend/index.html` — серверная форма и вывод результата через Jinja2.

Лимит файла — 20 МБ. Для PDF действует лимит 100 страниц. DOCX читается по абзацам без преобразования в PDF, поэтому проверка числа страниц DOCX и координаты цитат отложены. Скелет работает локально без постоянного хранилища. Для MVP запланированы LibreOffice, HTMX, BGE-M3, NumPy и SQLite. Сканированные документы требуют OCR и выходят за границы MVP.
