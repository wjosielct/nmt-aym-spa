# =========================
# ./src/data/web_scraper.py
# =========================

import json
import re
from pathlib import Path
from time import sleep
from bs4 import BeautifulSoup
from curl_cffi import requests


BOOKS = {
    "GEN": 50, "EXO": 40, "LEV": 27, "NUM": 36, "DEU": 34, "JOS": 24, "JDG": 21, "RUT": 4, "1SA": 31, "2SA": 24,
    "1KI": 22, "2KI": 25, "1CH": 29, "2CH": 36, "EZR": 10, "NEH": 13, "EST": 10, "JOB": 42, "PSA": 150, "PRO": 31,
    "ECC": 12, "SNG": 8, "ISA": 66, "JER": 52, "LAM": 5, "EZK": 48, "DAN": 12, "HOS": 14, "JOL": 3, "AMO": 9,
    "OBA": 1, "JON": 4, "MIC": 7, "NAM": 3, "HAB": 3, "ZEP": 3, "HAG": 2, "ZEC": 14, "MAL": 4, "MAT": 28,
    "MRK": 16, "LUK": 24, "JHN": 21, "ACT": 28, "ROM": 16, "1CO": 16, "2CO": 13, "GAL": 6, "EPH": 6, "PHP": 4,
    "COL": 4, "1TH": 5, "2TH": 3, "1TI": 6, "2TI": 4, "TIT": 3, "PHM": 1, "HEB": 13, "JAS": 5, "1PE": 5,
    "2PE": 3, "1JN": 5, "2JN": 1, "3JN": 1, "JUD": 1, "REV": 22
}


# Fuera de data/raw/bible para que el alineador solo vea las exportaciones.
CACHE = Path(".bible_cache")
LOCAL_HTML = Path(".bible_html")
CONTENT = re.compile(r"_content", re.IGNORECASE)
RETRYABLE = {408, 500, 502, 503, 504}


class ChapterError(RuntimeError):
    """El capítulo no se puede incorporar al corpus de forma segura."""


def _valid_chapter(data, chapter):
    # Algunas ediciones combinan claves, por ejemplo GEN.14.8+GEN.14.9.
    return isinstance(data, dict) and bool(data) and all(
        isinstance(key, str) and key.startswith(chapter + ".")
        and isinstance(value, str) and value.strip()
        for key, value in data.items()
    )


def _parse_chapter(html, bible_code, chapter, *, local=False):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True)[:100] if soup.title else "(sin título)"
    if "client challenge" in title.lower():
        raise ChapterError(f"{title}: el sitio pide verificación en el navegador.")

    versions = soup.select("[data-vid]")
    if (local or versions) and not any(v["data-vid"] == str(bible_code) for v in versions):
        raise ChapterError(f"El HTML no corresponde a la edición {bible_code}.")

    # Mismos selectores, orden de fragmentos y normalización que el original.
    verses = {}
    for elem in soup.find_all("span", attrs={"data-usfm": True}):
        code = elem["data-usfm"].strip()
        if not code.startswith(chapter + "."):
            continue
        version = elem.find_parent(attrs={"data-vid": True})
        if versions and (version is None or version["data-vid"] != str(bible_code)):
            continue
        for block in elem.find_all(class_=CONTENT):
            text = re.sub(r"\s+", " ", block.get_text(" ", strip=True)).strip()
            if text:
                verses.setdefault(code, []).append(text)

    if not verses:
        raise ChapterError(
            f"Sin texto para {chapter} en span[data-usfm] con clase _content. "
            f"Título recibido: {title!r}."
        )
    return {code: " ".join(parts) for code, parts in verses.items()}


def _download(session, url, bible_code, chapter):
    for attempt in range(3):
        # Limitar la frecuencia y reintentar solo errores transitorios.
        sleep((1, 3, 8)[attempt])
        try:
            response = session.get(url, timeout=30)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == 2:
                raise ChapterError(f"Error de conexión: {exc}") from exc
            print(f"[WARN] {chapter}: error de conexión. Reintento {attempt + 1}/2.")
            continue
        except requests.exceptions.RequestException as exc:
            raise ChapterError(f"Error de solicitud: {exc}") from exc

        status = response.status_code
        if status in RETRYABLE and attempt < 2:
            print(f"[WARN] {chapter}: HTTP {status}. Reintento {attempt + 1}/2.")
            continue
        if status == 429:
            wait = response.headers.get("Retry-After")
            detail = f" Retry-After: {wait}." if wait else ""
            raise ChapterError(f"HTTP 429: límite de solicitudes.{detail} Reanuda más tarde.")
        if status != 200:
            raise ChapterError(f"HTTP {status} en {response.url}.")
        try:
            return _parse_chapter(response.text, bible_code, chapter)
        except ChapterError as exc:
            raise ChapterError(f"HTTP {status}, {len(response.content)} bytes. {exc}") from exc


def scrap_bible_chapter(bible_code, book_code, chapter_number, *, session=None):
    """Obtiene un capítulo. Si falla, nunca devuelve un capítulo vacío como válido."""
    chapter = f"{book_code}.{chapter_number}"
    url = f"https://www.bible.com/bible/{bible_code}/{chapter}"
    local = LOCAL_HTML / str(bible_code) / f"{chapter}.html"
    try:
        if local.is_file():
            html = local.read_text(encoding="utf-8-sig")
            return _parse_chapter(html, bible_code, chapter, local=True)
        if session is not None:
            return _download(session, url, bible_code, chapter)
        with requests.Session(headers={"User-Agent": "nmt-aym-spa/1.0"}) as client:
            return _download(client, url, bible_code, chapter)
    except (ChapterError, OSError, UnicodeError) as exc:
        raise ChapterError(
            f"{url} — {exc}\n"
            f"Reanuda más tarde o coloca el HTML autorizado del capítulo en {local} "
            "y vuelve a ejecutar el mismo comando."
        ) from exc


def scrap_bible(bible_code, lang):
    """Reanuda por capítulo y solo entrega al exportador ediciones sin capítulos vacíos."""
    folder = CACHE / str(bible_code)
    folder.mkdir(parents=True, exist_ok=True)
    full_bible = {}
    print(f"\nExtrayendo edición {bible_code} ({lang}). Avance en {folder}")
    with requests.Session(headers={"User-Agent": "nmt-aym-spa/1.0"}) as session:
        for index, (book, count) in enumerate(BOOKS.items(), 1):
            print(f"[{index}/{len(BOOKS)}] {book} ({count} capítulos)...", flush=True)
            for number in range(1, count + 1):
                chapter = f"{book}.{number}"
                path = folder / f"{chapter}.json"
                data = None
                if path.is_file():
                    try:
                        data = json.loads(path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, UnicodeError):
                        print(f"[WARN] Caché ilegible en {path}. Se recuperará el capítulo.")

                if not _valid_chapter(data, chapter):
                    try:
                        data = scrap_bible_chapter(bible_code, book, number, session=session)
                        if not _valid_chapter(data, chapter):
                            raise ChapterError(f"Contenido inválido en {chapter}.")
                    except ChapterError as exc:
                        # El lanzador original solo abre el JSON de destino tras este retorno.
                        raise ChapterError(
                            f"Extracción pausada en {chapter}. Se conserva el avance en {folder}. "
                            f"No se escribió el JSON final de la edición {bible_code}.\n{exc}"
                        ) from None
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                    temp.replace(path)
                full_bible.update(data)
    print(f"Edición {bible_code}: {len(full_bible):,} claves USFM.")
    return full_bible
