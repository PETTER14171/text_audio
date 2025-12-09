import argparse
import asyncio
import os
import sys
import re
from pathlib import Path
from typing import List, Optional

import chardet
import edge_tts
from tqdm import tqdm

# Voces útiles en español (puedes cambiarlas con --voice):
#   es-MX-DaliaNeural   (femenina, México)
#   es-MX-JorgeNeural   (masculina, México)
#   es-ES-ElviraNeural  (femenina, España)
#   es-ES-AlvaroNeural  (masculina, España)
#   es-AR-ElenaNeural   (femenina, Argentina)
#   es-CO-GonzaloNeural (masculina, Colombia)
#   es-US-PalomaNeural  (femenina, español EE.UU.)
DEFAULT_VOICE = "es-MX-DaliaNeural"

# --- Utilidades --- #
def detect_encoding(path: Path) -> str:
    with open(path, "rb") as f:
        raw = f.read(65536)
    return chardet.detect(raw).get("encoding") or "utf-8"

def read_text_file(path: Path) -> str:
    enc = detect_encoding(path)
    with open(path, "r", encoding=enc, errors="replace") as f:
        return f.read()

def sanitize_filename(name: str) -> str:
    name = re.sub(r"[^\w\s.-]", "", name, flags=re.UNICODE)
    name = re.sub(r"\s+", "_", name.strip())
    return name or "salida"

def chunk_text(text: str, max_chars: int = 4000) -> List[str]:
    """Divide el texto en trozos sin cortar frases bruscamente."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[\.\!\?\…]\s)|\n{2,}", text)
    chunks, current = [], ""

    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(current) + len(s) <= max_chars:
            current += (" " if current and not current.endswith("\n") else "") + s
        else:
            if current:
                chunks.append(current.strip())
            # Si la frase es extremadamente larga, cortar duro
            if len(s) > max_chars:
                for i in range(0, len(s), max_chars):
                    chunks.append(s[i:i+max_chars])
                current = ""
            else:
                current = s
    if current:
        chunks.append(current.strip())
    return chunks

async def synth_to_file(text: str, out_file: Path, voice: str, rate: str, pitch: str, volume: str):
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        pitch=pitch,
        volume=volume
    )
    await communicate.save(str(out_file))

async def synth_chunks_to_file(chunks: List[str], out_file: Path, voice: str, rate: str, pitch: str, volume: str):
    """Genera un MP3 final uniendo trozos: edge-tts no concatena; generamos parciales y los pegamos binariamente.
       Nota: MP3 se puede concatenar de forma simple; la mayoría de players lo reproducen bien.
    """
    temp_parts = []
    for idx, chunk in enumerate(tqdm(chunks, desc="Generando audio", unit="parte")):
        temp_path = out_file.with_suffix(f".part{idx:03d}.mp3")
        await synth_to_file(chunk, temp_path, voice, rate, pitch, volume)
        temp_parts.append(temp_path)

    with open(out_file, "wb") as fout:
        for p in temp_parts:
            with open(p, "rb") as fin:
                fout.write(fin.read())
            p.unlink(missing_ok=True)

def collect_text_sources(input_path: Path) -> List[Path]:
    """Regresa lista de archivos .txt/.md si es carpeta; si es archivo, regresa [archivo]."""
    if input_path.is_file():
        return [input_path]
    elif input_path.is_dir():
        files = sorted([p for p in input_path.rglob("*") if p.suffix.lower() in (".txt", ".md")])
        if not files:
            print("No se encontraron .txt o .md en la carpeta.", file=sys.stderr)
        return files
    else:
        print(f"No existe: {input_path}", file=sys.stderr)
        return []

async def list_voices(filter_locale: Optional[str] = None):
    voices = await edge_tts.list_voices()
    rows = []
    for v in voices:
        if (filter_locale and filter_locale.lower() not in v["Locale"].lower()):
            continue
        rows.append((v["ShortName"], v["Gender"], v["Locale"], v.get("FriendlyName", "")))
    rows.sort()
    for short, gender, locale, friendly in rows:
        print(f"{short:25s}  {gender:6s}  {locale:7s}  {friendly}")

async def main():
    parser = argparse.ArgumentParser(
        description="Convierte texto a audio MP3 con voces neuronales (edge-tts)."
    )
    g_input = parser.add_mutually_exclusive_group(required=False)
    g_input.add_argument("--text", help="Texto directo a convertir (si se usa, no es necesario --input).")
    g_input.add_argument("--input", type=str, help="Archivo de texto o carpeta con .txt/.md.")
    parser.add_argument("--output", type=str, help="Archivo mp3 de salida o carpeta (si procesas varios).")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help=f"Voz (por defecto: {DEFAULT_VOICE}). Usa --list-voices para ver opciones.")
    parser.add_argument("--rate", default="+0%", help="Velocidad, ej: +0%, +10%, -10%.")
    parser.add_argument("--pitch", default="+0Hz", help="Tono, ej: +0Hz, +50Hz, -50Hz.")
    parser.add_argument("--volume", default="+0%", help="Volumen, ej: +0%, +6%, -6%.")
    parser.add_argument("--max-chars", type=int, default=4000, help="Máx. caracteres por trozo (auto-split).")
    parser.add_argument("--list-voices", action="store_true", help="Lista voces disponibles. Opcional: --locale es-")
    parser.add_argument("--locale", default=None, help="Filtrar en --list-voices por locale (ej. es-, en-, pt-).")
    args = parser.parse_args()

    if args.list_voices:
        await list_voices(args.locale)
        return

    if not args.text and not args.input:
        parser.error("Debes usar --text '...' o --input ruta/al/archivo_o_carpeta")

    voice = args.voice
    rate = args.rate
    pitch = args.pitch
    volume = args.volume
    max_chars = max(500, min(args.max_chars, 10000))  # límites seguros

    # Caso 1: Texto directo
    if args.text:
        text = args.text.strip()
        if not text:
            print("El texto está vacío.", file=sys.stderr)
            sys.exit(1)
        out_file = Path(args.output) if args.output else Path(sanitize_filename(text[:40]) + ".mp3")
        chunks = chunk_text(text, max_chars=max_chars)
        await synth_chunks_to_file(chunks, out_file, voice, rate, pitch, volume)
        print(f"✅ Audio generado: {out_file}")
        return

    # Caso 2: Archivo o carpeta
    input_path = Path(args.input)
    sources = collect_text_sources(input_path)
    if not sources:
        sys.exit(1)

    output_base = Path(args.output) if args.output else (input_path if input_path.is_dir() else input_path.parent)
    if len(sources) > 1 and (output_base.exists() and output_base.is_file()):
        print("Cuando conviertes múltiples archivos, --output debe ser una carpeta.", file=sys.stderr)
        sys.exit(1)
    output_base.mkdir(parents=True, exist_ok=True)

    for src in sources:
        text = read_text_file(src)
        if not text.strip():
            print(f"⚠️  Archivo vacío: {src.name}")
            continue
        out_name = sanitize_filename(src.stem) + ".mp3"
        out_file = output_base / out_name
        chunks = chunk_text(text, max_chars=max_chars)
        print(f"==> {src.name}  ({len(text)} chars, {len(chunks)} partes) → {out_file.name}")
        await synth_chunks_to_file(chunks, out_file, voice, rate, pitch, volume)

    print("✅ Conversión finalizada.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
