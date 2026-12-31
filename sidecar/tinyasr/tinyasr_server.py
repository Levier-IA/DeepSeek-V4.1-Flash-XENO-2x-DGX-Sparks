#!/usr/bin/env python3
"""75-language dkaraush/tinyasr ARM64 CPU Sidecar (:18960).

Zero external dependencies (Python 3 stdlib + ctypes + ffmpeg subprocess).
- Always resident: silero_vad (~2 MiB) + tinylid (~4 MiB, 78 langs) + optional tinypar (~0.7 MiB)
- Bounded LRU cache (TINYASR_MAX_LOADED_MODELS=3) for 75-language .tzf packs (0% GPU)
- OpenAI-compatible endpoints:
    GET  /health
    GET  /v1/models
    POST /v1/audio/transcriptions
    POST /v1/chat/completions  (transparent input_audio -> transcript proxy to :8888)
"""

from __future__ import annotations

import array
import base64
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import os
from pathlib import Path
import re
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Optional
import urllib.parse
import wave

from tinyasr_ffi import (
    DEFAULT_BEAM,
    SAMPLE_RATE,
    TinyASRError,
    TinyASRLibrary,
    TinyASRModel,
    TinyLIDModel,
    pcm_bytes_to_f32_array,
    read_maybe_gzip,
    resolve_model_path,
)

LOGGER = logging.getLogger("tinyasr_sidecar")

_SAFE_AUDIO_FORMATS = frozenset(
    {
        "wav",
        "mp3",
        "ogg",
        "opus",
        "m4a",
        "webm",
        "flac",
        "aac",
        "mp4",
        "amr",
        "wma",
        "mkv",
        "mpeg",
        "mpga",
        "oga",
        "caf",
        "aiff",
        "bin",
    }
)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

_DISPOSITION_PARAM_RE = re.compile(r';\s*([A-Za-z0-9_-]+)=(?:"([^"]*)"|([^;\s]*))')


class SidecarHTTPError(Exception):
    """Structured HTTP error returned as OpenAI-compatible JSON."""

    def __init__(self, status: int, message: str, error_type: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type


@dataclass(frozen=True)
class ResolvedLanguage:
    canonical: str
    pack: str
    model_lang: str


@dataclass
class MultipartFile:
    name: str
    filename: Optional[str]
    content_type: str
    data: bytes


def _norm_lang_key(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower()).replace("_", "-")


def get_rss_mib() -> float:
    """Read current process resident set size (MiB) from Linux /proc/self/status."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
    except OSError:
        pass
    # Fallback: ru_maxrss is KiB on Linux, bytes on macOS
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(ru / divisor, 2)


class LanguageRegistry:
    """Complete 75-language (+ script/dialect variants) resolver backed by tinyasr_lang_map.json."""

    def __init__(self, map_path: str | Path) -> None:
        self.map_path = Path(map_path)
        raw = json.loads(self.map_path.read_text(encoding="utf-8"))
        self.auxiliary: dict[str, str] = dict(raw["auxiliary_models"])
        self.packs: dict[str, dict[str, Any]] = dict(raw["packs"])
        self.languages: dict[str, dict[str, Any]] = dict(raw["languages"])
        self.variants: dict[str, dict[str, Any]] = dict(raw.get("variants", {}))

        # Normalized lookup key -> (canonical_code, primary_pack, fallback_packs, model_lang)
        self._lookup: dict[str, tuple[str, str, tuple[str, ...], str]] = {}
        self._build_index()

    def _register_key(self, key: Optional[str], target: tuple[str, str, tuple[str, ...], str]) -> None:
        if not key:
            return
        norm = _norm_lang_key(key)
        if not norm:
            return
        # First registration wins (primary languages before variants/aliases)
        self._lookup.setdefault(norm, target)

    def _build_index(self) -> None:
        # 1. Exact canonical language codes & model_lang codes first
        for code, info in self.languages.items():
            target = (
                code,
                info["pack"],
                tuple(info.get("fallback_packs", ())),
                info["model_lang"],
            )
            self._register_key(code, target)
            self._register_key(info["model_lang"], target)
            self._register_key(info.get("iso639_1"), target)
            self._register_key(info.get("iso639_3"), target)

        # 2. Exact script/dialect variant codes
        for vcode, vinfo in self.variants.items():
            base = vinfo["base"]
            fallbacks = tuple(self.languages.get(base, {}).get("fallback_packs", ()))
            target = (vcode, vinfo["pack"], fallbacks, vinfo["model_lang"])
            self._register_key(vcode, target)
            self._register_key(vinfo["model_lang"], target)

        # 3. Language names & aliases
        for code, info in self.languages.items():
            target = (
                code,
                info["pack"],
                tuple(info.get("fallback_packs", ())),
                info["model_lang"],
            )
            self._register_key(info.get("name"), target)
            for alias in info.get("aliases", ()):
                self._register_key(alias, target)

        for vcode, vinfo in self.variants.items():
            base = vinfo["base"]
            fallbacks = tuple(self.languages.get(base, {}).get("fallback_packs", ()))
            target = (vcode, vinfo["pack"], fallbacks, vinfo["model_lang"])
            self._register_key(vinfo.get("name"), target)
            for alias in vinfo.get("aliases", ()):
                self._register_key(alias, target)

    @property
    def supported_language_count(self) -> int:
        return len(self.languages)

    @property
    def supported_language_codes(self) -> list[str]:
        return sorted(self.languages.keys())

    def resolve(
        self,
        lang: str,
        available_packs: Optional[set[str]] = None,
    ) -> ResolvedLanguage:
        if not lang or not lang.strip():
            raise SidecarHTTPError(400, "Language code must be non-empty")
        norm = _norm_lang_key(lang)
        entry = self._lookup.get(norm)
        if entry is None and "-" in norm:
            # Graceful BCP-47 fallback (e.g. "fr-lu" -> "fr")
            entry = self._lookup.get(norm.split("-", 1)[0])
        if entry is None:
            raise SidecarHTTPError(400, f"Unsupported language: {lang!r}")

        canonical, primary_pack, fallbacks, model_lang = entry
        if available_packs is None:
            return ResolvedLanguage(canonical=canonical, pack=primary_pack, model_lang=model_lang)

        if primary_pack in available_packs:
            return ResolvedLanguage(canonical=canonical, pack=primary_pack, model_lang=model_lang)
        for fb in fallbacks:
            if fb in available_packs:
                return ResolvedLanguage(canonical=canonical, pack=fb, model_lang=model_lang)

        raise SidecarHTTPError(
            503,
            f"Model pack {primary_pack!r} for language {canonical!r} is not present in models directory",
            error_type="service_unavailable",
        )

    def tinylid_candidates(self, available_packs: set[str]) -> str:
        """Return comma-separated tinylid_detect candidate codes for available packs."""
        candidates: list[str] = []
        seen: set[str] = set()
        for code, info in self.languages.items():
            if not info.get("tinylid_candidate", False):
                continue
            pack_ok = info["pack"] in available_packs or any(
                fb in available_packs for fb in info.get("fallback_packs", ())
            )
            if not pack_ok:
                continue
            model_lang = info["model_lang"]
            if model_lang not in seen:
                seen.add(model_lang)
                candidates.append(model_lang)
        return ",".join(candidates)


def _sanitize_audio_ext(format_hint: Optional[str], filename: Optional[str] = None) -> str:
    candidates: list[str] = []
    if format_hint:
        candidates.append(format_hint.strip().lower().lstrip("."))
    if filename:
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext:
            candidates.append(ext)
    for ext in candidates:
        if ext in _SAFE_AUDIO_FORMATS:
            return ext
    return "bin"


def _try_decode_pcm16_wav_16k_mono(
    audio_bytes: bytes,
    max_audio_seconds: float = 1800.0,
) -> Optional[array.array]:
    """Fast-path pure-stdlib decode for 16 kHz mono 16-bit PCM WAV (0 subprocess cost)."""
    if len(audio_bytes) < 44 or audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            if (
                wf.getcomptype() != "NONE"
                or wf.getnchannels() != 1
                or wf.getframerate() != SAMPLE_RATE
                or wf.getsampwidth() != 2
            ):
                return None
            max_frames = int(max(1.0, max_audio_seconds) * SAMPLE_RATE)
            frames = wf.readframes(min(wf.getnframes(), max_frames))
    except (wave.Error, EOFError, struct.error):
        return None

    if len(frames) % 2 != 0:
        frames = frames[: len(frames) - 1]
    pcm_i16 = array.array("h")
    pcm_i16.frombytes(frames)
    if sys.byteorder != "little":
        pcm_i16.byteswap()
    scale = 1.0 / 32768.0
    return array.array("f", (max(-1.0, min(1.0, s * scale)) for s in pcm_i16))


def decode_audio_to_pcm_f32(
    audio_bytes: bytes,
    *,
    format_hint: Optional[str] = None,
    filename: Optional[str] = None,
    ffmpeg_bin: str = "ffmpeg",
    timeout: float = 60.0,
    max_audio_seconds: float = 1800.0,
) -> array.array:
    """Decode any audio container into 16 kHz mono float32 PCM in [-1, 1].

    Uses a zero-subprocess fast path for 16 kHz mono PCM16 WAV, and safe list-arg
    ffmpeg subprocess (shell=False, -protocol_whitelist file,pipe, -t cap) with
    guaranteed temp-file cleanup for all other formats.
    """
    if not audio_bytes:
        raise SidecarHTTPError(400, "Empty audio payload")

    cap_seconds = max(1.0, float(max_audio_seconds))
    fast = _try_decode_pcm16_wav_16k_mono(audio_bytes, max_audio_seconds=cap_seconds)
    if fast is not None:
        return fast

    ext = _sanitize_audio_ext(format_hint, filename)
    fd, tmp_path = tempfile.mkstemp(prefix="tinyasr_in_", suffix=f".{ext}")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(audio_bytes)

        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            tmp_path,
            "-vn",
            "-sn",
            "-dn",
            "-t",
            f"{cap_seconds:g}",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                shell=False,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SidecarHTTPError(500, f"ffmpeg binary not found: {ffmpeg_bin!r}", "server_error") from exc
        except subprocess.TimeoutExpired as exc:
            raise SidecarHTTPError(408, f"Audio decoding timed out after {timeout:.0f}s", "timeout_error") from exc

        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            raise SidecarHTTPError(400, f"Failed to decode audio ({ext}): {err_msg or 'invalid audio stream'}")

        if len(proc.stdout) % 4 != 0:
            raise SidecarHTTPError(500, "ffmpeg returned misaligned PCM f32 stream", "server_error")

        return pcm_bytes_to_f32_array(proc.stdout)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def parse_multipart_form_data(
    content_type: str,
    body: bytes,
) -> tuple[dict[str, str], dict[str, MultipartFile]]:
    """Binary-safe RFC 7578 multipart/form-data parser (stdlib only, no cgi module)."""
    if not content_type or "multipart/form-data" not in content_type.lower():
        raise SidecarHTTPError(400, "Expected Content-Type: multipart/form-data")

    boundary_match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
    if not boundary_match:
        raise SidecarHTTPError(400, "Missing multipart boundary parameter")
    boundary = (boundary_match.group(1) or boundary_match.group(2)).encode("latin-1")
    delim = b"--" + boundary

    pos = body.find(delim)
    if pos == -1:
        raise SidecarHTTPError(400, "Malformed multipart body: opening boundary not found")

    fields: dict[str, str] = {}
    files: dict[str, MultipartFile] = {}

    idx = pos + len(delim)
    while idx < len(body):
        # Closing delimiter "--boundary--"
        if body[idx : idx + 2] == b"--":
            break
        if body[idx : idx + 2] == b"\r\n":
            idx += 2
        elif body[idx : idx + 1] == b"\n":
            idx += 1
        else:
            raise SidecarHTTPError(400, "Malformed multipart boundary terminator")

        # Locate next boundary marker preceded by CRLF (or LF)
        next_crlf = body.find(b"\r\n" + delim, idx)
        next_lf = body.find(b"\n" + delim, idx)
        if next_crlf != -1 and (next_lf == -1 or next_crlf <= next_lf):
            part_end = next_crlf
            next_idx = next_crlf + 2 + len(delim)
        elif next_lf != -1:
            part_end = next_lf
            next_idx = next_lf + 1 + len(delim)
        else:
            raise SidecarHTTPError(400, "Malformed multipart body: closing boundary not found")

        part = body[idx:part_end]
        idx = next_idx

        sep_idx = part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = part.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            raise SidecarHTTPError(400, "Malformed multipart part: missing header separator")

        raw_headers = part[:sep_idx].decode("latin-1")
        payload = part[sep_idx + sep_len :]

        headers: dict[str, str] = {}
        for line in raw_headers.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        disp = headers.get("content-disposition", "")
        params: dict[str, str] = {}
        for m in _DISPOSITION_PARAM_RE.finditer(disp):
            params[m.group(1).lower()] = m.group(2) if m.group(2) is not None else m.group(3)

        name = params.get("name")
        if not name:
            continue
        filename = params.get("filename")
        part_ct = headers.get("content-type", "application/octet-stream")
        if filename is not None or name == "file":
            files[name] = MultipartFile(name=name, filename=filename, content_type=part_ct, data=payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")

    return fields, files


class _ModelSlot:
    """Reference-counted LRU cache entry protecting tinyasr_models* from use-after-free."""

    def __init__(self, pack: str, model: Any) -> None:
        self.pack = pack
        self.model = model
        self.infer_lock = threading.Lock()
        self.refcount = 0
        self.evicted = False


class TinyASREngine:
    """Thread-safe tinyasr + tinylid engine with bounded LRU model cache."""

    def __init__(
        self,
        *,
        registry: LanguageRegistry,
        models_dir: str | Path,
        lib: Optional[TinyASRLibrary] = None,
        max_loaded_models: int = 3,
        threads: int = 4,
        beam: int = DEFAULT_BEAM,
        default_lang: str = "en",
        ffmpeg_bin: str = "ffmpeg",
        ffmpeg_timeout: float = 60.0,
        max_audio_seconds: float = 1800.0,
        model_loader: Optional[Callable[[str, Path], Any]] = None,
        lid_model: Optional[Any] = None,
        audio_decoder: Optional[Callable[..., array.array]] = None,
    ) -> None:
        self.registry = registry
        self.models_dir = Path(models_dir)
        self.lib = lib
        self.max_loaded_models = max(1, int(max_loaded_models))
        self.threads = max(1, int(threads))
        self.beam = max(1, int(beam))
        self.default_lang = default_lang
        self.ffmpeg_bin = ffmpeg_bin
        self.ffmpeg_timeout = ffmpeg_timeout
        self.max_audio_seconds = max(1.0, float(max_audio_seconds))
        self._custom_model_loader = model_loader
        self._audio_decoder = audio_decoder or decode_audio_to_pcm_f32

        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, _ModelSlot] = OrderedDict()
        self._loading: dict[str, threading.Event] = {}
        self._lid_refcount = 0
        self._closed = False

        self.vad_path: Optional[Path] = resolve_model_path(
            self.models_dir, self.registry.auxiliary["vad"]
        )
        self.vad_bytes: Optional[bytes] = (
            read_maybe_gzip(self.vad_path) if self.vad_path is not None else None
        )
        self.para_path: Optional[Path] = resolve_model_path(
            self.models_dir, self.registry.auxiliary["para"]
        )
        self.para_bytes: Optional[bytes] = (
            read_maybe_gzip(self.para_path) if self.para_path is not None else None
        )
        self.lid_path: Optional[Path] = resolve_model_path(
            self.models_dir, self.registry.auxiliary["lid"]
        )

        self.lid: Optional[Any] = lid_model
        if self.lid is None and self.lib is not None and self.lid_path is not None:
            lid_bytes = read_maybe_gzip(self.lid_path)
            self.lid = TinyLIDModel.load_from_bytes(
                self.lib,
                lid_bytes,
                vad_bytes=self.vad_bytes,
                threads=self.threads,
            )
            LOGGER.info(
                "Loaded resident tinylid (%d languages, vad=%s, threads=%d)",
                len(self.lid.languages),
                self.lid.vad_attached,
                self.threads,
            )

        self.available_packs: dict[str, Path] = self._discover_packs()
        self._lid_candidates = self.registry.tinylid_candidates(set(self.available_packs.keys()))

    def _discover_packs(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for pack in self.registry.packs:
            p = resolve_model_path(self.models_dir, pack)
            if p is not None:
                found[pack] = p
        return found

    def refresh_available_packs(self) -> set[str]:
        self.available_packs = self._discover_packs()
        self._lid_candidates = self.registry.tinylid_candidates(set(self.available_packs.keys()))
        return set(self.available_packs.keys())

    def loaded_models(self) -> list[str]:
        with self._cache_lock:
            return list(self._cache.keys())

    def _load_pack_uncached(self, pack: str) -> Any:
        pack_path = self.available_packs.get(pack)
        if pack_path is None:
            raise SidecarHTTPError(
                503,
                f"Model pack {pack!r} not found in {self.models_dir}",
                error_type="service_unavailable",
            )
        if self._custom_model_loader is not None:
            return self._custom_model_loader(pack, pack_path)
        if self.lib is None:
            raise SidecarHTTPError(500, "libtinyasr.so is not loaded", error_type="server_error")
        if self.vad_path is None:
            raise SidecarHTTPError(
                503,
                f"Required Silero VAD model ({self.registry.auxiliary['vad']}) not found in {self.models_dir}",
                error_type="service_unavailable",
            )
        return TinyASRModel.load_from_files(
            self.lib,
            pack_path,
            self.vad_path,
            para_bytes=self.para_bytes,
            threads=self.threads,
            pack_name=pack,
        )

    @contextmanager
    def _borrow_lid(self) -> Iterator[Optional[Any]]:
        """Refcount-safe borrow of resident tinylid preventing UAF during engine.close()."""
        with self._cache_lock:
            if self._closed:
                raise SidecarHTTPError(503, "Engine is shutting down", error_type="service_unavailable")
            lid = self.lid
            if lid is None:
                borrowed = False
            else:
                self._lid_refcount += 1
                borrowed = True
        try:
            yield lid
        finally:
            if borrowed:
                lid_to_close: Optional[Any] = None
                with self._cache_lock:
                    self._lid_refcount -= 1
                    if self._closed and self._lid_refcount == 0 and self.lid is not None:
                        lid_to_close = self.lid
                        self.lid = None
                if lid_to_close is not None:
                    LOGGER.info("Freed deferred tinylid handle")
                    lid_to_close.close()

    @contextmanager
    def _borrow_model(self, pack: str) -> Iterator[_ModelSlot]:
        """Borrow a cached model slot (LRU-managed, load-deduplicated, refcount-safe)."""
        slot: Optional[_ModelSlot] = None
        while slot is None:
            to_load = False
            wait_evt: Optional[threading.Event] = None
            with self._cache_lock:
                if self._closed:
                    raise SidecarHTTPError(503, "Engine is shutting down", error_type="service_unavailable")
                existing = self._cache.get(pack)
                if existing is not None:
                    self._cache.move_to_end(pack)
                    existing.refcount += 1
                    slot = existing
                elif pack in self._loading:
                    wait_evt = self._loading[pack]
                else:
                    wait_evt = threading.Event()
                    self._loading[pack] = wait_evt
                    to_load = True

            if slot is not None:
                break

            if not to_load:
                assert wait_evt is not None
                wait_evt.wait()
                continue

            # Perform disk/FFI load outside cache lock so other packs stay responsive
            evicted_to_close: list[_ModelSlot] = []
            try:
                t0 = time.perf_counter()
                model = self._load_pack_uncached(pack)
                load_ms = (time.perf_counter() - t0) * 1000.0
                new_slot = _ModelSlot(pack=pack, model=model)
                with self._cache_lock:
                    if self._closed:
                        evicted_to_close.append(new_slot)
                        raise SidecarHTTPError(503, "Engine is shutting down", error_type="service_unavailable")
                    while len(self._cache) >= self.max_loaded_models:
                        _, old_slot = self._cache.popitem(last=False)
                        old_slot.evicted = True
                        if old_slot.refcount == 0:
                            evicted_to_close.append(old_slot)
                    new_slot.refcount = 1
                    self._cache[pack] = new_slot
                    slot = new_slot
                LOGGER.info(
                    "Loaded pack %s in %.1f ms (cached=%d/%d)",
                    pack,
                    load_ms,
                    len(self._cache),
                    self.max_loaded_models,
                )
            finally:
                with self._cache_lock:
                    evt = self._loading.pop(pack, None)
                    if evt is not None:
                        evt.set()
                for dead in evicted_to_close:
                    LOGGER.info("Evicted and freed pack %s", dead.pack)
                    dead.model.close()

        assert slot is not None
        try:
            yield slot
        finally:
            close_now = False
            with self._cache_lock:
                slot.refcount -= 1
                if slot.evicted and slot.refcount == 0:
                    close_now = True
            if close_now:
                LOGGER.info("Freed deferred evicted pack %s", slot.pack)
                slot.model.close()

    def preload(self, packs: list[str]) -> None:
        for pack in packs:
            pack = pack.strip()
            if not pack:
                continue
            if pack not in self.available_packs:
                LOGGER.warning("Preload pack %s not found in %s; skipping", pack, self.models_dir)
                continue
            with self._borrow_model(pack):
                pass

    def _detect_language(self, pcm: array.array) -> tuple[ResolvedLanguage, float, float]:
        """Run resident tinylid + Silero VAD to select one language & model pack."""
        t0 = time.perf_counter()
        detected: Optional[str] = None
        confidence = 0.0
        if len(pcm) > 0:
            with self._borrow_lid() as lid:
                if lid is not None:
                    candidates = self._lid_candidates or None
                    detected, confidence = lid.detect(pcm, candidates)
        lid_ms = (time.perf_counter() - t0) * 1000.0

        available = set(self.available_packs.keys())
        if detected:
            try:
                resolved = self.registry.resolve(detected, available_packs=available)
                return resolved, confidence, lid_ms
            except SidecarHTTPError:
                LOGGER.warning("tinylid returned %r which is unavailable; falling back", detected)

        # Fallback follows tinyasr.h idiom when tinylid_detect returns 0 (no speech / unavailable)
        try:
            resolved = self.registry.resolve(self.default_lang, available_packs=available)
            return resolved, confidence, lid_ms
        except SidecarHTTPError:
            # Fall back to first language of first available pack
            for pack_name in sorted(available):
                langs = self.registry.packs.get(pack_name, {}).get("langs", [])
                if langs:
                    return (
                        ResolvedLanguage(canonical=langs[0], pack=pack_name, model_lang=langs[0]),
                        confidence,
                        lid_ms,
                    )
            raise SidecarHTTPError(
                503,
                f"No tinyasr .tzf model packs available in {self.models_dir}",
                error_type="service_unavailable",
            )

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        *,
        language: Optional[str] = None,
        format_hint: Optional[str] = None,
        filename: Optional[str] = None,
        prompt: Optional[str] = None,
        beam: Optional[int] = None,
    ) -> dict[str, Any]:
        """Decode audio bytes and transcribe via tinyasr (with optional auto-LID)."""
        pcm = self._audio_decoder(
            audio_bytes,
            format_hint=format_hint,
            filename=filename,
            ffmpeg_bin=self.ffmpeg_bin,
            timeout=self.ffmpeg_timeout,
            max_audio_seconds=self.max_audio_seconds,
        )
        return self.transcribe_pcm(pcm, language=language, prompt=prompt, beam=beam)

    def transcribe_pcm(
        self,
        pcm: array.array,
        *,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        beam: Optional[int] = None,
    ) -> dict[str, Any]:
        duration = round(len(pcm) / float(SAMPLE_RATE), 4)
        lang_clean = (language or "").strip()
        lid_ms = 0.0
        lid_confidence: Optional[float] = None

        if not lang_clean or lang_clean.lower() == "auto":
            resolved, conf, lid_ms = self._detect_language(pcm)
            lid_confidence = round(conf, 4)
        else:
            resolved = self.registry.resolve(lang_clean, available_packs=set(self.available_packs.keys()))

        if len(pcm) == 0:
            return {
                "task": "transcribe",
                "language": resolved.canonical,
                "duration": 0.0,
                "text": "",
                "words": [],
                "segments": [],
                "rtf": 0.0,
                "asr_ms": 0.0,
                "lid_ms": round(lid_ms, 2),
                "lid_confidence": lid_confidence,
                "model_pack": resolved.pack,
                "model_lang": resolved.model_lang,
            }

        t0 = time.perf_counter()
        with self._borrow_model(resolved.pack) as slot:
            with slot.infer_lock:
                res = slot.model.transcribe_file(
                    pcm,
                    resolved.model_lang,
                    beam=beam if beam is not None else self.beam,
                    prompt=prompt,
                )
        asr_ms = (time.perf_counter() - t0) * 1000.0
        rtf = round((asr_ms / 1000.0) / duration, 4) if duration > 0 else 0.0

        words_out = [
            {
                "word": w.get("text", ""),
                "text": w.get("text", ""),
                "start": w.get("start", 0.0),
                "end": w.get("end", 0.0),
                **({"join": True} if w.get("join") else {}),
            }
            for w in res.get("words", [])
        ]

        return {
            "task": "transcribe",
            "language": resolved.canonical,
            "duration": duration,
            "text": res.get("text", ""),
            "words": words_out,
            "segments": res.get("segments", []),
            "rtf": rtf,
            "asr_ms": round(asr_ms, 2),
            "lid_ms": round(lid_ms, 2),
            "lid_confidence": lid_confidence,
            "model_pack": resolved.pack,
            "model_lang": res.get("model_lang", resolved.model_lang),
        }

    def health_status(self) -> dict[str, Any]:
        with self._cache_lock:
            loaded = list(self._cache.keys())
            lid = self.lid if not self._closed else None
            lid_loaded = lid is not None
            lid_langs = len(lid.languages) if lid is not None else 0
        return {
            "status": "ok",
            "engine": "tinyasr",
            "tinyasr_version": self.lib.api_version if self.lib is not None else 10,
            "gpu": "none (CPU)",
            "loaded_models": loaded,
            "max_loaded_models": self.max_loaded_models,
            "available_packs": sorted(self.available_packs.keys()),
            "supported_languages": self.registry.supported_language_count,
            "tinylid_loaded": lid_loaded,
            "tinylid_languages": lid_langs,
            "vad_loaded": self.vad_bytes is not None,
            "tinypar_loaded": self.para_bytes is not None,
            "rss_mib": get_rss_mib(),
        }

    def close(self) -> None:
        to_close: list[_ModelSlot] = []
        lid_to_close: Optional[Any] = None
        with self._cache_lock:
            self._closed = True
            while self._cache:
                _, slot = self._cache.popitem(last=False)
                slot.evicted = True
                if slot.refcount == 0:
                    to_close.append(slot)
            if self.lid is not None and self._lid_refcount == 0:
                lid_to_close = self.lid
                self.lid = None
        for slot in to_close:
            slot.model.close()
        if lid_to_close is not None:
            lid_to_close.close()


def _decode_input_audio_b64(data_str: str) -> bytes:
    """Decode base64 audio string (optionally stripping a data: URI prefix)."""
    if not isinstance(data_str, str) or not data_str.strip():
        raise SidecarHTTPError(400, "input_audio.data must be a non-empty base64 string")
    raw = data_str.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        decoded = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise SidecarHTTPError(400, f"Invalid base64 in input_audio.data: {exc}") from exc
    if not decoded:
        raise SidecarHTTPError(400, "Decoded input_audio.data is empty")
    return decoded


def rewrite_chat_input_audio(
    payload: dict[str, Any],
    engine: TinyASREngine,
) -> tuple[dict[str, Any], bool]:
    """Rewrite any OpenAI input_audio blocks into text transcript blocks.

    Returns (possibly_modified_payload, modified_flag). Pure-text payloads return
    (payload, False) with zero audio processing.
    """
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload, False

    has_audio = False
    for msg in messages:
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    has_audio = True
                    break
        if has_audio:
            break

    if not has_audio:
        return payload, False

    new_messages: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
            new_messages.append(msg)
            continue
        new_parts: list[Any] = []
        changed_msg = False
        for part in msg["content"]:
            if not (isinstance(part, dict) and part.get("type") == "input_audio"):
                new_parts.append(part)
                continue
            changed_msg = True
            audio_obj = part.get("input_audio")
            if not isinstance(audio_obj, dict):
                raise SidecarHTTPError(400, "input_audio block must contain an 'input_audio' object")
            audio_bytes = _decode_input_audio_b64(audio_obj.get("data", ""))
            fmt = audio_obj.get("format")
            if fmt is not None and not isinstance(fmt, str):
                raise SidecarHTTPError(400, "input_audio.format must be a string")
            lang_hint = audio_obj.get("language")
            if lang_hint is not None and not isinstance(lang_hint, str):
                raise SidecarHTTPError(400, "input_audio.language must be a string")
            result = engine.transcribe_audio_bytes(
                audio_bytes,
                language=lang_hint,
                format_hint=fmt or None,
            )
            transcript = result.get("text", "").strip()
            detected_lang = result.get("language", "unknown")
            if transcript:
                injected = f"[Audio transcript ({detected_lang}): {transcript}]"
            else:
                injected = f"[Audio transcript ({detected_lang}): <no speech detected>]"
            new_parts.append({"type": "text", "text": injected})
        if changed_msg:
            new_msg = dict(msg)
            new_msg["content"] = new_parts
            new_messages.append(new_msg)
        else:
            new_messages.append(msg)

    rewritten = dict(payload)
    rewritten["messages"] = new_messages
    return rewritten, True


class TinyASRHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        engine: TinyASREngine,
        upstream_llm_url: str = "http://127.0.0.1:8888",
        upstream_timeout: float = 300.0,
        max_upload_bytes: int = 100 * 1024 * 1024,
    ) -> None:
        self.engine = engine
        self.upstream_llm_url = upstream_llm_url.rstrip("/")
        self.upstream_timeout = upstream_timeout
        self.max_upload_bytes = max_upload_bytes
        super().__init__(server_address, TinyASRRequestHandler)


class TinyASRRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: TinyASRHTTPServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)

    def _send_json(self, status: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str) -> None:
        body = text.encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, error_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": error_type}})

    def _read_request_body(self) -> bytes:
        max_bytes = self.server.max_upload_bytes
        max_line = 65536
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(max_line)
                if not size_line:
                    raise SidecarHTTPError(400, "Truncated chunked transfer encoding")
                if len(size_line) >= max_line and not size_line.endswith(b"\n"):
                    raise SidecarHTTPError(400, "Chunk size line exceeds maximum length")
                size_str = size_line.split(b";", 1)[0].strip()
                if not size_str or not all(c in b"0123456789abcdefABCDEF" for c in size_str):
                    raise SidecarHTTPError(400, "Invalid chunked transfer encoding")
                chunk_size = int(size_str, 16)
                if chunk_size < 0:
                    raise SidecarHTTPError(400, "Negative chunk size in chunked transfer encoding")
                if chunk_size == 0:
                    # Consume trailing CRLF/trailers with strict line count & length caps
                    for _ in range(100):
                        trailer = self.rfile.readline(max_line)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                        if len(trailer) >= max_line and not trailer.endswith(b"\n"):
                            raise SidecarHTTPError(400, "Chunked trailer line exceeds maximum length")
                    break
                total += chunk_size
                if total > max_bytes:
                    raise SidecarHTTPError(
                        413, f"Request body exceeds limit of {max_bytes} bytes", "request_too_large"
                    )
                chunk = self.rfile.read(chunk_size)
                if len(chunk) != chunk_size:
                    raise SidecarHTTPError(400, "Truncated chunk payload")
                chunks.append(chunk)
                crlf = self.rfile.readline(max_line)
                if crlf not in (b"\r\n", b"\n"):
                    raise SidecarHTTPError(400, "Missing chunk terminator CRLF")
            return b"".join(chunks)

        cl_header = self.headers.get("Content-Length")
        if cl_header is None:
            return b""
        try:
            length = int(cl_header)
        except ValueError as exc:
            raise SidecarHTTPError(400, "Invalid Content-Length header") from exc
        if length < 0:
            raise SidecarHTTPError(400, "Negative Content-Length header")
        if length > max_bytes:
            raise SidecarHTTPError(
                413, f"Request body exceeds limit of {max_bytes} bytes", "request_too_large"
            )
        return self.rfile.read(length)

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path == "/health":
                status = self.server.engine.health_status()
                status["upstream_llm_url"] = self.server.upstream_llm_url
                self._send_json(200, status)
                return

            if path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "tinyasr-auto",
                                "object": "model",
                                "created": 1735603200,
                                "owned_by": "tinyasr",
                            },
                            {
                                "id": "whisper-1",
                                "object": "model",
                                "created": 1735603200,
                                "owned_by": "tinyasr",
                            },
                        ],
                    },
                )
                return

            self._send_error_json(404, f"Not found: {path}", "not_found")
        except SidecarHTTPError as exc:
            self._send_error_json(exc.status, exc.message, exc.error_type)
        except Exception as exc:
            LOGGER.exception("Unhandled GET error on %s", path)
            self._send_error_json(500, str(exc), "server_error")

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path == "/v1/audio/transcriptions":
                self._handle_transcriptions()
                return
            if path == "/v1/chat/completions":
                self._handle_chat_completions()
                return
            self._send_error_json(404, f"Not found: {path}", "not_found")
        except SidecarHTTPError as exc:
            self._send_error_json(exc.status, exc.message, exc.error_type)
        except TinyASRError as exc:
            LOGGER.error("tinyasr C API error: %s", exc)
            self._send_error_json(500, str(exc), "asr_error")
        except Exception as exc:
            LOGGER.exception("Unhandled POST error on %s", path)
            self._send_error_json(500, str(exc), "server_error")

    def _handle_transcriptions(self) -> None:
        raw_body = self._read_request_body()
        content_type = self.headers.get("Content-Type", "")
        fields, files = parse_multipart_form_data(content_type, raw_body)

        audio_part = files.get("file")
        if audio_part is None or not audio_part.data:
            raise SidecarHTTPError(400, "Missing required multipart field 'file'")

        language = fields.get("language", "").strip()
        prompt = fields.get("prompt", "").strip() or None
        response_format = (fields.get("response_format") or "json").strip().lower()
        if response_format not in ("json", "verbose_json", "text"):
            raise SidecarHTTPError(
                400,
                f"Unsupported response_format {response_format!r}; expected json, verbose_json, or text",
            )

        result = self.server.engine.transcribe_audio_bytes(
            audio_part.data,
            language=language or None,
            filename=audio_part.filename,
            prompt=prompt,
        )

        if response_format == "text":
            self._send_text(200, result["text"])
        elif response_format == "json":
            self._send_json(200, {"text": result["text"]})
        else:
            self._send_json(200, result)

    def _handle_chat_completions(self) -> None:
        raw_body = self._read_request_body()
        if not raw_body:
            raise SidecarHTTPError(400, "Empty JSON body for /v1/chat/completions")

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise SidecarHTTPError(400, f"Invalid JSON body: {exc}") from exc

        if not isinstance(payload, dict):
            raise SidecarHTTPError(400, "Request body must be a JSON object")

        rewritten, modified = rewrite_chat_input_audio(payload, self.server.engine)
        forward_body = json.dumps(rewritten, ensure_ascii=False).encode("utf-8") if modified else raw_body
        self._proxy_to_upstream(forward_body, expect_stream=bool(payload.get("stream")))

    def _proxy_to_upstream(self, body: bytes, *, expect_stream: bool) -> None:
        parsed = urllib.parse.urlsplit(self.server.upstream_llm_url)
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            raise SidecarHTTPError(502, f"Unsupported upstream scheme: {scheme!r}", "upstream_error")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        req_parsed = urllib.parse.urlsplit(self.path)
        target_path = f"{base_path}{req_parsed.path}"
        if req_parsed.query:
            target_path = f"{target_path}?{req_parsed.query}"

        fwd_headers: dict[str, str] = {}
        for key, val in self.headers.items():
            kl = key.lower()
            if kl not in _HOP_BY_HOP_HEADERS and kl != "content-type":
                fwd_headers[key] = val
        fwd_headers["Content-Type"] = "application/json"
        fwd_headers["Content-Length"] = str(len(body))
        fwd_headers["Connection"] = "close"

        conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=self.server.upstream_timeout)
        headers_sent = False
        try:
            conn.request("POST", target_path, body=body, headers=fwd_headers)
            resp = conn.getresponse()

            resp_ct = resp.getheader("Content-Type", "application/json")
            is_sse = expect_stream or "text/event-stream" in resp_ct.lower()

            if is_sse:
                self.close_connection = True
                self.send_response(resp.status)
                self.send_header("Content-Type", resp_ct)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                for key, val in resp.getheaders():
                    kl = key.lower()
                    if kl not in _HOP_BY_HOP_HEADERS and kl not in ("content-type", "cache-control"):
                        self.send_header(key, val)
                self.end_headers()
                headers_sent = True
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
            else:
                resp_body = resp.read()
                self.close_connection = True
                self.send_response(resp.status)
                self.send_header("Content-Type", resp_ct)
                self.send_header("Content-Length", str(len(resp_body)))
                self.send_header("Connection", "close")
                for key, val in resp.getheaders():
                    kl = key.lower()
                    if kl not in _HOP_BY_HOP_HEADERS and kl != "content-type":
                        self.send_header(key, val)
                self.end_headers()
                headers_sent = True
                self.wfile.write(resp_body)
        except OSError as exc:
            if headers_sent:
                LOGGER.warning("Connection closed mid-response during upstream proxy: %s", exc)
                return
            raise SidecarHTTPError(
                502,
                f"Upstream LLM unreachable at {self.server.upstream_llm_url}: {exc}",
                "upstream_error",
            ) from exc
        finally:
            conn.close()


def _resolve_default_lib_path() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "libtinyasr.so",
        here.parent / "tinyasr" / "target" / "release" / "libtinyasr.so",
        Path("/usr/local/lib/libtinyasr.so"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("TINYASR_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    here = Path(__file__).resolve().parent
    host = os.environ.get("TINYASR_HOST", "127.0.0.1")
    port = int(os.environ.get("TINYASR_PORT", "18960"))
    lib_path = Path(
        os.environ.get("TINYASR_LIB_PATH") or os.environ.get("TINYASR_LIB") or _resolve_default_lib_path()
    )
    models_dir = Path(os.environ.get("TINYASR_MODELS_DIR", str(here / "models")))
    lang_map_path = Path(
        os.environ.get("TINYASR_LANG_MAP_PATH")
        or os.environ.get("TINYASR_LANG_MAP")
        or str(here / "tinyasr_lang_map.json")
    )
    max_loaded = int(os.environ.get("TINYASR_MAX_LOADED_MODELS", "3"))
    threads = int(os.environ.get("TINYASR_THREADS", "4"))
    beam = int(os.environ.get("TINYASR_BEAM", str(DEFAULT_BEAM)))
    default_lang = os.environ.get("TINYASR_DEFAULT_LANG", "en")
    ffmpeg_bin = os.environ.get("TINYASR_FFMPEG_BIN", "ffmpeg")
    ffmpeg_timeout = float(os.environ.get("TINYASR_FFMPEG_TIMEOUT", "60"))
    max_audio_seconds = float(os.environ.get("TINYASR_MAX_AUDIO_SECONDS", "1800"))
    max_upload = int(os.environ.get("TINYASR_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
    upstream_url = os.environ.get("TINYASR_UPSTREAM_LLM_URL", "http://127.0.0.1:8888")
    upstream_timeout = float(os.environ.get("TINYASR_UPSTREAM_TIMEOUT", "300"))
    preload_packs = [p.strip() for p in os.environ.get("TINYASR_PRELOAD_PACKS", "").split(",") if p.strip()]

    registry = LanguageRegistry(lang_map_path)
    lib = TinyASRLibrary(lib_path)
    engine = TinyASREngine(
        registry=registry,
        models_dir=models_dir,
        lib=lib,
        max_loaded_models=max_loaded,
        threads=threads,
        beam=beam,
        default_lang=default_lang,
        ffmpeg_bin=ffmpeg_bin,
        ffmpeg_timeout=ffmpeg_timeout,
        max_audio_seconds=max_audio_seconds,
    )
    if preload_packs:
        engine.preload(preload_packs)

    server = TinyASRHTTPServer(
        (host, port),
        engine=engine,
        upstream_llm_url=upstream_url,
        upstream_timeout=upstream_timeout,
        max_upload_bytes=max_upload,
    )

    def _shutdown(signum: int, _frame: Any) -> None:
        LOGGER.info("Received signal %d; shutting down tinyasr sidecar...", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    LOGGER.info(
        "tinyasr sidecar listening on http://%s:%d (api=v%d, packs=%d, max_loaded=%d, threads=%d, upstream=%s, rss=%.1f MiB)",
        host,
        port,
        lib.api_version,
        len(engine.available_packs),
        max_loaded,
        threads,
        upstream_url,
        get_rss_mib(),
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
