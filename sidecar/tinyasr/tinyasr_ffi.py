"""ctypes FFI bindings for dkaraush/tinyasr (include/tinyasr.h & include/tinylid.h).

Zero external dependencies (Python 3 stdlib only). Matches every exported C ABI
symbol in libtinyasr.so (API version 10) with explicit ownership, idempotent
freeing, aligned float32 PCM buffers, and transparent gzip model support.
"""

from __future__ import annotations

import array
import ctypes
from ctypes import (
    POINTER,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int32,
    c_int64,
    c_size_t,
    c_uint8,
    c_uint32,
    c_void_p,
)
import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Callable, Iterable, Optional, Sequence

SAMPLE_RATE = 16_000
EXPECTED_API_VERSION = 10
DEFAULT_BEAM = 4
DEFAULT_CHUNK_SAMPLES = 80_000  # 5.0 s at 16 kHz, matches upstream web demo
_ERR_BUF_LEN = 512
_LANG_BUF_LEN = 64
_GZIP_MAGIC = b"\x1f\x8b"

# Callback signatures from include/tinyasr.h & include/tinylid.h
TINYASR_CLOCK_FN = ctypes.CFUNCTYPE(c_double)
TINYASR_TASK_FN = ctypes.CFUNCTYPE(None, c_void_p, c_size_t)
TINYASR_PARALLEL_FOR_FN = ctypes.CFUNCTYPE(None, c_void_p, c_size_t, TINYASR_TASK_FN, c_void_p)

TINYASR_SYMBOLS = (
    "tinyasr_version",
    "tinyasr_load",
    "tinyasr_load_file",
    "tinyasr_set_para",
    "tinyasr_set_para_file",
    "tinyasr_free",
    "tinyasr_chunk_ms",
    "tinyasr_lang_count",
    "tinyasr_lang",
    "tinyasr_set_threads",
    "tinyasr_set_parallel_for",
    "tinyasr_session_new",
    "tinyasr_session_push",
    "tinyasr_session_finish",
    "tinyasr_session_lang",
    "tinyasr_session_set_context",
    "tinyasr_session_free",
    "tinyasr_file_new",
    "tinyasr_file_set_context",
    "tinyasr_file_push",
    "tinyasr_file_finish",
    "tinyasr_file_lang",
    "tinyasr_file_next",
    "tinyasr_file_progress",
    "tinyasr_file_position",
    "tinyasr_file_free",
)

TINYLID_SYMBOLS = (
    "tinylid_load",
    "tinylid_free",
    "tinylid_num_languages",
    "tinylid_language",
    "tinylid_set_threads",
    "tinylid_set_parallel_for",
    "tinylid_set_vad",
    "tinylid_speech",
    "tinylid_predict",
    "tinylid_predict_parallel",
    "tinylid_restrict",
    "tinylid_detect",
    "tinylid_log_mel",
)


class TinyASRError(RuntimeError):
    """Raised on tinyasr/tinylid C API load, initialization, or inference errors."""


def _is_gzip_file(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(2) == _GZIP_MAGIC


def resolve_model_path(models_dir: Path, filename: str) -> Optional[Path]:
    """Resolve an uncompressed model file or its .gz sibling in models_dir."""
    plain = models_dir / filename
    if plain.is_file():
        return plain
    if not filename.endswith(".gz"):
        gz = models_dir / f"{filename}.gz"
        if gz.is_file():
            return gz
    else:
        uncompressed = models_dir / filename[:-3]
        if uncompressed.is_file():
            return uncompressed
    return None


def read_maybe_gzip(path: str | Path) -> bytes:
    """Read a plain or gzip-compressed model file into uncompressed bytes."""
    p = Path(path)
    raw = p.read_bytes()
    if raw[:2] == _GZIP_MAGIC:
        return gzip.decompress(raw)
    return raw


def _gunzip_to_tempfile(src: Path, suffix: str) -> Path:
    """Stream-decompress a .gz file into a temporary file (low peak RAM)."""
    fd, tmp_name = tempfile.mkstemp(prefix="tinyasr_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as dst_fh, gzip.open(src, "rb") as src_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=256 * 1024)
        return Path(tmp_name)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _as_u8_ptr(data: bytes | bytearray | memoryview) -> tuple[Any, int, Any]:
    """Return (POINTER(c_uint8), length, keepalive_ref) for a byte buffer."""
    if not data:
        return POINTER(c_uint8)(), 0, None
    if isinstance(data, bytes):
        buf = c_char_p(data)
        return ctypes.cast(buf, POINTER(c_uint8)), len(data), (data, buf)
    if isinstance(data, bytearray):
        arr = (c_uint8 * len(data)).from_buffer(data)
        return arr, len(data), (data, arr)
    raw = bytes(data)
    buf = c_char_p(raw)
    return ctypes.cast(buf, POINTER(c_uint8)), len(raw), (raw, buf)


def pcm_bytes_to_f32_array(pcm_bytes: bytes | bytearray | memoryview) -> array.array:
    """Convert raw little-endian float32 PCM bytes into an aligned array('f')."""
    if len(pcm_bytes) % 4 != 0:
        raise ValueError(f"PCM f32 byte length must be divisible by 4, got {len(pcm_bytes)}")
    arr = array.array("f")
    arr.frombytes(pcm_bytes)
    return arr


def _as_f32_ptr(
    pcm: array.array | bytes | bytearray | memoryview | Sequence[float],
) -> tuple[Any, int, Any]:
    """Return (POINTER(c_float), sample_count, keepalive_ref) with 4-byte alignment."""
    if isinstance(pcm, array.array) and pcm.typecode == "f":
        n = len(pcm)
        if n == 0:
            return POINTER(c_float)(), 0, pcm
        addr, _ = pcm.buffer_info()
        return ctypes.cast(addr, POINTER(c_float)), n, pcm
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        arr = pcm_bytes_to_f32_array(pcm)
        n = len(arr)
        if n == 0:
            return POINTER(c_float)(), 0, arr
        addr, _ = arr.buffer_info()
        return ctypes.cast(addr, POINTER(c_float)), n, arr
    arr = array.array("f", pcm)
    n = len(arr)
    if n == 0:
        return POINTER(c_float)(), 0, arr
    addr, _ = arr.buffer_info()
    return ctypes.cast(addr, POINTER(c_float)), n, arr


def _decode_err(buf: ctypes.Array[c_char]) -> str:
    return buf.value.decode("utf-8", errors="replace").strip()


def join_words(words: Sequence[dict[str, Any]]) -> str:
    """Join tinyasr Word dicts into plain text, honoring join=True and tinypar breaks."""
    parts: list[str] = []
    for w in words:
        text = w.get("text", "")
        if not text:
            continue
        if text in ("\n", "\n\n"):
            parts.append(text)
            continue
        if parts and not parts[-1].endswith("\n") and not w.get("join", False):
            parts.append(" ")
        parts.append(text)
    return "".join(parts)


def build_segments(words: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group word list into sentence/paragraph segments for OpenAI verbose_json."""
    if not words:
        return []
    sentence_ends = (".", "!", "?", "。", "？", "！", "؟", "।", "॥", "។", "៕", "။", "።", "։", "۔", "།")
    segments: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def _flush() -> None:
        if not cur:
            return
        text = join_words(cur).strip()
        if text:
            segments.append(
                {
                    "id": len(segments),
                    "start": round(float(cur[0].get("start", 0.0)), 3),
                    "end": round(float(cur[-1].get("end", 0.0)), 3),
                    "text": text,
                }
            )
        cur.clear()

    for w in words:
        t = w.get("text", "")
        if t in ("\n", "\n\n"):
            _flush()
            continue
        cur.append(w)
        if t.endswith(sentence_ends):
            _flush()
    _flush()
    return segments


class TinyASRLibrary:
    """Bound ctypes handle to libtinyasr.so (tinyasr.h + tinylid.h)."""

    def __init__(self, lib_path: str | Path, *, verify_version: bool = True) -> None:
        self.lib_path = str(lib_path)
        self._lib = ctypes.CDLL(self.lib_path)
        self._bind_symbols()
        self.api_version = int(self._lib.tinyasr_version())
        if verify_version and self.api_version != EXPECTED_API_VERSION:
            raise TinyASRError(
                f"Incompatible libtinyasr API version: got {self.api_version}, expected {EXPECTED_API_VERSION}"
            )

    def _bind_symbols(self) -> None:
        lib = self._lib

        # --- tinyasr.h ---
        lib.tinyasr_version.argtypes = []
        lib.tinyasr_version.restype = c_uint32

        lib.tinyasr_load.argtypes = [
            POINTER(c_uint8),
            c_size_t,
            POINTER(c_uint8),
            c_size_t,
            c_char_p,
            c_size_t,
        ]
        lib.tinyasr_load.restype = c_void_p

        lib.tinyasr_load_file.argtypes = [c_char_p, c_char_p, c_char_p, c_size_t]
        lib.tinyasr_load_file.restype = c_void_p

        lib.tinyasr_set_para.argtypes = [
            c_void_p,
            POINTER(c_uint8),
            c_size_t,
            c_char_p,
            c_size_t,
        ]
        lib.tinyasr_set_para.restype = c_int

        lib.tinyasr_set_para_file.argtypes = [c_void_p, c_char_p, c_char_p, c_size_t]
        lib.tinyasr_set_para_file.restype = c_int

        lib.tinyasr_free.argtypes = [c_void_p]
        lib.tinyasr_free.restype = None

        lib.tinyasr_chunk_ms.argtypes = [c_void_p]
        lib.tinyasr_chunk_ms.restype = c_uint32

        lib.tinyasr_lang_count.argtypes = [c_void_p]
        lib.tinyasr_lang_count.restype = c_uint32

        lib.tinyasr_lang.argtypes = [c_void_p, c_uint32]
        lib.tinyasr_lang.restype = c_char_p

        lib.tinyasr_set_threads.argtypes = [c_void_p, c_uint32]
        lib.tinyasr_set_threads.restype = None

        lib.tinyasr_set_parallel_for.argtypes = [c_void_p, c_void_p, c_void_p, c_uint32]
        lib.tinyasr_set_parallel_for.restype = None

        lib.tinyasr_session_new.argtypes = [
            c_void_p,
            c_char_p,
            c_void_p,
            c_uint32,
            c_int,
            c_char_p,
            c_size_t,
        ]
        lib.tinyasr_session_new.restype = c_void_p

        lib.tinyasr_session_push.argtypes = [c_void_p, POINTER(c_float), c_size_t]
        lib.tinyasr_session_push.restype = c_char_p

        lib.tinyasr_session_finish.argtypes = [c_void_p]
        lib.tinyasr_session_finish.restype = c_char_p

        lib.tinyasr_session_lang.argtypes = [c_void_p]
        lib.tinyasr_session_lang.restype = c_char_p

        lib.tinyasr_session_set_context.argtypes = [
            c_void_p,
            c_char_p,
            c_char_p,
            c_char_p,
            c_float,
        ]
        lib.tinyasr_session_set_context.restype = None

        lib.tinyasr_session_free.argtypes = [c_void_p]
        lib.tinyasr_session_free.restype = None

        lib.tinyasr_file_new.argtypes = [c_void_p, c_char_p, c_uint32, c_char_p, c_size_t]
        lib.tinyasr_file_new.restype = c_void_p

        lib.tinyasr_file_set_context.argtypes = [
            c_void_p,
            c_char_p,
            c_char_p,
            c_char_p,
            c_float,
        ]
        lib.tinyasr_file_set_context.restype = None

        lib.tinyasr_file_push.argtypes = [c_void_p, POINTER(c_float), c_size_t]
        lib.tinyasr_file_push.restype = None

        lib.tinyasr_file_finish.argtypes = [c_void_p]
        lib.tinyasr_file_finish.restype = None

        lib.tinyasr_file_lang.argtypes = [c_void_p]
        lib.tinyasr_file_lang.restype = c_char_p

        lib.tinyasr_file_next.argtypes = [c_void_p]
        lib.tinyasr_file_next.restype = c_char_p

        lib.tinyasr_file_progress.argtypes = [c_void_p]
        lib.tinyasr_file_progress.restype = c_float

        lib.tinyasr_file_position.argtypes = [c_void_p]
        lib.tinyasr_file_position.restype = c_float

        lib.tinyasr_file_free.argtypes = [c_void_p]
        lib.tinyasr_file_free.restype = None

        # --- tinylid.h ---
        lib.tinylid_load.argtypes = [POINTER(c_uint8), c_size_t]
        lib.tinylid_load.restype = c_void_p

        lib.tinylid_free.argtypes = [c_void_p]
        lib.tinylid_free.restype = None

        lib.tinylid_num_languages.argtypes = [c_void_p]
        lib.tinylid_num_languages.restype = c_uint32

        lib.tinylid_language.argtypes = [c_void_p, c_uint32]
        lib.tinylid_language.restype = c_char_p

        lib.tinylid_set_threads.argtypes = [c_void_p, c_uint32]
        lib.tinylid_set_threads.restype = None

        lib.tinylid_set_parallel_for.argtypes = [c_void_p, c_void_p, c_void_p, c_uint32]
        lib.tinylid_set_parallel_for.restype = None

        lib.tinylid_set_vad.argtypes = [c_void_p, POINTER(c_uint8), c_size_t]
        lib.tinylid_set_vad.restype = c_int32

        lib.tinylid_speech.argtypes = [c_void_p, POINTER(c_float), c_size_t, POINTER(c_float)]
        lib.tinylid_speech.restype = c_int64

        lib.tinylid_predict.argtypes = [
            c_void_p,
            POINTER(c_float),
            c_size_t,
            c_uint32,
            c_int32,
            POINTER(c_float),
        ]
        lib.tinylid_predict.restype = c_int32

        lib.tinylid_predict_parallel.argtypes = [
            c_void_p,
            POINTER(c_float),
            c_size_t,
            c_uint32,
            c_int32,
            POINTER(c_float),
        ]
        lib.tinylid_predict_parallel.restype = c_int32

        lib.tinylid_restrict.argtypes = [c_void_p, POINTER(c_float), c_char_p, POINTER(c_float)]
        lib.tinylid_restrict.restype = c_int32

        lib.tinylid_detect.argtypes = [
            c_void_p,
            POINTER(c_float),
            c_size_t,
            c_char_p,
            c_char_p,
            c_size_t,
            POINTER(c_float),
        ]
        lib.tinylid_detect.restype = c_int32

        lib.tinylid_log_mel.argtypes = [
            c_void_p,
            POINTER(c_float),
            c_size_t,
            c_uint32,
            POINTER(c_float),
        ]
        lib.tinylid_log_mel.restype = c_int32

    @property
    def raw(self) -> ctypes.CDLL:
        return self._lib

    def version(self) -> int:
        return int(self._lib.tinyasr_version())


class TinyASRSession:
    """Managed live streaming session (`tinyasr_session *`).

    Must be closed before its parent TinyASRModel is freed.
    """

    def __init__(self, lib: TinyASRLibrary, handle: int, model: "TinyASRModel") -> None:
        self._lib = lib
        self._handle: Optional[int] = handle
        self._model = model
        self._lock = threading.Lock()

    def set_context(
        self,
        title: Optional[str] = None,
        description: Optional[str] = None,
        caption: Optional[str] = None,
        score: float = 0.0,
    ) -> None:
        with self._lock:
            if not self._handle:
                raise TinyASRError("tinyasr_session is closed")
            self._lib.raw.tinyasr_session_set_context(
                self._handle,
                title.encode("utf-8") if title else None,
                description.encode("utf-8") if description else None,
                caption.encode("utf-8") if caption else None,
                c_float(score),
            )

    def push(self, pcm: array.array | bytes | bytearray | Sequence[float]) -> list[dict[str, Any]]:
        ptr, n, _keep = _as_f32_ptr(pcm)
        with self._lock:
            if not self._handle:
                raise TinyASRError("tinyasr_session is closed")
            raw = self._lib.raw.tinyasr_session_push(self._handle, ptr, n)
            if not raw:
                return []
            return json.loads(raw.decode("utf-8"))

    def finish(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._handle:
                raise TinyASRError("tinyasr_session is closed")
            raw = self._lib.raw.tinyasr_session_finish(self._handle)
            if not raw:
                return []
            return json.loads(raw.decode("utf-8"))

    def lang(self) -> str:
        with self._lock:
            if not self._handle:
                return ""
            raw = self._lib.raw.tinyasr_session_lang(self._handle)
            return raw.decode("utf-8") if raw else ""

    def close(self) -> None:
        with self._lock:
            if self._handle:
                h = self._handle
                self._handle = None
                self._lib.raw.tinyasr_session_free(h)

    def __enter__(self) -> "TinyASRSession":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class TinyASRModel:
    """Managed recognizer handle (`tinyasr_models *`) with safe file & live transcription."""

    def __init__(self, lib: TinyASRLibrary, handle: int, pack_name: str = "") -> None:
        self._lib = lib
        self._handle: Optional[int] = handle
        self.pack_name = pack_name
        self._close_lock = threading.Lock()
        self._langs = self._query_langs()
        self._chunk_ms = int(self._lib.raw.tinyasr_chunk_ms(self._handle))

    @classmethod
    def load_from_bytes(
        cls,
        lib: TinyASRLibrary,
        asr_bytes: bytes,
        vad_bytes: bytes,
        *,
        para_bytes: Optional[bytes] = None,
        threads: int = 4,
        pack_name: str = "",
    ) -> "TinyASRModel":
        asr_ptr, asr_len, _k1 = _as_u8_ptr(asr_bytes)
        vad_ptr, vad_len, _k2 = _as_u8_ptr(vad_bytes)
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        handle = lib.raw.tinyasr_load(asr_ptr, asr_len, vad_ptr, vad_len, err_buf, _ERR_BUF_LEN)
        if not handle:
            raise TinyASRError(f"tinyasr_load({pack_name or 'bytes'}) failed: {_decode_err(err_buf) or 'unknown error'}")
        model = cls(lib, handle, pack_name=pack_name)
        try:
            if para_bytes:
                model.set_para_bytes(para_bytes)
            if threads > 1:
                model.set_threads(threads)
        except Exception:
            model.close()
            raise
        return model

    @classmethod
    def load_from_files(
        cls,
        lib: TinyASRLibrary,
        asr_path: str | Path,
        vad_path: str | Path,
        *,
        para_path: Optional[str | Path] = None,
        para_bytes: Optional[bytes] = None,
        threads: int = 4,
        pack_name: str = "",
    ) -> "TinyASRModel":
        """Load via tinyasr_load_file (streams .tzf one tensor at a time for lowest peak RSS).

        Transparently handles .tzf.gz / .onnx.gz / .tpar.gz by streaming gunzip to a
        short-lived temp file and unlinking immediately after load returns.
        """
        asr_p = Path(asr_path)
        vad_p = Path(vad_path)
        temp_paths: list[Path] = []
        try:
            if _is_gzip_file(asr_p):
                asr_p = _gunzip_to_tempfile(asr_p, ".tzf")
                temp_paths.append(asr_p)
            if _is_gzip_file(vad_p):
                vad_p = _gunzip_to_tempfile(vad_p, ".onnx")
                temp_paths.append(vad_p)

            err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
            handle = lib.raw.tinyasr_load_file(
                os.fsencode(asr_p),
                os.fsencode(vad_p),
                err_buf,
                _ERR_BUF_LEN,
            )
            if not handle:
                raise TinyASRError(
                    f"tinyasr_load_file({pack_name or asr_path}) failed: {_decode_err(err_buf) or 'unknown error'}"
                )
            model = cls(lib, handle, pack_name=pack_name or Path(asr_path).name)
            try:
                if para_bytes:
                    model.set_para_bytes(para_bytes)
                elif para_path is not None:
                    p_path = Path(para_path)
                    if _is_gzip_file(p_path):
                        model.set_para_bytes(read_maybe_gzip(p_path))
                    else:
                        model.set_para_file(p_path)
                if threads > 1:
                    model.set_threads(threads)
            except Exception:
                model.close()
                raise
            return model
        finally:
            for tp in temp_paths:
                try:
                    tp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _query_langs(self) -> list[str]:
        if not self._handle:
            return []
        count = int(self._lib.raw.tinyasr_lang_count(self._handle))
        out: list[str] = []
        for i in range(count):
            raw = self._lib.raw.tinyasr_lang(self._handle, i)
            if raw:
                out.append(raw.decode("utf-8"))
        return out

    @property
    def langs(self) -> tuple[str, ...]:
        return tuple(self._langs)

    @property
    def chunk_ms(self) -> int:
        return self._chunk_ms

    @property
    def is_closed(self) -> bool:
        return self._handle is None

    def set_threads(self, threads: int) -> None:
        if not self._handle:
            raise TinyASRError("tinyasr_models is closed")
        self._lib.raw.tinyasr_set_threads(self._handle, max(1, int(threads)))

    def set_para_bytes(self, para_bytes: Optional[bytes]) -> None:
        if not self._handle:
            raise TinyASRError("tinyasr_models is closed")
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        if not para_bytes:
            ok = self._lib.raw.tinyasr_set_para(self._handle, POINTER(c_uint8)(), 0, err_buf, _ERR_BUF_LEN)
        else:
            ptr, n, _keep = _as_u8_ptr(para_bytes)
            ok = self._lib.raw.tinyasr_set_para(self._handle, ptr, n, err_buf, _ERR_BUF_LEN)
        if ok != 1:
            raise TinyASRError(f"tinyasr_set_para failed: {_decode_err(err_buf) or 'unknown error'}")

    def set_para_file(self, para_path: Optional[str | Path]) -> None:
        if not self._handle:
            raise TinyASRError("tinyasr_models is closed")
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        encoded = os.fsencode(para_path) if para_path else None
        ok = self._lib.raw.tinyasr_set_para_file(self._handle, encoded, err_buf, _ERR_BUF_LEN)
        if ok != 1:
            raise TinyASRError(f"tinyasr_set_para_file failed: {_decode_err(err_buf) or 'unknown error'}")

    def open_session(
        self,
        lang: str,
        *,
        beam: int = DEFAULT_BEAM,
        low_cpu: bool = False,
    ) -> TinyASRSession:
        if not self._handle:
            raise TinyASRError("tinyasr_models is closed")
        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        handle = self._lib.raw.tinyasr_session_new(
            self._handle,
            lang.encode("utf-8"),
            None,
            int(beam),
            1 if low_cpu else 0,
            err_buf,
            _ERR_BUF_LEN,
        )
        if not handle:
            raise TinyASRError(f"tinyasr_session_new({lang!r}) failed: {_decode_err(err_buf) or 'unknown error'}")
        return TinyASRSession(self._lib, handle, self)

    def transcribe_file(
        self,
        pcm: array.array | bytes | bytearray | Sequence[float],
        lang: str,
        *,
        beam: int = DEFAULT_BEAM,
        prompt: Optional[str] = None,
        chunk_samples: int = DEFAULT_CHUNK_SAMPLES,
    ) -> dict[str, Any]:
        """Run full-context chunked file transcription via tinyasr_file_*."""
        if not self._handle:
            raise TinyASRError("tinyasr_models is closed")
        if not lang or not lang.strip():
            raise TinyASRError("tinyasr_file_new requires exactly one non-empty language code")

        if isinstance(pcm, array.array) and pcm.typecode == "f":
            samples = pcm
        elif isinstance(pcm, (bytes, bytearray, memoryview)):
            samples = pcm_bytes_to_f32_array(pcm)
        else:
            samples = array.array("f", pcm)

        err_buf = ctypes.create_string_buffer(_ERR_BUF_LEN)
        f_handle = self._lib.raw.tinyasr_file_new(
            self._handle,
            lang.encode("utf-8"),
            int(beam),
            err_buf,
            _ERR_BUF_LEN,
        )
        if not f_handle:
            raise TinyASRError(f"tinyasr_file_new({lang!r}) failed: {_decode_err(err_buf) or 'unknown error'}")

        words: list[dict[str, Any]] = []
        try:
            if prompt and prompt.strip():
                self._lib.raw.tinyasr_file_set_context(
                    f_handle,
                    None,
                    prompt.strip().encode("utf-8"),
                    None,
                    c_float(0.0),
                )

            def _drain() -> None:
                while True:
                    raw = self._lib.raw.tinyasr_file_next(f_handle)
                    if not raw:
                        break
                    piece = json.loads(raw.decode("utf-8"))
                    if piece:
                        words.extend(piece)

            total = len(samples)
            step = max(16_000, int(chunk_samples))
            if total > 0:
                base_addr, _ = samples.buffer_info()
                for offset in range(0, total, step):
                    n = min(step, total - offset)
                    ptr = ctypes.cast(base_addr + offset * 4, POINTER(c_float))
                    self._lib.raw.tinyasr_file_push(f_handle, ptr, n)
                    _drain()

            self._lib.raw.tinyasr_file_finish(f_handle)
            _drain()

            resolved_raw = self._lib.raw.tinyasr_file_lang(f_handle)
            resolved_lang = resolved_raw.decode("utf-8") if resolved_raw else lang
        finally:
            self._lib.raw.tinyasr_file_free(f_handle)

        text = join_words(words).strip()
        segments = build_segments(words)
        return {
            "text": text,
            "words": words,
            "segments": segments,
            "model_lang": resolved_lang,
            "duration": round(len(samples) / float(SAMPLE_RATE), 4),
        }

    def close(self) -> None:
        with self._close_lock:
            if self._handle:
                h = self._handle
                self._handle = None
                self._lib.raw.tinyasr_free(h)

    def __enter__(self) -> "TinyASRModel":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class TinyLIDModel:
    """Managed spoken language identification handle (`TinylidModel *`).

    Immutable and thread-safe after tinylid_set_vad / tinylid_set_threads.
    """

    def __init__(self, lib: TinyASRLibrary, handle: int) -> None:
        self._lib = lib
        self._handle: Optional[int] = handle
        self._close_lock = threading.Lock()
        self._vad_attached = False
        self._languages = self._query_languages()

    @classmethod
    def load_from_bytes(
        cls,
        lib: TinyASRLibrary,
        lid_bytes: bytes,
        *,
        vad_bytes: Optional[bytes] = None,
        threads: int = 4,
    ) -> "TinyLIDModel":
        ptr, n, _keep = _as_u8_ptr(lid_bytes)
        handle = lib.raw.tinylid_load(ptr, n)
        if not handle:
            raise TinyASRError("tinylid_load failed: invalid tinylid.bin data")
        model = cls(lib, handle)
        try:
            if vad_bytes:
                model.set_vad(vad_bytes)
            if threads > 1:
                model.set_threads(threads)
        except Exception:
            model.close()
            raise
        return model

    def _query_languages(self) -> list[str]:
        if not self._handle:
            return []
        count = int(self._lib.raw.tinylid_num_languages(self._handle))
        out: list[str] = []
        for i in range(count):
            raw = self._lib.raw.tinylid_language(self._handle, i)
            if raw:
                out.append(raw.decode("utf-8"))
        return out

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(self._languages)

    @property
    def vad_attached(self) -> bool:
        return self._vad_attached

    @property
    def is_closed(self) -> bool:
        return self._handle is None

    def set_threads(self, threads: int) -> None:
        if not self._handle:
            raise TinyASRError("TinylidModel is closed")
        self._lib.raw.tinylid_set_threads(self._handle, max(1, int(threads)))

    def set_vad(self, vad_bytes: bytes) -> None:
        if not self._handle:
            raise TinyASRError("TinylidModel is closed")
        ptr, n, _keep = _as_u8_ptr(vad_bytes)
        rc = int(self._lib.raw.tinylid_set_vad(self._handle, ptr, n))
        if rc != 0:
            raise TinyASRError(f"tinylid_set_vad failed with status {rc}")
        self._vad_attached = True

    def speech(self, pcm: array.array | bytes | bytearray | Sequence[float]) -> array.array:
        """Extract only Silero-VAD speech samples (16 kHz mono f32)."""
        if not self._handle:
            raise TinyASRError("TinylidModel is closed")
        ptr, n, _keep = _as_f32_ptr(pcm)
        if n == 0:
            return array.array("f")
        out = array.array("f", [0.0]) * n
        out_addr, _ = out.buffer_info()
        written = int(self._lib.raw.tinylid_speech(self._handle, ptr, n, ctypes.cast(out_addr, POINTER(c_float))))
        if written < 0:
            raise TinyASRError("tinylid_speech failed (ensure tinylid_set_vad was called)")
        del out[written:]
        return out

    def predict(
        self,
        pcm: array.array | bytes | bytearray | Sequence[float],
        *,
        sample_rate: int = SAMPLE_RATE,
        exact: bool = False,
        parallel: bool = True,
    ) -> list[float]:
        if not self._handle:
            raise TinyASRError("TinylidModel is closed")
        ptr, n, _keep = _as_f32_ptr(pcm)
        num_langs = len(self._languages)
        probs = (c_float * num_langs)()
        fn = self._lib.raw.tinylid_predict_parallel if parallel else self._lib.raw.tinylid_predict
        rc = int(fn(self._handle, ptr, n, int(sample_rate), 1 if exact else 0, probs))
        if rc != 0:
            raise TinyASRError(f"tinylid_predict failed with status {rc}")
        return [float(probs[i]) for i in range(num_langs)]

    def restrict(self, probs: Sequence[float], langs: Optional[str]) -> list[float]:
        if not self._handle:
            raise TinyASRError("TinylidModel is closed")
        num_langs = len(self._languages)
        if len(probs) != num_langs:
            raise ValueError(f"Expected {num_langs} probabilities, got {len(probs)}")
        in_arr = (c_float * num_langs)(*probs)
        out_arr = (c_float * num_langs)()
        encoded = langs.encode("utf-8") if langs else None
        rc = int(self._lib.raw.tinylid_restrict(self._handle, in_arr, encoded, out_arr))
        if rc != 0:
            raise TinyASRError(f"tinylid_restrict failed with status {rc}")
        return [float(out_arr[i]) for i in range(num_langs)]

    def detect(
        self,
        pcm: array.array | bytes | bytearray | Sequence[float],
        candidates: Optional[str | Iterable[str]] = None,
    ) -> tuple[Optional[str], float]:
        """Detect the single best language code among candidates (16 kHz mono f32).

        Returns (lang_code, probability) on match, or (None, 0.0) when no speech
        is detected or no candidate is recognized by tinylid.
        """
        if not self._handle:
            raise TinyASRError("TinylidModel is closed")
        ptr, n, _keep = _as_f32_ptr(pcm)
        if n == 0:
            return None, 0.0
        if candidates is None:
            cand_bytes = None
        elif isinstance(candidates, str):
            cand_bytes = candidates.encode("utf-8") if candidates.strip() else None
        else:
            joined = ",".join(c.strip() for c in candidates if c and c.strip())
            cand_bytes = joined.encode("utf-8") if joined else None

        lang_buf = ctypes.create_string_buffer(_LANG_BUF_LEN)
        prob = c_float(0.0)
        rc = int(
            self._lib.raw.tinylid_detect(
                self._handle,
                ptr,
                n,
                cand_bytes,
                lang_buf,
                _LANG_BUF_LEN,
                ctypes.byref(prob),
            )
        )
        if rc == 1:
            return lang_buf.value.decode("utf-8"), float(prob.value)
        if rc == 0:
            return None, 0.0
        raise TinyASRError(f"tinylid_detect failed with status {rc}")

    def close(self) -> None:
        with self._close_lock:
            if self._handle:
                h = self._handle
                self._handle = None
                self._lib.raw.tinylid_free(h)

    def __enter__(self) -> "TinyLIDModel":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
