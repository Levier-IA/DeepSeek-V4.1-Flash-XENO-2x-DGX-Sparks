"""CPU-only unit & HTTP integration tests for the 75-language tinyasr sidecar.

Zero external dependencies beyond stdlib + pytest, zero GPU required.
"""

from __future__ import annotations

import array
import base64
import ctypes
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.request
import wave

import pytest

SIDECAR_DIR = Path(__file__).resolve().parent.parent / "tinyasr"
if str(SIDECAR_DIR) not in sys.path:
    sys.path.insert(0, str(SIDECAR_DIR))

from tinyasr_ffi import (  # noqa: E402
    EXPECTED_API_VERSION,
    SAMPLE_RATE,
    TINYASR_SYMBOLS,
    TINYLID_SYMBOLS,
    TinyASRError,
    TinyASRLibrary,
    TinyASRModel,
    build_segments,
    join_words,
)
from tinyasr_server import (  # noqa: E402
    LanguageRegistry,
    SidecarHTTPError,
    TinyASREngine,
    TinyASRHTTPServer,
    decode_audio_to_pcm_f32,
    parse_multipart_form_data,
    rewrite_chat_input_audio,
)

LANG_MAP_PATH = SIDECAR_DIR / "tinyasr_lang_map.json"
LOCAL_BUILT_SO = SIDECAR_DIR / "libtinyasr.so"


def make_wav_bytes(duration_sec: float = 0.25, freq_hz: float = 440.0, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Synthesize a clean 16-bit mono PCM WAV in memory."""
    n = int(duration_sec * sample_rate)
    samples = array.array(
        "h",
        (int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n)),
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def build_multipart_body(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
    boundary: str = "----TinyASRTestBoundary7MA4YWxkTrZu0gW",
) -> tuple[str, bytes]:
    parts: list[bytes] = []
    b = boundary.encode("latin-1")
    for k, v in fields.items():
        parts.append(
            b"--"
            + b
            + b"\r\n"
            + f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8")
            + v.encode("utf-8")
            + b"\r\n"
        )
    for k, (fname, data, ctype) in files.items():
        parts.append(
            b"--"
            + b
            + b"\r\n"
            + f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'.encode("utf-8")
            + f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(b"--" + b + b"--\r\n")
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


class MockASRModel:
    """Mock TinyASRModel tracking close/free calls and optional transcription delay."""

    def __init__(
        self,
        pack: str,
        closed_log: list[str],
        *,
        delay_sec: float = 0.0,
        started_evt: Optional[threading.Event] = None,
        release_evt: Optional[threading.Event] = None,
    ) -> None:
        self.pack = pack
        self.closed_log = closed_log
        self.closed = False
        self.close_count = 0
        self.delay_sec = delay_sec
        self.started_evt = started_evt
        self.release_evt = release_evt
        self.calls: list[dict[str, Any]] = []

    def transcribe_file(
        self,
        pcm: array.array,
        lang: str,
        *,
        beam: int = 4,
        prompt: Optional[str] = None,
        chunk_samples: int = 80_000,
    ) -> dict[str, Any]:
        if self.closed:
            raise AssertionError(f"USE-AFTER-FREE: transcribe_file called on freed model {self.pack}")
        self.calls.append({"lang": lang, "samples": len(pcm), "beam": beam, "prompt": prompt})
        if self.started_evt is not None:
            self.started_evt.set()
        if self.release_evt is not None:
            self.release_evt.wait(timeout=5.0)
        elif self.delay_sec > 0:
            time.sleep(self.delay_sec)
        if self.closed:
            raise AssertionError(f"USE-AFTER-FREE: model {self.pack} freed mid-inference!")
        words = [
            {"text": f"Hello-{lang}", "start": 0.05, "end": 0.15},
            {"text": f"from-{self.pack}.", "start": 0.16, "end": 0.24},
        ]
        return {
            "text": join_words(words),
            "words": words,
            "segments": build_segments(words),
            "model_lang": lang,
            "duration": round(len(pcm) / float(SAMPLE_RATE), 4),
        }

    def close(self) -> None:
        self.close_count += 1
        if self.close_count > 1:
            raise AssertionError(f"DOUBLE-FREE on mock model {self.pack}")
        self.closed = True
        self.closed_log.append(self.pack)


class MockLIDModel:
    def __init__(self, detected: Optional[str] = "fr", prob: float = 0.96) -> None:
        self.detected = detected
        self.prob = prob
        self.languages = ("en", "fr", "de", "ar", "es", "ru", "zh", "yue", "ku-Kurmanji", "ku-Sorani")
        self.vad_attached = True
        self.closed = False
        self.calls: list[Optional[str]] = []

    def detect(self, pcm: array.array, candidates: Optional[str] = None) -> tuple[Optional[str], float]:
        self.calls.append(candidates)
        if self.detected is None:
            return None, 0.0
        return self.detected, self.prob

    def close(self) -> None:
        self.closed = True


def _create_dummy_models_dir(tmp_path: Path, packs: list[str]) -> Path:
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "silero_vad.onnx").write_bytes(b"mock-vad")
    (mdir / "tinylid.bin").write_bytes(b"mock-lid")
    (mdir / "tinypar.tpar").write_bytes(b"mock-para")
    for p in packs:
        (mdir / p).write_bytes(b"TZF7-mock")
    return mdir


# ---------------------------------------------------------------------------
# 1. Language map & 75-language resolution tests
# ---------------------------------------------------------------------------


def test_lang_map_completeness_and_pack_integrity() -> None:
    reg = LanguageRegistry(LANG_MAP_PATH)
    assert len(reg.packs) == 38, f"Expected 38 upstream .tzf packs, got {len(reg.packs)}"
    assert reg.supported_language_count == 75, f"Expected 75 languages, got {reg.supported_language_count}"

    # Every language and variant must map to a known pack whose langs list contains model_lang
    for code, info in reg.languages.items():
        pack = info["pack"]
        assert pack in reg.packs, f"{code}: unknown pack {pack}"
        assert info["model_lang"] in reg.packs[pack]["langs"], (
            f"{code}: model_lang {info['model_lang']!r} missing from {pack}"
        )
        for fb in info.get("fallback_packs", ()):
            assert fb in reg.packs, f"{code}: unknown fallback pack {fb}"
            assert info["model_lang"] in reg.packs[fb]["langs"], (
                f"{code}: model_lang {info['model_lang']!r} missing from fallback {fb}"
            )

    for vcode, vinfo in reg.variants.items():
        pack = vinfo["pack"]
        assert pack in reg.packs, f"variant {vcode}: unknown pack {pack}"
        assert vinfo["model_lang"] in reg.packs[pack]["langs"], (
            f"variant {vcode}: model_lang {vinfo['model_lang']!r} missing from {pack}"
        )


def test_lang_resolution_iso_variants_names_and_tinylid_codes() -> None:
    reg = LanguageRegistry(LANG_MAP_PATH)

    # ISO-639-1, ISO-639-3, common names, native names, tinylid codes, script variants, Arabic dialects
    cases = [
        ("en", "en-ru-uk.tzf", "en"),
        ("ENG", "en-ru-uk.tzf", "en"),
        ("English", "en-ru-uk.tzf", "en"),
        ("en-US", "en-ru-uk.tzf", "en"),
        ("es", "en-es-it-pt.tzf", "es"),
        ("Spanish", "en-es-it-pt.tzf", "es"),
        ("it", "en-es-it-pt.tzf", "it"),
        ("pt-BR", "en-es-it-pt.tzf", "pt"),
        ("fr", "fr-de.tzf", "fr"),
        ("fra", "fr-de.tzf", "fr"),
        ("French", "fr-de.tzf", "fr"),
        ("deu", "fr-de.tzf", "de"),
        ("ar", "ar.tzf", "ar"),
        ("Arabic", "ar.tzf", "ar"),
        ("ar-EG", "ar.tzf", "ar-EG"),
        ("Egyptian Arabic", "ar.tzf", "ar-EG"),
        ("ar-Levantine", "ar.tzf", "ar-Levantine"),
        ("darija", "ar.tzf", "ar-MA"),
        ("zh", "zh.tzf", "zh-Hans"),
        ("cmn", "zh.tzf", "zh-Hans"),
        ("zh-TW", "zh.tzf", "zh-Hant"),
        ("yue", "yue.tzf", "yue"),
        ("Cantonese", "yue.tzf", "yue"),
        ("zh-HK", "yue.tzf", "yue"),
        ("ms", "id-ms.tzf", "ms"),
        ("msa", "id-ms.tzf", "ms"),  # ISO-639-3 Malay must NOT collide with Arabic!
        ("id", "id-ms.tzf", "id"),
        ("in", "id-ms.tzf", "id"),
        ("he", "he.tzf", "he"),
        ("iw", "he.tzf", "he"),
        ("fa", "fa.tzf", "fa"),
        ("Farsi", "fa.tzf", "fa"),
        ("no", "nl-sv-no-da-is-af.tzf", "no-Bokmål"),
        ("nb", "nl-sv-no-da-is-af.tzf", "no-Bokmål"),
        ("nn", "nl-sv-no-da-is-af.tzf", "no-Nynorsk"),
        ("uz", "uz.tzf", "uz-Latn"),
        ("uz-Cyrl", "uz.tzf", "uz-Cyrl"),
        ("uz_cyrl", "uz.tzf", "uz-Cyrl"),
        ("sr", "bg-sr-hr-bs-sl-mk.tzf", "sr"),
        ("sr-Latn", "bg-sr-hr-bs-sl-mk.tzf", "sr_latn"),
        ("ku", "ku.tzf", "ku-Kurmanji"),
        ("kmr", "ku.tzf", "ku-Kurmanji"),
        ("ckb", "ku.tzf", "ku-Sorani"),
        ("ku-Sorani", "ku.tzf", "ku-Sorani"),
        ("ja-Hira", "ja.tzf", "ja-Hira"),
        ("ja-Kana", "ja.tzf", "ja-Kana"),
        ("hi-Deva", "hi-mr-ur.tzf", "hi-Deva"),
        ("bn", "bn.tzf", "bn"),
        ("km", "en-km.tzf", "km"),
        ("am", "am.tzf", "am"),
        ("be", "be.tzf", "be"),
    ]
    for query, exp_pack, exp_model_lang in cases:
        res = reg.resolve(query)
        assert res.pack == exp_pack, f"{query!r}: expected pack {exp_pack}, got {res.pack}"
        assert res.model_lang == exp_model_lang, f"{query!r}: expected {exp_model_lang}, got {res.model_lang}"

    # Verify fallback pack selection when primary pack is absent
    res_en = reg.resolve("en", available_packs={"en-es-it-pt.tzf"})
    assert res_en.pack == "en-es-it-pt.tzf"
    res_bn = reg.resolve("bn", available_packs={"gu-bn-pa-si-or-as.tzf"})
    assert res_bn.pack == "gu-bn-pa-si-or-as.tzf"
    res_fa = reg.resolve("fa", available_packs={"en-fa.tzf"})
    assert res_fa.pack == "en-fa.tzf"

    with pytest.raises(SidecarHTTPError) as exc_info:
        reg.resolve("xx-unknown-lang")
    assert exc_info.value.status == 400


# ---------------------------------------------------------------------------
# 2. Real compiled libtinyasr.so ABI verification (when present)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not LOCAL_BUILT_SO.is_file(), reason="libtinyasr.so not compiled locally")
def test_real_libtinyasr_so_abi_bindings() -> None:
    lib = TinyASRLibrary(LOCAL_BUILT_SO)
    assert lib.version() == EXPECTED_API_VERSION == 10

    # Verify every single symbol in include/tinyasr.h and include/tinylid.h is bound
    for sym in (*TINYASR_SYMBOLS, *TINYLID_SYMBOLS):
        assert hasattr(lib.raw, sym), f"Missing exported C symbol: {sym}"

    # NULL-safety checks documented in include/tinyasr.h
    assert lib.raw.tinyasr_chunk_ms(None) == 0
    assert lib.raw.tinyasr_lang_count(None) == 0
    assert lib.raw.tinyasr_file_progress(None) == pytest.approx(-1.0)
    assert lib.raw.tinyasr_file_position(None) == pytest.approx(-1.0)
    assert lib.raw.tinylid_num_languages(None) == 0

    # Corrupt model bytes must fail gracefully with an error message, never crash
    with pytest.raises(TinyASRError, match="tinyasr_load"):
        TinyASRModel.load_from_bytes(lib, b"not-a-tzf", b"not-an-onnx", pack_name="bad.tzf")


# ---------------------------------------------------------------------------
# 3. Word joining & segment assembly
# ---------------------------------------------------------------------------


def test_join_words_and_tinypar_paragraphs() -> None:
    words = [
        {"text": "Hello,", "start": 0.1, "end": 0.4},
        {"text": "world.", "start": 0.5, "end": 0.9},
        {"text": "\n\n", "start": 0.9, "end": 0.9, "join": True},
        {"text": "你", "start": 1.0, "end": 1.1},
        {"text": "好", "start": 1.1, "end": 1.2, "join": True},
        {"text": "。", "start": 1.2, "end": 1.3, "join": True},
    ]
    assert join_words(words) == "Hello, world.\n\n你好。"
    segs = build_segments(words)
    assert len(segs) == 2
    assert segs[0]["text"] == "Hello, world."
    assert segs[1]["text"] == "你好。"


# ---------------------------------------------------------------------------
# 4. Bounded LRU cache eviction, free() calls, and refcounted concurrency
# ---------------------------------------------------------------------------


def test_lru_eviction_order_and_free_calls(tmp_path: Path) -> None:
    reg = LanguageRegistry(LANG_MAP_PATH)
    packs = ["en-ru-uk.tzf", "fr-de.tzf", "ar.tzf", "ja.tzf"]
    mdir = _create_dummy_models_dir(tmp_path, packs)
    closed_log: list[str] = []
    loaded_log: list[str] = []

    def loader(pack: str, _path: Path) -> MockASRModel:
        loaded_log.append(pack)
        return MockASRModel(pack, closed_log)

    engine = TinyASREngine(
        registry=reg,
        models_dir=mdir,
        max_loaded_models=3,
        model_loader=loader,
        lid_model=MockLIDModel("en"),
    )
    pcm = array.array("f", [0.0] * 1600)

    # Load 3 packs: en-ru-uk, fr-de, ar
    engine.transcribe_pcm(pcm, language="en")
    engine.transcribe_pcm(pcm, language="fr")
    engine.transcribe_pcm(pcm, language="ar")
    assert engine.loaded_models() == ["en-ru-uk.tzf", "fr-de.tzf", "ar.tzf"]
    assert closed_log == []

    # Touch en-ru-uk -> now fr-de is LRU
    engine.transcribe_pcm(pcm, language="ru")
    assert engine.loaded_models() == ["fr-de.tzf", "ar.tzf", "en-ru-uk.tzf"]

    # Load 4th pack (ja) -> MUST evict fr-de.tzf and call close()/tinyasr_free()!
    engine.transcribe_pcm(pcm, language="ja")
    assert engine.loaded_models() == ["ar.tzf", "en-ru-uk.tzf", "ja.tzf"]
    assert closed_log == ["fr-de.tzf"]

    # Closing engine frees all remaining 3 models + tinylid
    engine.close()
    assert sorted(closed_log) == sorted(packs)
    assert engine.lid is None


def test_lru_deferred_free_during_inflight_inference(tmp_path: Path) -> None:
    """Evicting a model while a thread is transcribing with it must defer free() until done."""
    reg = LanguageRegistry(LANG_MAP_PATH)
    packs = ["en-ru-uk.tzf", "fr-de.tzf", "ar.tzf"]
    mdir = _create_dummy_models_dir(tmp_path, packs)
    closed_log: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def loader(pack: str, _path: Path) -> MockASRModel:
        if pack == "en-ru-uk.tzf":
            return MockASRModel(pack, closed_log, started_evt=started, release_evt=release)
        return MockASRModel(pack, closed_log)

    engine = TinyASREngine(
        registry=reg,
        models_dir=mdir,
        max_loaded_models=2,
        model_loader=loader,
        lid_model=MockLIDModel("en"),
    )
    pcm = array.array("f", [0.0] * 1600)
    errors: list[BaseException] = []

    def slow_worker() -> None:
        try:
            res = engine.transcribe_pcm(pcm, language="en")
            assert "Hello-en" in res["text"]
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=slow_worker)
    t.start()
    assert started.wait(timeout=3.0)

    # Load 2 more packs -> evicts en-ru-uk.tzf while slow_worker is still inside transcribe_file!
    engine.transcribe_pcm(pcm, language="fr")
    engine.transcribe_pcm(pcm, language="ar")

    # Must NOT have freed en-ru-uk.tzf yet (would cause use-after-free in C!)
    assert "en-ru-uk.tzf" not in closed_log
    assert engine.loaded_models() == ["fr-de.tzf", "ar.tzf"]

    # Release slow_worker -> deferred close() must fire immediately after inference ends
    release.set()
    t.join(timeout=3.0)
    assert not errors
    assert closed_log == ["en-ru-uk.tzf"]
    engine.close()


# ---------------------------------------------------------------------------
# 5. Multipart parser & WAV decoder tests
# ---------------------------------------------------------------------------


def test_multipart_parser_binary_safe_with_crlf_and_nul() -> None:
    payload = b"RIFF\x00\x01\r\n--fake-boundary\r\n\x00\xffEND"
    ct, body = build_multipart_body(
        fields={"model": "tinyasr-auto", "language": "ar-EG", "response_format": "verbose_json"},
        files={"file": ("clip.wav", payload, "audio/wav")},
    )
    fields, files = parse_multipart_form_data(ct, body)
    assert fields == {"model": "tinyasr-auto", "language": "ar-EG", "response_format": "verbose_json"}
    assert "file" in files
    assert files["file"].filename == "clip.wav"
    assert files["file"].data == payload

    # Quoted boundary parameter
    ct_quoted = ct.replace("boundary=", 'boundary="') + '"'
    fields2, files2 = parse_multipart_form_data(ct_quoted, body)
    assert fields2["language"] == "ar-EG"
    assert files2["file"].data == payload


def test_decode_wav_fastpath_and_empty_error() -> None:
    wav_bytes = make_wav_bytes(duration_sec=0.2)
    pcm = decode_audio_to_pcm_f32(wav_bytes, format_hint="wav")
    assert isinstance(pcm, array.array) and pcm.typecode == "f"
    assert len(pcm) == int(0.2 * SAMPLE_RATE)
    assert all(-1.0 <= v <= 1.0 for v in pcm[:200])

    with pytest.raises(SidecarHTTPError) as exc:
        decode_audio_to_pcm_f32(b"")
    assert exc.value.status == 400


# ---------------------------------------------------------------------------
# 6. Full HTTP server & input_audio proxy tests (streaming + non-streaming)
# ---------------------------------------------------------------------------


class _MockUpstreamHandler(BaseHTTPRequestHandler):
    received_bodies: list[bytes] = []
    received_headers: list[dict[str, str]] = []

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).received_bodies.append(body)
        type(self).received_headers.append(dict(self.headers.items()))
        payload = json.loads(body.decode("utf-8"))

        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            chunks = [
                {"id": "chatcmpl-1", "choices": [{"delta": {"content": "Ack: "}, "index": 0}]},
                {
                    "id": "chatcmpl-1",
                    "choices": [{"delta": {"content": json.dumps(payload["messages"])}, "index": 0}],
                },
            ]
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        resp = json.dumps(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "echo_messages": payload.get("messages"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(resp)


@pytest.fixture()
def sidecar_fixture(tmp_path: Path):
    _MockUpstreamHandler.received_bodies.clear()
    _MockUpstreamHandler.received_headers.clear()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstreamHandler)
    up_host, up_port = upstream.server_address
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    reg = LanguageRegistry(LANG_MAP_PATH)
    packs = ["en-ru-uk.tzf", "fr-de.tzf", "ar.tzf", "en-es-it-pt.tzf"]
    mdir = _create_dummy_models_dir(tmp_path, packs)
    closed_log: list[str] = []
    lid = MockLIDModel("fr", prob=0.94)

    engine = TinyASREngine(
        registry=reg,
        models_dir=mdir,
        max_loaded_models=3,
        model_loader=lambda p, _path: MockASRModel(p, closed_log),
        lid_model=lid,
    )
    server = TinyASRHTTPServer(
        ("127.0.0.1", 0),
        engine=engine,
        upstream_llm_url=f"http://{up_host}:{up_port}",
        max_upload_bytes=32 * 1024,
    )
    host, port = server.server_address
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        yield f"http://{host}:{port}", engine, lid, closed_log
    finally:
        server.shutdown()
        server.server_close()
        engine.close()
        upstream.shutdown()
        upstream.server_close()


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: Optional[bytes] = None,
    headers: Optional[dict[str, str]] = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(f"{base_url}{path}", data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def test_http_health_and_models(sidecar_fixture) -> None:
    base_url, _, _, _ = sidecar_fixture

    status, _, raw = _http_request(base_url, "GET", "/health")
    assert status == 200
    data = json.loads(raw)
    assert data["status"] == "ok"
    assert data["gpu"] == "none (CPU)"
    assert data["max_loaded_models"] == 3
    assert data["supported_languages"] == 75
    assert data["tinylid_loaded"] is True
    assert data["rss_mib"] > 0
    assert set(data["available_packs"]) == {"en-ru-uk.tzf", "fr-de.tzf", "ar.tzf", "en-es-it-pt.tzf"}

    status, _, raw = _http_request(base_url, "GET", "/v1/models")
    assert status == 200
    models = json.loads(raw)
    assert models["object"] == "list"
    ids = {m["id"] for m in models["data"]}
    assert ids == {"tinyasr-auto", "whisper-1"}


def test_http_audio_transcriptions_all_formats_and_auto_lid(sidecar_fixture) -> None:
    base_url, _, lid, _ = sidecar_fixture
    wav = make_wav_bytes(0.3)

    # 1. Auto-LID (language omitted) + verbose_json
    ct, body = build_multipart_body(
        {"model": "tinyasr-auto", "response_format": "verbose_json", "prompt": "DeepSeek"},
        {"file": ("speech.wav", wav, "audio/wav")},
    )
    status, _, raw = _http_request(base_url, "POST", "/v1/audio/transcriptions", body=body, headers={"Content-Type": ct})
    assert status == 200
    res = json.loads(raw)
    assert res["language"] == "fr"
    assert res["model_pack"] == "fr-de.tzf"
    assert res["duration"] == pytest.approx(0.3, abs=0.01)
    assert res["text"] == "Hello-fr from-fr-de.tzf."
    assert len(res["words"]) == 2
    assert len(res["segments"]) == 1
    assert "rtf" in res and "asr_ms" in res and "lid_ms" in res
    assert res["lid_confidence"] == pytest.approx(0.94, abs=1e-3)
    assert len(lid.calls) == 1

    # 2. Explicit language (skips LID) + json
    ct, body = build_multipart_body(
        {"model": "whisper-1", "language": "ar-EG", "response_format": "json"},
        {"file": ("egypt.wav", wav, "audio/wav")},
    )
    status, _, raw = _http_request(base_url, "POST", "/v1/audio/transcriptions", body=body, headers={"Content-Type": ct})
    assert status == 200
    assert json.loads(raw) == {"text": "Hello-ar-EG from-ar.tzf."}
    assert len(lid.calls) == 1  # LID not called for explicit language

    # 3. Plain text format
    ct, body = build_multipart_body(
        {"language": "es", "response_format": "text"},
        {"file": ("spain.wav", wav, "audio/wav")},
    )
    status, headers, raw = _http_request(
        base_url, "POST", "/v1/audio/transcriptions", body=body, headers={"Content-Type": ct}
    )
    assert status == 200
    assert "text/plain" in headers.get("Content-Type", "")
    assert raw.decode("utf-8") == "Hello-es from-en-es-it-pt.tzf."


def test_http_chat_completions_passthrough_and_input_audio_rewrite(sidecar_fixture) -> None:
    base_url, _, _, _ = sidecar_fixture
    wav_b64 = base64.b64encode(make_wav_bytes(0.25)).decode("ascii")

    # 1. Pure text request passes through verbatim (exact raw bytes!)
    pure_text = b'{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"2+2?"}]}'
    status, _, raw = _http_request(
        base_url,
        "POST",
        "/v1/chat/completions",
        body=pure_text,
        headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
    )
    assert status == 200
    assert _MockUpstreamHandler.received_bodies[-1] == pure_text
    assert _MockUpstreamHandler.received_headers[-1].get("Authorization") == "Bearer test-key"

    # 2. Non-streaming input_audio block is transcribed and rewritten
    audio_req = {
        "model": "deepseek-v4.1-flash",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize this voice note:"},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                ],
            }
        ],
    }
    status, _, raw = _http_request(
        base_url,
        "POST",
        "/v1/chat/completions",
        body=json.dumps(audio_req).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    resp_json = json.loads(raw)
    echoed_parts = resp_json["echo_messages"][0]["content"]
    assert echoed_parts[0] == {"type": "text", "text": "Summarize this voice note:"}
    assert echoed_parts[1] == {
        "type": "text",
        "text": "[Audio transcript (fr): Hello-fr from-fr-de.tzf.]",
    }

    # 3. SSE streaming input_audio request streams back text/event-stream chunks
    stream_req = {
        "model": "deepseek-v4.1-flash",
        "stream": True,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": f"data:audio/wav;base64,{wav_b64}", "format": "wav", "language": "en"},
                    }
                ],
            }
        ],
    }
    status, headers, raw = _http_request(
        base_url,
        "POST",
        "/v1/chat/completions",
        body=json.dumps(stream_req).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    assert "text/event-stream" in headers.get("Content-Type", "")
    sse_text = raw.decode("utf-8")
    assert "[Audio transcript (en): Hello-en from-en-ru-uk.tzf.]" in sse_text
    assert "data: [DONE]" in sse_text


def test_http_error_handling(sidecar_fixture) -> None:
    base_url, _, _, _ = sidecar_fixture
    wav = make_wav_bytes(0.1)

    # Unknown route -> 404
    status, _, _ = _http_request(base_url, "GET", "/does-not-exist")
    assert status == 404

    # Unsupported language -> 400
    ct, body = build_multipart_body({"language": "klingon"}, {"file": ("a.wav", wav, "audio/wav")})
    status, _, raw = _http_request(base_url, "POST", "/v1/audio/transcriptions", body=body, headers={"Content-Type": ct})
    assert status == 400
    assert "Unsupported language" in json.loads(raw)["error"]["message"]

    # Missing file -> 400
    ct, body = build_multipart_body({"language": "en"}, {})
    status, _, _ = _http_request(base_url, "POST", "/v1/audio/transcriptions", body=body, headers={"Content-Type": ct})
    assert status == 400

    # Bad response_format -> 400
    ct, body = build_multipart_body({"language": "en", "response_format": "xml"}, {"file": ("a.wav", wav, "audio/wav")})
    status, _, _ = _http_request(base_url, "POST", "/v1/audio/transcriptions", body=body, headers={"Content-Type": ct})
    assert status == 400

    # Invalid base64 in input_audio -> 400
    bad_audio_chat = json.dumps(
        {
            "model": "deepseek",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": "!!!not-base64!!!", "format": "wav"}}],
                }
            ],
        }
    ).encode("utf-8")
    status, _, raw = _http_request(
        base_url, "POST", "/v1/chat/completions", body=bad_audio_chat, headers={"Content-Type": "application/json"}
    )
    assert status == 400
    assert "Invalid base64" in json.loads(raw)["error"]["message"]

    # Oversized upload (> 32 KiB test limit) -> 413
    status, _, raw = _http_request(
        base_url,
        "POST",
        "/v1/audio/transcriptions",
        body=b"x" * (32 * 1024 + 10),
        headers={"Content-Type": "multipart/form-data; boundary=abc"},
    )
    assert status == 413
    assert json.loads(raw)["error"]["type"] == "request_too_large"


def test_http_upstream_unreachable_returns_502(tmp_path: Path) -> None:
    reg = LanguageRegistry(LANG_MAP_PATH)
    mdir = _create_dummy_models_dir(tmp_path, ["en-ru-uk.tzf"])
    engine = TinyASREngine(
        registry=reg,
        models_dir=mdir,
        max_loaded_models=2,
        model_loader=lambda p, _path: MockASRModel(p, []),
        lid_model=MockLIDModel("en"),
    )
    # Bind and close an ephemeral port to guarantee connection refused
    probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    dead_port = probe.server_address[1]
    probe.server_close()

    server = TinyASRHTTPServer(
        ("127.0.0.1", 0),
        engine=engine,
        upstream_llm_url=f"http://127.0.0.1:{dead_port}",
        upstream_timeout=2.0,
    )
    host, port = server.server_address
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        body = json.dumps({"model": "deepseek", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
        status, _, raw = _http_request(
            f"http://{host}:{port}",
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        assert status == 502
        assert json.loads(raw)["error"]["type"] == "upstream_error"
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


def test_lid_deferred_free_during_inflight_detect_and_close(tmp_path: Path) -> None:
    """Calling engine.close() while a thread is inside tinylid.detect() must defer tinylid_free()."""
    started = threading.Event()
    release = threading.Event()

    class BlockingLID:
        def __init__(self) -> None:
            self.languages = ("en", "fr")
            self.vad_attached = True
            self.closed = False
            self.close_count = 0

        def detect(self, pcm: array.array, candidates: Optional[str] = None) -> tuple[Optional[str], float]:
            if self.closed:
                raise AssertionError("USE-AFTER-FREE: lid.detect called on freed tinylid")
            started.set()
            release.wait(timeout=5.0)
            if self.closed:
                raise AssertionError("USE-AFTER-FREE: tinylid freed mid-detect!")
            return "en", 0.99

        def close(self) -> None:
            self.close_count += 1
            if self.close_count > 1:
                raise AssertionError("DOUBLE-FREE on tinylid")
            self.closed = True

    reg = LanguageRegistry(LANG_MAP_PATH)
    mdir = _create_dummy_models_dir(tmp_path, ["en-ru-uk.tzf"])
    lid = BlockingLID()
    engine = TinyASREngine(
        registry=reg,
        models_dir=mdir,
        max_loaded_models=2,
        model_loader=lambda p, _path: MockASRModel(p, []),
        lid_model=lid,
    )
    pcm = array.array("f", [0.0] * 1600)
    worker_exc: list[BaseException] = []

    def detect_worker() -> None:
        try:
            engine.transcribe_pcm(pcm, language="auto")
        except SidecarHTTPError as exc:
            # Expected 503 when proceeding to _borrow_model after engine.close()
            assert exc.status == 503
        except BaseException as exc:
            worker_exc.append(exc)

    t = threading.Thread(target=detect_worker)
    t.start()
    assert started.wait(timeout=3.0)

    # Close engine while detect() is still active -> lid MUST NOT be freed yet
    engine.close()
    assert lid.closed is False
    assert lid.close_count == 0

    release.set()
    t.join(timeout=3.0)
    assert not worker_exc
    assert lid.closed is True
    assert lid.close_count == 1
    assert engine.lid is None


def test_chunked_negative_and_overlong_lines_rejected(sidecar_fixture) -> None:
    import socket
    import urllib.parse

    base_url, _, _, _ = sidecar_fixture
    parsed = urllib.parse.urlsplit(base_url)

    def _raw_post(raw_payload: bytes) -> bytes:
        with socket.create_connection((parsed.hostname, parsed.port), timeout=5.0) as sock:
            sock.sendall(raw_payload)
            chunks: list[bytes] = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)

    # Negative chunk size (-1) must be rejected with HTTP 400 (never rfile.read(-1))
    neg_req = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Transfer-Encoding: chunked\r\n"
        b"Connection: close\r\n\r\n"
        b"-1\r\n{}\r\n0\r\n\r\n"
    )
    resp = _raw_post(neg_req)
    assert resp.startswith(b"HTTP/1.1 400 ")

    # Overlong chunk size line (> 65536 bytes) must be rejected with HTTP 400
    overlong_req = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Transfer-Encoding: chunked\r\n"
        b"Connection: close\r\n\r\n"
        + (b"1" * 70000)
        + b"\r\n0\r\n\r\n"
    )
    resp2 = _raw_post(overlong_req)
    assert resp2.startswith(b"HTTP/1.1 400 ")


def test_ffmpeg_protocol_whitelist_and_duration_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import tinyasr_server

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, *, shell, capture_output, timeout, check):
        assert shell is False
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"\x00\x00\x00\x00" * 16, stderr=b"")

    monkeypatch.setattr(tinyasr_server.subprocess, "run", fake_run)
    pcm = decode_audio_to_pcm_f32(b"FAKE-MP3-BYTES", format_hint="mp3", max_audio_seconds=900.0)
    assert len(pcm) == 16
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    pw_idx = cmd.index("-protocol_whitelist")
    assert cmd[pw_idx + 1] == "file,pipe"
    assert pw_idx < cmd.index("-i")
    t_idx = cmd.index("-t")
    assert cmd[t_idx + 1] == "900"


def test_input_audio_non_string_language_and_lowercase_content_type_dedup(sidecar_fixture) -> None:
    base_url, _, _, _ = sidecar_fixture
    wav_b64 = base64.b64encode(make_wav_bytes(0.1)).decode("ascii")

    # Non-string input_audio.language must return HTTP 400 (not 500 AttributeError)
    bad_lang_req = json.dumps(
        {
            "model": "deepseek",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav", "language": 42}}
                    ],
                }
            ],
        }
    ).encode("utf-8")
    status, _, raw = _http_request(
        base_url, "POST", "/v1/chat/completions", body=bad_lang_req, headers={"Content-Type": "application/json"}
    )
    assert status == 400
    assert "input_audio.language" in json.loads(raw)["error"]["message"]

    # Lowercase client content-type must NOT produce duplicate Content-Type headers upstream
    ok_req = b'{"model":"deepseek","messages":[{"role":"user","content":"ping"}]}'
    status, _, _ = _http_request(
        base_url, "POST", "/v1/chat/completions", body=ok_req, headers={"content-type": "application/json"}
    )
    assert status == 200
    upstream_hdrs = _MockUpstreamHandler.received_headers[-1]
    ct_keys = [k for k in upstream_hdrs if k.lower() == "content-type"]
    assert ct_keys == ["Content-Type"]


def test_sse_midstream_reset_does_not_inject_502_body(tmp_path: Path) -> None:
    import socket
    import urllib.parse

    class _DroppingSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
            self.wfile.flush()
            # Abruptly drop socket mid-stream without [DONE]
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            self.connection.close()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _DroppingSSEHandler)
    up_host, up_port = upstream.server_address
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    reg = LanguageRegistry(LANG_MAP_PATH)
    mdir = _create_dummy_models_dir(tmp_path, ["en-ru-uk.tzf"])
    engine = TinyASREngine(
        registry=reg,
        models_dir=mdir,
        max_loaded_models=2,
        model_loader=lambda p, _path: MockASRModel(p, []),
        lid_model=MockLIDModel("en"),
    )
    server = TinyASRHTTPServer(
        ("127.0.0.1", 0),
        engine=engine,
        upstream_llm_url=f"http://{up_host}:{up_port}",
        upstream_timeout=5.0,
    )
    host, port = server.server_address
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        body = json.dumps({"model": "deepseek", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(
            "utf-8"
        )
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + body
        )
        with socket.create_connection((host, port), timeout=5.0) as sock:
            sock.sendall(raw_req)
            chunks: list[bytes] = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        full = b"".join(chunks)
        assert full.startswith(b"HTTP/1.1 200 ")
        assert b'"partial"' in full
        # Must NOT have appended a second HTTP/1.1 502 response inside the SSE stream
        assert b"HTTP/1.1 502" not in full
    finally:
        server.shutdown()
        server.server_close()
        engine.close()
        upstream.shutdown()
        upstream.server_close()


