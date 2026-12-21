#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import pytest

pytest.importorskip("sarvamai")

from pipecat.services.sarvam.stt import SarvamSTTService, language_to_sarvam_language
from pipecat.transcriptions.language import Language


@pytest.mark.parametrize(
    "language, expected",
    [
        (Language.HI_IN, "hi-IN"),
        (Language.UR_IN, "ur-IN"),
        (Language.KOK_IN, "kok-IN"),
        (Language.MAI_IN, "mai-IN"),
        (Language.SD_IN, "sd-IN"),
    ],
)
def test_language_to_sarvam_language_maps_enum_values(language, expected):
    assert language_to_sarvam_language(language) == expected


@pytest.mark.parametrize("language_code", ["ne-IN", "sat-IN"])
def test_get_language_string_passes_through_string_values(language_code):
    service = SarvamSTTService(api_key="test-key")
    service._settings.language = language_code

    assert service._get_language_string() == language_code


def test_get_language_string_resolves_enum_via_mapping():
    service = SarvamSTTService(api_key="test-key")
    service._settings.language = Language.HI_IN

    assert service._get_language_string() == "hi-IN"


def test_get_language_string_returns_model_default_when_unset():
    service = SarvamSTTService(api_key="test-key")
    service._settings.language = None

    assert service._get_language_string() == service._config.default_language
    assert service._config.default_language == "unknown"


def test_prepare_audio_chunk_prepends_wav_header_only_on_first_chunk():
    service = SarvamSTTService(api_key="test-key", sample_rate=16000)
    assert service._needs_wav_header is True

    pcm_chunk_1 = b"\x00\x00" * 160  # 10ms of silence
    pcm_chunk_2 = b"\x12\x34" * 160

    prepared_1 = service._prepare_audio_chunk(pcm_chunk_1)
    # Header should be 44 bytes + 320 bytes PCM = 364 bytes
    assert len(prepared_1) == 44 + len(pcm_chunk_1)
    assert prepared_1.startswith(b"RIFF")
    assert b"WAVEfmt " in prepared_1
    assert b"data" in prepared_1
    assert service._needs_wav_header is False

    # Second chunk must NOT have the header prepended again
    prepared_2 = service._prepare_audio_chunk(pcm_chunk_2)
    assert len(prepared_2) == len(pcm_chunk_2)
    assert prepared_2 == pcm_chunk_2


def test_prepare_audio_chunk_does_not_duplicate_existing_riff_header():
    service = SarvamSTTService(api_key="test-key")
    existing_wav = b"RIFF" + b"\x00" * 40 + b"audio_data"
    result = service._prepare_audio_chunk(existing_wav)
    assert result == existing_wav


def test_sarvam_stt_dual_engine_model_routing():
    from pipecat.services.sarvam.stt import SarvamSTTSettings

    # Realtime flagship models
    s_v4 = SarvamSTTService(api_key="test-key", settings=SarvamSTTSettings(model="saaras:v4"))
    assert s_v4._config.use_realtime_endpoint is True
    assert s_v4._config.api_model == "saaras:v4"
    assert s_v4._config.default_language == "auto"

    s_v4_rt = SarvamSTTService(api_key="test-key", settings=SarvamSTTSettings(model="saaras:v4-realtime"))
    assert s_v4_rt._config.use_realtime_endpoint is True
    assert s_v4_rt._config.api_model == "saaras:v4"
    assert s_v4_rt._config.default_language == "auto"

    # Legacy fallback models
    s_v4_leg = SarvamSTTService(api_key="test-key", settings=SarvamSTTSettings(model="saaras:v4-legacy"))
    assert s_v4_leg._config.use_realtime_endpoint is False
    assert s_v4_leg._config.api_model == "saaras:v4"
    assert s_v4_leg._config.default_language == "unknown"

    s_v3 = SarvamSTTService(api_key="test-key", settings=SarvamSTTSettings(model="saaras:v3"))
    assert s_v3._config.use_realtime_endpoint is False
    assert s_v3._config.api_model == "saaras:v3"
    assert s_v3._config.default_language == "unknown"

    s_v25 = SarvamSTTService(api_key="test-key", settings=SarvamSTTSettings(model="saarika:v2.5"))
    assert s_v25._config.use_realtime_endpoint is False
    assert s_v25._config.api_model == "saarika:v2.5"
    assert s_v25._config.default_language == "unknown"


@pytest.mark.asyncio
async def test_sarvam_stt_fallback_when_sdk_lacks_realtime_streaming():
    from unittest.mock import AsyncMock, MagicMock
    from pipecat.services.sarvam.stt import SarvamSTTSettings

    service = SarvamSTTService(api_key="test-key", settings=SarvamSTTSettings(model="saaras:v4"))
    mock_tm = MagicMock()
    mock_tm.create_task.side_effect = lambda coro, *a, **k: (coro.close(), MagicMock())[1]
    mock_tm.cancel_task = AsyncMock()
    service._task_manager = mock_tm

    mock_client = MagicMock()
    # Ensure speech_to_text_realtime_streaming does not exist on client
    del mock_client.speech_to_text_realtime_streaming

    mock_streaming = MagicMock()
    mock_context = AsyncMock()
    mock_socket = MagicMock()
    mock_context.__aenter__.return_value = mock_socket
    mock_streaming.connect.return_value = mock_context
    mock_client.speech_to_text_streaming = mock_streaming

    service._sarvam_client = mock_client
    await service._connect()

    assert service._is_realtime_active is False
    mock_streaming.connect.assert_called_once()
    await service._disconnect()


@pytest.mark.asyncio
async def test_sarvam_stt_realtime_forwards_min_speech_duration_and_threshold():
    from unittest.mock import AsyncMock, MagicMock
    from pipecat.services.sarvam.stt import SarvamSTTSettings

    service = SarvamSTTService(
        api_key="test-key",
        settings=SarvamSTTSettings(
            model="saaras:v4",
            min_speech_duration_ms=120,
            positive_speech_threshold=0.3,
            silence_duration_ms=250,
        ),
    )
    mock_tm = MagicMock()
    mock_tm.create_task.side_effect = lambda coro, *a, **k: (coro.close(), MagicMock())[1]
    mock_tm.cancel_task = AsyncMock()
    service._task_manager = mock_tm

    mock_client = MagicMock()
    mock_rt_streaming = MagicMock()
    mock_context = AsyncMock()
    mock_socket = MagicMock()
    mock_context.__aenter__.return_value = mock_socket
    mock_rt_streaming.connect.return_value = mock_context
    mock_client.speech_to_text_realtime_streaming = mock_rt_streaming

    service._sarvam_client = mock_client
    await service._connect()

    assert service._is_realtime_active is True
    mock_rt_streaming.connect.assert_called_once()
    call_kwargs = mock_rt_streaming.connect.call_args.kwargs
    assert call_kwargs["min_speech_duration_ms"] == "120"
    assert call_kwargs["threshold"] == "0.3"
    assert call_kwargs["silence_duration_ms"] == "250"
    await service._disconnect()


@pytest.mark.asyncio
async def test_sarvam_stt_standard_streaming_first_turn_inherits_min_frames():
    from unittest.mock import AsyncMock, MagicMock
    from pipecat.services.sarvam.stt import SarvamSTTSettings

    service = SarvamSTTService(
        api_key="test-key",
        settings=SarvamSTTSettings(
            model="saaras:v4-legacy",
            min_speech_frames=1,
        ),
    )
    mock_tm = MagicMock()
    mock_tm.create_task.side_effect = lambda coro, *a, **k: (coro.close(), MagicMock())[1]
    mock_tm.cancel_task = AsyncMock()
    service._task_manager = mock_tm

    mock_client = MagicMock()
    mock_streaming = MagicMock()
    mock_context = AsyncMock()
    mock_socket = MagicMock()
    mock_context.__aenter__.return_value = mock_socket
    mock_streaming.connect.return_value = mock_context
    mock_client.speech_to_text_streaming = mock_streaming

    service._sarvam_client = mock_client
    await service._connect()

    mock_streaming.connect.assert_called_once()
    call_kwargs = mock_streaming.connect.call_args.kwargs
    assert call_kwargs["min_speech_frames"] == "1"
    assert call_kwargs["first_turn_min_speech_frames"] == "1"
    await service._disconnect()


@pytest.mark.asyncio
async def test_sarvam_stt_realtime_formats_keyterms_as_json_array_of_strings():
    import json
    from unittest.mock import AsyncMock, MagicMock
    from pipecat.services.sarvam.stt import SarvamSTTSettings

    # Test keyterms format method directly
    assert SarvamSTTService._format_keyterms(["Sarvam", "New Delhi"]) == json.dumps(["Sarvam", "New Delhi"])
    assert SarvamSTTService._format_keyterms("Sarvam, New Delhi") == json.dumps(["Sarvam", "New Delhi"])
    assert SarvamSTTService._format_keyterms(json.dumps(["Sarvam", "New Delhi"])) == json.dumps(["Sarvam", "New Delhi"])
    assert SarvamSTTService._format_keyterms(None) is None
    assert SarvamSTTService._format_keyterms("") is None

    # Test in _connect for realtime streaming
    service = SarvamSTTService(
        api_key="test-key",
        settings=SarvamSTTSettings(
            model="saaras:v4",
            keyterms=["Talkar", "Delhi"],
        ),
    )
    mock_tm = MagicMock()
    mock_tm.create_task.side_effect = lambda coro, *a, **k: (coro.close(), MagicMock())[1]
    mock_tm.cancel_task = AsyncMock()
    service._task_manager = mock_tm

    mock_client = MagicMock()
    mock_rt_streaming = MagicMock()
    mock_context = AsyncMock()
    mock_socket = MagicMock()
    mock_context.__aenter__.return_value = mock_socket
    mock_rt_streaming.connect.return_value = mock_context
    mock_client.speech_to_text_realtime_streaming = mock_rt_streaming

    service._sarvam_client = mock_client
    await service._connect()

    assert service._is_realtime_active is True
    mock_rt_streaming.connect.assert_called_once()
    call_kwargs = mock_rt_streaming.connect.call_args.kwargs
    # Must be valid JSON array of strings
    assert "keyterms" in call_kwargs
    parsed_keyterms = json.loads(call_kwargs["keyterms"])
    assert parsed_keyterms == ["Talkar", "Delhi"]
    await service._disconnect()


@pytest.mark.asyncio
async def test_sarvam_stt_reconnects_and_retries_on_connection_closed():
    from unittest.mock import AsyncMock, MagicMock

    service = SarvamSTTService(api_key="test-key")
    mock_tm = MagicMock()
    mock_tm.create_task.side_effect = lambda coro, *a, **k: (coro.close(), MagicMock())[1]
    mock_tm.cancel_task = AsyncMock()
    service._task_manager = mock_tm

    class ConnectionClosedError(Exception):
        pass

    dead_socket = MagicMock()
    dead_socket.transcribe = AsyncMock(
        side_effect=ConnectionClosedError("no close frame received or sent")
    )
    dead_ctx = AsyncMock()
    dead_ctx.__aenter__.return_value = dead_socket

    fresh_socket = MagicMock()
    fresh_socket.transcribe = AsyncMock(return_value=None)
    fresh_ctx = AsyncMock()
    fresh_ctx.__aenter__.return_value = fresh_socket

    mock_streaming = MagicMock()
    mock_streaming.connect.side_effect = [dead_ctx, fresh_ctx]
    mock_client = MagicMock()
    mock_client.speech_to_text_streaming = mock_streaming
    service._sarvam_client = mock_client

    await service._connect()
    assert service._socket_client is dead_socket

    frames = [f async for f in service.run_stt(b"\x01\x02" * 160)]
    assert frames == [None]
    assert service._socket_client is fresh_socket
    fresh_socket.transcribe.assert_awaited_once()
    await service._disconnect()


@pytest.mark.asyncio
async def test_sarvam_stt_does_not_reconnect_when_closing():
    from unittest.mock import AsyncMock

    service = SarvamSTTService(api_key="test-key")
    service._closing = True
    service._connect = AsyncMock()

    frames = [f async for f in service.run_stt(b"\x01\x02" * 160)]
    assert frames == [None]
    service._connect.assert_not_awaited()



