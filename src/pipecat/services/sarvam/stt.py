#
# Copyright (c) 2024–2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Sarvam AI Speech-to-Text service implementation.

This module provides a streaming Speech-to-Text service using Sarvam AI's WebSocket-based
API. It supports real-time transcription with Voice Activity Detection (VAD) and
can handle multiple audio formats for Indian language speech recognition.
"""

import asyncio
import base64
import struct
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    StartFrame,
    StopFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.sarvam._sdk import sdk_headers
from pipecat.services.settings import (
    NOT_GIVEN,
    STTSettings,
    _NotGiven,
    assert_given,
    is_given,
)
from pipecat.services.stt_latency import SARVAM_TTFS_P99
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language, resolve_language
from pipecat.utils.deprecation import deprecated
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

try:
    from sarvamai import AsyncSarvamAI
    from sarvamai.core.api_error import ApiError
    from sarvamai.core.events import EventType
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error('In order to use Sarvam, you need to `uv add "pipecat-ai[sarvam]"`.')
    raise ImportError(f"Missing module: {e}") from e


def language_to_sarvam_language(language: Language) -> str:
    """Convert a Language enum to Sarvam's language code format.

    Args:
        language: The Language enum value to convert.

    Returns:
        The Sarvam language code string.
    """
    # Mapping of pipecat Language enum to Sarvam language codes
    LANGUAGE_MAP = {
        Language.BN_IN: "bn-IN",
        Language.GU_IN: "gu-IN",
        Language.HI_IN: "hi-IN",
        Language.KN_IN: "kn-IN",
        Language.ML_IN: "ml-IN",
        Language.MR_IN: "mr-IN",
        Language.TA_IN: "ta-IN",
        Language.TE_IN: "te-IN",
        Language.PA_IN: "pa-IN",
        Language.OR_IN: "od-IN",
        Language.EN_IN: "en-IN",
        Language.AS_IN: "as-IN",
        Language.UR_IN: "ur-IN",
        Language.KOK_IN: "kok-IN",
        Language.MAI_IN: "mai-IN",
        Language.SD_IN: "sd-IN",
    }

    return resolve_language(language, LANGUAGE_MAP, use_base_code=False)


@dataclass(frozen=True)
class ModelConfig:
    """Immutable configuration for a Sarvam STT model.

    Parameters:
        supports_prompt: Whether the model accepts prompt parameter.
        supports_mode: Whether the model accepts mode parameter.
        supports_language: Whether the model accepts language parameter.
        supports_vad_params: Whether the model accepts fine-grained VAD parameters.
        supports_keyterms: Whether the model accepts keyterms parameter.
        default_language: Default language code (None = auto-detect).
        default_mode: Default mode (None = not applicable).
        use_translate_endpoint: Whether to use speech_to_text_translate_streaming endpoint.
        use_translate_method: Whether to use translate() method instead of transcribe().
        use_realtime_endpoint: Whether to use speech_to_text_realtime_streaming endpoint.
        api_model: Model name passed to Sarvam API.
    """

    supports_prompt: bool
    supports_mode: bool
    supports_language: bool
    supports_vad_params: bool
    default_language: str | None
    default_mode: str | None
    use_translate_endpoint: bool
    use_translate_method: bool
    supports_keyterms: bool = False
    use_realtime_endpoint: bool = False
    api_model: str | None = None


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "saarika:v2.5": ModelConfig(
        supports_prompt=False,
        supports_mode=False,
        supports_language=True,
        supports_vad_params=False,
        default_language="unknown",
        default_mode=None,
        use_translate_endpoint=False,
        use_translate_method=False,
        supports_keyterms=False,
        use_realtime_endpoint=False,
        api_model="saarika:v2.5",
    ),
    "saaras:v2.5": ModelConfig(
        supports_prompt=True,
        supports_mode=False,
        supports_language=False,
        supports_vad_params=False,
        default_language=None,  # Auto-detects language
        default_mode=None,
        use_translate_endpoint=True,
        use_translate_method=True,
        supports_keyterms=False,
        use_realtime_endpoint=False,
        api_model="saaras:v2.5",
    ),
    "saaras:v3": ModelConfig(
        supports_prompt=False,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="unknown",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        supports_keyterms=False,
        use_realtime_endpoint=False,
        api_model="saaras:v3",
    ),
    "saaras:v4-legacy": ModelConfig(
        supports_prompt=False,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="unknown",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        supports_keyterms=True,
        use_realtime_endpoint=False,
        api_model="saaras:v4",
    ),
    "saaras:v4": ModelConfig(
        supports_prompt=True,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="auto",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        supports_keyterms=True,
        use_realtime_endpoint=True,
        api_model="saaras:v4",
    ),
    "saaras:v4-realtime": ModelConfig(
        supports_prompt=True,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="auto",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        supports_keyterms=True,
        use_realtime_endpoint=True,
        api_model="saaras:v4",
    ),
    "saaras:v3-realtime": ModelConfig(
        supports_prompt=True,
        supports_mode=True,
        supports_language=True,
        supports_vad_params=True,
        default_language="auto",
        default_mode="transcribe",
        use_translate_endpoint=False,
        use_translate_method=False,
        supports_keyterms=False,
        use_realtime_endpoint=True,
        api_model="saaras:v3-realtime",
    ),
}


@dataclass
class SarvamSTTSettings(STTSettings):
    """Settings for SarvamSTTService.

    Parameters:
        prompt: Optional prompt to guide transcription/translation style/context.
            Only applicable to models that support prompts (e.g., saaras:v2.5).
        mode: Mode of operation for saaras:v3 and saaras:v4 models. Options: transcribe,
            translate, verbatim, translit, codemix.
        keyterms: List of domain-specific keywords/keyterms to bias recognition (saaras:v4 only).
        vad_signals: Enable VAD signals in response.
        high_vad_sensitivity: Enable high VAD sensitivity.
        positive_speech_threshold: VAD probability threshold (0.0-1.0) above which
            a frame is considered speech. Only for saaras:v3 and saaras:v4.
        negative_speech_threshold: VAD probability threshold (0.0-1.0) below which
            a frame is considered silence. Only for saaras:v3 and saaras:v4.
        min_speech_frames: Minimum consecutive speech frames to start a speech
            segment. Only for saaras:v3 and saaras:v4.
        first_turn_min_speech_frames: Minimum speech frames for the first user
            turn. Only for saaras:v3 and saaras:v4.
        negative_frames_count: Number of silence frames within the window to end
            a speech segment. Only for saaras:v3 and saaras:v4.
        negative_frames_window: Sliding window size (in frames) for counting
            negative frames. Only for saaras:v3 and saaras:v4.
        start_speech_volume_threshold: Volume level (dB) below which audio is
            too quiet to be speech. Only for saaras:v3 and saaras:v4.
        interrupt_min_speech_frames: Minimum speech frames to register a
            barge-in/interruption. Only for saaras:v3 and saaras:v4.
        pre_speech_pad_frames: Number of audio frames to prepend before detected
            speech onset. Only for saaras:v3 and saaras:v4.
        num_initial_ignored_frames: Number of leading audio frames to skip at
            connection start. Only for saaras:v3 and saaras:v4.
    """

    prompt: str | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    mode: Literal["transcribe", "translate", "verbatim", "translit", "codemix"] | None | _NotGiven = (
        field(default_factory=lambda: NOT_GIVEN)
    )
    keyterms: list[str] | str | None | _NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    vad_signals: bool | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    high_vad_sensitivity: bool | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    positive_speech_threshold: float | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    negative_speech_threshold: float | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_speech_frames: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    min_speech_duration_ms: int | str | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    first_turn_min_speech_frames: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    silence_duration_ms: int | str | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    negative_frames_count: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    negative_frames_window: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    start_speech_volume_threshold: float | None | _NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    interrupt_min_speech_frames: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    pre_speech_pad_frames: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    num_initial_ignored_frames: int | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)


class SarvamSTTService(STTService):
    """Sarvam speech-to-text service.

    Provides real-time speech recognition using Sarvam's WebSocket API.

    Event handlers available (in addition to STTService events):

    - on_connected(service): Connected to Sarvam WebSocket
    - on_disconnected(service): Disconnected from Sarvam WebSocket
    - on_connection_error(service, error): Connection error occurred

    Example::

        @stt.event_handler("on_connected")
        async def on_connected(service):
            ...
    """

    Settings = SarvamSTTSettings
    _settings: Settings

    @deprecated(
        "`SarvamSTTService.InputParams` is deprecated since 0.0.105 and will be removed in 2.0.0. "
        "Use `SarvamSTTService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Configuration parameters for Sarvam STT service.

        .. deprecated:: 0.0.105
            Use ``settings=SarvamSTTService.Settings(...)`` instead.
            Will be removed in 2.0.0.

        Parameters:
            language: Target language for transcription.
                - saarika:v2.5: Defaults to "unknown" (auto-detect supported)
                - saaras:v2.5: Not used (auto-detects language)
                - saaras:v3: Defaults to "unknown" (auto-detect supported)
            prompt: Optional prompt to guide transcription/translation style/context.
                Only applicable to saaras:v2.5. Defaults to None.
            mode: Mode of operation for saaras:v3 models only. Options: transcribe, translate,
                verbatim, translit, codemix. Defaults to "transcribe" for saaras:v3.
            vad_signals: Enable VAD signals in response. Defaults to None.
            high_vad_sensitivity: Enable high VAD sensitivity. Defaults to None.
        """

        language: Language | None = None
        prompt: str | None = None
        mode: Literal["transcribe", "translate", "verbatim", "translit", "codemix"] | None = None
        vad_signals: bool | None = None
        high_vad_sensitivity: bool | None = None

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        mode: Literal["transcribe", "translate", "verbatim", "translit", "codemix"] | None = None,
        sample_rate: int | None = None,
        input_audio_codec: str = "wav",
        params: InputParams | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = SARVAM_TTFS_P99,
        keepalive_timeout: float | None = None,
        keepalive_interval: float = 5.0,
        mid_speech_flush_interval_secs: float = 0.0,
        mid_speech_flush_min_words: int = 2,
        max_mid_speech_flushes: int = 3,
        **kwargs,
    ):
        """Initialize the Sarvam STT service.

        Args:
            api_key: Sarvam API key for authentication.
            model: Sarvam model to use for transcription.

                .. deprecated:: 0.0.105
                    Use ``settings=SarvamSTTService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            mode: Mode of operation. Options: transcribe, translate, verbatim,
                translit, codemix. Only applicable to models that support it
                (e.g., saaras:v3). Defaults to the model's default mode.
            sample_rate: Audio sample rate. Defaults to 16000 if not specified.
            input_audio_codec: Audio codec/format of the input file. Defaults to "wav".
            params: Configuration parameters for Sarvam STT service.

                .. deprecated:: 0.0.105
                    Use ``settings=SarvamSTTService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            ttfs_p99_latency: P99 latency from speech end to final transcript in seconds.
                Override for your deployment. See https://github.com/pipecat-ai/stt-benchmark
            keepalive_timeout: Seconds of no audio before sending silence to keep the
                connection alive. None disables keepalive.
            keepalive_interval: Seconds between idle checks when keepalive is enabled.
            **kwargs: Additional arguments passed to the parent STTService.
        """
        # --- 1. Hardcoded defaults ---
        default_settings = self.Settings(
            model="saaras:v3",
            language=None,
            prompt=None,
            mode=None,
            keyterms=None,
            vad_signals=None,
            high_vad_sensitivity=None,
            positive_speech_threshold=None,
            negative_speech_threshold=None,
            min_speech_frames=None,
            min_speech_duration_ms=None,
            first_turn_min_speech_frames=None,
            silence_duration_ms=None,
            negative_frames_count=None,
            negative_frames_window=None,
            start_speech_volume_threshold=None,
            interrupt_min_speech_frames=None,
            pre_speech_pad_frames=None,
            num_initial_ignored_frames=None,
        )

        # --- 2. Deprecated direct-arg overrides ---
        if model is not None:
            self._warn_init_param_moved_to_settings("model", "model")
            default_settings.model = model

        # --- 3. Deprecated params overrides ---
        if params is not None:
            self._warn_init_param_moved_to_settings("params")
            if not settings:
                default_settings.language = params.language
                default_settings.prompt = params.prompt
                if params.mode is not None:
                    mode = params.mode
                default_settings.vad_signals = params.vad_signals
                default_settings.high_vad_sensitivity = params.high_vad_sensitivity

        # --- 4. Settings delta (canonical API, always wins) ---
        if settings is not None:
            default_settings.apply_update(settings)

        # Resolve model config and validate (after all overrides)
        resolved_model = assert_given(default_settings.model)
        if resolved_model is None or resolved_model not in MODEL_CONFIGS:
            allowed = ", ".join(sorted(MODEL_CONFIGS.keys()))
            raise ValueError(f"Unsupported model '{resolved_model}'. Allowed values: {allowed}.")

        self._config = MODEL_CONFIGS[resolved_model]

        # Validate parameters against model capabilities
        if default_settings.prompt is not None and not self._config.supports_prompt:
            raise ValueError(f"Model '{resolved_model}' does not support prompt parameter.")
        if default_settings.mode is not None:
            mode = default_settings.mode
        if mode is not None and not self._config.supports_mode:
            raise ValueError(f"Model '{resolved_model}' does not support mode parameter.")
        if default_settings.keyterms is not None and not self._config.supports_keyterms:
            raise ValueError(f"Model '{resolved_model}' does not support keyterms parameter (saaras:v4 only).")
        if default_settings.language is not None and not self._config.supports_language:
            raise ValueError(
                f"Model '{resolved_model}' does not support language parameter (auto-detects language)."
            )

        if not self._config.supports_vad_params:
            vad_param_names = [
                "positive_speech_threshold",
                "negative_speech_threshold",
                "min_speech_frames",
                "first_turn_min_speech_frames",
                "negative_frames_count",
                "negative_frames_window",
                "start_speech_volume_threshold",
                "interrupt_min_speech_frames",
                "pre_speech_pad_frames",
                "num_initial_ignored_frames",
            ]
            for param_name in vad_param_names:
                if getattr(default_settings, param_name) is not None:
                    raise ValueError(
                        f"Model '{resolved_model}' does not support {param_name} parameter. "
                        f"Fine-grained VAD parameters are only supported by saaras:v3 and saaras:v4."
                    )

        # Resolve mode default from model config
        if mode is None:
            mode = self._config.default_mode

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            keepalive_timeout=keepalive_timeout,
            keepalive_interval=keepalive_interval,
            settings=default_settings,
            **kwargs,
        )

        if sample_rate:
            self._sample_rate = sample_rate

        self._mid_speech_flush_interval_secs = max(0.0, float(mid_speech_flush_interval_secs or 0.0))
        self._mid_speech_flush_min_words = max(1, int(mid_speech_flush_min_words or 2))
        self._max_mid_speech_flushes = max(1, int(max_mid_speech_flushes or 3))
        self._bot_speaking = False
        self._user_speaking = False
        self._mid_speech_flush_task: asyncio.Task | None = None
        self._flush_lock = asyncio.Lock()
        self._has_audio_since_flush = False
        self._barge_in_pending_text = ""
        self._barge_in_language: Language | None = None

        self._api_key = api_key

        # Init-only connection config (not runtime-updatable)
        self._mode = mode

        # Store connection parameters
        self._input_audio_codec = input_audio_codec

        # Initialize Sarvam SDK client
        self._sdk_headers = sdk_headers()
        # Pass Pipecat SDK headers directly at client construction time so they are
        # merged by the Sarvam SDK's client wrapper and consistently applied to
        # WebSocket handshake requests.
        self._sarvam_client = AsyncSarvamAI(api_subscription_key=api_key, headers=self._sdk_headers)
        self._websocket_context = None
        self._socket_client = None
        self._receive_task = None
        self._needs_wav_header = True
        self._is_realtime_active = False
        self._closing = False
        self._reconnect_lock = asyncio.Lock()
        self._last_reconnect_at = 0.0

        if default_settings.vad_signals:
            self._register_event_handler("on_speech_started")
            self._register_event_handler("on_speech_stopped")
            self._register_event_handler("on_utterance_end")

        logger.info(f"Sarvam STT initialized with SDK headers: {self._sdk_headers}")

    def language_to_service_language(self, language: Language) -> str:
        """Convert pipecat Language enum to Sarvam's language code.

        Args:
            language: The Language enum value to convert.

        Returns:
            The Sarvam language code string.
        """
        return language_to_sarvam_language(language)

    def _get_language_string(self) -> str | None:
        """Resolve the current language setting to a Sarvam language code string."""
        language = assert_given(self._settings.language)
        if language:
            # String passthrough for BCP-47 codes that have no Language enum entry
            # (e.g. ne-IN, sat-IN). Sarvam accepts them directly per
            # https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe
            if isinstance(language, str):
                return language
            return language_to_sarvam_language(language)
        return self._config.default_language

    @staticmethod
    def _format_keyterms(keyterms: Any) -> str | None:
        """Format keyterms as a JSON array string of up to 50 items (max 64 chars each) for Sarvam saaras:v4.

        Sarvam requires keyterms to be a valid JSON-encoded array of strings, e.g. '["Sarvam","New Delhi"]'.
        """
        if not keyterms:
            return None
        import json

        terms: list[str] = []
        if isinstance(keyterms, (list, tuple, set)):
            terms = [str(t).strip()[:64] for t in keyterms if str(t).strip()]
        elif isinstance(keyterms, str):
            keyterms_str = keyterms.strip()
            if not keyterms_str:
                return None
            try:
                parsed = json.loads(keyterms_str)
                if isinstance(parsed, list):
                    terms = [str(t).strip()[:64] for t in parsed if str(t).strip()]
                elif parsed:
                    terms = [str(parsed).strip()[:64]]
            except Exception:
                terms = [t.strip()[:64] for t in keyterms_str.split(",") if t.strip()]
        if terms:
            return json.dumps(terms[:50])
        return None

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as Sarvam service supports metrics generation.
        """
        return True

    def _should_use_mid_speech_flush(self) -> bool:
        return (
            self._mid_speech_flush_interval_secs > 0.0
            and not self._is_realtime_active
            and not self._settings.vad_signals
        )

    def _cancel_mid_speech_flush_task(self):
        if self._mid_speech_flush_task and not self._mid_speech_flush_task.done():
            self._mid_speech_flush_task.cancel()
        self._mid_speech_flush_task = None

    def _maybe_start_mid_speech_flush_task(self):
        if (
            self._should_use_mid_speech_flush()
            and self._bot_speaking
            and self._user_speaking
            and self._socket_client is not None
            and (self._mid_speech_flush_task is None or self._mid_speech_flush_task.done())
        ):
            self._mid_speech_flush_task = asyncio.create_task(self._mid_speech_flush_loop())

    async def _flush_non_realtime_locked(self, *, require_audio: bool = False):
        async with self._flush_lock:
            if not self._socket_client or self._is_realtime_active:
                return
            if require_audio and not self._has_audio_since_flush:
                return
            await self._socket_client.flush()
            self._has_audio_since_flush = False

    async def _mid_speech_flush_loop(self):
        try:
            for _ in range(self._max_mid_speech_flushes):
                await asyncio.sleep(self._mid_speech_flush_interval_secs)
                if not (
                    self._should_use_mid_speech_flush()
                    and self._bot_speaking
                    and self._user_speaking
                    and self._socket_client
                ):
                    break
                try:
                    await self._flush_non_realtime_locked(require_audio=True)
                except Exception as e:
                    logger.debug(f"Sarvam mid-speech flush skipped ({e})")
                    break
        except asyncio.CancelledError:
            return
        finally:
            self._mid_speech_flush_task = None

    async def _emit_pending_barge_in_text(self):
        pending = self._barge_in_pending_text.strip()
        if not pending:
            return
        lang = self._barge_in_language
        self._barge_in_pending_text = ""
        self._barge_in_language = None
        await self._handle_transcription(pending, True, lang)
        await self.emit_stt_usage_metrics()
        await self.push_frame(
            TranscriptionFrame(
                pending,
                self._user_id,
                time_now_iso8601(),
                lang,
                finalized=True,
            )
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming frames.

        Handles VAD frames for TTFB tracking when using Pipecat's VAD
        instead of Sarvam's built-in VAD, plus optional mid-speech flushes
        for non-realtime models when min_words interruption is active.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._maybe_start_mid_speech_flush_task()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._cancel_mid_speech_flush_task()
            if not self._user_speaking and self._barge_in_pending_text:
                await self._emit_pending_barge_in_text()
        elif isinstance(frame, InterruptionFrame):
            self._cancel_mid_speech_flush_task()
        elif isinstance(frame, (CancelFrame, EndFrame, StopFrame)):
            self._cancel_mid_speech_flush_task()
            self._barge_in_pending_text = ""
            self._barge_in_language = None

        # Only handle VAD frames when not using Sarvam's VAD signals
        if not self._settings.vad_signals:
            if isinstance(frame, (VADUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
                self._user_speaking = True
                await self._start_metrics()
                self._maybe_start_mid_speech_flush_task()
            elif isinstance(frame, (VADUserStoppedSpeakingFrame, UserStoppedSpeakingFrame)):
                self._user_speaking = False
                self._cancel_mid_speech_flush_task()
                if self._socket_client:
                    if self._is_realtime_active:
                        from sarvamai.types.realtime_flush import RealtimeFlush
                        await self._socket_client.send_realtime_flush(RealtimeFlush())
                    else:
                        await self._flush_non_realtime_locked()

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply a settings delta, validate, sync state, and reconnect.

        Args:
            delta: A :class:`STTSettings` (or ``SarvamSTTService.Settings``) delta.

        Returns:
            Dict mapping changed field names to their previous values.

        Raises:
            ValueError: If a setting is not supported by the current model.
        """
        # Validate against model capabilities before applying
        if is_given(delta.language) and delta.language is not None:
            if not self._config.supports_language:
                raise ValueError(
                    f"Model '{self._settings.model}' does not support language parameter "
                    "(auto-detects language)."
                )
        if isinstance(delta, self.Settings) and is_given(delta.prompt) and delta.prompt is not None:
            if not self._config.supports_prompt:
                raise ValueError(
                    f"Model '{self._settings.model}' does not support prompt parameter."
                )

        if isinstance(delta, self.Settings) and not self._config.supports_vad_params:
            vad_param_names = [
                "positive_speech_threshold",
                "negative_speech_threshold",
                "min_speech_frames",
                "first_turn_min_speech_frames",
                "negative_frames_count",
                "negative_frames_window",
                "start_speech_volume_threshold",
                "interrupt_min_speech_frames",
                "pre_speech_pad_frames",
                "num_initial_ignored_frames",
            ]
            for param_name in vad_param_names:
                val = getattr(delta, param_name, NOT_GIVEN)
                if is_given(val) and val is not None:
                    raise ValueError(
                        f"Model '{self._settings.model}' does not support {param_name} "
                        f"parameter. Fine-grained VAD parameters are only supported by saaras:v3 and saaras:v4."
                    )

        changed = await super()._update_settings(delta)

        # These are all WebSocket connect-time parameters; reconnect to apply.
        reconnect_fields = {
            "language",
            "prompt",
            "positive_speech_threshold",
            "negative_speech_threshold",
            "min_speech_frames",
            "first_turn_min_speech_frames",
            "negative_frames_count",
            "negative_frames_window",
            "start_speech_volume_threshold",
            "interrupt_min_speech_frames",
            "pre_speech_pad_frames",
            "num_initial_ignored_frames",
        }
        if changed.keys() & reconnect_fields:
            await self._disconnect()
            await self._connect()

        unhandled = {k: v for k, v in changed.items() if k not in reconnect_fields}
        if unhandled:
            self._warn_unhandled_updated_settings(unhandled)

        return changed

    @deprecated(
        "`SarvamSTTService.set_prompt` is deprecated since 0.0.104 and will be removed in 2.0.0. "
        "Use `STTUpdateSettingsFrame(SarvamSTTService.Settings(prompt=...))` instead."
    )
    async def set_prompt(self, prompt: str | None):
        """Set the transcription/translation prompt and reconnect.

        .. deprecated:: 0.0.104
            Use ``STTUpdateSettingsFrame(SarvamSTTService.Settings(prompt=...))`` instead.
            Will be removed in 2.0.0.

        Args:
            prompt: Prompt text to guide transcription/translation style/context.
                   Pass None to clear/disable prompt.
                   Only applicable to models that support prompts.
        """
        if not self._config.supports_prompt:
            if prompt is not None:
                raise ValueError(
                    f"Model '{self._settings.model}' does not support prompt parameter."
                )
            # If prompt is None and model doesn't support prompts, silently return (no-op)
            return

        logger.info(f"Updating {self._settings.model} prompt.")
        self._settings.prompt = prompt
        await self._disconnect()
        await self._connect()

    async def start(self, frame: StartFrame):
        """Start the Sarvam STT service.

        Args:
            frame: The start frame containing initialization parameters.
        """
        await super().start(frame)
        self._closing = False
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Stop the Sarvam STT service.

        Args:
            frame: The end frame.
        """
        self._closing = True
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        """Cancel the Sarvam STT service.

        Args:
            frame: The cancel frame.
        """
        self._closing = True
        await super().cancel(frame)
        await self._disconnect()

    def _prepare_audio_chunk(self, audio: bytes) -> bytes:
        """Prepend a streaming 44-byte RIFF/WAVE header to the first audio chunk on each connection.

        Sarvam's WebSocket endpoint strictly enforces audio/wav encoding. Because incoming
        frames from Pipecat pipelines contain headerless raw PCM, the server's WAV demuxer
        requires a standard RIFF/WAVE header on the first chunk to initialize stream decoding.
        """
        if self._needs_wav_header and not audio.startswith(b"RIFF"):
            sample_rate = self.sample_rate or self._init_sample_rate or 16000
            byte_rate = sample_rate * 2  # 16-bit mono PCM
            wav_header = struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF",
                0x7FFFFFFF,  # Maximum length for continuous streaming
                b"WAVE",
                b"fmt ",
                16,          # Subchunk size for PCM
                1,           # AudioFormat (1 = PCM)
                1,           # NumChannels (1 = mono)
                sample_rate,
                byte_rate,
                2,           # BlockAlign
                16,          # BitsPerSample
                b"data",
                0x7FFFFFFF,
            )
            self._needs_wav_header = False
            return wav_header + audio
        return audio

    _RECONNECT_COOLDOWN_SECONDS = 2.0

    @staticmethod
    def _is_connection_error(exc: Exception) -> bool:
        """Return True if exception indicates a dropped/closed WebSocket."""
        msg = str(exc).lower()
        cls_name = type(exc).__name__.lower()
        return (
            "connectionclosed" in cls_name
            or "websocket" in cls_name
            or isinstance(exc, (ConnectionError, EOFError, TimeoutError))
            or "no close frame" in msg
            or "connection closed" in msg
            or "not connected" in msg
        )

    async def _send_audio_payload(self, audio: bytes) -> None:
        """Send a single audio chunk over the active Sarvam WebSocket."""
        if not self._socket_client:
            raise ConnectionError("Sarvam WebSocket is not connected")

        if self._is_realtime_active:
            from sarvamai.types.realtime_audio_input import RealtimeAudioInput

            audio_base64 = base64.b64encode(audio).decode("utf-8")
            await self._socket_client.send_realtime_audio_input(
                RealtimeAudioInput(audio=audio_base64)
            )
            return

        prepared = self._prepare_audio_chunk(audio)
        audio_base64 = base64.b64encode(prepared).decode("utf-8")
        encoding = (
            self._input_audio_codec
            if self._input_audio_codec.startswith("audio/")
            else f"audio/{self._input_audio_codec}"
        )
        method_kwargs = {
            "audio": audio_base64,
            "encoding": encoding,
            "sample_rate": self.sample_rate or self._init_sample_rate or 16000,
        }
        if self._config.use_translate_method:
            await self._socket_client.translate(**method_kwargs)
        else:
            await self._socket_client.transcribe(**method_kwargs)

    async def _reconnect(self, *, force: bool = False) -> bool:
        """Safely reconnect Sarvam WebSocket under lock with cooldown."""
        if self._closing:
            return False

        async with self._reconnect_lock:
            if self._closing:
                return False
            loop_time = asyncio.get_running_loop().time()
            if (
                not force
                and self._socket_client is not None
                and (loop_time - self._last_reconnect_at) < self._RECONNECT_COOLDOWN_SECONDS
            ):
                return True

            if not force and (loop_time - self._last_reconnect_at) < self._RECONNECT_COOLDOWN_SECONDS:
                return False

            self._last_reconnect_at = loop_time
            await self._disconnect()
            if self._closing:
                return False
            await self._connect()
            return self._socket_client is not None

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Send audio data to Sarvam for transcription.

        Args:
            audio: Raw audio bytes to transcribe.

        Yields:
            Frame: None (transcription results come via WebSocket callbacks).
        """
        if self._closing:
            yield None
            return

        if not self._socket_client:
            reconnected = await self._reconnect()
            if not reconnected:
                yield None
                return

        try:
            await self._send_audio_payload(audio)
            if audio:
                self._has_audio_since_flush = True
        except Exception as e:
            if self._closing:
                yield None
                return

            if self._is_connection_error(e):
                logger.warning(f"Sarvam WebSocket dropped ({e}); attempting reconnect")
                reconnected = await self._reconnect(force=True)
                if reconnected:
                    try:
                        await self._send_audio_payload(audio)
                        yield None
                        return
                    except Exception as retry_err:
                        yield ErrorFrame(
                            error=f"Error sending audio to Sarvam after reconnect: {retry_err}",
                            exception=retry_err,
                        )
                        yield None
                        return

            yield ErrorFrame(error=f"Error sending audio to Sarvam: {e}", exception=e)

        yield None

    async def _connect(self):
        """Connect to Sarvam WebSocket API using the SDK."""
        logger.debug("Connecting to Sarvam")
        self._needs_wav_header = True

        try:
            sample_rate = self.sample_rate or self._init_sample_rate or 16000
            # Build common connection parameters
            api_model = getattr(self._config, "api_model", None) or self._settings.model
            connect_kwargs = {
                "model": api_model,
                "sample_rate": str(sample_rate),
            }

            # Enable flush signal when using Pipecat's VAD (not Sarvam's) so that
            # the flush() call on user-stopped-speaking is honored by the server.
            if not self._settings.vad_signals:
                connect_kwargs["flush_signal"] = "true"

            # Only send vad parameters when explicitly set (avoid overriding server defaults)
            if self._settings.vad_signals is not None:
                connect_kwargs["vad_signals"] = "true" if self._settings.vad_signals else "false"
            if self._settings.high_vad_sensitivity is not None:
                connect_kwargs["high_vad_sensitivity"] = (
                    "true" if self._settings.high_vad_sensitivity else "false"
                )

            # Fine-grained VAD parameters (saaras:v3 only, sent as strings per SDK spec)
            if self._config.supports_vad_params:
                min_frames = self._settings.min_speech_frames
                min_dur_ms = getattr(self._settings, "min_speech_duration_ms", NOT_GIVEN)
                if min_frames is None and is_given(min_dur_ms) and min_dur_ms is not None:
                    try:
                        min_frames = max(1, int(min_dur_ms) // 30)
                    except (ValueError, TypeError):
                        pass

                first_turn_frames = getattr(self._settings, "first_turn_min_speech_frames", NOT_GIVEN)
                if not is_given(first_turn_frames) or first_turn_frames is None:
                    first_turn_frames = min_frames

                _vad_params = {
                    "positive_speech_threshold": self._settings.positive_speech_threshold,
                    "negative_speech_threshold": self._settings.negative_speech_threshold,
                    "min_speech_frames": min_frames,
                    "first_turn_min_speech_frames": first_turn_frames,
                    "negative_frames_count": self._settings.negative_frames_count,
                    "negative_frames_window": self._settings.negative_frames_window,
                    "start_speech_volume_threshold": self._settings.start_speech_volume_threshold,
                    "interrupt_min_speech_frames": self._settings.interrupt_min_speech_frames,
                    "pre_speech_pad_frames": self._settings.pre_speech_pad_frames,
                    "num_initial_ignored_frames": self._settings.num_initial_ignored_frames,
                }
                for k, v in _vad_params.items():
                    if v is not None:
                        connect_kwargs[k] = str(v)

            # Add language_code for models that support it
            language_string = self._get_language_string()
            if language_string is not None:
                if not getattr(self._config, "use_realtime_endpoint", False) and language_string == "auto":
                    connect_kwargs["language_code"] = "unknown"
                else:
                    connect_kwargs["language_code"] = language_string

            # Add mode for models that support it
            if self._config.supports_mode and self._mode is not None:
                connect_kwargs["mode"] = self._mode

            # Add keyterms for models that support it (saaras:v4)
            if getattr(self._config, "supports_keyterms", False) and self._settings.keyterms:
                formatted_keyterms = self._format_keyterms(self._settings.keyterms)
                if formatted_keyterms:
                    connect_kwargs["keyterms"] = formatted_keyterms

            # Prompt support differs across sarvamai versions. Prefer connect-time prompt
            # when available and gracefully degrade if the SDK doesn't accept it.
            if self._settings.prompt is not None and self._config.supports_prompt:
                connect_kwargs["prompt"] = self._settings.prompt

            def _connect_with_sdk_headers(connect_fn, **kwargs):
                # If prompt or keyterms are unsupported at connect-time, retry without them.
                # Headers are supplied through request_options because this is a
                # documented SDK parameter that survives SDK signature changes.
                request_options = {"additional_headers": self._sdk_headers}

                attempts = [kwargs]
                if "keyterms" in kwargs:
                    attempts.append({k: v for k, v in kwargs.items() if k != "keyterms"})
                if "prompt" in kwargs:
                    attempts.append({k: v for k, v in kwargs.items() if k != "prompt"})
                if "keyterms" in kwargs and "prompt" in kwargs:
                    attempts.append({k: v for k, v in kwargs.items() if k not in ("keyterms", "prompt")})

                last_type_error = None
                for attempt_kwargs in attempts:
                    try:
                        return connect_fn(
                            **attempt_kwargs,
                            request_options=request_options,
                        )
                    except TypeError as e:
                        last_type_error = e
                    try:
                        # Fallback for SDK builds that don't expose request_options.
                        return connect_fn(**attempt_kwargs)
                    except TypeError as e:
                        last_type_error = e

                if last_type_error is not None:
                    raise last_type_error
                return connect_fn(**kwargs)

            # Choose the appropriate endpoint based on model configuration
            use_realtime = (
                getattr(self._config, "use_realtime_endpoint", False)
                and hasattr(self._sarvam_client, "speech_to_text_realtime_streaming")
            )
            self._is_realtime_active = use_realtime

            if use_realtime:
                realtime_model = getattr(self._config, "api_model", "saaras:v4") or "saaras:v4"
                realtime_kwargs = {
                    "model": realtime_model,
                    "sample_rate": str(sample_rate),
                    "encoding": "linear16",
                    "stream_type": "fast",
                }
                # Map language: "unknown" or None -> "auto"
                language_string = self._get_language_string()
                if not language_string or language_string == "unknown":
                    realtime_kwargs["language_code"] = "auto"
                else:
                    realtime_kwargs["language_code"] = language_string

                if self._mode is not None:
                    realtime_kwargs["mode"] = self._mode
                if self._settings.prompt is not None and self._config.supports_prompt:
                    realtime_kwargs["prompt"] = self._settings.prompt
                if getattr(self._config, "supports_keyterms", False) and self._settings.keyterms:
                    formatted_keyterms = self._format_keyterms(self._settings.keyterms)
                    if formatted_keyterms:
                        realtime_kwargs["keyterms"] = formatted_keyterms

                # Realtime VAD parameters: forward min_speech_duration_ms and threshold
                min_speech_dur = getattr(self._settings, "min_speech_duration_ms", NOT_GIVEN)
                if is_given(min_speech_dur) and min_speech_dur is not None:
                    realtime_kwargs["min_speech_duration_ms"] = str(min_speech_dur)
                elif is_given(self._settings.min_speech_frames) and self._settings.min_speech_frames is not None:
                    # Convert frames (~30ms each) to milliseconds, floor at 80ms
                    realtime_kwargs["min_speech_duration_ms"] = str(max(80, int(self._settings.min_speech_frames * 30)))
                elif self._settings.high_vad_sensitivity:
                    realtime_kwargs["min_speech_duration_ms"] = "120"

                pos_thresh = getattr(self._settings, "positive_speech_threshold", NOT_GIVEN)
                if is_given(pos_thresh) and pos_thresh is not None:
                    realtime_kwargs["threshold"] = str(pos_thresh)
                elif self._settings.high_vad_sensitivity:
                    realtime_kwargs["threshold"] = "0.25"

                silence_dur = getattr(self._settings, "silence_duration_ms", NOT_GIVEN)
                if is_given(silence_dur) and silence_dur is not None:
                    realtime_kwargs["silence_duration_ms"] = str(silence_dur)
                elif self._settings.high_vad_sensitivity:
                    realtime_kwargs["silence_duration_ms"] = "250"

                self._websocket_context = _connect_with_sdk_headers(
                    self._sarvam_client.speech_to_text_realtime_streaming.connect,
                    **realtime_kwargs,
                )
            elif self._config.use_translate_endpoint:
                self._websocket_context = _connect_with_sdk_headers(
                    self._sarvam_client.speech_to_text_translate_streaming.connect,
                    **connect_kwargs,
                )
            else:
                if getattr(self._config, "use_realtime_endpoint", False) and not use_realtime:
                    logger.warning(
                        "Sarvam realtime streaming requested, but installed sarvamai SDK lacks "
                        "'speech_to_text_realtime_streaming'. Falling back to standard streaming."
                    )
                self._websocket_context = _connect_with_sdk_headers(
                    self._sarvam_client.speech_to_text_streaming.connect,
                    **connect_kwargs,
                )

            # Enter the async context manager
            self._socket_client = await self._websocket_context.__aenter__()

            # Fallback for SDKs that support runtime prompt updates.
            if self._settings.prompt is not None and self._config.supports_prompt:
                prompt_setter = getattr(self._socket_client, "set_prompt", None)
                if callable(prompt_setter):
                    await prompt_setter(self._settings.prompt)

            # Register event handler for incoming messages
            def _message_handler(message):
                """Wrapper to handle async response handler."""
                # Use Pipecat's built-in task management
                self.create_task(self._handle_message(message))

            self._socket_client.on(EventType.MESSAGE, _message_handler)

            # Start receive task using Pipecat's task management
            self._receive_task = self.create_task(self._receive_task_handler())

            self._create_keepalive_task()

            logger.info("Connected to Sarvam successfully")

        except ApiError as e:
            self._socket_client = None
            self._websocket_context = None
            await self.push_error(error_msg=f"Sarvam API error: {e}", exception=e)
        except Exception as e:
            self._socket_client = None
            self._websocket_context = None
            await self.push_error(error_msg=f"Failed to connect to Sarvam: {e}", exception=e)

    async def cleanup(self):
        """Cancel any active mid-speech flush task on processor cleanup."""
        self._cancel_mid_speech_flush_task()
        self._barge_in_pending_text = ""
        self._barge_in_language = None
        await super().cleanup()

    async def _disconnect(self):
        """Disconnect from Sarvam WebSocket API using SDK."""
        self._needs_wav_header = True
        self._cancel_mid_speech_flush_task()
        self._has_audio_since_flush = False
        await self._cancel_keepalive_task()

        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None

        # Clear references first to prevent run_stt from sending audio
        # during the close handshake.
        socket_client = self._socket_client
        websocket_context = self._websocket_context
        self._socket_client = None
        self._websocket_context = None
        self._is_realtime_active = False

        if websocket_context and socket_client:
            try:
                await websocket_context.__aexit__(None, None, None)
            except Exception as e:
                await self.push_error(
                    error_msg=f"Error closing WebSocket connection: {e}", exception=e
                )
            finally:
                logger.debug("Disconnected from Sarvam WebSocket")

    async def _receive_task_handler(self):
        """Handle incoming messages from Sarvam WebSocket.

        This task wraps the SDK's start_listening() method which processes
        messages via the registered event handler callback.
        """
        if not self._socket_client:
            return

        try:
            # Start listening for messages from the Sarvam SDK
            # Messages will be handled via the _message_handler callback
            await self._socket_client.start_listening()
        except Exception as e:
            if self._closing:
                return
            if self._is_connection_error(e):
                logger.warning(f"Sarvam receive task connection closed: {e}")
                return
            await self.push_error(error_msg=f"Sarvam receive task error: {e}", exception=e)

    async def _handle_message(self, message):
        """Handle incoming WebSocket message from Sarvam SDK.

        Processes transcription data and VAD events from the Sarvam service.

        Args:
            message: The parsed response object from Sarvam WebSocket.
        """
        logger.debug(f"Received response: {message}")

        try:
            if self._is_realtime_active:
                msg_type = type(message).__name__
                dump_fn = getattr(message, "model_dump", None) or getattr(message, "dict", None)
                msg_dict = dump_fn() if callable(dump_fn) else str(message)

                if msg_type == "RealtimeTranscriptPartial":
                    transcript = getattr(message, "text", "")
                    if transcript and transcript.strip():
                        language_code = getattr(message, "language", None)
                        language = (
                            self._map_language_code_to_enum(language_code)
                            if language_code
                            else Language.HI_IN
                        )
                        await self.push_frame(
                            InterimTranscriptionFrame(
                                transcript,
                                self._user_id,
                                time_now_iso8601(),
                                language,
                                result=msg_dict,
                            )
                        )
                elif msg_type == "RealtimeTranscriptFinal":
                    transcript = getattr(message, "text", "")
                    language_code = getattr(message, "language", None)
                    language = (
                        self._map_language_code_to_enum(language_code)
                        if language_code
                        else Language.HI_IN
                    )
                    await self._call_event_handler("on_utterance_end")
                    if transcript and transcript.strip():
                        await self._handle_transcription(transcript, True, language)
                        await self.emit_stt_usage_metrics()
                        await self.push_frame(
                            TranscriptionFrame(
                                transcript,
                                self._user_id,
                                time_now_iso8601(),
                                language,
                                result=msg_dict,
                                finalized=True,
                            )
                        )
                    await self.stop_processing_metrics()
                elif msg_type == "RealtimeVadSpeechStart":
                    await self._start_metrics()
                    if self._settings.vad_signals:
                        await self._call_event_handler("on_speech_started")
                        await self.broadcast_frame(UserStartedSpeakingFrame)
                        await self.broadcast_interruption()
                elif msg_type == "RealtimeVadSpeechEnd":
                    if self._settings.vad_signals:
                        await self._call_event_handler("on_speech_stopped")
                        await self.broadcast_frame(UserStoppedSpeakingFrame)
                return

            if message.type == "events":
                # VAD event
                signal = message.data.signal_type
                timestamp = message.data.occured_at
                logger.debug(f"VAD Signal: {signal}, Occurred at: {timestamp}")

                if signal == "START_SPEECH":
                    await self._start_metrics()
                    logger.debug("User started speaking")
                    await self._call_event_handler("on_speech_started")
                    await self.broadcast_frame(UserStartedSpeakingFrame)
                    await self.broadcast_interruption()

                elif signal == "END_SPEECH":
                    logger.debug("User stopped speaking")
                    await self._call_event_handler("on_speech_stopped")
                    await self.broadcast_frame(UserStoppedSpeakingFrame)

            elif message.type == "data":
                transcript = message.data.transcript
                language_code = message.data.language_code
                # Prefer language from message (auto-detected for translate models). Fallback to configured.
                if language_code:
                    language = self._map_language_code_to_enum(language_code)
                else:
                    language_string = self._get_language_string()
                    if language_string:
                        language = self._map_language_code_to_enum(language_string)
                    else:
                        language = Language.HI_IN

                # Emit utterance end event
                await self._call_event_handler("on_utterance_end")

                combined = f"{self._barge_in_pending_text} {transcript or ''}".strip()
                if combined:
                    if (
                        self._should_use_mid_speech_flush()
                        and self._bot_speaking
                        and self._user_speaking
                        and len(combined.split()) < self._mid_speech_flush_min_words
                    ):
                        self._barge_in_pending_text = combined
                        self._barge_in_language = language
                    else:
                        self._barge_in_pending_text = ""
                        self._barge_in_language = None
                        # Record tracing for this transcription event
                        await self._handle_transcription(combined, True, language)
                        # Report usage before the transcription frame so tracing
                        # can attach it to the STT span the frame closes.
                        await self.emit_stt_usage_metrics()
                        await self.push_frame(
                            TranscriptionFrame(
                                combined,
                                self._user_id,
                                time_now_iso8601(),
                                language,
                                result=(message.dict() if hasattr(message, "dict") else str(message)),
                                finalized=True,
                            )
                        )

                await self.stop_processing_metrics()

        except Exception as e:
            await self.push_error(error_msg=f"Failed to handle message: {e}", exception=e)
            await self.stop_all_metrics()

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ):
        """Handle a transcription result with tracing.

        This method is decorated with @traced_stt for observability.
        """
        pass

    def _map_language_code_to_enum(self, language_code: str) -> Language:
        """Map Sarvam language code to pipecat Language enum."""
        mapping = {
            "bn-IN": Language.BN_IN,
            "gu-IN": Language.GU_IN,
            "hi-IN": Language.HI_IN,
            "kn-IN": Language.KN_IN,
            "ml-IN": Language.ML_IN,
            "mr-IN": Language.MR_IN,
            "ta-IN": Language.TA_IN,
            "te-IN": Language.TE_IN,
            "pa-IN": Language.PA_IN,
            "od-IN": Language.OR_IN,
            "en-US": Language.EN_US,
            "en-IN": Language.EN_IN,
            "as-IN": Language.AS_IN,
        }
        return mapping.get(language_code, Language.HI_IN)

    def _is_keepalive_ready(self) -> bool:
        """Check if the Sarvam SDK websocket client is connected."""
        return self._socket_client is not None

    async def _send_keepalive(self, silence: bytes):
        """Send silent audio via the Sarvam SDK to keep the connection alive.

        Args:
            silence: Silent 16-bit mono PCM audio bytes.
        """
        if self._is_realtime_active:
            from sarvamai.types.realtime_ping import RealtimePing
            try:
                await self._socket_client.send_realtime_ping(RealtimePing())
            except Exception as e:
                logger.warning(f"Error sending keepalive ping to Sarvam: {e}")
            return

        silence = self._prepare_audio_chunk(silence)
        audio_base64 = base64.b64encode(silence).decode("utf-8")
        encoding = (
            self._input_audio_codec
            if self._input_audio_codec.startswith("audio/")
            else f"audio/{self._input_audio_codec}"
        )
        method_kwargs = {
            "audio": audio_base64,
            "encoding": encoding,
            "sample_rate": self.sample_rate or self._init_sample_rate or 16000,
        }
        if self._config.use_translate_method:
            await self._socket_client.translate(**method_kwargs)
        else:
            await self._socket_client.transcribe(**method_kwargs)

    async def _start_metrics(self):
        """Start processing metrics collection."""
        await self.start_processing_metrics()
