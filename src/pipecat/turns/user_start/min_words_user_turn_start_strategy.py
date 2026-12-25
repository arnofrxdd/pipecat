#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""User turn start strategy based on a minimum number of words spoken by the user."""

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserMuteStartedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy


class MinWordsUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """User turn start strategy based on a minimum number of words spoken by the user.

    This strategy signals the start of a user turn once the user has spoken at
    least a specified number of words, as determined from transcription frames.
    Optionally, interim transcriptions can be used for earlier detection.

    """

    def __init__(
        self,
        *,
        min_words: int,
        use_interim: bool = True,
        allow_transcription_fallback: bool = True,
        require_vad_for_interruption: bool = False,
        **kwargs,
    ):
        """Initialize the minimum words bot turn start strategy.

        Args:
            min_words: Minimum number of spoken words required to trigger the
                start of a user turn.
            use_interim: Whether to consider interim transcription frames for
                earlier detection.
            allow_transcription_fallback: When True, transcriptions can start
                the turn when the bot is silent even if VAD missed it.
            require_vad_for_interruption: When True, transcriptions during bot
                speech can only interrupt if VAD approved speech activity for
                that utterance (e.g. Smart Asymmetric VAD gate).
            **kwargs: Additional keyword arguments.
        """
        super().__init__(**kwargs)
        self._min_words = min_words
        self._use_interim = use_interim
        self._allow_transcription_fallback = allow_transcription_fallback
        self._require_vad_for_interruption = require_vad_for_interruption
        self._bot_speaking = False
        self._vad_speaking = False
        self._vad_approved_during_bot = False

    async def handle_user_turn_started(self):
        """Ready the strategy for a new user turn.

        Clears the bot-speaking, VAD-speaking, and VAD-approval flags so the
        next turn's word counting starts clean and does not retroactively
        re-trigger on a subsequent BotStoppedSpeakingFrame.
        """
        self._bot_speaking = False
        self._vad_speaking = False
        self._vad_approved_during_bot = False

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        """Process an incoming frame to detect the start of a user turn.

        This method updates internal state based on transcription frames and
        triggers the user turn once the minimum word count is reached.

        Args:
            frame: The frame to be analyzed.

        Returns:
            STOP if the minimum word count was reached, CONTINUE otherwise.
        """
        if isinstance(frame, BotStartedSpeakingFrame):
            await self._handle_bot_started_speaking(frame)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            return await self._handle_bot_stopped_speaking(frame)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._vad_speaking = True
            if self._bot_speaking:
                self._vad_approved_during_bot = True
            else:
                # When bot is silent, any voice starts the user turn immediately (0ms delay),
                # allowing downstream turn analyzers to track the turn from speech onset.
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._vad_speaking = False
        elif isinstance(frame, UserMuteStartedFrame):
            self._vad_speaking = False
            self._vad_approved_during_bot = False
        elif isinstance(frame, TranscriptionFrame):
            return await self._handle_transcription(frame)
        elif isinstance(frame, InterimTranscriptionFrame) and self._use_interim:
            return await self._handle_transcription(frame)

        return ProcessFrameResult.CONTINUE

    async def _handle_bot_started_speaking(self, frame: BotStartedSpeakingFrame):
        """Handle bot started speaking frame.

        If the bot is speaking we want to interrupt using min words.

        Args:
            frame: The frame to be processed.
        """
        self._bot_speaking = True
        self._vad_approved_during_bot = self._vad_speaking

    async def _handle_bot_stopped_speaking(
        self, frame: BotStoppedSpeakingFrame
    ) -> ProcessFrameResult:
        """Handle bot stopped speaking frame.

        If the user is already actively speaking (e.g. started during the
        output transport's stop-tail window) or VAD approved speech whose batch
        STT transcript is still in flight, immediately hand off to start the
        user turn instead of dropping the event.

        Args:
            frame: The frame to be processed.

        Returns:
            STOP if a retroactive turn start was triggered, CONTINUE otherwise.
        """
        self._bot_speaking = False
        should_handoff = self._vad_speaking or (
            self._require_vad_for_interruption and self._vad_approved_during_bot
        )
        self._vad_approved_during_bot = False
        if should_handoff:
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        return ProcessFrameResult.CONTINUE

    async def _handle_transcription(
        self, frame: TranscriptionFrame | InterimTranscriptionFrame
    ) -> ProcessFrameResult:
        """Handle a transcription frame and check word count.

        Args:
            frame: The transcription frame to be processed.

        Returns:
            STOP if the minimum word count was reached, CONTINUE otherwise.
        """
        if not self._bot_speaking and not self._allow_transcription_fallback:
            # In strict acoustic mode, transcriptions alone cannot start a user turn
            # when the bot is silent; only VADUserStartedSpeakingFrame can.
            # Do not reset aggregation here: if a user turn is already active,
            # resetting would wipe the in-progress user transcription.
            return ProcessFrameResult.CONTINUE

        if (
            self._bot_speaking
            and self._require_vad_for_interruption
            and not self._vad_approved_during_bot
        ):
            # Asymmetric / strict VAD gate: block STT hallucinations or background
            # chatter during bot speech when VAD never approved speech activity.
            return ProcessFrameResult.CONTINUE

        min_words = self._min_words if self._bot_speaking else 1

        word_count = len(frame.text.split())
        should_trigger = word_count >= min_words
        is_interim = isinstance(frame, InterimTranscriptionFrame)

        logger.debug(
            f"{self} should_trigger={should_trigger} num_spoken_words={word_count} "
            f"min_words={min_words} bot_speaking={self._bot_speaking} interim_transcription={is_interim}"
        )

        if should_trigger:
            await self.trigger_user_turn_started()
            return ProcessFrameResult.STOP
        if self._bot_speaking and not is_interim and not self._vad_speaking:
            # Final utterance failed min_words after VAD closed; consume the
            # approval so later unapproved noise cannot hijack it.
            self._vad_approved_during_bot = False
        await self.trigger_reset_aggregation()

        return ProcessFrameResult.CONTINUE
