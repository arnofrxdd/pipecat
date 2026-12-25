#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import asyncio
import unittest
from unittest.mock import Mock

from pipecat.frames.frames import (
    BotOutputAudioPauseFrame,
    BotOutputAudioResumeFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserMuteStartedFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start import (
    ExternalUserTurnStartStrategy,
    MinWordsUserTurnStartStrategy,
    ProvisionalVADUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.utils.asyncio.task_manager import TaskManager, TaskManagerParams


class TestMinWordsInterruptionStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_bot_speaking_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="Hello there!", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

        # A new turn starts; the strategy re-arms.
        should_start = None
        await strategy.handle_user_turn_started()

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="How are you?", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_bot_speaking_singlw_words(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=3)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text="One", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(TranscriptionFrame(text="Two", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

        await strategy.process_frame(TranscriptionFrame(text="Three", user_id="cat", timestamp=""))
        self.assertFalse(should_start)

    async def test_bot_speaking_interim_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )
        self.assertFalse(should_start)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello there!", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_bot_speaking_all_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )
        self.assertFalse(should_start)

        await strategy.process_frame(
            TranscriptionFrame(text="Hello there!", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_bot_not_speaking_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(TranscriptionFrame(text="Hello", user_id="cat", timestamp=""))
        self.assertTrue(should_start)

    async def test_bot_not_speaking_interim_transcriptions(self):
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )
        self.assertTrue(should_start)

    async def test_bot_not_speaking_vad(self):
        """When bot is not speaking, VAD starts turn immediately without waiting for STT."""
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        result = await strategy.process_frame(
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0)
        )
        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertTrue(should_start)

    async def test_bot_speaking_vad(self):
        """When bot is speaking, VAD does NOT start turn (min_words required to interrupt)."""
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        result = await strategy.process_frame(
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0)
        )
        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertIsNone(should_start)

        # Single word does not trigger interruption
        result = await strategy.process_frame(
            TranscriptionFrame(text="Yeah", user_id="user", timestamp="")
        )
        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertIsNone(should_start)

        # Two words trigger interruption
        result = await strategy.process_frame(
            TranscriptionFrame(text="Wait stop", user_id="user", timestamp="")
        )
        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertTrue(should_start)

    async def test_require_vad_blocks_streaming_noise_while_bot_speaking(self):
        """When require_vad_for_interruption=True, unapproved STT frames never interrupt."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0
        resets = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset_aggregation(strategy):
            nonlocal resets
            resets += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        res1 = await strategy.process_frame(
            InterimTranscriptionFrame(text="hello how are you", user_id="user", timestamp="")
        )
        res2 = await strategy.process_frame(
            TranscriptionFrame(text="background tv chatter", user_id="user", timestamp="")
        )

        self.assertEqual(res1, ProcessFrameResult.CONTINUE)
        self.assertEqual(res2, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)
        self.assertEqual(resets, 0)

    async def test_require_vad_allows_batch_stt_after_vad_stopped(self):
        """Batch STT final transcript arriving after VADUserStoppedSpeakingFrame still interrupts."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(VADUserStoppedSpeakingFrame(timestamp=2.0, stop_secs=0.5))

        res = await strategy.process_frame(
            TranscriptionFrame(text="Wait one second", user_id="user", timestamp="")
        )
        self.assertEqual(res, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

    async def test_require_vad_blocks_stale_pre_bot_transcript(self):
        """BotStartedSpeakingFrame resets prior state so stale transcripts cannot interrupt."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        res = await strategy.process_frame(
            TranscriptionFrame(text="stale pre bot words", user_id="user", timestamp="")
        )
        self.assertEqual(res, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)

    async def test_require_vad_resets_after_failed_final_cough_but_keeps_open_vad(self):
        """A failed final 1-word cough consumes VAD approval; open VAD keeps it."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=3,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(VADUserStoppedSpeakingFrame(timestamp=1.3, stop_secs=0.3))
        # Final 1-word cough fails min_words=3 while VAD is closed -> consumes approval
        await strategy.process_frame(TranscriptionFrame(text="uh", user_id="user", timestamp=""))
        # Later unapproved noise must be blocked
        res = await strategy.process_frame(
            TranscriptionFrame(text="four unapproved noise words", user_id="user", timestamp="")
        )
        self.assertEqual(res, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)

        # Now user speaks continuously while VAD stays open: interim < 3, then final >= 3
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=3.0, start_secs=0.0))
        await strategy.process_frame(
            InterimTranscriptionFrame(text="Wait", user_id="user", timestamp="")
        )
        res2 = await strategy.process_frame(
            TranscriptionFrame(text="Wait hold on", user_id="user", timestamp="")
        )
        self.assertEqual(res2, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

    async def test_require_vad_min_words_one_requires_both_vad_and_word(self):
        """With min_words=1, raw VAD alone and unapproved STT alone both do not interrupt."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=1,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        # Unapproved 1-word STT -> blocked
        await strategy.process_frame(TranscriptionFrame(text="noise", user_id="user", timestamp=""))
        self.assertEqual(starts, 0)

        # Raw VAD alone -> waits for at least 1 word
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        self.assertEqual(starts, 0)

        # 1 real word after VAD approval -> interrupts
        res = await strategy.process_frame(
            TranscriptionFrame(text="Wait", user_id="user", timestamp="")
        )
        self.assertEqual(res, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

    async def test_require_vad_bot_stopped_handoff_for_inflight_batch(self):
        """BotStoppedSpeakingFrame hands off if VAD approved speech whose batch STT is in flight."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(VADUserStoppedSpeakingFrame(timestamp=1.5, stop_secs=0.3))

        res = await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(res, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

    async def test_require_vad_user_mute_clears_approval(self):
        """UserMuteStartedFrame clears both VAD speaking and approval state."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(UserMuteStartedFrame())

        res = await strategy.process_frame(
            TranscriptionFrame(text="should be blocked", user_id="user", timestamp="")
        )
        self.assertEqual(res, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)

    async def test_require_vad_duplicate_bot_started_preserves_active_vad(self):
        """Duplicate BotStartedSpeakingFrame preserves approval if VAD is actively open."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2,
            allow_transcription_fallback=False,
            require_vad_for_interruption=True,
        )

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(BotStartedSpeakingFrame())

        res = await strategy.process_frame(
            TranscriptionFrame(text="Wait stop", user_id="user", timestamp="")
        )
        self.assertEqual(res, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

    async def test_active_turn_does_not_reset_aggregation_when_fallback_disabled(self):
        """Transcriptions when bot is silent must not reset aggregation."""
        strategy = MinWordsUserTurnStartStrategy(
            min_words=2, allow_transcription_fallback=False
        )

        reset_count = 0

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset_aggregation(strategy):
            nonlocal reset_count
            reset_count += 1

        await strategy.process_frame(
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0)
        )
        await strategy.handle_user_turn_started()

        await strategy.process_frame(
            InterimTranscriptionFrame(text="Yes", user_id="user", timestamp="")
        )
        await strategy.process_frame(
            TranscriptionFrame(text="Yes I am interested", user_id="user", timestamp="")
        )
        self.assertEqual(reset_count, 0)

    async def test_retroactive_vad_handoff_on_bot_stopped_speaking(self):
        """Active VAD at BotStoppedSpeakingFrame triggers user turn start."""
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        result = await strategy.process_frame(
            VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0)
        )
        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)

        result = await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

    async def test_ended_vad_before_bot_stopped_does_not_trigger(self):
        """Noise/cough that ended before BotStoppedSpeakingFrame must not trigger."""
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(VADUserStoppedSpeakingFrame(timestamp=1.2, stop_secs=0.2))

        result = await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)

    async def test_muted_mid_speech_clears_vad_state(self):
        """UserMuteStartedFrame clears _vad_speaking so BotStoppedSpeakingFrame won't fire."""
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        await strategy.process_frame(UserMuteStartedFrame())

        result = await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 0)

    async def test_mid_speech_min_words_interruption_does_not_double_trigger(self):
        """Interruption via min_words clears _vad_speaking before BotStoppedSpeakingFrame."""
        strategy = MinWordsUserTurnStartStrategy(min_words=2)

        starts = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal starts
            starts += 1

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame(timestamp=1.0, start_secs=0.0))
        result = await strategy.process_frame(
            TranscriptionFrame(text="Wait stop", user_id="user", timestamp="")
        )
        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertEqual(starts, 1)

        await strategy.handle_user_turn_started()

        result = await strategy.process_frame(BotStoppedSpeakingFrame())
        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertEqual(starts, 1)


class TestVADUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_vad_strategy(self):
        strategy = VADUserTurnStartStrategy()

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertTrue(should_start)


class TestTranscriptionUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_transcription_strategy(self):
        strategy = TranscriptionUserTurnStartStrategy()

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(TranscriptionFrame(text="Hello!", user_id="", timestamp="now"))
        self.assertTrue(should_start)


class TestProvisionalVADUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.task_manager = TaskManager()
        self.task_manager.setup(TaskManagerParams(loop=asyncio.get_running_loop()))

    async def test_vad_while_bot_speaking_pauses_without_starting_turn(self):
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=0.05)
        await strategy.setup(self.task_manager)

        pushed_frames = []
        should_start = False

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        result = await strategy.process_frame(VADUserStartedSpeakingFrame())

        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertFalse(should_start)
        self.assertIsInstance(pushed_frames[-1], BotOutputAudioPauseFrame)

        await strategy.cleanup()

    async def test_transcript_during_provisional_pause_starts_turn(self):
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=1.0)
        await strategy.setup(self.task_manager)

        pushed_frames = []
        should_start = False

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        result = await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )

        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertTrue(should_start)
        # Confirming the turn resumes output audio explicitly so the transport
        # is unblocked even when interruptions are disabled.
        self.assertEqual(
            [type(frame) for frame in pushed_frames],
            [BotOutputAudioPauseFrame, BotOutputAudioResumeFrame],
        )

        await strategy.cleanup()

    async def test_no_transcript_resumes_and_locks_out_until_bot_stops(self):
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=0.01)
        await strategy.setup(self.task_manager)

        pushed_frames = []
        should_start = False
        reset_aggregation = Mock()

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset_aggregation(strategy):
            reset_aggregation()

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await self._wait_for_frame(pushed_frames, BotOutputAudioResumeFrame)

        result = await strategy.process_frame(
            InterimTranscriptionFrame(text="late", user_id="cat", timestamp="")
        )

        self.assertEqual(result, ProcessFrameResult.CONTINUE)
        self.assertFalse(should_start)
        reset_aggregation.assert_called_once()

        await strategy.process_frame(BotStoppedSpeakingFrame())
        result = await strategy.process_frame(
            TranscriptionFrame(text="new", user_id="cat", timestamp="")
        )
        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertTrue(should_start)

        await strategy.cleanup()

    async def test_turn_started_during_provisional_pause_resumes_output_audio(self):
        # A long pause window keeps the provisional pause armed so the only way
        # the transport gets resumed is the handle_user_turn_started() guard.
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=10.0)
        await strategy.setup(self.task_manager)

        pushed_frames = []

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsInstance(pushed_frames[-1], BotOutputAudioPauseFrame)

        await strategy.handle_user_turn_started()

        self.assertIsInstance(pushed_frames[-1], BotOutputAudioResumeFrame)

        await strategy.cleanup()

    async def test_turn_stopped_during_provisional_pause_resumes_output_audio(self):
        # Turns can end by any path (e.g. a forced semantic stop) while a
        # provisional pause is armed; the stop callback must resume audio.
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=10.0)
        await strategy.setup(self.task_manager)

        pushed_frames = []

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsInstance(pushed_frames[-1], BotOutputAudioPauseFrame)

        await strategy.handle_user_turn_stopped()

        self.assertIsInstance(pushed_frames[-1], BotOutputAudioResumeFrame)
        # Live bot-speaking state survives the stop callback.
        self.assertTrue(strategy._bot_speaking)

        await strategy.cleanup()

    async def test_cleanup_during_provisional_pause_resumes_output_audio(self):
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=10.0)
        await strategy.setup(self.task_manager)

        pushed_frames = []

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertIsInstance(pushed_frames[-1], BotOutputAudioPauseFrame)

        await strategy.cleanup()

        self.assertIsInstance(pushed_frames[-1], BotOutputAudioResumeFrame)

    async def test_transcript_resumes_output_audio_when_interruptions_disabled(self):
        # With interruptions disabled, trigger_user_turn_started() emits no
        # InterruptionFrame, so the strategy must resume the transport itself.
        strategy = ProvisionalVADUserTurnStartStrategy(pause_secs=10.0, enable_interruptions=False)
        await strategy.setup(self.task_manager)

        pushed_frames = []
        should_start = False

        @strategy.event_handler("on_push_frame")
        async def on_push_frame(strategy, frame, direction):
            pushed_frames.append(frame)

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        result = await strategy.process_frame(
            InterimTranscriptionFrame(text="Hello", user_id="cat", timestamp="")
        )

        self.assertEqual(result, ProcessFrameResult.STOP)
        self.assertTrue(should_start)
        self.assertEqual(
            [type(frame) for frame in pushed_frames],
            [BotOutputAudioPauseFrame, BotOutputAudioResumeFrame],
        )

        await strategy.cleanup()

    async def _wait_for_frame(self, frames, frame_type):
        for _ in range(20):
            if any(isinstance(frame, frame_type) for frame in frames):
                return
            await asyncio.sleep(0.01)
        self.fail(f"{frame_type.__name__} was not pushed")


class TestExternalUserTurnStartStrategy(unittest.IsolatedAsyncioTestCase):
    async def test_external_strategy(self):
        strategy = ExternalUserTurnStartStrategy()

        should_start = None

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            nonlocal should_start
            should_start = True

        await strategy.process_frame(VADUserStartedSpeakingFrame())
        self.assertFalse(should_start)

        await strategy.process_frame(UserStartedSpeakingFrame())
        self.assertTrue(should_start)


if __name__ == "__main__":
    unittest.main()
