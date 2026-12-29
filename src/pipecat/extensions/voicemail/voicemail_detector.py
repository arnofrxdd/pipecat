#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Voicemail detection module for Pipecat.

This module provides voicemail detection capabilities using parallel pipeline
processing to classify incoming calls as either voicemail messages or live
conversations. It's specifically designed for outbound calling scenarios where
a bot needs to determine if a human answered or if the call went to voicemail.

Note:
    The voicemail module is optimized for text LLMs only.
"""

import asyncio

from loguru import logger

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    StopFrame,
    SystemFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.sync.base_notifier import BaseNotifier
from pipecat.utils.sync.event_notifier import EventNotifier


class NotifierGate(FrameProcessor):
    """Base gate processor that controls frame flow based on notifier signals.

    This base class provides common gate functionality for processors that need to
    start open and close permanently when a notifier signals. Subclasses define
    which frames are allowed through when the gate is closed.

    The gate starts open to allow initial processing and closes permanently once
    the notifier signals. This ensures controlled frame flow based on external
    decisions or events.
    """

    def __init__(self, notifier: BaseNotifier, worker_name: str = "gate"):
        """Initialize the notifier gate.

        Args:
            notifier: Notifier that signals when the gate should close.
            worker_name: Name for the notification waiting task (for debugging).
        """
        super().__init__()
        self._notifier = notifier
        self._worker_name = worker_name
        self._gate_opened = True
        self._gate_task: asyncio.Task | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor with required components.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._gate_task = self.create_task(self._wait_for_notification())

    async def cleanup(self):
        """Clean up the processor resources."""
        await super().cleanup()
        if self._gate_task:
            await self.cancel_task(self._gate_task)
            self._gate_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and control gate state based on notifier signals.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # Gate logic: open gate allows all frames, closed gate filters frames
        if self._gate_opened:
            await self.push_frame(frame, direction)
        elif isinstance(
            frame,
            (SystemFrame, EndFrame, StopFrame),
        ):
            await self.push_frame(frame, direction)

    async def _wait_for_notification(self):
        """Wait for notifier signal and close the gate.

        This method blocks until the notifier signals, then closes the gate
        permanently to change frame filtering behavior.
        """
        await self._notifier.wait()

        if self._gate_opened:
            self._gate_opened = False


class ClassifierGate(NotifierGate):
    """Gate processor that controls frame flow based on classification decisions.

    Inherits from NotifierGate and starts open to allow initial classification
    processing. Closes permanently once a classification decision is made
    (CONVERSATION or VOICEMAIL). This ensures the classifier only runs until a
    definitive decision is reached, preventing unnecessary LLM calls and maintaining
    system efficiency.

    When closed, only allows system frames and user speaking frames to continue.
    Speaking frames are needed for voicemail timing control, but not for conversation.
    """

    def __init__(self, gate_notifier: BaseNotifier, conversation_notifier: BaseNotifier):
        """Initialize the classifier gate.

        Args:
            gate_notifier: Notifier that signals when a classification decision has
                been made and the gate should close.
            conversation_notifier: Notifier that signals when conversation is detected.
        """
        super().__init__(gate_notifier, worker_name="classifier_gate")
        self._conversation_notifier = conversation_notifier
        self._conversation_detected = False
        self._conversation_task: asyncio.Task | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor with required components.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._conversation_task = self.create_task(self._wait_for_conversation())

    async def cleanup(self):
        """Clean up the processor resources."""
        await super().cleanup()
        if self._conversation_task:
            await self.cancel_task(self._conversation_task)
            self._conversation_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and control gate state based on notifier signals.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await FrameProcessor.process_frame(self, frame, direction)

        # Never allow InterruptionFrame into the classifier branch so the
        # classification LLM completes without being cancelled.
        if isinstance(frame, InterruptionFrame):
            return

        # Gate logic: open gate allows all frames, closed gate filters frames
        if self._gate_opened:
            await self.push_frame(frame, direction)
        elif isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame)):
            # Only allow speaking frames if conversation was NOT detected (i.e., voicemail case)
            # This prevents the UserContextAggregator from issuing a warning about no aggregation
            # to push.
            if not self._conversation_detected:
                await self.push_frame(frame, direction)
        elif isinstance(frame, (SystemFrame, EndFrame, StopFrame)):
            # Always allow system frames through
            # This includes the UserStartedSpeakingFrame and UserStoppedSpeakingFrame
            # which are used to detect voicemail timing.
            await self.push_frame(frame, direction)

    async def _wait_for_conversation(self):
        """Wait for conversation detection notification and mark conversation detected."""
        await self._conversation_notifier.wait()
        self._conversation_detected = True


class ConversationGate(NotifierGate):
    """Gate processor that blocks conversation flow when voicemail is detected.

    Inherits from NotifierGate and starts open to allow normal conversation
    processing. Closes permanently when voicemail is detected to prevent the
    main conversation LLM from processing additional input after voicemail
    classification.

    When closed, only allows system frames and user speaking frames to continue.
    """

    def __init__(self, voicemail_notifier: BaseNotifier):
        """Initialize the conversation gate.

        Args:
            voicemail_notifier: Notifier that signals when voicemail has been
                detected and the conversation should be blocked.
        """
        super().__init__(voicemail_notifier, worker_name="conversation_gate")
        self._vad_speaking = False
        self._speech_activity_event = asyncio.Event()
        self._cancelled = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Track user VAD speaking state while enforcing gate filtering."""
        if isinstance(frame, (VADUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
            self._vad_speaking = True
            self._speech_activity_event.set()
        elif isinstance(frame, (VADUserStoppedSpeakingFrame, UserStoppedSpeakingFrame)):
            self._vad_speaking = False
            self._speech_activity_event.set()
        elif isinstance(frame, (EndFrame, StopFrame)):
            self._cancelled = True
            self._speech_activity_event.set()
        elif isinstance(frame, TTSSpeakFrame) and not self._gate_opened:
            await FrameProcessor.process_frame(self, frame, direction)
            await self.push_frame(frame, direction)
            return
        await super().process_frame(frame, direction)

    async def cleanup(self):
        self._cancelled = True
        self._speech_activity_event.set()
        await super().cleanup()

    async def wait_for_mailbox_silence(
        self,
        *,
        tail_secs: float = 1.0,
        max_wait_secs: float = 12.0,
    ) -> bool:
        """Wait for voicemail greeting + trailing beep to finish via Silero VAD.

        Returns True once continuous silence of ``tail_secs`` is observed, or
        False if ``max_wait_secs`` expires while speech is still active or
        the pipeline is tearing down.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max_wait_secs

        while not self._cancelled:
            now = loop.time()
            remaining = deadline - now
            if remaining <= 0:
                return not self._vad_speaking

            if self._vad_speaking:
                self._speech_activity_event.clear()
                try:
                    await asyncio.wait_for(self._speech_activity_event.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    return False
                continue

            # Currently silent: wait for ``tail_secs`` debounce; reset if speech/beep starts
            wait_for = min(tail_secs, remaining)
            self._speech_activity_event.clear()
            try:
                await asyncio.wait_for(self._speech_activity_event.wait(), timeout=wait_for)
                # Activity event fired (either speech started or teardown); loop will re-check
                continue
            except asyncio.TimeoutError:
                return not self._cancelled and not self._vad_speaking

        return False


class ClassifierUpstreamGate(FrameProcessor):
    """Gate that blocks upstream frames to classifier branch when conversation is detected.

    This gate sits at the bottom of the classifier branch and blocks frames flowing
    upstream after conversation is detected. Function-call lifecycle and result frames
    are always blocked so tool activity in the main pipeline cannot trigger voicemail
    classification. Downstream frames always pass through.
    """

    def __init__(self, conversation_notifier: BaseNotifier):
        """Initialize the classifier conversation gate.

        Args:
            conversation_notifier: Notifier that signals when conversation has been
                detected and upstream frames should be blocked.
        """
        super().__init__()
        self._conversation_notifier = conversation_notifier
        self._gate_open = True
        self._conversation_task: asyncio.Task | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor with required components.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._conversation_task = self.create_task(self._wait_for_conversation())

    async def cleanup(self):
        """Clean up the processor resources."""
        await super().cleanup()
        if self._conversation_task:
            await self.cancel_task(self._conversation_task)
            self._conversation_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and block upstream frames when conversation is detected.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # Never allow InterruptionFrame into the classifier branch so the
        # classification LLM completes without being cancelled.
        if isinstance(frame, InterruptionFrame):
            return

        # Function-call frames are broadcast upstream by the main LLM. If they reach
        # the classifier's assistant aggregator, a result can produce an LLMContextFrame
        # and invoke the voicemail classifier without any user speech.
        if direction == FrameDirection.UPSTREAM and isinstance(
            frame,
            (
                FunctionCallsStartedFrame,
                FunctionCallInProgressFrame,
                FunctionCallResultFrame,
                FunctionCallCancelFrame,
            ),
        ):
            return

        # Always allow downstream frames through
        if direction == FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
        # Gate upstream frames when conversation is detected
        elif self._gate_open:
            await self.push_frame(frame, direction)

    async def _wait_for_conversation(self):
        """Wait for conversation detection and close the gate."""
        await self._conversation_notifier.wait()
        self._gate_open = False


class ClassificationProcessor(FrameProcessor):
    """Processor that handles LLM classification responses and triggers events.

    This processor aggregates LLM text tokens into complete responses and analyzes
    them to determine if the call reached a voicemail system or a live person.
    It uses the LLM response frame delimiters (LLMFullResponseStartFrame and
    LLMFullResponseEndFrame) to ensure complete token aggregation regardless
    of how the LLM tokenizes the response words.

    The processor expects responses containing either "CONVERSATION" (indicating
    a human answered) or "VOICEMAIL" (indicating an automated system). Once a
    decision is made, it triggers the appropriate notifications and event handlers.
    """

    def __init__(
        self,
        *,
        gate_notifier: BaseNotifier,
        conversation_notifier: BaseNotifier,
        voicemail_notifier: BaseNotifier,
        mailbox_message_mode: bool = False,
        llm: LLMService | None = None,
        context: LLMContext | None = None,
    ):
        """Initialize the voicemail processor."""
        super().__init__()
        self._gate_notifier = gate_notifier
        self._conversation_notifier = conversation_notifier
        self._voicemail_notifier = voicemail_notifier
        self._mailbox_message_mode = mailbox_message_mode
        self._llm = llm
        self._context = context

        # Register the conversation and voicemail detected events
        self._register_event_handler("on_conversation_detected")
        self._register_event_handler("on_voicemail_detected")
        self._register_event_handler("on_voicemail_mailbox_detected")
        self._register_event_handler("on_voicemail_carrier_detected")

        # Aggregation state for collecting complete LLM responses
        self._processing_response = False
        self._response_buffer = ""
        self._decision_made = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and handle LLM classification responses."""
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            # Begin aggregating a new LLM response
            self._processing_response = True
            self._response_buffer = ""

        elif isinstance(frame, LLMFullResponseEndFrame):
            # Complete response received - make classification decision
            if self._processing_response and not self._decision_made:
                await self._process_classification(self._response_buffer.strip())
            self._processing_response = False
            self._response_buffer = ""

        elif isinstance(frame, LLMTextFrame) and self._processing_response:
            # Accumulate text tokens from the streaming LLM response
            self._response_buffer += frame.text

        else:
            # Pass all non-LLM frames through
            # Blocking LLM frames prevents interference with the downstream LLM
            await self.push_frame(frame, direction)

    async def _process_classification(self, full_response: str):
        """Process the complete LLM classification response and trigger actions."""
        if self._decision_made:
            return

        response = full_response.upper()
        logger.debug(f"{self}: Classifying response: '{full_response}'")

        if "CONVERSATION" in response:
            # Human answered - continue normal conversation flow
            self._decision_made = True
            logger.info(f"{self}: CONVERSATION detected")
            await self._gate_notifier.notify()  # Close the classifier gate
            await self._conversation_notifier.notify()  # Release buffered TTS frames
            await self._call_event_handler("on_conversation_detected")

        elif self._mailbox_message_mode and "VOICEMAIL_MAILBOX" in response:
            # Real voicemail mailbox detected - allow waiting for beep & leaving message
            self._decision_made = True
            self._voicemail_detected = True
            logger.info(f"{self}: VOICEMAIL_MAILBOX detected")
            await self._gate_notifier.notify()
            await self._voicemail_notifier.notify()
            await self.broadcast_interruption()
            await self._call_event_handler("on_voicemail_mailbox_detected")

        elif self._mailbox_message_mode and "VOICEMAIL_CARRIER" in response:
            # Carrier announcement / IVR detected - hang up immediately
            self._decision_made = True
            self._voicemail_detected = True
            logger.info(f"{self}: VOICEMAIL_CARRIER detected")
            await self._gate_notifier.notify()
            await self._voicemail_notifier.notify()
            await self.broadcast_interruption()
            await self._call_event_handler("on_voicemail_carrier_detected")

        elif self._mailbox_message_mode and "VOICEMAIL" in response:
            # 2-way prompt returned "VOICEMAIL"; disambiguate mailbox vs carrier
            self._decision_made = True
            self._voicemail_detected = True
            is_mailbox = await self._classify_mailbox_vs_carrier()
            await self._gate_notifier.notify()
            await self._voicemail_notifier.notify()
            await self.broadcast_interruption()
            if is_mailbox:
                logger.info(f"{self}: VOICEMAIL -> VOICEMAIL_MAILBOX detected")
                await self._call_event_handler("on_voicemail_mailbox_detected")
            else:
                logger.info(f"{self}: VOICEMAIL -> VOICEMAIL_CARRIER detected")
                await self._call_event_handler("on_voicemail_carrier_detected")

        elif "VOICEMAIL" in response:
            # Voicemail detected - trigger voicemail handling
            self._decision_made = True
            self._voicemail_detected = True
            logger.info(f"{self}: VOICEMAIL detected")
            await self._gate_notifier.notify()  # Close the classifier gate
            await self._voicemail_notifier.notify()  # Clear buffered TTS frames

            # Interrupt the current pipeline to stop any ongoing processing
            await self.broadcast_interruption()

            # Immediately trigger the voicemail event handler
            await self._call_event_handler("on_voicemail_detected")

        elif self._mailbox_message_mode:
            # Fail-open on unrecognized classifier output so live humans are never dropped
            self._decision_made = True
            logger.warning(
                f"{self}: Unrecognized 3-way classification '{full_response}'; defaulting to CONVERSATION"
            )
            await self._gate_notifier.notify()
            await self._conversation_notifier.notify()
            await self._call_event_handler("on_conversation_detected")

        else:
            # This can happen if the LLM is interrupted before completing the response
            logger.debug(f"{self}: No classification found: '{full_response}'")

    _MAILBOX_CUES = (
        "record your message",
        "leave a message",
        "at the tone",
        "after the tone",
        "after the beep",
        "leave your name",
        "forwarded to voicemail",
    )

    _MAILBOX_SUBCLASSIFIER_PROMPT = (
        "Classify this outbound call transcript into EXACTLY ONE label:\n"
        '- "VOICEMAIL_MAILBOX": A personal or business voicemail box asking to leave or record a message '
        '(e.g. "please record your message", "leave a message", "at the tone", "after the beep", '
        '"your call has been forwarded to voicemail... not available at the tone").\n'
        '- "VOICEMAIL_CARRIER": A carrier unreachability announcement (switched off, not reachable, '
        "out of service, busy with NO invitation to record a message) or an IVR menu.\n"
        "TIE-BREAKER: If the message mentions BOTH unavailability AND recording/leaving a message "
        '(such as "not available at the tone" or "please record your message"), respond "VOICEMAIL_MAILBOX".\n'
        'Respond with ONLY "VOICEMAIL_MAILBOX" or "VOICEMAIL_CARRIER".'
    )

    def _extract_transcript_text(self) -> str:
        if self._context is None:
            return ""
        parts: list[str] = []
        for msg in getattr(self._context, "messages", []) or []:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content.strip())
        return " ".join(parts).strip()

    async def _classify_mailbox_vs_carrier(self) -> bool:
        """Disambiguate plain VOICEMAIL into mailbox (True) vs carrier/IVR (False)."""
        transcript = self._extract_transcript_text()
        if not transcript:
            return False

        if self._llm is not None and hasattr(self._llm, "run_inference"):
            try:
                sub_ctx = LLMContext(
                    [{"role": "user", "content": transcript}],
                    skip_set_tools_frame=True,
                )
                sub_resp = await asyncio.wait_for(
                    self._llm.run_inference(
                        sub_ctx,
                        system_instruction=self._MAILBOX_SUBCLASSIFIER_PROMPT,
                    ),
                    timeout=5.0,
                )
                if isinstance(sub_resp, tuple):
                    sub_resp = sub_resp[0]
                if isinstance(sub_resp, str):
                    upper = sub_resp.upper()
                    if "VOICEMAIL_MAILBOX" in upper:
                        return True
                    if "VOICEMAIL_CARRIER" in upper:
                        return False
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    f"{self}: Mailbox sub-classification failed ({type(exc).__name__}): {exc or repr(exc)}"
                )

        lower = transcript.lower()
        return any(cue in lower for cue in self._MAILBOX_CUES)


class TTSGate(FrameProcessor):
    """Gates TTS frames until voicemail classification decision is made.

    This processor holds TTS output frames in a gate while the voicemail
    classification is in progress. This prevents audio from being played
    to the caller before determining if they're human or a voicemail system.

    The gate operates in two modes based on the classification result:

    - CONVERSATION: Opens the gate to release all held frames for normal dialogue
    - VOICEMAIL: Clears held frames since they're not needed for voicemail

    The gating only applies to TTS-related frames (TTSTextFrame, TTSAudioRawFrame).
    All other frames pass through immediately to maintain proper pipeline flow.
    """

    def __init__(self, conversation_notifier: BaseNotifier, voicemail_notifier: BaseNotifier):
        """Initialize the TTS gate.

        Args:
            conversation_notifier: Notifier that signals when a conversation is
                detected and gated frames should be released for playback.
            voicemail_notifier: Notifier that signals when voicemail is detected
                and gated frames should be cleared (not played).
        """
        super().__init__()
        self._conversation_notifier = conversation_notifier
        self._voicemail_notifier = voicemail_notifier
        self._frame_buffer: list[tuple[Frame, FrameDirection]] = []
        self._gating_active = True
        self._conversation_task: asyncio.Task | None = None
        self._voicemail_task: asyncio.Task | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor with required components.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)

        self._conversation_task = self.create_task(self._wait_for_conversation())
        self._voicemail_task = self.create_task(self._wait_for_voicemail())

    async def cleanup(self):
        """Clean up the processor resources."""
        await super().cleanup()
        if self._conversation_task:
            await self.cancel_task(self._conversation_task)
            self._conversation_task = None
        if self._voicemail_task:
            await self.cancel_task(self._voicemail_task)
            self._voicemail_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames and handle gating logic based on frame type.

        TTS frames are gated while classification is active. All other frames
        pass through immediately. The gating state is controlled by the
        classification notifications.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        # Core gating logic: hold TTS frames, pass everything else through
        if self._gating_active and isinstance(
            frame, (TTSStartedFrame, TTSStoppedFrame, TTSTextFrame, TTSAudioRawFrame)
        ):
            # Gate TTS frames while waiting for classification decision
            self._frame_buffer.append((frame, direction))
        else:
            # Pass through all non-TTS frames immediately
            await self.push_frame(frame, direction)

    async def _wait_for_conversation(self):
        """Wait for conversation detection notification and release gated frames.

        When a conversation is detected, all gated TTS frames are released
        in order to continue normal dialogue flow. This allows the bot to
        respond naturally to the human caller.
        """
        await self._conversation_notifier.wait()

        # Release all gated frames in original order
        self._gating_active = False
        for frame, direction in self._frame_buffer:
            await self.push_frame(frame, direction)
        self._frame_buffer.clear()

    async def _wait_for_voicemail(self):
        """Wait for voicemail detection notification and clear gated frames.

        When voicemail is detected, all gated TTS frames are discarded
        since they were intended for human conversation and are not appropriate
        for voicemail systems. The developer event handlers will handle voicemail-
        specific audio output.
        """
        await self._voicemail_notifier.wait()

        # Clear gated frames without playing them
        self._gating_active = False
        self._frame_buffer.clear()


class LLMGate(FrameProcessor):
    """Gates LLMContextFrame until voicemail classification decision is made.

    This processor buffers the most recent LLMContextFrame while voicemail
    classification is in progress, preventing the main conversation LLM from
    being triggered before determining if the call reached a human or a
    voicemail system. If multiple LLMContextFrame objects arrive while the gate
    is closed, only the latest one is kept (it carries the most up-to-date
    context).

    Based on the classification result:

    - CONVERSATION: Opens the gate and releases the buffered frame to trigger the LLM
    - VOICEMAIL: Discards the buffered frame since the call will be ended

    Only LLMContextFrame is gated. All other frames pass through immediately
    to maintain proper pipeline flow (turn detection, speaking events, etc.).
    """

    def __init__(self, conversation_notifier: BaseNotifier, voicemail_notifier: BaseNotifier):
        """Initialize the LLM gate.

        Args:
            conversation_notifier: Notifier that signals when a conversation is
                detected and gated frames should be released for LLM processing.
            voicemail_notifier: Notifier that signals when voicemail is detected
                and gated frames should be discarded.
        """
        super().__init__()
        self._conversation_notifier = conversation_notifier
        self._voicemail_notifier = voicemail_notifier
        self._buffered_context_frame: tuple[Frame, FrameDirection] | None = None
        self._gating_active = True
        self._voicemail_detected = False
        self._conversation_task: asyncio.Task | None = None
        self._voicemail_task: asyncio.Task | None = None

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor with required components.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._conversation_task = self.create_task(self._wait_for_conversation())
        self._voicemail_task = self.create_task(self._wait_for_voicemail())

    async def cleanup(self):
        """Clean up the processor resources."""
        await super().cleanup()
        if self._conversation_task:
            await self.cancel_task(self._conversation_task)
            self._conversation_task = None
        if self._voicemail_task:
            await self.cancel_task(self._voicemail_task)
            self._voicemail_task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, buffering LLMContextFrame while classification is active.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            if self._gating_active:
                # Keep only the latest LLMContextFrame — it carries the most
                # up-to-date context, so earlier ones are redundant.
                self._buffered_context_frame = (frame, direction)
            elif not self._voicemail_detected:
                await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _wait_for_conversation(self):
        """Wait for conversation detection and release the gated frame.

        When a conversation is detected, the buffered LLMContextFrame is
        released to trigger the main LLM for normal dialogue flow.
        """
        await self._conversation_notifier.wait()

        self._gating_active = False
        if self._buffered_context_frame:
            frame, direction = self._buffered_context_frame
            self._buffered_context_frame = None
            await self.push_frame(frame, direction)

    async def _wait_for_voicemail(self):
        """Wait for voicemail detection and discard the gated frame.

        When voicemail is detected, the buffered LLMContextFrame and any later
        context frames are discarded since the call is ending. Teardown can
        flush pending user text into a new context frame before ``CancelFrame``
        reaches the main LLM, so the gate must remain closed to context frames.
        """
        await self._voicemail_notifier.wait()

        self._voicemail_detected = True
        self._gating_active = False
        self._buffered_context_frame = None


class VoicemailDetector(ParallelPipeline):
    """Parallel pipeline for detecting voicemail vs. live conversation in outbound calls.

    This detector uses a parallel pipeline architecture to perform real-time
    classification of outbound phone calls without interrupting the conversation
    flow. It determines whether a human answered the phone or if the call went
    to a voicemail system.

    Architecture:

    - Conversation branch: Empty pipeline that allows normal frame flow
    - Classification branch: Contains the LLM classifier and decision logic

    The system uses a gate mechanism to control when classification runs and
    a gating system to prevent TTS output until classification is complete.
    Once a decision is made, the appropriate action is taken:

    - CONVERSATION: Continue normal bot dialogue
    - VOICEMAIL: Trigger developer event handler for custom voicemail handling

    Example::

        classification_llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"))
        detector = VoicemailDetector(llm=classification_llm)

        @detector.event_handler("on_voicemail_detected")
        async def handle_voicemail(processor):
            await processor.push_frame(TTSSpeakFrame("Please leave a message."))

        pipeline = Pipeline([
            transport.input(),
            stt,
            detector.detector(),          # Classification
            context_aggregator.user(),
            llm,
            tts,
            detector.gate(),              # TTS gating
            transport.output(),
            context_aggregator.assistant(),
        ])

        # For custom prompts, append the required response instruction:
        custom_prompt = "Your custom classification logic here. " + VoicemailDetector.CLASSIFIER_RESPONSE_INSTRUCTION

    Events:
        on_conversation_detected: Triggered when a human conversation is detected. The
            event handler receives one argument: the ClassificationProcessor instance
            which can be used to push frames.
        on_voicemail_detected: Triggered immediately when voicemail is detected. The
            event handler receives one argument: the ClassificationProcessor
            instance which can be used to push frames.

    Constants:
        CLASSIFIER_RESPONSE_INSTRUCTION: The exact text that must be included in custom
            system prompts to ensure proper classification functionality.
    """

    CLASSIFIER_RESPONSE_INSTRUCTION = 'Respond with ONLY "CONVERSATION" if a person answered, or "VOICEMAIL" if it\'s voicemail/recording.'

    MAILBOX_CLASSIFIER_RESPONSE_INSTRUCTION = (
        'Respond with ONLY "CONVERSATION" if a live person answered, '
        '"VOICEMAIL_MAILBOX" if it is a personal/business voicemail box asking to leave a message after the tone/beep, '
        'or "VOICEMAIL_CARRIER" if it is a carrier unreachability announcement (switched off, not reachable, busy, out of service) or an IVR menu.'
    )

    DEFAULT_SYSTEM_PROMPT = (
        """You are a voicemail detection classifier for an OUTBOUND calling system. A bot has called a phone number and you need to determine if a live human answered or if the call went to voicemail, an automated recording, or a carrier message.

HUMAN ANSWERED - LIVE CONVERSATION (respond "CONVERSATION"):
- Personal greetings in any language: "Hello?", "Hi", "Haanji?", "Bolo", "Yeah?", "John speaking"
- Interactive responses: "Who is this?", "Kaun bol raha hai?", "What do you want?", "Can I help you?"
- Live busy, driving, or callback requests: "Sorry, call me back in one minute", "Call me tomorrow at 3 PM", "I'm in a meeting, call later", "Abhi busy hoon, baad mein call karna"
- Live rejections or wrong number: "Not interested", "Wrong number", "Please remove my number"
- Conversational tone expecting back-and-forth dialogue or questions: "Hello? Anyone there?"
- Informal, spontaneous, or short replies: "Yep", "What's up?", "Speaking", "Wait a second"
- Carrier call-waiting / hold announcements before pickup: "The person you are calling is on another call, please stay on the line"

VOICEMAIL SYSTEM (respond "VOICEMAIL"):
- Automated voicemail greetings: "Hi, you've reached [name], please leave a message", "This is [name], I'm not available right now"
- Instructions to record a message: "leave a message", "leave your name and number", "after the tone", "after the beep", "record your message"
- Automated callback promises in recordings: "leave a message and I'll get back to you", "our team will return your call"
- Phone carrier unreachability announcements (English or Hindi): "The number you have dialed is not in service", "currently unavailable", "not reachable", "switched off", "all circuits are busy", "आप जिस नंबर पर कॉल कर रहे हैं वह अभी व्यस्त है / उपलब्ध नहीं है"
- Carrier system messages: "mailbox is full", "has not been set up", "invalid number"
- Business hours / IVR menus: "our office is currently closed", "press 1 for...", "welcome to [company], your call is important to us"

TIE-BREAKER RULE:
- A live person saying they are busy or asking you to call them back is ALWAYS "CONVERSATION".
- Only respond "VOICEMAIL" when the speech is clearly an automated recording, carrier unreachability announcement, IVR menu, or voicemail prompt.

"""
        + CLASSIFIER_RESPONSE_INSTRUCTION
    )

    def __init__(
        self,
        *,
        llm: LLMService,
        custom_system_prompt: str | None = None,
        long_speech_timeout: float | None = None,
        mailbox_message_mode: bool = False,
    ):
        """Initialize the voicemail detector with classification and buffering components.

        Args:
            llm: LLM service used for voicemail vs conversation classification.
                Should be fast and reliable for real-time classification.
            custom_system_prompt: Optional custom system prompt for classification. If None,
                uses the default prompt optimized for outbound calling scenarios.
                Custom prompts should instruct the LLM to respond with exactly
                "CONVERSATION" or "VOICEMAIL" for proper detection functionality.
            long_speech_timeout: Optional timeout in seconds. When the first turn has
                continuous speech exceeding this duration, classification is triggered
                early with whatever transcript is available. Useful for detecting long
                voicemail greetings without waiting for the caller to stop speaking.
                Requires ``eager_eot_threshold`` on Deepgram Flux for interim
                transcripts. Defaults to None (disabled).
        """
        self._classifier_llm = llm
        self._mailbox_message_mode = mailbox_message_mode
        if custom_system_prompt is not None:
            self._prompt = custom_system_prompt
        else:
            self._prompt = self.DEFAULT_SYSTEM_PROMPT

        # Validate custom prompts to ensure they work with the detection logic
        if custom_system_prompt is not None:
            self._validate_prompt(self._prompt)

        # Set the system prompt as LLM system_instruction instead of a context message
        self._classifier_llm._settings.system_instruction = self._prompt

        # Create the LLM context and aggregators for conversation management
        self._messages = []
        self._context = LLMContext(self._messages, skip_set_tools_frame=True)

        # Set OTel span name for tracing
        self._context.set_otel_span_name("llm-voicemail-detector")
        self._context_aggregator = LLMContextAggregatorPair(
            self._context,
            user_params=LLMUserAggregatorParams(user_turn_strategies=ExternalUserTurnStrategies()),
        )

        # Create notification system for coordinating between components
        self._gate_notifier = EventNotifier()  # Signals classification completion
        self._conversation_notifier = EventNotifier()  # Signals conversation detected
        self._voicemail_notifier = EventNotifier()  # Signals voicemail detected

        # Create the processor components
        self._classifier_gate = ClassifierGate(self._gate_notifier, self._conversation_notifier)
        self._classifier_upstream_gate = ClassifierUpstreamGate(self._conversation_notifier)
        self._conversation_gate = ConversationGate(self._voicemail_notifier)
        self._classification_processor = ClassificationProcessor(
            gate_notifier=self._gate_notifier,
            conversation_notifier=self._conversation_notifier,
            voicemail_notifier=self._voicemail_notifier,
            mailbox_message_mode=mailbox_message_mode,
            llm=self._classifier_llm,
            context=self._context,
        )
        self._voicemail_gate = TTSGate(self._conversation_notifier, self._voicemail_notifier)
        self._llm_gate = LLMGate(self._conversation_notifier, self._voicemail_notifier)

        # Create first-turn speech monitor if long speech timeout is configured
        self._first_turn_speech_monitor = None
        if long_speech_timeout is not None:
            self._first_turn_speech_monitor = FirstTurnSpeechMonitor(
                timeout_secs=long_speech_timeout,
                context=self._context,
                gate_notifier=self._gate_notifier,
            )

        # Build classification branch
        classification_pipeline: list[FrameProcessor] = [self._classifier_gate]
        if self._first_turn_speech_monitor:
            classification_pipeline.append(self._first_turn_speech_monitor)
        classification_pipeline.extend(
            [
                self._context_aggregator.user(),
                self._classifier_llm,
                self._classification_processor,
                self._context_aggregator.assistant(),
                self._classifier_upstream_gate,
            ]
        )

        # Initialize the parallel pipeline with conversation and classifier branches
        super().__init__(
            # Conversation pipeline: gate that blocks after voicemail detection
            [self._conversation_gate],
            # Classification pipeline
            classification_pipeline,
        )

        # Register the voicemail detected events after super().__init__()
        self._register_event_handler("on_voicemail_detected")
        self._register_event_handler("on_voicemail_mailbox_detected")
        self._register_event_handler("on_voicemail_carrier_detected")

    def _validate_prompt(self, prompt: str) -> None:
        """Validate custom prompt contains required response format instructions.

        Custom prompts must instruct the LLM to respond with exactly "CONVERSATION"
        or "VOICEMAIL" for the detection logic to work properly. This method
        checks for the presence of these keywords and warns if they're missing.

        Args:
            prompt: The custom system prompt to validate.
        """
        has_conversation = "CONVERSATION" in prompt
        has_voicemail = "VOICEMAIL" in prompt

        if not has_conversation or not has_voicemail:
            logger.warning(
                "Custom system prompt should instruct the LLM to respond with exactly "
                '"CONVERSATION" or "VOICEMAIL" for proper detection functionality. '
                f"Consider appending VoicemailDetector.CLASSIFIER_RESPONSE_INSTRUCTION to your prompt: "
                f'"{self.CLASSIFIER_RESPONSE_INSTRUCTION}"'
            )

    def detector(self) -> "VoicemailDetector":
        """Get the detector pipeline for placement after STT in the main pipeline.

        This should be placed after the STT service and before the context
        aggregator in your main pipeline to enable voicemail classification.

        Returns:
            The VoicemailDetector instance itself (which is a ParallelPipeline).
        """
        return self

    def gate(self) -> TTSGate:
        """Get the gate processor for placement after TTS in the main pipeline.

        This should be placed after the TTS service and before the transport
        output to enable TTS frame gating during classification.

        Returns:
            The TTSGate processor instance.
        """
        return self._voicemail_gate

    def llm_gate(self) -> LLMGate:
        """Get the LLM gate for placement before the main LLM in the pipeline.

        This should be placed after the user context aggregator and before the
        main LLM service to prevent the LLM from being triggered before
        voicemail classification completes. Only ``LLMContextFrame`` is gated;
        all other frames pass through immediately.

        Returns:
            The LLMGate processor instance.
        """
        return self._llm_gate

    async def wait_for_mailbox_silence(
        self,
        *,
        tail_secs: float = 1.0,
        max_wait_secs: float = 12.0,
    ) -> bool:
        """Wait for the voicemail greeting + beep to finish via Silero VAD."""
        return await self._conversation_gate.wait_for_mailbox_silence(
            tail_secs=tail_secs,
            max_wait_secs=max_wait_secs,
        )

    def add_event_handler(self, event_name: str, handler):
        """Add an event handler for voicemail detection events.

        Args:
            event_name: The name of the event to handle.
            handler: The function to call when the event occurs.
        """
        if event_name in (
            "on_conversation_detected",
            "on_voicemail_detected",
            "on_voicemail_mailbox_detected",
            "on_voicemail_carrier_detected",
        ):
            self._classification_processor.add_event_handler(event_name, handler)
        else:
            super().add_event_handler(event_name, handler)


class FirstTurnSpeechMonitor(FrameProcessor):
    """Monitors the first conversation turn for extended continuous speech.

    Used internally by :class:`VoicemailDetector`. When continuous speech in
    the first turn exceeds the configured timeout, it adds the accumulated
    transcript to the classifier ``LLMContext`` and pushes an
    ``LLMContextFrame`` downstream. Because this processor lives inside the
    classification branch of the parallel pipeline, the frame is consumed by
    the classifier LLM and never leaks into the main pipeline.

    For Deepgram Flux, ensure ``eager_eot_threshold`` is set so that
    ``InterimTranscriptionFrame`` s are pushed during speech pauses.
    """

    def __init__(self, *, timeout_secs: float, context: LLMContext, gate_notifier: BaseNotifier):
        """Initialize the first turn speech monitor."""
        super().__init__()
        self._timeout_secs = timeout_secs
        self._context = context
        self._gate_notifier = gate_notifier
        self._is_first_turn = True
        self._final_transcripts: list[str] = []
        self._latest_interim = ""
        self._timer = None
        self._triggered = False

    async def cleanup(self):
        """Clean up timer resources."""
        await super().cleanup()
        self._cancel_timer()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames, tracking first-turn speech and interim transcripts."""
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            # Start timer now since Voicemail Detector relies on
            # External Turn Stop strategies, and the main pipeline
            # might be muted till first Bot Stopped Speaking
            self._schedule_timer()
        elif not self._triggered and self._is_first_turn:
            if isinstance(frame, UserStoppedSpeakingFrame):
                self._cancel_timer()
                self._is_first_turn = False

            elif isinstance(frame, TranscriptionFrame):
                self._final_transcripts.append(frame.text)
                self._latest_interim = ""

            elif isinstance(frame, InterimTranscriptionFrame):
                self._latest_interim = frame.text

        await self.push_frame(frame, direction)

    def _get_best_transcript(self) -> str:
        """Return accumulated finals + latest interim."""
        parts = list(self._final_transcripts)
        if self._latest_interim:
            parts.append(self._latest_interim)
        return " ".join(parts).strip()

    def _schedule_timer(self):
        self._cancel_timer()
        loop = asyncio.get_event_loop()
        self._timer = loop.call_later(
            self._timeout_secs,
            lambda: asyncio.create_task(self._on_timeout()),
        )

    def _cancel_timer(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None

    async def _on_timeout(self):
        if self._is_first_turn and not self._triggered:
            self._triggered = True
            self._timer = None
            transcript = self._get_best_transcript()
            if not transcript:
                logger.warning(
                    f"{self}: First turn exceeded {self._timeout_secs}s "
                    "but no transcript available yet"
                )
                return
            logger.info(
                f"{self}: First turn exceeded {self._timeout_secs}s, "
                f"triggering classification with: {transcript!r}"
            )
            # Close the classifier gate to prevent subsequent UserStoppedSpeaking
            # from triggering another classification LLM call
            await self._gate_notifier.notify()

            # Inject transcript into classifier context and trigger LLM
            self._context.add_message({"role": "user", "content": transcript})
            await self.push_frame(LLMContextFrame(self._context))
