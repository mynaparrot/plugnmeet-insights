package insightsservice

import (
	"context"
	"errors"
	"strings"
	"time"

	mediasdk "github.com/livekit/media-sdk"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"

	"github.com/mynaparrot/plugnmeet-insights"
)

// pushAudio queues participant audio, dropping the oldest chunk on overflow so the RTP reader is never blocked.
// Audio that arrives before the opening greeting prompt is dropped, so the provider hears nothing until the lesson opens.
func (a *AIAgent) pushAudio(userID string, sample mediasdk.PCM16Sample) {
	if !a.canAcceptParticipantAudio() {
		return
	}
	if isSpeechFrame(sample) {
		a.lastParticipantSpeechAt.Store(time.Now().UnixMilli())
	}
	a.speech.add(userID, sample)
	select {
	case a.inAudio <- sample:
		return
	default:
	}
	select {
	case <-a.inAudio:
	default:
	}
	select {
	case a.inAudio <- sample:
	default:
	}
}

func (a *AIAgent) writeAudioLoop() {
	for {
		select {
		case <-a.ctx.Done():
			return
		case sample, ok := <-a.inAudio:
			if !ok {
				return
			}
			if a.paused.Load() || !a.canAcceptParticipantAudio() {
				continue
			}
			session := a.currentSession()
			if session == nil {
				continue
			}
			if err := session.SendAudio(pcm16SampleToBytes(sample)); err != nil {
				a.logger.WithError(err).Debug("ai agent: failed to send participant audio")
			}
		}
	}
}

func (a *AIAgent) readEventLoop(loop *aiAgentLoop) {
	defer close(loop.done)
	for {
		select {
		case <-a.ctx.Done():
			return
		case <-loop.stop:
			return
		case ev, ok := <-loop.events:
			if !ok {
				return
			}
			if !a.acceptsRetiredEvent(loop, ev) {
				continue
			}
			a.handleEvent(loop.session, ev)
		}
	}
}

// acceptsRetiredEvent reports whether an event may still be handled once the
// agent is stopping or the loop was retired: only usage is recorded, so a
// closing session cannot resurrect stale tool calls or transcripts.
func (a *AIAgent) acceptsRetiredEvent(loop *aiAgentLoop, ev insights.RealtimeEvent) bool {
	if ev.Type == insights.RealtimeEventUsage {
		return true
	}
	if a.stopping.Load() {
		return false
	}
	select {
	case <-loop.stop:
		return false
	default:
		return true
	}
}

// marksTurnActivity reports whether the event belongs to a model turn, so a
// usage report that follows it names the current turn instead of the previous
// one.
func marksTurnActivity(eventType insights.RealtimeEventType) bool {
	switch eventType {
	case insights.RealtimeEventThinking,
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventTranscriptAgent,
		insights.RealtimeEventInterrupted:
		return true
	}
	return false
}

func (a *AIAgent) handleEvent(session insights.RealtimeSession, ev insights.RealtimeEvent) {
	if marksTurnActivity(ev.Type) {
		a.usageTurn.Store(a.turnSeq.Load() + 1)
	}
	switch ev.Type {
	case insights.RealtimeEventAudioDelta:
		if a.paused.Load() || len(ev.AudioPCM24k) == 0 {
			return
		}
		a.markProviderHealthy()
		if a.publisher != nil {
			if _, err := a.publisher.Write(ev.AudioPCM24k); err != nil {
				a.logger.WithError(err).Debug("ai agent: failed to write agent audio")
			}
		}
		a.markSpeaking()

	case insights.RealtimeEventThinking:
		// The provider closed the participant's speech segment (VAD or transcription), so the turn is the agent's
		// again and it may speak on its own once it listens.
		a.participantAudioActive.Store(false)
		a.markThinkingIfParticipantQuiet()

	case insights.RealtimeEventInterrupted:
		// The provider reports the participant's speech start as a barge-in, well before STT finalizes: the lesson is
		// paced from here and no background prompt may speak over them.
		a.noteParticipantSpeechStarted()
		// A barge-in is a cause of a generation, but it must not relabel an
		// explicit cause that is still waiting to be billed.
		a.noteGenerationTriggerIfEmpty("participant_speech")
		// Barge-in: every queued millisecond is a UX bug.
		if a.publisher != nil {
			a.publisher.Flush()
		}
		// A running tool keeps its label: the execution continues, so only the
		// speech is cut.
		if !a.dropSpeakingForRunningTool() {
			a.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
		}

	case insights.RealtimeEventTranscriptUser:
		a.noteGenerationTriggerIfEmpty("participant_speech")
		a.recordUserTranscript(ev)

	case insights.RealtimeEventTranscriptAgent:
		if ev.Final && strings.TrimSpace(ev.Text) != "" {
			a.markProviderHealthy()
			a.logger.WithField("text", ev.Text).Debug("ai agent: assistant transcript")
			a.recordTranscriptTurn(transcriptRoleAgent, ev.Text)
		}
		if ev.Final && a.guard.CheckAgentTranscript(ev.Text) {
			a.logger.WithField("strikes", a.guard.OffTopicRedirectsCount()).Warn("ai agent: agent transcript drifted from the boundary")
		}

	case insights.RealtimeEventTurnComplete:
		// The turn is over. A provider that delivers TurnComplete before its
		// same-message UsageMetadata still owns this turn's report; one that
		// already reported its usage before TurnComplete is done with the turn.
		turn := a.turnSeq.Add(1)
		if a.lastBilledTurn.Load() >= turn {
			a.usageTurn.Store(turn + 1)
		} else {
			a.usageTurn.Store(turn)
		}
		// Defensive: a provider that completes the turn without closing the speech segment with THINKING must not keep
		// background prompts switched off.
		a.participantAudioActive.Store(false)
		// The utterance is over, so the client is told where the segment ends.
		if a.publisher != nil {
			a.publisher.EndSegment()
		}
		// The participant speaks next, so the captured clip starts over.
		a.speech.onTurnComplete()
		// The check-in clock starts once the agent's own turn is over, so a queued playout is still heard as speech.
		a.markWaitClockTurnCompleted()
		// A turn that ends while paused must not flip the paused state back.
		a.finishSpeakingOrListen()
		// A turn that was already listening (a silent tool turn) does not change state again, so the clock is armed here too.
		a.armWaitClock()
		// A tool call closes its own silent turn: counting it would fire the
		// anchor on action turns that produced no speech.
		if a.toolTurn.Swap(false) {
			return
		}
		if inject, anchor := a.guard.OnTurnComplete(); inject {
			if err := a.sendContextText("topic_anchor", anchor); err != nil {
				a.logger.WithError(err).Debug("ai agent: failed to inject the topic anchor")
			}
		}

	case insights.RealtimeEventToolCall:
		// The segment stays open: the sentence announcing the tool may still be playing out, and
		// a provider can keep streaming filler audio after the call. Only a completed turn closes a segment.
		// The answer of this turn is a tool call, not speech.
		a.toolTurn.Store(true)
		a.handleToolCall(session, ev)

	case insights.RealtimeEventGoAway:
		a.logger.Info("ai agent: provider will close the session, redialling")
		a.handleGoAway()

	case insights.RealtimeEventUsage:
		a.recordUsage(ev)

	case insights.RealtimeEventError:
		if ev.Err != nil {
			a.logger.WithError(ev.Err).Error("ai agent: session error")
		}
		// Never stop from a loop goroutine: Stop waits for the loops to finish.
		go a.Stop("error")
	}
}

const (
	// maxConsecutiveRedials bounds how often a flapping provider may close a
	// fresh session before the agent gives up.
	maxConsecutiveRedials = 5
	// aiAgentRedialBackoffStep is multiplied by the redial count for the wait
	// before redialling again.
	aiAgentRedialBackoffStep = 500 * time.Millisecond
	// aiAgentHealthySessionUptime is how long a session must stay up before the
	// redial budget counts as recovered.
	aiAgentHealthySessionUptime = 30 * time.Second
)

// handleGoAway redials the provider session, backing off while the provider keeps
// closing fresh sessions and giving up once the budget is spent.
func (a *AIAgent) handleGoAway() {
	a.redialMu.Lock()
	if !a.sessionOpenedAt.IsZero() && time.Since(a.sessionOpenedAt) > aiAgentHealthySessionUptime {
		a.consecutiveRedials = 0
	}
	a.consecutiveRedials++
	count := a.consecutiveRedials
	a.redialMu.Unlock()

	if count > maxConsecutiveRedials {
		a.logger.WithField("redials", count-1).Warn("ai agent: the provider keeps closing the session, giving up")
		// Never stop from a loop goroutine: Stop waits for the loops to finish.
		go a.Stop("redial_limit")
		return
	}

	var delay time.Duration
	if count > 1 {
		delay = time.Duration(count-1) * aiAgentRedialBackoffStep
	}
	go func() {
		if delay > 0 {
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-a.ctx.Done():
				return
			case <-timer.C:
			}
		}
		a.redial()
	}()
}

// markProviderHealthy clears the redial budget: the session delivered audio or
// text, so the provider is working again.
func (a *AIAgent) markProviderHealthy() {
	a.redialMu.Lock()
	a.consecutiveRedials = 0
	a.redialMu.Unlock()
}

// redial replaces a session the provider is about to close, keeping the LiveKit
// participant and the room state untouched.
func (a *AIAgent) redial() {
	if a.newSession == nil {
		return
	}
	// A session that is closing must not open a new socket, and Stop already waits for the loops.
	if a.stopping.Load() || a.ctx.Err() != nil {
		return
	}
	if budget := a.sessionBudget(); budget > 0 && time.Since(a.startedAt) >= budget {
		// Never stop from a loop goroutine: Stop waits for the loops to finish.
		go a.Stop("budget")
		return
	}

	a.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_RECONNECTING, "goaway")
	session, err := a.newSession(a.ctx)
	if err != nil {
		a.logger.WithError(err).Error("ai agent: redial failed")
		// Never stop from a loop goroutine: Stop waits for the loops to finish.
		go a.Stop("error")
		return
	}

	// Stop nils the session before it closes it, so installing here after a stop
	// started would leak the freshly dialled socket.
	a.sessionMu.Lock()
	if a.stopping.Load() || a.ctx.Err() != nil {
		a.sessionMu.Unlock()
		if err := session.Close(); err != nil {
			a.logger.WithError(err).Debug("ai agent: failed to close the redialled session")
		}
		return
	}
	old := a.session
	a.session = session
	a.wg.Add(1)
	a.sessionMu.Unlock()

	// A new provider session starts with its own prompt baseline, so a prompt
	// count from the old socket cannot look like a compression drop.
	a.resetSessionStateAnchor()

	// The abort above returns before this point: a redial that lost the race with
	// Stop must not retire the running loop or install the abandoned session.
	a.loopMu.Lock()
	oldLoop := a.loop
	loop := a.trackLoop(session)
	a.loopMu.Unlock()

	a.redialMu.Lock()
	a.sessionOpenedAt = time.Now()
	a.redialMu.Unlock()

	if old != nil {
		if err := old.Close(); err != nil {
			a.logger.WithError(err).Debug("ai agent: failed to close the replaced session")
		}
	}
	if old != nil && oldLoop != nil {
		// The retired loop must finish before its final usage is drained, so
		// the two never persist the telemetry at the same time.
		<-oldLoop.done
	}
	a.drainRetiredSessionUsage(old)

	go func() {
		defer a.wg.Done()
		a.readEventLoop(loop)
	}()

	// The dialled session resends the same envelope, so the cost log repeats it.
	a.logStaticEnvelope()

	// The participant keeps talking after the provider reconnected, so the new
	// socket opens with the conversation so far. The system instruction is left
	// untouched, so its cached prefix and the tools still hit the cache.
	if handoff := a.buildReconnectHandoff(); handoff != "" {
		a.noteGenerationTrigger("reconnect")
		a.logContextInjected("reconnect_handoff", len(handoff), false, 0)
		if err := session.SendContextText("user", handoff, false); err != nil {
			a.logger.WithError(err).Debug("ai agent: failed to inject the reconnect handoff")
		} else if guide := a.knowledgeSourceGuide(a.ctx); guide != "" {
			// The handoff carried the current guide, so a later completion check must not send it again.
			a.knowledgeGuideMu.Lock()
			a.lastDeliveredGuide = guide
			a.knowledgeGuideMu.Unlock()
		}
	}

	a.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	a.logger.Info("ai agent: redialled the provider session")
}

// trackLoop installs loop as the current event loop and retires the previous one.
// The caller must hold loopMu.
func (a *AIAgent) trackLoop(session insights.RealtimeSession) *aiAgentLoop {
	loop := &aiAgentLoop{session: session, events: session.Events(), stop: make(chan struct{}), done: make(chan struct{})}
	if a.loop != nil {
		close(a.loop.stop)
	}
	a.loop = loop
	return loop
}

// drainRetiredSessionUsage records the usage events an xAI session emitted
// after its event loop stopped, e.g. the final report of Close. Only usage is
// read: a retired session's tool calls and transcripts are never processed.
func (a *AIAgent) drainRetiredSessionUsage(session insights.RealtimeSession) {
	if session == nil || a.providerType != insights.ProviderXAI {
		return
	}
	events := session.Events()
	for {
		select {
		case ev, ok := <-events:
			if !ok {
				return
			}
			if ev.Type == insights.RealtimeEventUsage {
				a.recordUsage(ev)
			}
		default:
			return
		}
	}
}

func (a *AIAgent) currentSession() insights.RealtimeSession {
	a.sessionMu.RLock()
	defer a.sessionMu.RUnlock()
	return a.session
}

func (a *AIAgent) sendContextText(source, text string) error {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	session := a.currentSession()
	if session == nil {
		return errors.New("ai agent: no active session")
	}
	a.logContextInjected(source, len(text), false, 0)
	return session.SendContextText("user", text, false)
}

func (a *AIAgent) sessionBudget() time.Duration {
	seconds := a.features.GetMaxSessionSeconds()
	if seconds == 0 {
		return 0
	}
	return time.Duration(seconds) * time.Second
}

// aiAgentAudioTask forwards a participant's transcoded PCM into the agent's
// bounded input queue. It is the insights.Task the RoomAgent pipelines run.
type aiAgentAudioTask struct {
	sink func(userID string, sample mediasdk.PCM16Sample)
}

func (t *aiAgentAudioTask) RunAudioStream(ctx context.Context, stream <-chan mediasdk.PCM16Sample, muted <-chan bool, _ uint64, _, userId string, _ []byte) error {
	var isMuted bool
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case state, ok := <-muted:
			if !ok {
				muted = nil
				continue
			}
			isMuted = state
		case sample, ok := <-stream:
			if !ok {
				return nil
			}
			if !isMuted && t.sink != nil {
				t.sink(userId, sample)
			}
		}
	}
}

func (t *aiAgentAudioTask) RunStateless(context.Context, []byte) (interface{}, error) {
	return nil, errors.New("ai agent: stateless tasks are not supported")
}

// pcm16SampleToBytes renders 16-bit mono samples as little-endian PCM bytes.
func pcm16SampleToBytes(sample mediasdk.PCM16Sample) []byte {
	out := make([]byte, len(sample)*2)
	for i, v := range sample {
		out[i*2] = byte(v)
		out[i*2+1] = byte(uint16(v) >> 8)
	}
	return out
}
