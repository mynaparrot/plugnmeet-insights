package deepgram

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	agentapi "github.com/deepgram/deepgram-go-sdk/v3/pkg/api/agent/v1/websocket/interfaces"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
)

const (
	// voiceAgentEventBuffer bounds the events handed to the caller and
	// voiceAgentCallbackBuffer every SDK callback channel: the SDK writes from its
	// socket read loop, so a slow consumer must back up in the session only.
	voiceAgentEventBuffer    = 256
	voiceAgentCallbackBuffer = 256
	// voiceAgentUsageInterval bounds how much connection time goes unbilled when
	// the session ends between two reports.
	voiceAgentUsageInterval = 15 * time.Second

	// pendingInjectionTTL bounds how long an unmatched injection can suppress a
	// provider echo, and pendingInjectionCap bounds how many stay pending.
	pendingInjectionTTL = 30 * time.Second
	pendingInjectionCap = 64

	// reportOffTopicTool is the silent sentinel the agent calls before refusing
	// an off-topic request.
	reportOffTopicTool = "report_off_topic_attempt"
)

var (
	errVoiceAgentClosed  = errors.New("deepgram: the voice agent session is closed")
	errPassiveContext    = errors.New("deepgram: the voice agent has no passive context channel, only triggered user-message injection is supported")
	errImageNotSupported = errors.New("deepgram: the voice agent does not accept images")
)

// agentCallbacks receives the SDK callbacks through buffered channels. It
// implements the SDK's message handler interface; the callbacks this package
// does not consume return no channel, so the SDK drops them.
type agentCallbacks struct {
	binary           chan *[]byte
	welcome          chan *agentapi.WelcomeResponse
	conversation     chan *agentapi.ConversationTextResponse
	userStarted      chan *agentapi.UserStartedSpeakingResponse
	thinking         chan *agentapi.AgentThinkingResponse
	functionCall     chan *agentapi.FunctionCallRequestResponse
	callCancelled    chan *agentapi.FunctionCallCancelledResponse
	audioDone        chan *agentapi.AgentAudioDoneResponse
	settingsApplied  chan *agentapi.SettingsAppliedResponse
	injectionRefused chan *agentapi.InjectionRefusedResponse
	warning          chan *agentapi.WarningResponse
	close            chan *agentapi.CloseResponse
	err              chan *agentapi.ErrorResponse
}

func newAgentCallbacks() *agentCallbacks {
	return &agentCallbacks{
		binary:           make(chan *[]byte, voiceAgentCallbackBuffer),
		welcome:          make(chan *agentapi.WelcomeResponse, voiceAgentCallbackBuffer),
		conversation:     make(chan *agentapi.ConversationTextResponse, voiceAgentCallbackBuffer),
		userStarted:      make(chan *agentapi.UserStartedSpeakingResponse, voiceAgentCallbackBuffer),
		thinking:         make(chan *agentapi.AgentThinkingResponse, voiceAgentCallbackBuffer),
		functionCall:     make(chan *agentapi.FunctionCallRequestResponse, voiceAgentCallbackBuffer),
		callCancelled:    make(chan *agentapi.FunctionCallCancelledResponse, voiceAgentCallbackBuffer),
		audioDone:        make(chan *agentapi.AgentAudioDoneResponse, voiceAgentCallbackBuffer),
		settingsApplied:  make(chan *agentapi.SettingsAppliedResponse, voiceAgentCallbackBuffer),
		injectionRefused: make(chan *agentapi.InjectionRefusedResponse, voiceAgentCallbackBuffer),
		warning:          make(chan *agentapi.WarningResponse, voiceAgentCallbackBuffer),
		close:            make(chan *agentapi.CloseResponse, voiceAgentCallbackBuffer),
		err:              make(chan *agentapi.ErrorResponse, voiceAgentCallbackBuffer),
	}
}

func (c *agentCallbacks) GetBinary() []*chan *[]byte { return []*chan *[]byte{&c.binary} }
func (c *agentCallbacks) GetOpen() []*chan *agentapi.OpenResponse {
	return nil
}
func (c *agentCallbacks) GetWelcome() []*chan *agentapi.WelcomeResponse {
	return []*chan *agentapi.WelcomeResponse{&c.welcome}
}
func (c *agentCallbacks) GetConversationText() []*chan *agentapi.ConversationTextResponse {
	return []*chan *agentapi.ConversationTextResponse{&c.conversation}
}
func (c *agentCallbacks) GetUserStartedSpeaking() []*chan *agentapi.UserStartedSpeakingResponse {
	return []*chan *agentapi.UserStartedSpeakingResponse{&c.userStarted}
}
func (c *agentCallbacks) GetAgentThinking() []*chan *agentapi.AgentThinkingResponse {
	return []*chan *agentapi.AgentThinkingResponse{&c.thinking}
}
func (c *agentCallbacks) GetFunctionCallRequest() []*chan *agentapi.FunctionCallRequestResponse {
	return []*chan *agentapi.FunctionCallRequestResponse{&c.functionCall}
}
func (c *agentCallbacks) GetFunctionCallCancelled() []*chan *agentapi.FunctionCallCancelledResponse {
	return []*chan *agentapi.FunctionCallCancelledResponse{&c.callCancelled}
}
func (c *agentCallbacks) GetAgentStartedSpeaking() []*chan *agentapi.AgentStartedSpeakingResponse {
	return nil
}
func (c *agentCallbacks) GetAgentAudioDone() []*chan *agentapi.AgentAudioDoneResponse {
	return []*chan *agentapi.AgentAudioDoneResponse{&c.audioDone}
}
func (c *agentCallbacks) GetClose() []*chan *agentapi.CloseResponse {
	return []*chan *agentapi.CloseResponse{&c.close}
}
func (c *agentCallbacks) GetError() []*chan *agentapi.ErrorResponse {
	return []*chan *agentapi.ErrorResponse{&c.err}
}
func (c *agentCallbacks) GetUnhandled() []*chan *[]byte { return nil }
func (c *agentCallbacks) GetInjectionRefused() []*chan *agentapi.InjectionRefusedResponse {
	return []*chan *agentapi.InjectionRefusedResponse{&c.injectionRefused}
}
func (c *agentCallbacks) GetKeepAlive() []*chan *agentapi.KeepAlive { return nil }
func (c *agentCallbacks) GetSettingsApplied() []*chan *agentapi.SettingsAppliedResponse {
	return []*chan *agentapi.SettingsAppliedResponse{&c.settingsApplied}
}
func (c *agentCallbacks) GetWarning() []*chan *agentapi.WarningResponse {
	return []*chan *agentapi.WarningResponse{&c.warning}
}

// voiceAgentConn is the subset of the Deepgram agent socket used here, so a test
// drives the session without a socket.
type voiceAgentConn interface {
	WriteJSON(payload interface{}) error
	WriteBinary(data []byte) error
	Stop()
}

// pendingToolCall is one function call the agent is waiting for a result on.
type pendingToolCall struct {
	name string
	// thoughtSignature is echoed unchanged, as a Gemini-backed think provider
	// requires it to accept a function result.
	thoughtSignature string
}

// pendingInjection is one injected message whose provider echo is still
// pending. The timestamp bounds how long an unmatched echo may suppress a real
// transcript.
type pendingInjection struct {
	text   string
	sentAt time.Time
}

// toolCallState reports how a tool result relates to the call it answers.
type toolCallState int

const (
	toolCallSettled toolCallState = iota
	toolCallCancelled
	toolCallAnswered
	toolCallUnknown
)

var _ insights.RealtimeSession = (*voiceAgentSession)(nil)
var _ insights.ToolResultResumption = (*voiceAgentSession)(nil)

// voiceAgentSession implements insights.RealtimeSession on a Deepgram Voice
// Agent socket.
type voiceAgentSession struct {
	conn   voiceAgentConn
	chans  *agentCallbacks
	logger *logrus.Entry
	// diagnostics carries content-free settings shape counts at session setup.
	diagnostics logrus.Fields
	// cancel aborts the SDK context, which closes the socket from its side.
	cancel context.CancelFunc

	events chan insights.RealtimeEvent
	done   chan struct{}
	// drained is closed by the drain loop when no callback is left to read.
	drained chan struct{}

	// pendingMu guards the queue between the drain loop, which appends the
	// translated events, and the emit loop, which writes them to the caller.
	pendingMu sync.Mutex
	pending   []insights.RealtimeEvent
	ready     chan struct{}

	// toolMu guards the tool call bookkeeping, which the drain loop and the tool
	// goroutines both touch.
	toolMu sync.Mutex
	// pendingCalls holds the calls of a FunctionCallRequest that still miss their
	// FunctionCallResponse.
	pendingCalls map[string]pendingToolCall
	// cancelledCalls holds the calls the agent cancelled, whose late result must
	// neither be sent nor settle a batch.
	cancelledCalls map[string]struct{}
	// answeredCalls holds the calls that already received their response, so a
	// repeated request cannot run a mutation twice.
	answeredCalls map[string]struct{}
	// resumedCalls reports per answered call whether its result resumed the agent.
	resumedCalls map[string]bool

	// pendingInjections keeps the newest injected user messages, so the
	// provider's echo is not reported as participant speech.
	injectMu          sync.Mutex
	pendingInjections []pendingInjection

	// sendMu serialises the writes: the socket takes one writer at a time.
	sendMu    sync.Mutex
	closeOnce sync.Once
	stopOnce  sync.Once
	wg        sync.WaitGroup

	// usageMu guards the connection clock: connectedAt is when the socket opened
	// and lastUsageAt the point the reported time reached. The connection time is
	// the billing unit of the voice agent, and it is reported in deltas so it is
	// never counted twice.
	usageMu     sync.Mutex
	connectedAt time.Time
	lastUsageAt time.Time
	// sawError reports that an error was reported, so the close that follows it
	// is not mistaken for a provider-requested redial. sawProviderError narrows
	// that to a provider error, after which the secondary transport error the
	// SDK reports while the socket closes is only a diagnostic.
	sawError         bool
	sawProviderError bool
}

func newVoiceAgentSession(conn voiceAgentConn, chans *agentCallbacks, logger *logrus.Entry, cancel context.CancelFunc) *voiceAgentSession {
	return &voiceAgentSession{
		conn:           conn,
		chans:          chans,
		logger:         logger,
		cancel:         cancel,
		events:         make(chan insights.RealtimeEvent, voiceAgentEventBuffer),
		done:           make(chan struct{}),
		drained:        make(chan struct{}),
		ready:          make(chan struct{}, 1),
		pendingCalls:   make(map[string]pendingToolCall),
		cancelledCalls: make(map[string]struct{}),
		answeredCalls:  make(map[string]struct{}),
		resumedCalls:   make(map[string]bool),
		connectedAt:    time.Now(),
	}
}

func (s *voiceAgentSession) Events() <-chan insights.RealtimeEvent {
	return s.events
}

// SendAudio forwards the participant audio to the socket: the session is
// configured for 16 kHz PCM16 input, the format it arrives in.
func (s *voiceAgentSession) SendAudio(pcm16kMono []byte) error {
	if len(pcm16kMono) == 0 {
		return nil
	}

	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.isClosed() {
		return errVoiceAgentClosed
	}
	if err := s.conn.WriteBinary(pcm16kMono); err != nil {
		return fmt.Errorf("deepgram: failed to send the participant audio: %w", err)
	}
	return nil
}

// SendImage is unsupported: the voice agent has no image input. The error tells
// the caller not to drop what the snapshot carries instead of acknowledging an
// image that never reached the model.
func (s *voiceAgentSession) SendImage(mimeType string, data []byte, caption string) error {
	return errImageNotSupported
}

// SendContextText injects text into the conversation.
//
// A triggered text is injected as a user message, which the agent answers the
// way it answers typed participant input. Deepgram may echo that injection as a
// role=user ConversationText, so the pending injection is tracked to suppress
// the echo: the caller already records proactive and typed turns. A passive text
// has no counterpart: the voice agent has no passive user-context channel, and
// UpdatePrompt appends to (and caps) the session instructions, which untrusted
// workspace content must never become. The error is returned instead of
// dropping the note.
func (s *voiceAgentSession) SendContextText(role, text string, triggerResponse bool) error {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	if !triggerResponse {
		return errPassiveContext
	}
	if role = strings.TrimSpace(role); role != "" && !strings.EqualFold(role, "user") {
		return fmt.Errorf("deepgram: %q context cannot be injected, the voice agent only takes user messages", role)
	}

	s.trackInjection(text)
	return s.sendJSON(&agentapi.InjectUserMessage{
		Type:    agentapi.TypeInjectUserMessage,
		Content: text,
	})
}

func (s *voiceAgentSession) trackInjection(text string) {
	key := strings.TrimSpace(text)
	if key == "" {
		return
	}
	s.injectMu.Lock()
	defer s.injectMu.Unlock()

	now := time.Now()
	s.pruneInjectionsLocked(now)
	if len(s.pendingInjections) >= pendingInjectionCap {
		copy(s.pendingInjections, s.pendingInjections[1:])
		s.pendingInjections = s.pendingInjections[:len(s.pendingInjections)-1]
	}
	s.pendingInjections = append(s.pendingInjections, pendingInjection{text: key, sentAt: now})
}

// consumeInjection reports whether text is the echo of a pending injection,
// consuming one occurrence. Expired entries are dropped first, so an unmatched
// injection cannot suppress a later genuine transcript.
func (s *voiceAgentSession) consumeInjection(text string) bool {
	key := strings.TrimSpace(text)
	if key == "" {
		return false
	}
	s.injectMu.Lock()
	defer s.injectMu.Unlock()

	s.pruneInjectionsLocked(time.Now())
	for i, entry := range s.pendingInjections {
		if entry.text != key {
			continue
		}
		copy(s.pendingInjections[i:], s.pendingInjections[i+1:])
		s.pendingInjections = s.pendingInjections[:len(s.pendingInjections)-1]
		return true
	}
	return false
}

func (s *voiceAgentSession) pruneInjectionsLocked(now time.Time) {
	kept := s.pendingInjections[:0]
	for _, entry := range s.pendingInjections {
		if now.Sub(entry.sentAt) <= pendingInjectionTTL {
			kept = append(kept, entry)
		}
	}
	s.pendingInjections = kept
}

// SendToolResult answers one function call of the agent.
//
// A call the agent cancelled, or a call that was answered already, is dropped:
// the provider would either reject the response or resume a turn that is over.
// The response of the last pending call of a FunctionCallRequest resumes the
// agent, which is reported as RealtimeEventThinking because the voice agent has
// no response.create to observe.
func (s *voiceAgentSession) SendToolResult(callID, toolName, resultJSON string, isError bool) error {
	if strings.TrimSpace(callID) == "" {
		return errors.New("deepgram: the tool result requires a call id")
	}

	call, settled, state := s.settleToolCall(callID)
	switch state {
	case toolCallCancelled:
		s.logger.WithFields(logrus.Fields{
			"callId": callID,
			"tool":   toolName,
		}).Warn("deepgram voice agent: dropping the result of a call the agent cancelled")
		s.recordToolResultResumed(callID, false)
		return nil
	case toolCallAnswered:
		s.logger.WithFields(logrus.Fields{
			"callId": callID,
			"tool":   toolName,
		}).Warn("deepgram voice agent: dropping a second result for a call that was answered")
		s.recordToolResultResumed(callID, false)
		return nil
	case toolCallUnknown:
		s.logger.WithFields(logrus.Fields{
			"callId": callID,
			"tool":   toolName,
		}).Warn("deepgram voice agent: skipping tool result for a call that is not pending")
		s.recordToolResultResumed(callID, false)
		return nil
	}

	name := call.name
	if name == "" {
		name = toolName
	}
	if name == "" {
		s.recordToolResultResumed(callID, false)
		return errors.New("deepgram: the tool result requires a tool name")
	}

	s.logger.WithFields(logrus.Fields{
		"callId":  callID,
		"tool":    name,
		"isError": isError,
		"settled": settled,
	}).Debug("deepgram voice agent: sending tool result")

	err := s.sendJSON(&agentapi.FunctionCallResponse{
		Type:             agentapi.TypeFunctionCallResponse,
		ID:               callID,
		Name:             name,
		Content:          formatToolOutputJSON(name, resultJSON, isError),
		ThoughtSignature: call.thoughtSignature,
	})
	if err != nil {
		s.recordToolResultResumed(callID, false)
		return fmt.Errorf("deepgram: failed to send the tool result: %w", err)
	}
	s.markToolCallAnswered(callID)

	if settled {
		s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventThinking})
	}
	s.recordToolResultResumed(callID, settled)
	return nil
}

// Interrupt is a no-op: the voice agent stops speaking on its own when it hears
// the participant and reports that barge-in as UserStartedSpeaking. The caller
// drops its queued audio locally.
func (s *voiceAgentSession) Interrupt() error {
	return nil
}

func (s *voiceAgentSession) Close() error {
	s.shutdown()
	s.wg.Wait()
	return nil
}

// TakeToolResultResumed reports whether the result of callID resumed the agent.
func (s *voiceAgentSession) TakeToolResultResumed(callID string) bool {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	resumed := s.resumedCalls[callID]
	delete(s.resumedCalls, callID)
	return resumed
}

func (s *voiceAgentSession) recordToolResultResumed(callID string, resumed bool) {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	s.resumedCalls[callID] = resumed
}

// settleToolCall forgets the call one tool result answers, reports whether the
// batch of its FunctionCallRequest is complete and whether the call could be
// answered at all. Both are decided under the lock, so the result that resumes
// the agent cannot race with a sibling call that just arrived.
func (s *voiceAgentSession) settleToolCall(callID string) (pendingToolCall, bool, toolCallState) {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	if _, cancelled := s.cancelledCalls[callID]; cancelled {
		delete(s.cancelledCalls, callID)
		return pendingToolCall{}, false, toolCallCancelled
	}
	if _, answered := s.answeredCalls[callID]; answered {
		return pendingToolCall{}, false, toolCallAnswered
	}
	call, ok := s.pendingCalls[callID]
	if !ok {
		return pendingToolCall{}, false, toolCallUnknown
	}
	delete(s.pendingCalls, callID)

	return call, len(s.pendingCalls) == 0, toolCallSettled
}

// markToolCallAnswered remembers that a call reached the agent, so a repeated
// request cannot run the same mutation again.
func (s *voiceAgentSession) markToolCallAnswered(callID string) {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	s.answeredCalls[callID] = struct{}{}
}

func (s *voiceAgentSession) sendJSON(payload interface{}) error {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.isClosed() {
		return errVoiceAgentClosed
	}
	if err := s.conn.WriteJSON(payload); err != nil {
		return err
	}
	return nil
}

func (s *voiceAgentSession) isClosed() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

// shutdown closes the socket exactly once. The socket teardown reports its close
// through the callbacks, so the drain loop can flush everything that arrived
// before it.
func (s *voiceAgentSession) shutdown() {
	s.closeOnce.Do(func() {
		close(s.done)
		s.stopSocket()
	})
}

// stopSocket releases the socket and the SDK context once.
func (s *voiceAgentSession) stopSocket() {
	s.stopOnce.Do(func() {
		s.conn.Stop()
		if s.cancel != nil {
			s.cancel()
		}
	})
}

// enqueue hands one translated event to the emit loop, so the drain loop never
// waits for the caller of the session.
func (s *voiceAgentSession) enqueue(ev insights.RealtimeEvent) {
	s.pendingMu.Lock()
	s.pending = append(s.pending, ev)
	s.pendingMu.Unlock()

	select {
	case s.ready <- struct{}{}:
	default:
	}
}

func (s *voiceAgentSession) flushPending() {
	s.pendingMu.Lock()
	pending := s.pending
	s.pending = nil
	s.pendingMu.Unlock()

	for _, ev := range pending {
		if !s.emit(ev) {
			return
		}
	}
}

// emit publishes one event from the emit loop, the sole writer of the public
// channel. A closed session drops events if the buffer is full.
func (s *voiceAgentSession) emit(ev insights.RealtimeEvent) bool {
	select {
	case s.events <- ev:
		return true
	default:
	}
	select {
	case s.events <- ev:
		return true
	case <-s.done:
		select {
		case s.events <- ev:
			return true
		default:
			return false
		}
	}
}

// emitLoop writes the translated events to the caller in order and ends the
// stream once the drain loop finished.
func (s *voiceAgentSession) emitLoop() {
	defer s.wg.Done()

	for {
		select {
		case <-s.ready:
			s.flushPending()
		case <-s.drained:
			s.reportConnectionTime()
			s.flushPending()
			close(s.events)
			return
		}
	}
}

// usageLoop reports the connection time while the session runs. The voice agent
// reports no token usage, so the time the socket stayed connected is the billed
// usage; the caller stops reading events once it tears a session down, so a
// report that only went out on close would never be billed.
func (s *voiceAgentSession) usageLoop() {
	defer s.wg.Done()

	ticker := time.NewTicker(voiceAgentUsageInterval)
	defer ticker.Stop()

	for {
		select {
		case <-s.done:
			return
		case <-s.drained:
			// The session ended; the emit loop reports the remaining time.
			return
		case <-ticker.C:
			s.reportConnectionTime()
		}
	}
}

// reportConnectionTime queues the connection time since the last report.
func (s *voiceAgentSession) reportConnectionTime() {
	s.usageMu.Lock()
	if s.connectedAt.IsZero() {
		s.usageMu.Unlock()
		return
	}
	if s.lastUsageAt.IsZero() {
		s.lastUsageAt = s.connectedAt
	}
	millis := time.Since(s.lastUsageAt).Milliseconds()
	if millis <= 0 {
		s.usageMu.Unlock()
		return
	}
	s.lastUsageAt = s.lastUsageAt.Add(time.Duration(millis) * time.Millisecond)
	s.usageMu.Unlock()

	s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, AudioMillis: uint64(millis)})
}

// drainLoop is the only reader of the SDK callback channels. It waits for one
// callback and then drains everything else that is queued in translation order,
// so a burst the SDK wrote in one turn is not reordered by the random choice of
// a select.
func (s *voiceAgentSession) drainLoop() {
	defer s.wg.Done()
	defer close(s.drained)
	defer s.stopSocket()

	warnings := s.chans.warning
	for {
		select {
		case <-s.done:
			s.drainQueued()
			return
		case data := <-s.chans.binary:
			s.handleAudio(data)
		case msg := <-s.chans.welcome:
			s.handleWelcome(msg)
		case msg := <-s.chans.conversation:
			s.handleConversationText(msg)
		case <-s.chans.userStarted:
			s.handleUserStartedSpeaking()
		case <-s.chans.thinking:
			s.handleAgentThinking()
		case msg := <-s.chans.functionCall:
			s.handleFunctionCallRequest(msg)
		case msg := <-s.chans.callCancelled:
			s.handleFunctionCallCancelled(msg)
		case <-s.chans.settingsApplied:
			s.handleSettingsApplied()
		case msg := <-s.chans.injectionRefused:
			s.handleInjectionRefused(msg)
		case msg, ok := <-warnings:
			if !ok {
				warnings = nil
				break
			}
			s.handleWarning(msg)
		case <-s.chans.audioDone:
			s.handleAgentAudioDone()
		case reported := <-s.chans.err:
			s.handleError(reported)
		case <-s.chans.close:
			s.handleClose()
			return
		}
		if s.drainQueued() {
			return
		}
	}
}

// drainQueued handles the callbacks that are already queued. A participant's
// barge-in and the control callbacks (errors, tool calls) go ahead of the
// audio/transcript backlog, so a full buffer cannot delay them; AgentAudioDone
// stays last so the turn's audio and final assistant text precede its end. It
// reports that the provider closed the session.
func takeCallback[T any](ch <-chan T, handle func(T)) bool {
	select {
	case value, ok := <-ch:
		if !ok {
			return false
		}
		handle(value)
		return true
	default:
		return false
	}
}

func (s *voiceAgentSession) drainQueued() bool {
	for {
		switch {
		case takeCallback(s.chans.userStarted, func(*agentapi.UserStartedSpeakingResponse) { s.handleUserStartedSpeaking() }):
		case takeCallback(s.chans.err, s.handleError):
		case takeCallback(s.chans.functionCall, s.handleFunctionCallRequest):
		case takeCallback(s.chans.callCancelled, s.handleFunctionCallCancelled):
		case takeCallback(s.chans.binary, s.handleAudio):
		case takeCallback(s.chans.conversation, s.handleConversationText):
		case takeCallback(s.chans.thinking, func(*agentapi.AgentThinkingResponse) { s.handleAgentThinking() }):
		case takeCallback(s.chans.welcome, s.handleWelcome):
		case takeCallback(s.chans.settingsApplied, func(*agentapi.SettingsAppliedResponse) { s.handleSettingsApplied() }):
		case takeCallback(s.chans.injectionRefused, s.handleInjectionRefused):
		case takeCallback(s.chans.warning, s.handleWarning):
		case takeCallback(s.chans.audioDone, func(*agentapi.AgentAudioDoneResponse) { s.handleAgentAudioDone() }):
		case takeCallback(s.chans.close, func(*agentapi.CloseResponse) { s.handleClose() }):
			return true
		default:
			return false
		}
	}
}

func (s *voiceAgentSession) handleAudio(data *[]byte) {
	if data == nil || len(*data) == 0 {
		return
	}
	s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventAudioDelta, AudioPCM24k: *data})
}

// handleWelcome logs the request id of the session: Deepgram's management API
// reconciles a billed session by it.
func (s *voiceAgentSession) handleWelcome(msg *agentapi.WelcomeResponse) {
	if msg == nil {
		return
	}
	s.logger.WithFields(s.diagnostics).WithField("requestId", msg.RequestID).Info("deepgram voice agent: session welcomed")
}

// handleSettingsApplied records that the service accepted the settings setup.
func (s *voiceAgentSession) handleSettingsApplied() {
	s.logger.WithFields(s.diagnostics).Debug("deepgram voice agent: settings applied")
}

// handleWarning logs the service's non-fatal warnings. They are diagnostics
// only: a warning emits no event and leaves the session running.
func (s *voiceAgentSession) handleWarning(msg *agentapi.WarningResponse) {
	if msg == nil {
		return
	}
	s.logger.WithFields(s.diagnostics).WithFields(logrus.Fields{
		"code":        msg.Code,
		"description": msg.Description,
	}).Warn("deepgram voice agent: service warning")
}

// handleConversationText reports the final text of an utterance. A transcript
// can arrive after the AgentAudioDone that closed its turn, so it is emitted
// whenever it comes instead of being held back for the turn's end.
func (s *voiceAgentSession) handleConversationText(msg *agentapi.ConversationTextResponse) {
	if msg == nil || strings.TrimSpace(msg.Content) == "" {
		return
	}

	switch strings.ToLower(strings.TrimSpace(msg.Role)) {
	case "user":
		if s.consumeInjection(msg.Content) {
			s.logger.Debug("deepgram voice agent: suppressing the transcript echo of an injected user message")
			return
		}
		s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventTranscriptUser, Text: msg.Content, Final: true})
	case "assistant", "agent":
		s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventTranscriptAgent, Text: msg.Content, Final: true})
	default:
		s.logger.WithField("role", msg.Role).Debug("deepgram voice agent: ignoring conversation text of an unknown role")
	}
}

// handleUserStartedSpeaking reports the participant's speech start, which the
// voice agent treats as a barge-in well before it transcribes the words.
func (s *voiceAgentSession) handleUserStartedSpeaking() {
	s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
}

func (s *voiceAgentSession) handleAgentThinking() {
	s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventThinking})
}

// handleAgentAudioDone closes the agent's turn: AgentAudioDone is the point the
// voice agent reports the audio of a turn as complete.
func (s *voiceAgentSession) handleAgentAudioDone() {
	s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete})
	// A completed turn is the natural billing checkpoint, so a session shorter
	// than the usage interval still reports its connection time before it ends.
	s.reportConnectionTime()
}

func (s *voiceAgentSession) handleInjectionRefused(msg *agentapi.InjectionRefusedResponse) {
	message := "the injected message was refused"
	if msg != nil && strings.TrimSpace(msg.Message) != "" {
		message = msg.Message
	}
	// A refused injection ends no session: the agent keeps listening and the next
	// injection can go through.
	s.logger.WithField("message", message).Warn("deepgram voice agent: message injection refused")
}

// handleFunctionCallRequest registers the whole batch before the first call goes
// out, so a fast tool result can never settle the batch while a sibling call of
// the same request still waits for its result.
func (s *voiceAgentSession) handleFunctionCallRequest(msg *agentapi.FunctionCallRequestResponse) {
	if msg == nil {
		return
	}

	calls := msg.Functions
	if len(calls) == 0 {
		return
	}

	events := make([]insights.RealtimeEvent, 0, len(calls))
	var repeated []string
	s.toolMu.Lock()
	for _, call := range calls {
		if call.ID == "" || call.Name == "" {
			continue
		}
		if _, pending := s.pendingCalls[call.ID]; pending {
			continue
		}
		if _, answered := s.answeredCalls[call.ID]; answered {
			// The call already ran: repeating it would run the mutation twice.
			repeated = append(repeated, call.ID)
			continue
		}
		delete(s.cancelledCalls, call.ID)
		s.pendingCalls[call.ID] = pendingToolCall{name: call.Name, thoughtSignature: call.ThoughtSignature}
		events = append(events, insights.RealtimeEvent{
			Type:     insights.RealtimeEventToolCall,
			CallID:   call.ID,
			ToolName: call.Name,
			ArgsJSON: defaultArgsJSON(call.Arguments),
		})
	}
	s.toolMu.Unlock()

	for _, callID := range repeated {
		s.logger.WithField("callId", callID).Warn("deepgram voice agent: ignoring a repeated request for a call that was answered")
	}
	for _, ev := range events {
		s.logger.WithFields(logrus.Fields{
			"callId":  ev.CallID,
			"tool":    ev.ToolName,
			"argsLen": len(ev.ArgsJSON),
		}).Debug("deepgram voice agent: tool call requested")
		s.enqueue(ev)
	}
}

// handleFunctionCallCancelled drops the calls the agent no longer needs, so a
// result that finishes later is not answered.
func (s *voiceAgentSession) handleFunctionCallCancelled(msg *agentapi.FunctionCallCancelledResponse) {
	if msg == nil {
		return
	}

	for _, call := range msg.Functions {
		if call.ID == "" {
			continue
		}
		s.toolMu.Lock()
		_, pending := s.pendingCalls[call.ID]
		if pending {
			delete(s.pendingCalls, call.ID)
			s.cancelledCalls[call.ID] = struct{}{}
		}
		s.toolMu.Unlock()
		if pending {
			s.logger.WithFields(logrus.Fields{
				"callId": call.ID,
				"tool":   call.Name,
			}).Debug("deepgram voice agent: tool call cancelled")
		}
	}
}

func (s *voiceAgentSession) handleError(reported *agentapi.ErrorResponse) {
	if reported == nil {
		return
	}
	transport := isTransportErrorResponse(reported)
	if s.sawProviderError && transport {
		s.logger.WithFields(logrus.Fields{
			"code":        firstNonEmpty(reported.Code, reported.ErrCode, reported.Variant),
			"description": firstNonEmpty(reported.Description, reported.ErrMsg),
		}).Debug("deepgram voice agent: ignoring a secondary transport error after a provider error")
		return
	}
	s.sawError = true
	if !transport {
		s.sawProviderError = true
	}
	if s.isClosed() {
		return
	}
	s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventError, Err: voiceAgentError(reported)})
}

// isTransportErrorResponse reports an ErrorResponse the SDK synthesized from a
// socket failure rather than one the provider sent. The SDK sets Variant to
// the WebSocket close code (or its unknown-error sentinel) and puts the read
// operation and code in ErrMsg; provider errors carry the service's own code
// and description.
func isTransportErrorResponse(reported *agentapi.ErrorResponse) bool {
	if reported == nil {
		return false
	}
	if variant := strings.TrimSpace(reported.Variant); variant != "" {
		if variant == "unknown deepgram error" || digitsOnly(variant) {
			return true
		}
	}
	for _, code := range []string{reported.Code, reported.ErrCode} {
		if digitsOnly(strings.TrimSpace(code)) {
			return true
		}
	}
	if msg := strings.ToLower(strings.TrimSpace(reported.ErrMsg)); msg != "" {
		for _, prefix := range []string{"close ", "read ", "write ", "unknown deepgram error"} {
			if strings.HasPrefix(msg, prefix) {
				return true
			}
		}
	}
	description := strings.ToLower(strings.TrimSpace(reported.Description))
	return strings.HasPrefix(description, "websocket:") ||
		strings.HasPrefix(description, "unknown deepgram error") ||
		strings.Contains(description, "close 1005")
}

func digitsOnly(value string) bool {
	if value == "" {
		return false
	}
	for _, r := range value {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// handleClose reports a session the provider ended, which the agent answers
// with a redial. Our own close is not a redial, and an error already ended the
// session, so neither sends a go-away.
func (s *voiceAgentSession) handleClose() {
	switch {
	case s.isClosed():
		s.logger.Debug("deepgram voice agent: socket closed")
	case s.sawError:
		s.logger.Debug("deepgram voice agent: the session closed after an error")
	default:
		s.logger.Info("deepgram voice agent: the provider closed the session, the agent will redial")
		s.enqueue(insights.RealtimeEvent{Type: insights.RealtimeEventGoAway, Text: "deepgram closed the voice agent session"})
	}
}

// supervise closes the session on context cancellation or when the configured
// maximum socket lifetime is reached. The caller is expected to re-dial.
func (s *voiceAgentSession) supervise(ctx context.Context, maxDuration time.Duration) {
	var maxLifetime <-chan time.Time
	if maxDuration > 0 {
		timer := time.NewTimer(maxDuration)
		defer timer.Stop()
		maxLifetime = timer.C
	}

	select {
	case <-s.done:
	case <-ctx.Done():
		s.shutdown()
	case <-maxLifetime:
		s.enqueue(insights.RealtimeEvent{
			Type: insights.RealtimeEventGoAway,
			Text: "max session duration reached",
		})
		s.shutdown()
	}
}

func voiceAgentError(reported *agentapi.ErrorResponse) error {
	if reported == nil {
		return errors.New("deepgram voice agent: unknown error")
	}

	message := firstNonEmpty(reported.Description, reported.ErrMsg, reported.Code, reported.Type, "unknown error")
	code := firstNonEmpty(reported.Code, reported.ErrCode, reported.Variant)
	if code != "" && code != message {
		return fmt.Errorf("deepgram voice agent: %s (%s)", message, code)
	}
	return fmt.Errorf("deepgram voice agent: %s", message)
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if value = strings.TrimSpace(value); value != "" {
			return value
		}
	}
	return ""
}

// formatToolOutputJSON normalizes a tool result into the JSON text the model
// reads, adding the hint that a write tool already reached the participant:
// without it a bare {"ok":true} acknowledgement reads like "nothing happened
// yet", and the model calls the tool a second time. Read results, failures and
// the off-topic sentinel stay untouched, the sentinel's redirect_hint already
// drives the refusal.
func formatToolOutputJSON(toolName, resultJSON string, isError bool) string {
	output := formatToolResultJSON(resultJSON, isError)
	if isError || insights.IsReadOnlyTool(toolName) || toolName == reportOffTopicTool {
		return output
	}

	var payload map[string]any
	if err := json.Unmarshal([]byte(output), &payload); err != nil || payload == nil {
		return output
	}
	if _, ok := payload["status"]; ok {
		return output
	}
	payload["status"] = insights.WriteToolHint

	enriched, err := json.Marshal(payload)
	if err != nil {
		return output
	}
	return string(enriched)
}

// formatToolResultJSON normalizes a tool result into the JSON text the model
// reads: failures carry an error key, an empty success is an empty object.
func formatToolResultJSON(resultJSON string, isError bool) string {
	const fallback = `{"error":"tool call failed"}`

	if !isError {
		if strings.TrimSpace(resultJSON) == "" {
			return "{}"
		}
		return resultJSON
	}
	if strings.TrimSpace(resultJSON) == "" {
		return fallback
	}
	payload, err := json.Marshal(map[string]string{"error": resultJSON})
	if err != nil {
		return fallback
	}
	return string(payload)
}

func defaultArgsJSON(args string) string {
	if strings.TrimSpace(args) == "" {
		return "{}"
	}
	return args
}
