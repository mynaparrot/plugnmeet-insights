package xai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
)

const (
	// reportOffTopicTool is the silent sentinel the agent calls before refusing
	// an off-topic request.
	reportOffTopicTool = "report_off_topic_attempt"
)

var (
	errRealtimeSessionClosed = errors.New("xai: realtime session is closed")

	// Keepalive for the realtime socket; variables so tests can shorten them.
	realtimePingInterval = 20 * time.Second
	realtimeReadWindow   = 60 * time.Second
	realtimeWriteTimeout = 10 * time.Second

	// usageReportInterval is the period of the connected-session duration
	// reports; a variable so tests can shorten it.
	usageReportInterval = 30 * time.Second
)

var (
	_ insights.RealtimeSession      = (*realtimeSession)(nil)
	_ insights.ToolResultResumption = (*realtimeSession)(nil)
)

// realtimeSession implements insights.RealtimeSession on a Grok Speech to
// Speech socket. xAI reports no usage telemetry, so the session reports its own
// connected duration instead.
type realtimeSession struct {
	conn   realtimeConn
	logger *logrus.Entry

	events chan insights.RealtimeEvent
	done   chan struct{}

	// usageMu guards the connected-duration and text-item accounting, so the
	// periodic report and the final one at teardown never count the same usage
	// twice.
	usageMu           sync.Mutex
	now               func() time.Time
	startedAt         time.Time
	reportedMillis    uint64
	textItems         uint64
	reportedTextItems uint64

	// toolMu guards the tool call bookkeeping, which the read loop and the
	// caller's goroutines both touch.
	toolMu sync.Mutex
	// queuedToolCalls holds the calls of a response that did not report its done
	// event yet. Only the read loop touches it.
	queuedToolCalls []insights.RealtimeEvent
	// pendingToolCalls holds the call ids that still miss a function_call_output.
	pendingToolCalls map[string]struct{}
	// resumedCalls reports per answered call whether its result resumed the conversation.
	resumedCalls map[string]bool
	// deferredEvents holds context that arrived while a response or a tool batch
	// was active; it goes out at the next legal lifecycle point.
	deferredEvents []outbound
	// deferredPassiveEvents holds context that must not force a turn: it waits
	// while the model answers or waits on a tool, and goes out silently after.
	deferredPassiveEvents []outbound
	// responseActive reports whether the server is still working on a response:
	// response.create is rejected until it reports response.done.
	responseActive bool
	// currentResponseNarrated reports whether the running response spoke yet, so
	// a write tool it called reads as already explained.
	currentResponseNarrated bool
	// batchNarrated is the narration of the response whose tool calls are pending.
	batchNarrated bool
	// batchHadError reports whether one of the pending calls failed.
	batchHadError bool
	// batchHasReadOnly, batchHasBookkeeping, batchHasOffTopic and
	// batchHasVisibleAction classify the calls of the pending batch, which
	// decide whether their results resume.
	batchHasReadOnly      bool
	batchHasBookkeeping   bool
	batchHasOffTopic      bool
	batchHasVisibleAction bool

	// emitMu guards eventsClosed, so a send can never race with the close.
	emitMu       sync.Mutex
	eventsClosed bool

	// sendMu serialises writes: the websocket accepts one writer at a time.
	sendMu sync.Mutex
	// terminalOnce guards the single terminal event of a failed or expired
	// socket, so the read loop, keepalive and max duration cannot report it
	// twice.
	terminalOnce sync.Once
	closeOnce    sync.Once
	wg           sync.WaitGroup
}

func newRealtimeSession(conn realtimeConn, logger *logrus.Entry) *realtimeSession {
	now := time.Now
	s := &realtimeSession{
		conn:             conn,
		logger:           logger,
		events:           make(chan insights.RealtimeEvent, realtimeEventBuffer),
		done:             make(chan struct{}),
		now:              now,
		startedAt:        now(),
		pendingToolCalls: make(map[string]struct{}),
		resumedCalls:     make(map[string]bool),
	}
	// Every pong (reply to our ping) extends the read window, so an idle but
	// healthy socket is not mistaken for a dead one.
	conn.SetPongHandler(func(string) error {
		return conn.SetReadDeadline(time.Now().Add(realtimeReadWindow))
	})
	s.refreshReadDeadline()
	return s
}

func (s *realtimeSession) Events() <-chan insights.RealtimeEvent {
	return s.events
}

// SendAudio forwards 16 kHz input audio as configured in the session; the
// session requests no other input rate.
func (s *realtimeSession) SendAudio(pcm16kMono []byte) error {
	if len(pcm16kMono) == 0 {
		return nil
	}
	return s.send(audioAppendEvent(pcm16kMono))
}

// SendImage reports the unsupported image input explicitly, so the caller keeps
// its scene-text fallback.
func (s *realtimeSession) SendImage(mimeType string, data []byte, caption string) error {
	if len(data) == 0 {
		return nil
	}
	return ErrImageNotSupported
}

func (s *realtimeSession) SendContextText(role, text string, triggerResponse bool) error {
	if text == "" {
		return nil
	}

	messageRole := "user"
	if !triggerResponse || role == "system" || role == "developer" {
		// Context the model must not mistake for participant speech.
		messageRole = "system"
	}
	item := textItemEvent(messageRole, text)

	if !triggerResponse {
		// A passive context, such as a knowledge guide that finished warming up,
		// must never cut into the turn the model is composing.
		return s.dispatchPassive(item)
	}

	return s.dispatch(item, responseCreateEvent())
}

func (s *realtimeSession) SendToolResult(callID, toolName, resultJSON string, isError bool) error {
	s.toolMu.Lock()
	_, pending := s.pendingToolCalls[callID]
	if !pending {
		// The call is stale: its response failed or the turn was already
		// answered, so a late output would resume a finished turn.
		s.toolMu.Unlock()
		s.logger.WithFields(logrus.Fields{
			"callId": callID,
			"tool":   toolName,
		}).Warn("xai realtime: skipping tool result for a call that is not pending")
		return nil
	}
	item := toolOutputEvent(callID, formatRealtimeToolOutputJSON(toolName, resultJSON, isError))
	delete(s.pendingToolCalls, callID)
	// A response that asked for several tools still waits for the others: one
	// response.create sent now is rejected with an incomplete batch.
	settled := len(s.pendingToolCalls) == 0
	pendingRemaining := len(s.pendingToolCalls)
	if isError {
		s.batchHadError = true
	}
	s.trackBatchCall(toolName)
	needsFollowUp := s.needsFollowUp()
	if settled {
		// The batch is over: a later result for an unknown call must not inherit
		// its narration or its classifications.
		s.resetBatch()
	}

	if s.responseActive {
		// The server still works on a response, so the batch waits for its
		// response.done before the outputs and the one continuation go out.
		if settled && (needsFollowUp || deferredTriggersResponse(s.deferredEvents)) {
			// Passive context queued before this result precedes the output that
			// resumes or joins its turn.
			s.deferredEvents = append(s.deferredEvents, s.deferredPassiveEvents...)
			s.deferredPassiveEvents = nil
		}
		s.queueDeferred(item)
		if settled && needsFollowUp {
			s.queueDeferred(responseCreateEvent())
		}
		s.toolMu.Unlock()

		s.logger.WithFields(logrus.Fields{
			"callId":           callID,
			"tool":             toolName,
			"isError":          isError,
			"settled":          settled,
			"pendingRemaining": pendingRemaining,
			"followUpNeeded":   needsFollowUp,
		}).Debug("xai realtime: tool result deferred until the running response is done")
		// The follow-up response starts only once the running one is done, so
		// this result cannot claim the generation that is still being billed.
		s.recordToolResultResumed(callID, false)
		return nil
	}

	var deferred, passive, queued []outbound
	triggered := false
	if settled {
		deferred = s.deferredEvents
		s.deferredEvents = nil
		triggered = deferredTriggersResponse(deferred)
		if needsFollowUp || triggered {
			// Passive context queued before this result precedes the output that
			// resumes or joins its turn.
			queued = s.deferredPassiveEvents
			s.deferredPassiveEvents = nil
		} else {
			// Nothing resumes the conversation, so the context held back during
			// the tool call goes out silently after the output and the turn
			// closes here.
			passive = s.deferredPassiveEvents
			s.deferredPassiveEvents = nil
		}
	}
	s.toolMu.Unlock()

	followUp := settled && needsFollowUp && !triggered
	// Only a call this session was waiting on closes the turn; a stale result
	// must not report the turn as complete a second time.
	settledSilently := pending && settled && !needsFollowUp && !triggered
	s.logger.WithFields(logrus.Fields{
		"callId":           callID,
		"tool":             toolName,
		"isError":          isError,
		"settled":          settled,
		"pendingRemaining": pendingRemaining,
		"deferredFlushed":  len(deferred),
		"passiveFlushed":   len(passive),
		"followUpResponse": followUp,
	}).Debug("xai realtime: sending tool result")

	events := make([]outbound, 0, 3+len(queued)+len(deferred)+len(passive))
	events = append(events, queued...)
	events = append(events, item)
	events = append(events, deferred...)
	events = append(events, passive...)
	if followUp {
		events = append(events, responseCreateEvent())
	}

	err := s.send(events...)
	// A deferred context append or the response.create above both ask the model
	// to answer; a silent settle does not.
	s.recordToolResultResumed(callID, err == nil && (followUp || triggered))
	if err != nil {
		return err
	}
	if settledSilently {
		// A response that called a function is never reported as a finished
		// turn, so the silent settle closes it here.
		s.emit(insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete})
	}
	return nil
}

// recordToolResultResumed remembers, per call, whether the result resumed the
// conversation so the caller can label the generation it bills.
func (s *realtimeSession) recordToolResultResumed(callID string, resumed bool) {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	if s.resumedCalls == nil {
		s.resumedCalls = make(map[string]bool)
	}
	s.resumedCalls[callID] = resumed
}

// TakeToolResultResumed reports whether the result of callID resumed generation.
func (s *realtimeSession) TakeToolResultResumed(callID string) bool {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	resumed := s.resumedCalls[callID]
	delete(s.resumedCalls, callID)
	return resumed
}

// resetBatch clears the classification of the finished batch, so a late result
// or an unknown call cannot inherit it.
// toolMu must be held.
func (s *realtimeSession) resetBatch() {
	s.batchNarrated = false
	s.batchHadError = false
	s.batchHasReadOnly = false
	s.batchHasBookkeeping = false
	s.batchHasOffTopic = false
	s.batchHasVisibleAction = false
}

// trackBatchCall records how one answered call affects the follow-up decision.
// The categories are exclusive: a result that only reads state, only stores
// progress, is the off-topic sentinel, changes nothing, or is the visible
// action of its turn.
func (s *realtimeSession) trackBatchCall(toolName string) {
	switch {
	case insights.IsReadOnlyTool(toolName):
		s.batchHasReadOnly = true
	case insights.IsBookkeepingTool(toolName):
		s.batchHasBookkeeping = true
	case toolName == reportOffTopicTool:
		s.batchHasOffTopic = true
	case insights.IsVisibleActionTool(toolName):
		s.batchHasVisibleAction = true
	}
}

// isWaitClockCancel reports whether the call cleared the wait clock for a
// finished task.
func isWaitClockCancel(toolName, argsJSON string) bool {
	if toolName != "manage_user_wait_clock" {
		return false
	}
	var args struct {
		Action string `json:"action"`
	}
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return false
	}
	return strings.EqualFold(strings.TrimSpace(args.Action), "cancel")
}

// needsFollowUp reports whether the settled batch still needs the model to
// speak: it does after a failure, a read result, or a turn that only saved
// progress, and for a silent turn that still has to explain a visible action or
// the off-topic sentinel.
// toolMu must be held.
func (s *realtimeSession) needsFollowUp() bool {
	soloProgress := s.batchHasBookkeeping && !s.batchHasVisibleAction
	unnarratedResult := !s.batchNarrated && (s.batchHasVisibleAction || s.batchHasOffTopic)
	return s.batchHadError || s.batchHasReadOnly || soloProgress || unnarratedResult
}

// deferredTriggersResponse reports whether the batch already asks the model to
// answer: a second response.create would collide with the one it starts.
func deferredTriggersResponse(events []outbound) bool {
	for _, ev := range events {
		if ev.event["type"] == "response.create" {
			return true
		}
	}
	return false
}

// Interrupt asks the server to cancel the running response. Grok supports
// response.cancel; OpenAI's output_audio_buffer.clear is not part of its API.
func (s *realtimeSession) Interrupt() error {
	return s.send(outbound{event: map[string]any{"type": "response.cancel"}})
}

func (s *realtimeSession) Close() error {
	err := s.shutdown()
	s.wg.Wait()
	return err
}

// dispatch sends context now, or holds it back while a tool call still misses
// its function_call_output or a response is still running: a response.create in
// between would be rejected.
func (s *realtimeSession) dispatch(events ...outbound) error {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	if len(s.pendingToolCalls) > 0 || s.responseActive {
		s.queueDeferred(events...)
		return nil
	}
	return s.send(events...)
}

// queueDeferred appends a batch to the deferred queue, keeping at most one
// response.create and always as its last entry: the continuation must follow
// every queued item and tool output. toolMu must be held.
func (s *realtimeSession) queueDeferred(events ...outbound) {
	triggered := deferredTriggersResponse(s.deferredEvents) || deferredTriggersResponse(events)
	pending := withoutResponseCreate(s.deferredEvents)
	pending = append(pending, withoutResponseCreate(events)...)
	if triggered {
		pending = append(pending, responseCreateEvent())
	}
	s.deferredEvents = pending
}

// withoutResponseCreate drops the response.create events of one batch.
func withoutResponseCreate(events []outbound) []outbound {
	filtered := make([]outbound, 0, len(events))
	for _, ev := range events {
		if ev.event["type"] == "response.create" {
			continue
		}
		filtered = append(filtered, ev)
	}
	return filtered
}

// dispatchPassive sends context that must not force a turn, or holds it back
// while the model answers or waits on a tool. It is never released together
// with a response.create.
func (s *realtimeSession) dispatchPassive(item outbound) error {
	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	if len(s.pendingToolCalls) > 0 || s.responseActive {
		s.deferredPassiveEvents = append(s.deferredPassiveEvents, item)
		return nil
	}
	return s.send(item)
}

// completeResponse registers every tool call of the finished response and hands
// them to the caller. The whole set is registered before the first call is
// emitted, so a fast tool can never resume the conversation while a sibling
// call of the same response is still unanswered. Context queued while the
// response ran is released only when no tool output is missing anymore.
func (s *realtimeSession) completeResponse(status string) (calls []insights.RealtimeEvent, deferred []outbound) {
	calls = s.queuedToolCalls
	s.queuedToolCalls = nil

	s.toolMu.Lock()
	defer s.toolMu.Unlock()

	s.responseActive = false
	// This response is the batch its tool results belong to.
	narrated := s.currentResponseNarrated
	s.currentResponseNarrated = false
	s.resetBatch()

	if strings.EqualFold(strings.TrimSpace(status), responseStatusFailed) || responseAbandoned(status) {
		// A failed, cancelled or incomplete response abandons its tool turn: its
		// calls must never run, and waiting for their outputs would block every
		// later turn. The deferred context goes with it, so it cannot resume a
		// turn that is over.
		s.pendingToolCalls = make(map[string]struct{})
		s.deferredEvents = nil
		s.deferredPassiveEvents = nil
		return nil, nil
	}

	s.pendingToolCalls = make(map[string]struct{}, len(calls))
	for _, call := range calls {
		if call.CallID != "" {
			s.pendingToolCalls[call.CallID] = struct{}{}
		}
	}
	if len(s.pendingToolCalls) > 0 {
		// Only a response whose calls are pending owns a batch: the narration
		// and the call categories are read when its results settle.
		s.batchNarrated = narrated
		for _, call := range calls {
			s.trackBatchCall(call.ToolName)
			// Cancelling the old wait after praising a finished task is
			// bookkeeping: the result may still lead into the next step.
			if isWaitClockCancel(call.ToolName, call.ArgsJSON) {
				s.batchHasBookkeeping = true
			}
		}
		// The queue keeps waiting for the last function_call_output.
		return calls, nil
	}

	deferred = s.deferredEvents
	s.deferredEvents = nil
	if !deferredTriggersResponse(deferred) {
		// No new response is starting, so nothing is left to talk over: the
		// passive context can go out silently.
		deferred = append(deferred, s.deferredPassiveEvents...)
		s.deferredPassiveEvents = nil
	}
	return calls, deferred
}

func (s *realtimeSession) send(events ...outbound) error {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.isClosed() {
		return errRealtimeSessionClosed
	}

	for _, ev := range events {
		_ = s.conn.SetWriteDeadline(time.Now().Add(realtimeWriteTimeout))
		if err := s.conn.WriteJSON(ev.event); err != nil {
			return fmt.Errorf("xai: failed to send realtime event: %w", err)
		}
		if ev.countItem {
			s.usageMu.Lock()
			s.textItems++
			s.usageMu.Unlock()
		}
	}
	return nil
}

// writePing sends one keepalive ping with a write deadline, serialised with the
// JSON writes. It never writes after the session closed.
func (s *realtimeSession) writePing() error {
	s.sendMu.Lock()
	defer s.sendMu.Unlock()

	if s.isClosed() {
		return errRealtimeSessionClosed
	}
	deadline := time.Now().Add(realtimeWriteTimeout)
	_ = s.conn.SetWriteDeadline(deadline)
	return s.conn.WriteControl(websocket.PingMessage, nil, deadline)
}

// refreshReadDeadline extends the read window: any traffic of the peer proves
// the connection alive.
func (s *realtimeSession) refreshReadDeadline() {
	_ = s.conn.SetReadDeadline(time.Now().Add(realtimeReadWindow))
}

// isReadTimeout reports whether a read error is the deadline of a silent
// socket rather than another connection failure.
func isReadTimeout(err error) bool {
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	return errors.Is(err, os.ErrDeadlineExceeded)
}

// failConnection publishes the one terminal event of a gone socket and closes
// it, so the read loop unblocks and the agent redials. An intentional Close or
// context cancellation has already closed done and reports nothing; whichever
// of the read loop, keepalive or max duration notices the failure first owns
// the event.
func (s *realtimeSession) failConnection(ev insights.RealtimeEvent) {
	s.terminalOnce.Do(func() {
		if s.isClosed() {
			return
		}
		s.emit(ev)
	})
	_ = s.shutdown()
}

func (s *realtimeSession) isClosed() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

// shutdown closes the socket exactly once. The read loop owns the events
// channel and closes it when it returns, so Close() waits for it.
func (s *realtimeSession) shutdown() error {
	var err error
	s.closeOnce.Do(func() {
		close(s.done)
		err = s.conn.Close()
	})
	return err
}

// emit publishes one event. The close and the send share emitMu, so a goroutine
// that fires during shutdown can never write to a closed channel. The socket is
// tried first so the final usage report still reaches a caller that stopped
// reading only when done was closed.
func (s *realtimeSession) emit(ev insights.RealtimeEvent) bool {
	s.emitMu.Lock()
	defer s.emitMu.Unlock()

	if s.eventsClosed {
		return false
	}

	select {
	case s.events <- ev:
		return true
	default:
	}

	select {
	case s.events <- ev:
		return true
	case <-s.done:
		return false
	}
}

// closeEvents ends the event stream. It shares emitMu with emit, so it cannot
// run concurrently with a send.
func (s *realtimeSession) closeEvents() {
	s.emitMu.Lock()
	defer s.emitMu.Unlock()

	if s.eventsClosed {
		return
	}
	s.eventsClosed = true
	close(s.events)
}

func (s *realtimeSession) readLoop() {
	defer s.wg.Done()
	defer s.closeEvents()
	defer s.reportSessionUsage()
	defer func() {
		if err := s.shutdown(); err != nil {
			s.logger.WithError(err).Debug("xai realtime: session close returned an error")
		}
	}()

	for {
		s.refreshReadDeadline()

		var msg serverEvent
		if err := s.conn.ReadJSON(&msg); err != nil {
			if s.isClosed() {
				return
			}
			if isReadTimeout(err) {
				s.logger.WithError(err).Warn("xai realtime: socket read timed out")
				s.failConnection(insights.RealtimeEvent{
					Type: insights.RealtimeEventGoAway,
					Text: "xai realtime socket read timed out",
				})
				return
			}
			s.failConnection(insights.RealtimeEvent{Type: insights.RealtimeEventError, Err: err})
			return
		}
		// Any traffic of the server proves the connection alive.
		s.refreshReadDeadline()
		if !s.handleServerMessage(&msg) {
			return
		}
	}
}

// handleServerMessage translates one server event, holds tool calls back until
// the response is done and reports whether the loop may continue.
func (s *realtimeSession) handleServerMessage(msg *serverEvent) bool {
	if msg.Type == eventError {
		s.logErrorEvent(msg)
	}

	narrated := false
	for _, ev := range translateServerEvent(msg) {
		switch ev.Type {
		case insights.RealtimeEventToolCall:
			s.queuedToolCalls = append(s.queuedToolCalls, ev)
			s.logger.WithFields(logrus.Fields{
				"callId":  ev.CallID,
				"tool":    ev.ToolName,
				"argsLen": len(ev.ArgsJSON),
			}).Debug("xai realtime: tool call queued")
			continue
		case insights.RealtimeEventAudioDelta:
			narrated = true
		case insights.RealtimeEventTranscriptAgent:
			if strings.TrimSpace(ev.Text) != "" {
				narrated = true
			}
		}
		if !s.emit(ev) {
			return false
		}
	}
	if narrated {
		// The response explained itself, so the tools it calls need no answer.
		s.toolMu.Lock()
		s.currentResponseNarrated = true
		s.toolMu.Unlock()
	}

	switch msg.Type {
	case eventSessionCreated, eventSessionUpdated:
		s.logger.WithFields(logrus.Fields{
			"event": msg.Type,
			"model": msg.Session.Model,
			"voice": msg.Session.Voice,
		}).Info("xai realtime: session ready")

	case eventResponseCreated:
		s.toolMu.Lock()
		s.responseActive = true
		s.currentResponseNarrated = false
		s.toolMu.Unlock()
		s.logger.WithField("responseId", msg.Response.ID).Debug("xai realtime: response started")

	case eventResponseDone:
		response := msg.Response
		hasToolCalls := len(s.queuedToolCalls) > 0 || responseHasFunctionCall(response)
		for _, ev := range translateResponseDone(response.Status, hasToolCalls) {
			if !s.emit(ev) {
				return false
			}
		}
		calls, deferred := s.completeResponse(response.Status)
		s.logResponseDone(response, len(calls))
		for _, call := range calls {
			if !s.emit(call) {
				return false
			}
		}
		if len(deferred) > 0 {
			// The batch carries its own response.create when it asked for an
			// answer, so none is added here.
			if err := s.send(deferred...); err != nil {
				s.logger.WithError(err).Warn("xai realtime: could not flush the context queued during the response")
			}
		}
	}
	return true
}

func (s *realtimeSession) logErrorEvent(msg *serverEvent) {
	fields := logrus.Fields{
		"code":    msg.Error.Code,
		"message": msg.Error.Message,
	}
	if isRecoverableError(msg.Error.Code, msg.Error.Message) {
		s.logger.WithFields(fields).Warn("xai realtime: ignoring recoverable error")
		return
	}
	s.logger.WithFields(fields).Warn("xai realtime: server error")
}

// logResponseDone records how a response ended. An early end is the reason a
// turn can look stuck, so it is reported together with the status.
func (s *realtimeSession) logResponseDone(response serverResponse, toolCalls int) {
	fields := logrus.Fields{
		"status":    response.Status,
		"toolCalls": toolCalls,
	}
	switch strings.ToLower(strings.TrimSpace(response.Status)) {
	case responseStatusCompleted, "":
		s.logger.WithFields(fields).Debug("xai realtime: response done")
	default:
		s.logger.WithFields(fields).Warn("xai realtime: response ended early")
	}
}

// takeUsage returns the connected milliseconds and ordinary text items not
// reported yet. Both are taken under one lock, so a periodic report and the
// final one never count the same usage twice.
func (s *realtimeSession) takeUsage() (audioMillis, textItems uint64) {
	s.usageMu.Lock()
	defer s.usageMu.Unlock()

	if elapsed := s.now().Sub(s.startedAt); elapsed > 0 {
		millis := uint64(elapsed / time.Millisecond)
		if millis > s.reportedMillis {
			audioMillis = millis - s.reportedMillis
			s.reportedMillis = millis
		}
	}
	if s.textItems > s.reportedTextItems {
		textItems = s.textItems - s.reportedTextItems
		s.reportedTextItems = s.textItems
	}
	return audioMillis, textItems
}

func (s *realtimeSession) reportedUsageMillis() uint64 {
	s.usageMu.Lock()
	defer s.usageMu.Unlock()
	return s.reportedMillis
}

func (s *realtimeSession) totalTextItems() uint64 {
	s.usageMu.Lock()
	defer s.usageMu.Unlock()
	return s.textItems
}

// reportUsage publishes the connected duration and ordinary text items not
// reported yet. xAI supplies no realtime usage telemetry, so the session
// measures them locally.
func (s *realtimeSession) reportUsage() {
	audioMillis, textItems := s.takeUsage()
	if audioMillis == 0 && textItems == 0 {
		return
	}
	s.emit(insights.RealtimeEvent{
		Type:        insights.RealtimeEventUsage,
		AudioMillis: audioMillis,
		TextItems:   textItems,
	})
}

func (s *realtimeSession) reportUsageLoop() {
	defer s.wg.Done()

	interval := usageReportInterval
	if interval <= 0 {
		return
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-s.done:
			return
		case <-ticker.C:
			s.reportUsage()
		}
	}
}

// keepAlive pings the socket on an interval, so a proxy does not drop an idle
// session and a half-open connection is detected. It stops with the session.
func (s *realtimeSession) keepAlive() {
	defer s.wg.Done()

	interval := realtimePingInterval
	if interval <= 0 {
		return
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-s.done:
			return
		case <-ticker.C:
			if err := s.writePing(); err != nil {
				if !s.isClosed() {
					s.logger.WithError(err).Warn("xai realtime: keepalive ping failed")
				}
				s.failConnection(insights.RealtimeEvent{
					Type: insights.RealtimeEventGoAway,
					Text: "xai realtime keepalive failed",
				})
				return
			}
		}
	}
}

// reportSessionUsage closes the usage accounting and records the session
// diagnostics. Both counters are reported as usage deltas; the configured
// pricing is authoritative for their cost.
func (s *realtimeSession) reportSessionUsage() {
	s.reportUsage()

	s.logger.WithFields(logrus.Fields{
		"audioMillis": s.reportedUsageMillis(),
		"textItems":   s.totalTextItems(),
	}).Info("xai realtime: session closed")
}

// supervise closes the session on context cancellation or when the configured
// maximum socket lifetime is reached. The caller is expected to re-dial.
func (s *realtimeSession) supervise(ctx context.Context, maxDuration time.Duration) {
	var maxLifetime <-chan time.Time
	if maxDuration > 0 {
		timer := time.NewTimer(maxDuration)
		defer timer.Stop()
		maxLifetime = timer.C
	}

	select {
	case <-s.done:
	case <-ctx.Done():
		_ = s.shutdown()
	case <-maxLifetime:
		s.failConnection(insights.RealtimeEvent{
			Type: insights.RealtimeEventGoAway,
			Text: "max session duration reached",
		})
	}
}
