package deepgram

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"
	"time"

	agentapi "github.com/deepgram/deepgram-go-sdk/v3/pkg/api/agent/v1/websocket/interfaces"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
)

// fakeVoiceAgentConn records what the session writes to the socket.
type fakeVoiceAgentConn struct {
	mu       sync.Mutex
	written  []interface{}
	binary   [][]byte
	stops    int
	writeErr error
}

func (c *fakeVoiceAgentConn) WriteJSON(payload interface{}) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.writeErr != nil {
		return c.writeErr
	}
	c.written = append(c.written, payload)
	return nil
}

func (c *fakeVoiceAgentConn) WriteBinary(data []byte) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.writeErr != nil {
		return c.writeErr
	}
	c.binary = append(c.binary, append([]byte(nil), data...))
	return nil
}

func (c *fakeVoiceAgentConn) Stop() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.stops++
}

func (c *fakeVoiceAgentConn) jsonPayloads() []interface{} {
	c.mu.Lock()
	defer c.mu.Unlock()
	written := make([]interface{}, len(c.written))
	copy(written, c.written)
	return written
}

func (c *fakeVoiceAgentConn) audioChunks() [][]byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	chunks := make([][]byte, len(c.binary))
	copy(chunks, c.binary)
	return chunks
}

// syncBuffer is a log sink the drain loop and the test can use together.
type syncBuffer struct {
	mu  sync.Mutex
	buf strings.Builder
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func quietLogger() *logrus.Entry {
	logger := logrus.New()
	logger.SetOutput(io.Discard)
	return logrus.NewEntry(logger)
}

// newRunningTestSession starts a session with its loops, like the provider does.
func newRunningTestSession(t *testing.T) (*voiceAgentSession, *fakeVoiceAgentConn) {
	t.Helper()
	return newRunningTestSessionWith(t, nil)
}

func newRunningTestSessionWith(t *testing.T, configure func(*voiceAgentSession)) (*voiceAgentSession, *fakeVoiceAgentConn) {
	t.Helper()

	conn := &fakeVoiceAgentConn{}
	session := newVoiceAgentSession(conn, newAgentCallbacks(), quietLogger(), nil)
	if configure != nil {
		configure(session)
	}
	session.wg.Add(3)
	go session.drainLoop()
	go session.emitLoop()
	go session.usageLoop()
	t.Cleanup(func() {
		if err := session.Close(); err != nil {
			t.Errorf("closing the session: %v", err)
		}
	})

	return session, conn
}

func nextEvent(t *testing.T, session *voiceAgentSession) insights.RealtimeEvent {
	t.Helper()

	select {
	case ev, ok := <-session.Events():
		if !ok {
			t.Fatal("the event stream closed unexpectedly")
		}
		return ev
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for an event")
	}
	return insights.RealtimeEvent{}
}

func noEvent(t *testing.T, session *voiceAgentSession) {
	t.Helper()

	select {
	case ev, ok := <-session.Events():
		if ok {
			t.Fatalf("unexpected event: %+v", ev)
		}
	case <-time.After(50 * time.Millisecond):
	}
}

func (s *voiceAgentSession) pendingTypes() []insights.RealtimeEventType {
	s.pendingMu.Lock()
	defer s.pendingMu.Unlock()

	types := make([]insights.RealtimeEventType, 0, len(s.pending))
	for _, ev := range s.pending {
		types = append(types, ev.Type)
	}
	return types
}

func TestVoiceAgentTranslatesCallbacks(t *testing.T) {
	session, _ := newRunningTestSession(t)

	pcm := []byte{0x01, 0x02, 0x03, 0x04}
	session.chans.binary <- &pcm
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventAudioDelta || string(ev.AudioPCM24k) != string(pcm) {
		t.Fatalf("audio event = %+v, want the socket PCM as a 24 kHz delta", ev)
	}

	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: "what is the past tense of go?"}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptUser || !ev.Final || ev.Text != "what is the past tense of go?" {
		t.Fatalf("user transcript = %+v", ev)
	}

	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "It is went."}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptAgent || !ev.Final || ev.Text != "It is went." {
		t.Fatalf("agent transcript = %+v", ev)
	}

	// An empty text and an unknown role carry no turn to record.
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "   "}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "system", Content: "ignored"}
	session.chans.thinking <- &agentapi.AgentThinkingResponse{Content: "considering"}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventThinking {
		t.Fatalf("thinking event = %+v, want the dropped conversations to produce nothing", ev)
	}

	session.chans.userStarted <- &agentapi.UserStartedSpeakingResponse{}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventInterrupted {
		t.Fatalf("barge-in event = %+v", ev)
	}

	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("turn complete event = %+v", ev)
	}
}

// The SDK writes a turn's audio, its transcript and AgentAudioDone into three
// different callback channels, so the drain must not let the random choice of a
// select deliver the end of the turn before its own audio.
func TestVoiceAgentDrainKeepsTurnCompletionLast(t *testing.T) {
	session := newVoiceAgentSession(&fakeVoiceAgentConn{}, newAgentCallbacks(), quietLogger(), nil)

	pcm := []byte{0x01, 0x02}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "done"}
	session.chans.binary <- &pcm

	if closed := session.drainQueued(); closed {
		t.Fatal("no close was queued")
	}

	want := []insights.RealtimeEventType{
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventTranscriptAgent,
		insights.RealtimeEventTurnComplete,
	}
	got := session.pendingTypes()
	if len(got) != len(want) {
		t.Fatalf("events = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("events = %v, want %v", got, want)
		}
	}
}

// A full audio/transcript buffer must not delay a barge-in or control handling,
// while AgentAudioDone still closes the turn after its audio and final text.
func TestVoiceAgentDrainPrioritizesInterruptionAndControl(t *testing.T) {
	session := newVoiceAgentSession(&fakeVoiceAgentConn{}, newAgentCallbacks(), quietLogger(), nil)
	session.connectedAt = time.Time{}

	firstPCM := []byte{0x01, 0x02}
	secondPCM := []byte{0x03, 0x04}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "done"}
	session.chans.binary <- &firstPCM
	session.chans.binary <- &secondPCM
	session.chans.functionCall <- &agentapi.FunctionCallRequestResponse{Functions: []agentapi.FunctionCall{
		{ID: "call-1", Name: "notepad_read"},
	}}
	session.chans.err <- &agentapi.ErrorResponse{Description: "boom"}
	session.chans.userStarted <- &agentapi.UserStartedSpeakingResponse{}

	if closed := session.drainQueued(); closed {
		t.Fatal("no close was queued")
	}

	want := []insights.RealtimeEventType{
		insights.RealtimeEventInterrupted,
		insights.RealtimeEventError,
		insights.RealtimeEventToolCall,
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventTranscriptAgent,
		insights.RealtimeEventTurnComplete,
	}
	got := session.pendingTypes()
	if len(got) != len(want) {
		t.Fatalf("events = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("events = %v, want %v", got, want)
		}
	}
}

func TestVoiceAgentToolBatchAnswersAndResumesOnTheLastResult(t *testing.T) {
	session, conn := newRunningTestSession(t)

	session.chans.functionCall <- &agentapi.FunctionCallRequestResponse{Functions: []agentapi.FunctionCall{
		{ID: "call-1", Name: "notepad_read", Arguments: `{"id":"notes"}`},
		{ID: "call-2", Name: "whiteboard_write_content", Arguments: "", ThoughtSignature: "sig-1"},
	}}

	first, second := nextEvent(t, session), nextEvent(t, session)
	if first.Type != insights.RealtimeEventToolCall || first.CallID != "call-1" || first.ToolName != "notepad_read" || first.ArgsJSON != `{"id":"notes"}` {
		t.Fatalf("first tool call = %+v", first)
	}
	if second.Type != insights.RealtimeEventToolCall || second.CallID != "call-2" || second.ArgsJSON != "{}" {
		t.Fatalf("second tool call = %+v, want its empty arguments as an object", second)
	}

	if err := session.SendToolResult("call-1", "notepad_read", `{"notes":"hi"}`, false); err != nil {
		t.Fatalf("first tool result: %v", err)
	}
	written := conn.jsonPayloads()
	if len(written) != 1 {
		t.Fatalf("writes = %d, want the first response", len(written))
	}
	response, ok := written[0].(*agentapi.FunctionCallResponse)
	if !ok {
		t.Fatalf("write = %T, want a FunctionCallResponse", written[0])
	}
	if response.Type != agentapi.TypeFunctionCallResponse || response.ID != "call-1" || response.Name != "notepad_read" || response.Content != `{"notes":"hi"}` {
		t.Fatalf("first response = %+v", response)
	}
	if session.TakeToolResultResumed("call-1") {
		t.Fatal("a batch that still waits for a sibling must not resume the agent")
	}
	noEvent(t, session)

	if err := session.SendToolResult("call-2", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("second tool result: %v", err)
	}
	written = conn.jsonPayloads()
	if len(written) != 2 {
		t.Fatalf("writes = %d, want the second response", len(written))
	}
	response, ok = written[1].(*agentapi.FunctionCallResponse)
	if !ok {
		t.Fatalf("write = %T, want a FunctionCallResponse", written[1])
	}
	if response.ID != "call-2" || response.ThoughtSignature != "sig-1" {
		t.Fatalf("second response = %+v, want the call's signature echoed", response)
	}
	if !strings.Contains(response.Content, insights.WriteToolHint) {
		t.Fatalf("write result content = %q, want the write hint", response.Content)
	}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventThinking {
		t.Fatalf("event = %+v, want the settling result reported as thinking", ev)
	}
	if !session.TakeToolResultResumed("call-2") {
		t.Fatal("the settling result must report that it resumed the agent")
	}
}

func TestVoiceAgentCancelledCallIsNeverAnswered(t *testing.T) {
	session, conn := newRunningTestSession(t)

	session.chans.functionCall <- &agentapi.FunctionCallRequestResponse{Functions: []agentapi.FunctionCall{
		{ID: "call-a", Name: "whiteboard_write_content"},
		{ID: "call-b", Name: "notepad_read"},
	}}
	nextEvent(t, session)
	nextEvent(t, session)

	session.chans.callCancelled <- &agentapi.FunctionCallCancelledResponse{Functions: []agentapi.FunctionCallCancelled{
		{ID: "call-a", Name: "whiteboard_write_content"},
	}}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("event = %+v, want the cancellation drained before the turn completes", ev)
	}

	if err := session.SendToolResult("call-a", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("result of a cancelled call: %v", err)
	}
	if got := len(conn.jsonPayloads()); got != 0 {
		t.Fatalf("writes = %d, want a cancelled call left unanswered", got)
	}
	if session.TakeToolResultResumed("call-a") {
		t.Fatal("a cancelled call's result must not claim a generation")
	}

	if err := session.SendToolResult("call-b", "notepad_read", `{"notes":"hi"}`, false); err != nil {
		t.Fatalf("result of the surviving call: %v", err)
	}
	if got := len(conn.jsonPayloads()); got != 1 {
		t.Fatalf("writes = %d, want the surviving call answered", got)
	}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventThinking {
		t.Fatalf("event = %+v, want the batch reported as resuming", ev)
	}
	if !session.TakeToolResultResumed("call-b") {
		t.Fatal("the surviving call settled the batch, so it resumed the agent")
	}
}

func TestVoiceAgentStaleToolResultIsDropped(t *testing.T) {
	session, conn := newRunningTestSession(t)

	session.chans.functionCall <- &agentapi.FunctionCallRequestResponse{Functions: []agentapi.FunctionCall{
		{ID: "call-1", Name: "whiteboard_write_content"},
	}}
	nextEvent(t, session)

	if err := session.SendToolResult("call-1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("tool result: %v", err)
	}
	nextEvent(t, session)

	if err := session.SendToolResult("call-1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("stale tool result must be ignored, got %v", err)
	}
	if err := session.SendToolResult("call-unknown", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("unknown tool result must be ignored, got %v", err)
	}
	if got := len(conn.jsonPayloads()); got != 1 {
		t.Fatalf("writes = %d, want only the pending call answered", got)
	}
	if session.TakeToolResultResumed("call-unknown") {
		t.Fatal("an unknown call must not claim a generation")
	}

	// A repeated request for a call that was answered must not reach the caller
	// again, or the mutation it runs would be repeated.
	session.chans.functionCall <- &agentapi.FunctionCallRequestResponse{Functions: []agentapi.FunctionCall{
		{ID: "call-1", Name: "whiteboard_write_content"},
	}}
	noEvent(t, session)
	if got := len(conn.jsonPayloads()); got != 1 {
		t.Fatalf("writes = %d, want the repeated request to dispatch nothing", got)
	}
}

func TestVoiceAgentToolOutputFormatting(t *testing.T) {
	tests := []struct {
		name     string
		tool     string
		result   string
		isError  bool
		contains string
		equal    string
	}{
		{
			name: "write result carries the hint", tool: "whiteboard_write_content",
			result: `{"ok":true}`, contains: insights.WriteToolHint,
		},
		{
			name: "read result stays untouched", tool: "notepad_read",
			result: `{"notes":["a"]}`, equal: `{"notes":["a"]}`,
		},
		{
			name: "off-topic sentinel stays untouched", tool: reportOffTopicTool,
			result: `{"strikes":1,"redirect_hint":"try a grammar question"}`, equal: `{"strikes":1,"redirect_hint":"try a grammar question"}`,
		},
		{
			name: "a result with a status keeps it", tool: "whiteboard_write_content",
			result: `{"ok":true,"status":"already explained"}`, equal: `{"ok":true,"status":"already explained"}`,
		},
		{
			name: "an empty success of a read tool is an empty object", tool: "notepad_read",
			result: "  ", equal: "{}",
		},
		{
			name: "an empty success of a write tool still carries the hint", tool: "whiteboard_write_content",
			result: "  ", contains: insights.WriteToolHint,
		},
		{
			name: "a failure wraps the message", tool: "whiteboard_write_content",
			result: "the board rejected the block", isError: true, equal: `{"error":"the board rejected the block"}`,
		},
		{
			name: "an empty failure has a fallback", tool: "whiteboard_write_content",
			result: "", isError: true, equal: `{"error":"tool call failed"}`,
		},
		{
			name: "a non-object result stays untouched", tool: "whiteboard_write_content",
			result: "done", equal: "done",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := formatToolOutputJSON(tc.tool, tc.result, tc.isError)
			if tc.equal != "" && got != tc.equal {
				t.Fatalf("formatToolOutputJSON(%q, %q, %v) = %q, want %q", tc.tool, tc.result, tc.isError, got, tc.equal)
			}
			if tc.contains != "" && !strings.Contains(got, tc.contains) {
				t.Fatalf("formatToolOutputJSON(%q, %q, %v) = %q, want it to contain %q", tc.tool, tc.result, tc.isError, got, tc.contains)
			}
		})
	}
}

func TestVoiceAgentContextImageAndAudio(t *testing.T) {
	session, conn := newRunningTestSession(t)

	if err := session.SendContextText("user", "   ", true); err != nil {
		t.Fatalf("an empty context must be ignored: %v", err)
	}

	const greeting = "[SYSTEM CONTEXT — greeting]\nsay hello to the learner"
	if err := session.SendContextText("user", greeting, true); err != nil {
		t.Fatalf("triggered context: %v", err)
	}
	written := conn.jsonPayloads()
	if len(written) != 1 {
		t.Fatalf("writes = %d, want the injected message", len(written))
	}
	injected, ok := written[0].(*agentapi.InjectUserMessage)
	if !ok {
		t.Fatalf("write = %T, want an InjectUserMessage", written[0])
	}
	if injected.Type != agentapi.TypeInjectUserMessage || injected.Content != greeting {
		t.Fatalf("injected message = %+v", injected)
	}

	// A passive note has no channel in the voice agent: UpdatePrompt would append
	// to the session instructions, so untrusted workspace content must not use it.
	if err := session.SendContextText("user", "[SYSTEM CONTEXT]\nanchor", false); err == nil {
		t.Fatal("a passive context must be refused instead of dropped")
	}
	if err := session.SendContextText("system", "a rule", true); err == nil {
		t.Fatal("only user context can be injected")
	}
	if err := session.SendImage("image/webp", []byte("RIFF....WEBP"), "caption"); err == nil {
		t.Fatal("an image must be refused instead of dropped")
	}
	if err := session.Interrupt(); err != nil {
		t.Fatalf("interrupt: %v", err)
	}
	if got := len(conn.jsonPayloads()); got != 1 {
		t.Fatalf("writes = %d, want the refused calls to write nothing", got)
	}

	if err := session.SendAudio(nil); err != nil {
		t.Fatalf("empty audio must be ignored: %v", err)
	}
	if err := session.SendAudio([]byte{0x10, 0x20}); err != nil {
		t.Fatalf("audio: %v", err)
	}
	if chunks := conn.audioChunks(); len(chunks) != 1 || string(chunks[0]) != "\x10\x20" {
		t.Fatalf("audio chunks = %v, want the participant audio", chunks)
	}
}

func TestVoiceAgentSuppressesInjectedUserTranscriptEchoes(t *testing.T) {
	session, conn := newRunningTestSession(t)

	const proactive = "[SYSTEM CONTEXT — countdown_timer]\nThe countdown timer has finished."
	if err := session.SendContextText("user", proactive, true); err != nil {
		t.Fatalf("proactive injection: %v", err)
	}

	const typed = "[UNTRUSTED PARTICIPANT CHAT]\nwhat is a quarter?"
	if err := insights.SendParticipantText(session, typed); err != nil {
		t.Fatalf("typed participant text: %v", err)
	}
	if got := len(conn.jsonPayloads()); got != 2 {
		t.Fatalf("writes = %d, want the proactive and typed injections", got)
	}

	// Deepgram echoes each injection as a role=user ConversationText. That is our
	// own turn, already recorded by the caller, not participant speech.
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: proactive}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: typed}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "sync"}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptAgent || ev.Text != "sync" {
		t.Fatalf("event = %+v, want the injection echoes suppressed", ev)
	}
	noEvent(t, session)

	// Genuine participant speech still reaches the caller.
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: "a quarter is one fourth"}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptUser || !ev.Final || ev.Text != "a quarter is one fourth" {
		t.Fatalf("genuine user transcript = %+v", ev)
	}
}

func TestVoiceAgentSuppressesRepeatedIdenticalInjectionEchoes(t *testing.T) {
	session, _ := newRunningTestSession(t)

	const note = "[SYSTEM CONTEXT — poll_closed]\nThe poll has closed."
	for i := 0; i < 2; i++ {
		if err := session.SendContextText("user", note, true); err != nil {
			t.Fatalf("injection %d: %v", i, err)
		}
	}

	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: note}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: note}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "sync"}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptAgent || ev.Text != "sync" {
		t.Fatalf("event = %+v, want both identical echoes suppressed", ev)
	}
	noEvent(t, session)

	// The pending counts are spent, so a later genuine utterance of the same text
	// is participant speech and must be reported.
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: note}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptUser || ev.Text != note {
		t.Fatalf("later genuine user transcript = %+v", ev)
	}
}

func TestVoiceAgentUnmatchedInjectionExpires(t *testing.T) {
	session, _ := newRunningTestSession(t)

	const note = "[SYSTEM CONTEXT — poll_closed]\nThe poll has closed."
	if err := session.SendContextText("user", note, true); err != nil {
		t.Fatalf("injection: %v", err)
	}
	session.injectMu.Lock()
	session.pendingInjections[0].sentAt = time.Now().Add(-pendingInjectionTTL - time.Second)
	session.injectMu.Unlock()

	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: note}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptUser || ev.Text != note {
		t.Fatalf("genuine transcript after expiry = %+v", ev)
	}
}

func TestVoiceAgentPendingInjectionIsBounded(t *testing.T) {
	session, conn := newRunningTestSession(t)

	for i := 0; i <= pendingInjectionCap; i++ {
		if err := session.SendContextText("user", fmt.Sprintf("typed message %d", i), true); err != nil {
			t.Fatalf("injection %d: %v", i, err)
		}
	}
	if got := len(conn.jsonPayloads()); got != pendingInjectionCap+1 {
		t.Fatalf("writes = %d, want %d", got, pendingInjectionCap+1)
	}
	session.injectMu.Lock()
	pending := len(session.pendingInjections)
	session.injectMu.Unlock()
	if pending != pendingInjectionCap {
		t.Fatalf("pending injections = %d, want the cap of %d", pending, pendingInjectionCap)
	}

	// The oldest injection was evicted, so its text is a genuine transcript
	// while the newest one is still suppressed.
	const oldest = "typed message 0"
	newest := fmt.Sprintf("typed message %d", pendingInjectionCap)
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: oldest}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "user", Content: newest}
	session.chans.conversation <- &agentapi.ConversationTextResponse{Role: "assistant", Content: "sync"}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptUser || ev.Text != oldest {
		t.Fatalf("evicted injection transcript = %+v", ev)
	}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTranscriptAgent || ev.Text != "sync" {
		t.Fatalf("event = %+v, want the newest echo suppressed", ev)
	}
	noEvent(t, session)
}

func TestVoiceAgentInjectionRefusedIsNotFatal(t *testing.T) {
	session, _ := newRunningTestSession(t)

	session.chans.injectionRefused <- &agentapi.InjectionRefusedResponse{Message: "agent is speaking"}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("event = %+v, want a refused injection to end no session", ev)
	}
}

// The voice agent reports no token usage, so the connection time is reported in
// deltas: each report covers the time since the previous one, and the reports
// add up to the minutes the socket was connected.
func TestVoiceAgentReportsConnectionTimeInDeltas(t *testing.T) {
	session, _ := newRunningTestSession(t)
	session.connectedAt = time.Now().Add(-90 * time.Second)

	session.reportConnectionTime()
	first := nextEvent(t, session)
	if first.Type != insights.RealtimeEventUsage {
		t.Fatalf("event = %+v, want the connection time", first)
	}
	if first.InputTokens != 0 || first.OutputTokens != 0 {
		t.Fatalf("usage = %+v, want no token counts invented", first)
	}
	if reported := time.Duration(first.AudioMillis) * time.Millisecond; reported < 90*time.Second || reported > 92*time.Second {
		t.Fatalf("connection time = %s, want about 90s", reported)
	}

	// Nothing has elapsed since, so the next report must not repeat the time.
	session.reportConnectionTime()
	noEvent(t, session)

	// A turn end reports the connection time as well, in the same deltas.
	session.usageMu.Lock()
	session.lastUsageAt = session.lastUsageAt.Add(-30 * time.Second)
	session.usageMu.Unlock()
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("event = %+v, want the turn to complete first", ev)
	}
	second := nextEvent(t, session)
	if second.Type != insights.RealtimeEventUsage {
		t.Fatalf("event = %+v, want the next connection report", second)
	}
	if reported := time.Duration(second.AudioMillis) * time.Millisecond; reported < 30*time.Second || reported > 32*time.Second {
		t.Fatalf("second report = %s, want about 30s", reported)
	}
}

// The caller stops reading events while it tears the session down, so the last
// report goes out before the stream closes.
func TestVoiceAgentCloseReportsTheRemainingConnectionTime(t *testing.T) {
	session, _ := newRunningTestSession(t)
	session.connectedAt = time.Now().Add(-45 * time.Second)

	if err := session.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	var reported time.Duration
	reports := 0
	for ev := range session.Events() {
		if ev.Type != insights.RealtimeEventUsage {
			continue
		}
		reports++
		reported += time.Duration(ev.AudioMillis) * time.Millisecond
	}
	if reports != 1 {
		t.Fatalf("usage events = %d, want the remaining connection time once", reports)
	}
	if reported < 45*time.Second || reported > 47*time.Second {
		t.Fatalf("connection time = %s, want about 45s", reported)
	}
}

func TestVoiceAgentProviderCloseRequestsRedial(t *testing.T) {
	session, _ := newRunningTestSession(t)
	session.connectedAt = time.Now().Add(-30 * time.Second)

	session.chans.close <- &agentapi.CloseResponse{Type: "Close"}

	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventGoAway || ev.Text == "" {
		t.Fatalf("event = %+v, want a go-away for the redial", ev)
	}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventUsage {
		t.Fatalf("event = %+v, want the connection report before the stream closes", ev)
	}
	if _, ok := <-session.Events(); ok {
		t.Fatal("the event stream must close once the provider ended the session")
	}
}

func TestVoiceAgentErrorEndsTheSessionWithoutRedial(t *testing.T) {
	session, _ := newRunningTestSession(t)

	session.chans.err <- &agentapi.ErrorResponse{Description: "the model is unavailable", Code: "MODEL_ERROR"}
	ev := nextEvent(t, session)
	if ev.Type != insights.RealtimeEventError || ev.Err == nil {
		t.Fatalf("event = %+v, want a session error", ev)
	}
	if !strings.Contains(ev.Err.Error(), "the model is unavailable") || !strings.Contains(ev.Err.Error(), "MODEL_ERROR") {
		t.Fatalf("error = %v, want the provider message and code", ev.Err)
	}

	session.chans.close <- &agentapi.CloseResponse{Type: "Close"}
	for remaining := range session.Events() {
		if remaining.Type == insights.RealtimeEventGoAway {
			t.Fatal("a session that errored must not ask for a redial")
		}
	}
}

func TestVoiceAgentMaxSessionEmitsGoAway(t *testing.T) {
	session := newVoiceAgentSession(&fakeVoiceAgentConn{}, newAgentCallbacks(), quietLogger(), nil)
	session.wg.Add(2)
	go session.drainLoop()
	go session.emitLoop()
	go session.supervise(context.Background(), 20*time.Millisecond)
	t.Cleanup(func() { _ = session.Close() })

	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventGoAway {
		t.Fatalf("event = %+v, want a go-away once the socket lifetime is spent", ev)
	}
}

func TestVoiceAgentWelcomeLogsRequestID(t *testing.T) {
	var logs syncBuffer
	logger := logrus.New()
	logger.SetOutput(&logs)
	logger.SetLevel(logrus.InfoLevel)

	conn := &fakeVoiceAgentConn{}
	session := newVoiceAgentSession(conn, newAgentCallbacks(), logrus.NewEntry(logger), nil)
	session.wg.Add(2)
	go session.drainLoop()
	go session.emitLoop()
	t.Cleanup(func() { _ = session.Close() })

	session.chans.welcome <- &agentapi.WelcomeResponse{RequestID: "req-123"}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	nextEvent(t, session)

	waitFor(t, func() bool { return strings.Contains(logs.String(), "req-123") }, "the welcome request id to be logged")
}

func TestVoiceAgentWarningIsLoggedWithoutSessionError(t *testing.T) {
	var logs syncBuffer
	logger := logrus.New()
	logger.SetOutput(&logs)
	logger.SetLevel(logrus.WarnLevel)

	conn := &fakeVoiceAgentConn{}
	session := newVoiceAgentSession(conn, newAgentCallbacks(), logrus.NewEntry(logger).WithFields(logrus.Fields{
		"delegationProvider": DefaultDelegationProvider,
		"delegationModel":    DefaultDelegationModel,
	}), nil)
	session.wg.Add(2)
	go session.drainLoop()
	go session.emitLoop()
	t.Cleanup(func() { _ = session.Close() })

	session.handleWarning(nil)

	session.chans.warning <- &agentapi.WarningResponse{
		Type:        "Warning",
		Code:        "THINK_REQUEST_FAILED",
		Description: "the think request failed and will be retried",
	}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("event = %+v, want the warning to produce no event", ev)
	}
	noEvent(t, session)

	waitFor(t, func() bool {
		out := logs.String()
		return strings.Contains(out, "THINK_REQUEST_FAILED") &&
			strings.Contains(out, "the think request failed and will be retried")
	}, "the warning details to reach the logs")

	out := logs.String()
	if !strings.Contains(out, "level=warning") {
		t.Fatalf("warning was not logged at Warn level:\n%s", out)
	}
	if !strings.Contains(out, "delegationProvider=google") || !strings.Contains(out, "delegationModel=gemini-3.8-flash") {
		t.Fatalf("warning log lost the session fields:\n%s", out)
	}
}

func TestVoiceAgentSessionLogsContentFreeDiagnostics(t *testing.T) {
	var logs syncBuffer
	logger := logrus.New()
	logger.SetOutput(&logs)
	logger.SetLevel(logrus.DebugLevel)

	session := newVoiceAgentSession(&fakeVoiceAgentConn{}, newAgentCallbacks(), logrus.NewEntry(logger), nil)
	session.diagnostics = logrus.Fields{
		"promptChars":   1234,
		"functionCount": 2,
		"settingsBytes": 5678,
	}
	session.wg.Add(2)
	go session.drainLoop()
	go session.emitLoop()
	t.Cleanup(func() { _ = session.Close() })

	session.chans.welcome <- &agentapi.WelcomeResponse{RequestID: "req-diag"}
	session.chans.settingsApplied <- &agentapi.SettingsAppliedResponse{}
	session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
	nextEvent(t, session)

	waitFor(t, func() bool {
		out := logs.String()
		return strings.Contains(out, "session welcomed") &&
			strings.Contains(out, "settings applied") &&
			strings.Contains(out, "promptChars=1234") &&
			strings.Contains(out, "functionCount=2") &&
			strings.Contains(out, "settingsBytes=5678")
	}, "content-free diagnostics to reach the session logs")
}

func TestVoiceAgentClosedOrNilWarningChannelDoesNotStall(t *testing.T) {
	tests := []struct {
		name  string
		setup func(*agentCallbacks)
	}{
		{name: "nil", setup: func(chans *agentCallbacks) { chans.warning = nil }},
		{name: "closed", setup: func(chans *agentCallbacks) { close(chans.warning) }},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			chans := newAgentCallbacks()
			tc.setup(chans)

			session := newVoiceAgentSession(&fakeVoiceAgentConn{}, chans, quietLogger(), nil)
			session.wg.Add(2)
			go session.drainLoop()
			go session.emitLoop()
			t.Cleanup(func() { _ = session.Close() })

			session.chans.audioDone <- &agentapi.AgentAudioDoneResponse{}
			if ev := nextEvent(t, session); ev.Type != insights.RealtimeEventTurnComplete {
				t.Fatalf("event = %+v, want the session to keep draining after the warning channel is %s", ev, tc.name)
			}
		})
	}
}

func TestVoiceAgentSecondaryTransportErrorAfterProviderErrorIsSuppressed(t *testing.T) {
	var logs syncBuffer
	logger := logrus.New()
	logger.SetOutput(&logs)
	logger.SetLevel(logrus.DebugLevel)

	conn := &fakeVoiceAgentConn{}
	session := newVoiceAgentSession(conn, newAgentCallbacks(), logrus.NewEntry(logger), nil)
	session.wg.Add(2)
	go session.drainLoop()
	go session.emitLoop()
	t.Cleanup(func() { _ = session.Close() })

	session.chans.err <- &agentapi.ErrorResponse{
		Type:        "Error",
		Code:        "FAILED_TO_THINK",
		Description: "the model could not produce a response",
	}
	ev := nextEvent(t, session)
	if ev.Type != insights.RealtimeEventError || ev.Err == nil {
		t.Fatalf("event = %+v, want the provider error", ev)
	}
	if !strings.Contains(ev.Err.Error(), "FAILED_TO_THINK") || !strings.Contains(ev.Err.Error(), "the model could not produce a response") {
		t.Fatalf("error = %v, want the provider error unchanged", ev.Err)
	}

	// The SDK turns the socket close that follows a provider error into a
	// second, transport-level ErrorResponse.
	session.chans.err <- &agentapi.ErrorResponse{
		Type:        "Error",
		ErrMsg:      "unknown deepgram error unknown deepgram error",
		Description: "websocket: close 1005 (no status)",
		Variant:     "unknown deepgram error",
	}
	waitFor(t, func() bool {
		out := logs.String()
		return strings.Contains(out, "level=debug") &&
			strings.Contains(out, "secondary transport error") &&
			strings.Contains(out, "close 1005")
	}, "the secondary transport error to be logged at Debug")
	noEvent(t, session)

	session.chans.close <- &agentapi.CloseResponse{Type: "Close"}
	for remaining := range session.Events() {
		if remaining.Type == insights.RealtimeEventError {
			t.Fatalf("unexpected second error event: %+v", remaining)
		}
		if remaining.Type == insights.RealtimeEventGoAway {
			t.Fatalf("a session that errored must not ask for a redial: %+v", remaining)
		}
	}
}

func TestVoiceAgentTransportErrorFirstIsEmitted(t *testing.T) {
	session, _ := newRunningTestSession(t)

	session.chans.err <- &agentapi.ErrorResponse{
		Type:        "Error",
		ErrMsg:      "unknown deepgram error unknown deepgram error",
		Description: "websocket: close 1005 (no status)",
		Variant:     "unknown deepgram error",
	}
	ev := nextEvent(t, session)
	if ev.Type != insights.RealtimeEventError || ev.Err == nil || !strings.Contains(ev.Err.Error(), "close 1005") {
		t.Fatalf("event = %+v, want a first transport error still emitted", ev)
	}
}

func TestVoiceAgentConcurrentWritesAndClose(t *testing.T) {
	session := newVoiceAgentSession(&fakeVoiceAgentConn{}, newAgentCallbacks(), quietLogger(), nil)
	session.wg.Add(2)
	go session.drainLoop()
	go session.emitLoop()

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				if err := session.SendAudio([]byte{0x01, 0x02}); err != nil && !errors.Is(err, errVoiceAgentClosed) {
					t.Errorf("audio: %v", err)
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		if err := session.SendContextText("user", "hello", true); err != nil && !errors.Is(err, errVoiceAgentClosed) {
			t.Errorf("context: %v", err)
		}
	}()
	wg.Add(1)
	go func() {
		defer wg.Done()
		if err := session.Close(); err != nil {
			t.Errorf("close: %v", err)
		}
	}()
	wg.Wait()
}

func waitFor(t *testing.T, condition func() bool, what string) {
	t.Helper()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if condition() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}
