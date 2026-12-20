package xai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
)

type fakeControl struct {
	messageType int
	deadline    time.Time
}

// fakeConn records writes and replays scripted server events through the same
// JSON codec the websocket uses.
type fakeConn struct {
	mu        sync.Mutex
	incoming  []map[string]any
	sent      []map[string]any
	block     chan struct{}
	closed    bool
	writeFail error
	readFail  error

	// writeEntered and writeRelease hold one JSON write in flight, so a test
	// can prove a ping waits for the send mutex.
	writeEntered     chan struct{}
	writeRelease     chan struct{}
	writeEnteredOnce sync.Once

	readDeadlines   []time.Time
	writeDeadlines  []time.Time
	pongHandler     func(appData string) error
	controls        []fakeControl
	controlAttempts int
	controlFail     error
}

func (c *fakeConn) WriteJSON(v any) error {
	c.mu.Lock()
	if c.writeFail != nil {
		err := c.writeFail
		c.mu.Unlock()
		return err
	}
	data, err := json.Marshal(v)
	if err != nil {
		c.mu.Unlock()
		return err
	}
	var event map[string]any
	if err := json.Unmarshal(data, &event); err != nil {
		c.mu.Unlock()
		return err
	}
	c.sent = append(c.sent, event)
	entered, release := c.writeEntered, c.writeRelease
	c.mu.Unlock()

	if entered != nil {
		c.writeEnteredOnce.Do(func() { close(entered) })
	}
	if release != nil {
		<-release
	}
	return nil
}

func (c *fakeConn) ReadJSON(v any) error {
	c.mu.Lock()
	if c.readFail != nil {
		err := c.readFail
		c.mu.Unlock()
		return err
	}
	if len(c.incoming) == 0 {
		block := c.block
		c.mu.Unlock()
		if block != nil {
			<-block
		}
		return io.EOF
	}
	raw := c.incoming[0]
	c.incoming = c.incoming[1:]
	c.mu.Unlock()

	data, err := json.Marshal(raw)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, v)
}

func (c *fakeConn) SetReadDeadline(t time.Time) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.readDeadlines = append(c.readDeadlines, t)
	return nil
}

func (c *fakeConn) SetWriteDeadline(t time.Time) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.writeDeadlines = append(c.writeDeadlines, t)
	return nil
}

func (c *fakeConn) SetPongHandler(h func(appData string) error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.pongHandler = h
}

func (c *fakeConn) WriteControl(messageType int, data []byte, deadline time.Time) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.controlAttempts++
	if c.controlFail != nil {
		return c.controlFail
	}
	c.controls = append(c.controls, fakeControl{messageType: messageType, deadline: deadline})
	return nil
}

func (c *fakeConn) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	if c.block != nil {
		close(c.block)
		c.block = nil
	}
	return nil
}

func (c *fakeConn) isClosed() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.closed
}

func (c *fakeConn) readDeadlineList() []time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]time.Time, len(c.readDeadlines))
	copy(out, c.readDeadlines)
	return out
}

func (c *fakeConn) lastReadDeadline() time.Time {
	deadlines := c.readDeadlineList()
	if len(deadlines) == 0 {
		return time.Time{}
	}
	return deadlines[len(deadlines)-1]
}

func (c *fakeConn) writeDeadlineList() []time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]time.Time, len(c.writeDeadlines))
	copy(out, c.writeDeadlines)
	return out
}

func (c *fakeConn) pongHandlerFunc() func(string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.pongHandler
}

func (c *fakeConn) controlMessages() []fakeControl {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]fakeControl, len(c.controls))
	copy(out, c.controls)
	return out
}

func (c *fakeConn) controlCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.controls)
}

func (c *fakeConn) controlAttemptCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.controlAttempts
}

func (c *fakeConn) sentEvents() []map[string]any {
	c.mu.Lock()
	defer c.mu.Unlock()
	events := make([]map[string]any, len(c.sent))
	copy(events, c.sent)
	return events
}

func newTestRealtimeSession(conn realtimeConn) *realtimeSession {
	s := newRealtimeSession(conn, testLogger())
	// A frozen connected-session clock: usage is only reported when a test
	// advances it.
	s.now = func() time.Time { return s.startedAt }
	return s
}

func drainRealtimeEvents(t *testing.T, events <-chan insights.RealtimeEvent) []insights.RealtimeEvent {
	t.Helper()
	var drained []insights.RealtimeEvent
	for {
		select {
		case ev, ok := <-events:
			if !ok {
				return drained
			}
			drained = append(drained, ev)
		default:
			return drained
		}
	}
}

func handleServerFrame(t *testing.T, s *realtimeSession, frame map[string]any) bool {
	t.Helper()
	data, err := json.Marshal(frame)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	var msg serverEvent
	if err := json.Unmarshal(data, &msg); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	return s.handleServerMessage(&msg)
}

func serverFrame(eventType string, fields map[string]any) map[string]any {
	frame := map[string]any{"type": eventType}
	for key, value := range fields {
		frame[key] = value
	}
	return frame
}

func responseDoneFrame(status string, toolCalls int) map[string]any {
	output := make([]any, 0, toolCalls)
	for i := 0; i < toolCalls; i++ {
		output = append(output, map[string]any{"type": "function_call"})
	}
	return serverFrame(eventResponseDone, map[string]any{
		"response": map[string]any{"id": "resp_1", "status": status, "output": output},
	})
}

func toolCallFrame(callID, name string) map[string]any {
	return serverFrame(eventToolCallArgumentsDone, map[string]any{
		"call_id":   callID,
		"name":      name,
		"arguments": `{"a":1}`,
	})
}

// toolTurn plays one response that called the given tools, preceded by agent
// speech when narrated. The calls are released as call_1, call_2, ...
func toolTurn(t *testing.T, s *realtimeSession, narrated bool, toolNames ...string) {
	t.Helper()

	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_1", "status": "in_progress"},
	}))
	if narrated {
		handleServerFrame(t, s, serverFrame(eventAgentAudioDelta, map[string]any{
			"delta": base64.StdEncoding.EncodeToString([]byte{1, 2}),
		}))
	}
	for i, name := range toolNames {
		handleServerFrame(t, s, toolCallFrame(fmt.Sprintf("call_%d", i+1), name))
	}
	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, len(toolNames)))
	drainRealtimeEvents(t, s.Events())
}

func sentItem(t *testing.T, event map[string]any) map[string]any {
	t.Helper()
	if event["type"] != "conversation.item.create" {
		t.Fatalf("expected conversation.item.create, got %v", event["type"])
	}
	item, ok := event["item"].(map[string]any)
	if !ok {
		t.Fatalf("event without an item: %v", event)
	}
	return item
}

func itemText(t *testing.T, item map[string]any) string {
	t.Helper()
	content, ok := item["content"].([]any)
	if !ok || len(content) != 1 {
		t.Fatalf("unexpected item content: %v", item["content"])
	}
	part, ok := content[0].(map[string]any)
	if !ok || part["type"] != "input_text" {
		t.Fatalf("unexpected content part: %v", item["content"])
	}
	text, _ := part["text"].(string)
	return text
}

func sentTypes(events []map[string]any) []string {
	types := make([]string, 0, len(events))
	for _, event := range events {
		types = append(types, fmt.Sprint(event["type"]))
	}
	return types
}

func countSentType(events []map[string]any, eventType string) int {
	count := 0
	for _, event := range events {
		if event["type"] == eventType {
			count++
		}
	}
	return count
}

func TestRealtimeSessionSendAudio(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	// 16 kHz PCM goes out as configured, without any resampling.
	pcm := []byte{1, 2, 3, 4}
	if err := s.SendAudio(pcm); err != nil {
		t.Fatalf("SendAudio() error = %v", err)
	}
	sent := conn.sentEvents()
	if len(sent) != 1 || sent[0]["type"] != "input_audio_buffer.append" {
		t.Fatalf("unexpected events: %v", sent)
	}
	audio, ok := sent[0]["audio"].(string)
	if !ok {
		t.Fatalf("audio is not a base64 string: %v", sent[0])
	}
	decoded, err := base64.StdEncoding.DecodeString(audio)
	if err != nil {
		t.Fatalf("audio is not base64: %v", err)
	}
	if string(decoded) != string(pcm) {
		t.Fatalf("audio = %v, want the untouched 16 kHz input %v", decoded, pcm)
	}

	if err := s.SendAudio(nil); err != nil {
		t.Fatalf("SendAudio(nil) error = %v", err)
	}
	if len(conn.sentEvents()) != 1 {
		t.Fatalf("empty audio must not be forwarded: %v", conn.sentEvents())
	}
}

func TestRealtimeSessionSendImageUnsupported(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	err := s.SendImage("image/webp", []byte("RIFF....WEBP"), "the board")
	if !errors.Is(err, ErrImageNotSupported) {
		t.Fatalf("SendImage() error = %v, want ErrImageNotSupported", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("an unsupported image must not reach the socket: %v", sent)
	}
	if err := s.SendImage("image/webp", nil, "the board"); err != nil {
		t.Fatalf("SendImage() without data error = %v, want nil", err)
	}
}

func TestRealtimeSessionSendContextText(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if err := s.SendContextText("system", "the poll is closed", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	sent := conn.sentEvents()
	if len(sent) != 1 {
		t.Fatalf("passive context must go out alone: %v", sent)
	}
	item := sentItem(t, sent[0])
	if item["type"] != "message" || item["role"] != "system" {
		t.Fatalf("silent context must be a system message: %v", item)
	}
	if got := itemText(t, item); got != "the poll is closed" {
		t.Fatalf("context text = %q, want the full text", got)
	}

	if err := s.SendContextText("user", "summarize the poll", true); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	sent = conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 || got[1] != "conversation.item.create" || got[2] != "response.create" {
		t.Fatalf("triggered context must be followed by response.create: %v", got)
	}
	user := sentItem(t, sent[1])
	if user["role"] != "user" || itemText(t, user) != "summarize the poll" {
		t.Fatalf("triggered context must be a user message: %v", user)
	}

	// A system-level role that triggers a response still stays a system message.
	if err := s.SendContextText("developer", "answer now", true); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	sent = conn.sentEvents()
	if role := sentItem(t, sent[3])["role"]; role != "system" {
		t.Fatalf("developer context role = %v, want system", role)
	}
	if sent[4]["type"] != "response.create" {
		t.Fatalf("a triggered system context must still request a response: %v", sent[4])
	}

	if err := s.SendContextText("user", "", true); err != nil {
		t.Fatalf("SendContextText() with empty text error = %v", err)
	}
	if len(conn.sentEvents()) != 5 {
		t.Fatalf("empty context must not be forwarded: %v", conn.sentEvents())
	}
}

func TestRealtimeSessionInterrupt(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if err := s.Interrupt(); err != nil {
		t.Fatalf("Interrupt() error = %v", err)
	}
	sent := conn.sentEvents()
	if len(sent) != 1 || sent[0]["type"] != "response.cancel" {
		t.Fatalf("interrupt must send only response.cancel: %v", sent)
	}
	for _, event := range sent {
		if event["type"] == "output_audio_buffer.clear" {
			t.Fatal("output_audio_buffer.clear is not supported by the Grok API")
		}
	}
}

func TestRealtimeSessionSendToolResult(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	// A read-only result resumes the conversation and names its generation.
	toolTurn(t, s, true, "get_poll_results")
	if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 2 || got[0] != "conversation.item.create" || got[1] != "response.create" {
		t.Fatalf("a read result must be followed by one response.create: %v", got)
	}
	output := sentItem(t, sent[0])
	if output["type"] != "function_call_output" || output["call_id"] != "call_1" || output["output"] != `{"votes":3}` {
		t.Fatalf("unexpected function call output: %v", output)
	}
	if !s.TakeToolResultResumed("call_1") {
		t.Fatal("a resuming result must report its generation")
	}

	// The write hint is added to a write tool result.
	toolTurn(t, s, false, "whiteboard_write_content")
	if err := s.SendToolResult("call_1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	writeOutput := sentItem(t, conn.sentEvents()[2])["output"].(string)
	var payload map[string]any
	if err := json.Unmarshal([]byte(writeOutput), &payload); err != nil {
		t.Fatalf("write result is not JSON: %v", err)
	}
	if payload["status"] != insights.WriteToolHint {
		t.Fatalf("write result must carry the write hint: %s", writeOutput)
	}

	// A failed result is wrapped and never carries the hint.
	toolTurn(t, s, true, "get_poll_results")
	if err := s.SendToolResult("call_1", "get_poll_results", "delegate rejected", true); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	failed := sentItem(t, conn.sentEvents()[4])["output"].(string)
	if !strings.Contains(failed, `"error"`) || !strings.Contains(failed, "delegate rejected") || strings.Contains(failed, insights.WriteToolHint) {
		t.Fatalf("failed result = %s, want a wrapped error without the hint", failed)
	}

	// An empty successful result defaults to an empty object.
	toolTurn(t, s, true, "get_poll_results")
	if err := s.SendToolResult("call_1", "get_poll_results", "", false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if got := sentItem(t, conn.sentEvents()[6])["output"]; got != "{}" {
		t.Fatalf("empty result output = %v, want {}", got)
	}
}

// The resumption flag follows the scheduling the session chose: a resuming
// result reports one generation, a silent settle none, and the reading clears it.
func TestRealtimeSessionTakeToolResultResumedFollowsScheduling(t *testing.T) {
	t.Run("resuming result is reported once", func(t *testing.T) {
		conn := &fakeConn{}
		s := newTestRealtimeSession(conn)

		toolTurn(t, s, true, "evaluate_speech")
		if err := s.SendToolResult("call_1", "evaluate_speech", `{"score":4}`, false); err != nil {
			t.Fatalf("SendToolResult() error = %v", err)
		}
		if len(conn.sentEvents()) != 2 {
			t.Fatalf("a read result must resume: %v", conn.sentEvents())
		}
		if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
			t.Fatalf("a resuming result must not close the turn: %+v", events)
		}
		if !s.TakeToolResultResumed("call_1") {
			t.Fatal("a resuming result must report its generation")
		}
		if s.TakeToolResultResumed("call_1") {
			t.Fatal("the resumption must be reported only once")
		}
	})

	t.Run("silent settle is not resumption", func(t *testing.T) {
		conn := &fakeConn{}
		s := newTestRealtimeSession(conn)

		toolTurn(t, s, true, "whiteboard_write_content")
		if err := s.SendToolResult("call_1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
			t.Fatalf("SendToolResult() error = %v", err)
		}
		if sent := conn.sentEvents(); len(sent) != 1 {
			t.Fatalf("a narrated action settles silently: %v", sent)
		}
		if s.TakeToolResultResumed("call_1") {
			t.Fatal("a silent settle must not report a generation")
		}
		events := drainRealtimeEvents(t, s.Events())
		if len(events) != 1 || events[0].Type != insights.RealtimeEventTurnComplete {
			t.Fatalf("the silent settle must close the turn: %+v", events)
		}
	})

	t.Run("unsettled result waits for its siblings", func(t *testing.T) {
		conn := &fakeConn{}
		s := newTestRealtimeSession(conn)

		toolTurn(t, s, true, "evaluate_speech", "get_poll_results")
		if err := s.SendToolResult("call_1", "evaluate_speech", `{"score":4}`, false); err != nil {
			t.Fatalf("SendToolResult() error = %v", err)
		}
		if sent := conn.sentEvents(); len(sent) != 1 || sent[0]["type"] != "conversation.item.create" {
			t.Fatalf("an unanswered sibling must withhold response.create: %v", sent)
		}
		if s.TakeToolResultResumed("call_1") {
			t.Fatal("an unsettled result must not report a generation")
		}

		if err := s.SendToolResult("call_2", "get_poll_results", `{"ok":true}`, false); err != nil {
			t.Fatalf("SendToolResult() error = %v", err)
		}
		sent := conn.sentEvents()
		if got := sentTypes(sent); len(got) != 3 || got[2] != "response.create" {
			t.Fatalf("the settled batch must resume exactly once: %v", got)
		}
		if !s.TakeToolResultResumed("call_2") {
			t.Fatal("the settled result must report its generation")
		}
	})

	t.Run("send error does not claim resumption", func(t *testing.T) {
		conn := &fakeConn{writeFail: errors.New("socket is broken")}
		s := newTestRealtimeSession(conn)

		toolTurn(t, s, true, "evaluate_speech")
		if err := s.SendToolResult("call_1", "evaluate_speech", `{"score":4}`, false); err == nil {
			t.Fatal("send errors must be reported")
		}
		if s.TakeToolResultResumed("call_1") {
			t.Fatal("a failed send must not report a generation")
		}
	})
}

// Parallel tool calls of one response must all be answered before the single
// continuation is requested.
func TestRealtimeSessionParallelToolCallsWaitForAllOutputs(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_1", "status": "in_progress"},
	}))
	drainRealtimeEvents(t, s.Events())
	handleServerFrame(t, s, toolCallFrame("call_1", "get_poll_results"))
	if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
		t.Fatalf("tool calls must wait for response.done: %+v", events)
	}
	handleServerFrame(t, s, toolCallFrame("call_2", "whiteboard_write_content"))
	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 2))

	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 2 || events[0].CallID != "call_1" || events[1].CallID != "call_2" {
		t.Fatalf("both tool calls must be released together: %+v", events)
	}
	if events[0].ToolName != "get_poll_results" || events[1].ToolName != "whiteboard_write_content" {
		t.Fatalf("unexpected tool calls: %+v", events)
	}

	if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 1 || got[0] != "conversation.item.create" {
		t.Fatalf("an unanswered sibling must withhold response.create: %v", got)
	}
	if output := sentItem(t, sent[0]); output["call_id"] != "call_1" {
		t.Fatalf("the first output must answer call_1: %v", output)
	}

	if err := s.SendToolResult("call_2", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	sent = conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 || got[1] != "conversation.item.create" || got[2] != "response.create" {
		t.Fatalf("the settled batch must send the last output and one response.create: %v", got)
	}
	if output := sentItem(t, sent[1]); output["call_id"] != "call_2" {
		t.Fatalf("the second output must answer call_2: %v", output)
	}
	if countSentType(sent, "response.create") != 1 {
		t.Fatalf("exactly one continuation is legal: %v", sent)
	}

	// The answered calls are gone: a late result must not reach the socket.
	if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("a stale SendToolResult() error = %v", err)
	}
	if len(conn.sentEvents()) != 3 {
		t.Fatalf("a stale result must be skipped: %v", conn.sentEvents())
	}
}

// Context that arrives while a response runs waits for its response.done and
// flushes once, with a single response.create.
func TestRealtimeSessionContextQueuedDuringResponseFlushesOnce(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_1", "status": "in_progress"},
	}))
	if err := s.SendContextText("user", "poll submitted", true); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendContextText("user", "poll answered", true); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("context must wait for the running response: %v", sent)
	}

	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))

	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 ||
		got[0] != "conversation.item.create" || got[1] != "conversation.item.create" || got[2] != "response.create" {
		t.Fatalf("the queued context must flush once with one response.create: %v", got)
	}
	if got := itemText(t, sentItem(t, sent[0])); got != "poll submitted" {
		t.Fatalf("first queued item = %q", got)
	}
	if got := itemText(t, sentItem(t, sent[1])); got != "poll answered" {
		t.Fatalf("second queued item = %q", got)
	}
}

// Passive context never forces a response: it waits for a running response and
// flushes silently after it.
func TestRealtimeSessionPassiveContextWaitsAndNeverTriggersAResponse(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	// Idle: passive context goes out at once, never with a response.create.
	if err := s.SendContextText("user", "the guide is ready", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	sent := conn.sentEvents()
	if len(sent) != 1 || sent[0]["type"] != "conversation.item.create" {
		t.Fatalf("passive context must go out alone: %v", sent)
	}

	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_1", "status": "in_progress"},
	}))
	if err := s.SendContextText("user", "the guide changed", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if len(conn.sentEvents()) != 1 {
		t.Fatalf("passive context must wait for the running response: %v", conn.sentEvents())
	}

	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	sent = conn.sentEvents()
	if len(sent) != 2 || sent[1]["type"] != "conversation.item.create" {
		t.Fatalf("the queued passive context must flush after the response: %v", sent)
	}
	if role := sentItem(t, sent[1])["role"]; role != "system" {
		t.Fatalf("passive context role = %v, want system", role)
	}
	if countSentType(sent, "response.create") != 0 {
		t.Fatalf("passive context must never request a response: %v", sent)
	}
}

// A tool that finishes while the server still runs a response must not push its
// output and response.create into it: both would be rejected as a race.
func TestRealtimeSessionSendToolResultWaitsForActiveResponse(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, false, "whiteboard_write_content")
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_2", "status": "in_progress"},
	}))
	if err := s.SendToolResult("call_1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("the tool result must wait for the running response: %v", sent)
	}
	if s.TakeToolResultResumed("call_1") {
		t.Fatal("a deferred result must not claim the generation that is still running")
	}

	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 2 || got[0] != "conversation.item.create" || got[1] != "response.create" {
		t.Fatalf("the deferred result must resume after response.done: %v", got)
	}
}

// Deferred context that asked for a response already carries its own
// response.create, so the tool result must not add a second one.
func TestRealtimeSessionDeferredContextTriggersResponseOnce(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, false, "whiteboard_capture_snapshot")
	if err := s.SendContextText("user", "read the board out loud", true); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendToolResult("call_1", "whiteboard_capture_snapshot", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}

	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 ||
		got[0] != "conversation.item.create" || got[1] != "conversation.item.create" || got[2] != "response.create" {
		t.Fatalf("unexpected flush order: %v", got)
	}
	if output := sentItem(t, sent[0]); output["type"] != "function_call_output" {
		t.Fatalf("the tool output must go first: %v", output)
	}
	if countSentType(sent, "response.create") != 1 {
		t.Fatalf("exactly one continuation is legal: %v", sent)
	}
}

// Passive context queued during a tool call settles with the tool output and
// never starts a response of its own.
func TestRealtimeSessionPassiveContextSettlesWithTheToolOutput(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, true, "manage_user_wait_clock")
	if err := s.SendContextText("user", "the lesson PDF is ready", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("passive context must wait for the pending tool call: %v", sent)
	}

	if err := s.SendToolResult("call_1", "manage_user_wait_clock", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 2 || got[0] != "conversation.item.create" || got[1] != "conversation.item.create" {
		t.Fatalf("expected the output and the passive context: %v", got)
	}
	if output := sentItem(t, sent[0]); output["type"] != "function_call_output" {
		t.Fatalf("the result must go first: %v", output)
	}
	if role := sentItem(t, sent[1])["role"]; role != "system" {
		t.Fatalf("passive context role = %v, want system", role)
	}
	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 1 || events[0].Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("the silent settle must close the turn: %+v", events)
	}
}

// Passive context queued while a read-only call is pending precedes the result
// that resumes the turn, so the model sees the scene before its output.
func TestRealtimeSessionPassiveContextPrecedesReadOnlyToolResult(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, true, "whiteboard_capture_snapshot")
	if err := s.SendContextText("user", "the whiteboard scene", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("passive context must wait for the pending tool call: %v", sent)
	}

	if err := s.SendToolResult("call_1", "whiteboard_capture_snapshot", `{"scene":"board"}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 ||
		got[0] != "conversation.item.create" || got[1] != "conversation.item.create" || got[2] != "response.create" {
		t.Fatalf("unexpected settle order: %v", got)
	}
	if role := sentItem(t, sent[0])["role"]; role != "system" {
		t.Fatalf("passive scene role = %v, want system", role)
	}
	if text := itemText(t, sentItem(t, sent[0])); text != "the whiteboard scene" {
		t.Fatalf("first item = %q, want the queued passive scene", text)
	}
	if output := sentItem(t, sent[1]); output["type"] != "function_call_output" || output["call_id"] != "call_1" {
		t.Fatalf("the tool output must follow the queued scene: %v", output)
	}
	if countSentType(sent, "response.create") != 1 {
		t.Fatalf("exactly one continuation is legal: %v", sent)
	}
	if got := s.totalTextItems(); got != 1 {
		t.Fatalf("text items = %d, want the one scene message", got)
	}
	if !s.TakeToolResultResumed("call_1") {
		t.Fatal("the read result must report its generation")
	}
}

// Parallel calls hold passive context until the final result settles, then send
// it before the settling output and the single continuation.
func TestRealtimeSessionParallelToolCallsHoldPassiveContextUntilSettled(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, true, "get_poll_results", "whiteboard_write_content")
	if err := s.SendContextText("user", "the whiteboard scene", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("first SendToolResult() error = %v", err)
	}
	sent := conn.sentEvents()
	if len(sent) != 1 || sent[0]["type"] != "conversation.item.create" {
		t.Fatalf("only the first output may go out before the batch settles: %v", sentTypes(sent))
	}
	if output := sentItem(t, sent[0]); output["type"] != "function_call_output" || output["call_id"] != "call_1" {
		t.Fatalf("unexpected first output: %v", output)
	}
	if s.TakeToolResultResumed("call_1") {
		t.Fatal("an unsettled result must not report a generation")
	}

	if err := s.SendToolResult("call_2", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("second SendToolResult() error = %v", err)
	}
	sent = conn.sentEvents()
	if got := sentTypes(sent); len(got) != 4 ||
		got[0] != "conversation.item.create" || got[1] != "conversation.item.create" ||
		got[2] != "conversation.item.create" || got[3] != "response.create" {
		t.Fatalf("unexpected final batch order: %v", got)
	}
	if text := itemText(t, sentItem(t, sent[1])); text != "the whiteboard scene" {
		t.Fatalf("the held passive scene must precede the settling output: %q", text)
	}
	if output := sentItem(t, sent[2]); output["type"] != "function_call_output" || output["call_id"] != "call_2" {
		t.Fatalf("the final output must follow the scene: %v", output)
	}
	if countSentType(sent, "response.create") != 1 {
		t.Fatalf("exactly one continuation is legal: %v", sent)
	}
	if got := s.totalTextItems(); got != 1 {
		t.Fatalf("text items = %d, want the one scene message", got)
	}
}

// A read-only result that waits for a running response keeps the passive scene
// ahead of its output and single continuation when response.done releases them.
func TestRealtimeSessionPassiveContextPrecedesDeferredToolResult(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, true, "whiteboard_capture_snapshot")
	if err := s.SendContextText("user", "the whiteboard scene", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_2", "status": "in_progress"},
	}))
	if err := s.SendToolResult("call_1", "whiteboard_capture_snapshot", `{"scene":"board"}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("the deferred result must wait for response.done: %v", sent)
	}
	if s.TakeToolResultResumed("call_1") {
		t.Fatal("a deferred result must not claim the running generation")
	}

	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 ||
		got[0] != "conversation.item.create" || got[1] != "conversation.item.create" || got[2] != "response.create" {
		t.Fatalf("unexpected deferred settle order: %v", got)
	}
	if text := itemText(t, sentItem(t, sent[0])); text != "the whiteboard scene" {
		t.Fatalf("first item = %q, want the queued passive scene", text)
	}
	if output := sentItem(t, sent[1]); output["type"] != "function_call_output" || output["call_id"] != "call_1" {
		t.Fatalf("the tool output must follow the queued scene: %v", output)
	}
	if countSentType(sent, "response.create") != 1 {
		t.Fatalf("exactly one continuation is legal: %v", sent)
	}
	if got := s.totalTextItems(); got != 1 {
		t.Fatalf("text items = %d, want the one scene message", got)
	}
}

// Passive context that arrives after the result must not be moved ahead of the
// output or the continuation it already queued.
func TestRealtimeSessionPassiveContextAfterToolResultStaysQueued(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, true, "whiteboard_capture_snapshot")
	if err := s.SendContextText("user", "the scene before the result", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_2", "status": "in_progress"},
	}))
	if err := s.SendToolResult("call_1", "whiteboard_capture_snapshot", `{"scene":"board"}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if err := s.SendContextText("user", "the scene after the result", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}

	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 3 || got[2] != "response.create" {
		t.Fatalf("only the context queued before the result may precede it: %v", got)
	}
	if text := itemText(t, sentItem(t, sent[0])); text != "the scene before the result" {
		t.Fatalf("first item = %q, want the pre-result scene", text)
	}
	if output := sentItem(t, sent[1]); output["type"] != "function_call_output" {
		t.Fatalf("second item must be the tool output: %v", output)
	}
	if got := s.totalTextItems(); got != 1 {
		t.Fatalf("text items = %d, want only the sent pre-result scene", got)
	}

	// With no response running, the late scene flushes silently after the turn.
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_3", "status": "in_progress"},
	}))
	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	sent = conn.sentEvents()
	if len(sent) != 4 || sent[3]["type"] != "conversation.item.create" {
		t.Fatalf("the late scene must flush silently after the continuation: %v", sentTypes(sent))
	}
	if text := itemText(t, sentItem(t, sent[3])); text != "the scene after the result" {
		t.Fatalf("late scene = %q", text)
	}
	if countSentType(sent, "response.create") != 1 {
		t.Fatalf("the late scene must not request a response: %v", sent)
	}
	if got := s.totalTextItems(); got != 2 {
		t.Fatalf("text items = %d, want both sent scenes", got)
	}
}

// A failed response abandons its tool turn: a late result is dropped instead of
// resuming a turn that is over, and the next turn must not be blocked by it.
func TestRealtimeSessionFailedResponseResetsToolTurn(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, false, "whiteboard_manage_board")
	if err := s.SendContextText("user", "the board is open", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	handleServerFrame(t, s, responseDoneFrame(responseStatusFailed, 0))
	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 1 || events[0].Type != insights.RealtimeEventError {
		t.Fatalf("a failed response must be reported: %+v", events)
	}

	if err := s.SendToolResult("call_1", "whiteboard_manage_board", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("a stale result for a dropped tool turn must be skipped: %v", sent)
	}
	if s.TakeToolResultResumed("call_1") {
		t.Fatal("a skipped result must not report a resumed generation")
	}

	// The dropped turn must not block a call the session really waits on.
	toolTurn(t, s, false, "whiteboard_manage_board")
	if err := s.SendToolResult("call_1", "whiteboard_manage_board", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	sent := conn.sentEvents()
	if got := sentTypes(sent); len(got) != 2 || got[0] != "conversation.item.create" || got[1] != "response.create" {
		t.Fatalf("the next tool turn must resume the conversation: %v", got)
	}
}

// A cancelled or incomplete response abandons its tool turn: its queued calls
// must never run, the turn closes once, and late results are skipped.
func TestRealtimeSessionAbandonedResponseDropsQueuedToolCalls(t *testing.T) {
	for _, status := range []string{responseStatusCancelled, responseStatusIncomplete} {
		t.Run(status, func(t *testing.T) {
			conn := &fakeConn{}
			s := newTestRealtimeSession(conn)

			handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
				"response": map[string]any{"id": "resp_1", "status": "in_progress"},
			}))
			// Context the response held back must not outlive it.
			if err := s.SendContextText("user", "the poll is closed", true); err != nil {
				t.Fatalf("SendContextText() error = %v", err)
			}
			handleServerFrame(t, s, toolCallFrame("call_1", "whiteboard_write_content"))
			handleServerFrame(t, s, toolCallFrame("call_2", "get_poll_results"))
			drainRealtimeEvents(t, s.Events())

			handleServerFrame(t, s, responseDoneFrame(status, 2))

			events := drainRealtimeEvents(t, s.Events())
			if len(events) != 1 || events[0].Type != insights.RealtimeEventTurnComplete {
				t.Fatalf("an %s response must only close the turn once: %+v", status, events)
			}
			if sent := conn.sentEvents(); len(sent) != 0 {
				t.Fatalf("an %s response must not send its calls or its queued context: %v", status, sent)
			}

			// A late result for a dropped call is skipped without sending
			// anything or starting a turn.
			if err := s.SendToolResult("call_1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
				t.Fatalf("SendToolResult() error = %v", err)
			}
			if sent := conn.sentEvents(); len(sent) != 0 {
				t.Fatalf("a late result for an abandoned call must not reach the socket: %v", sent)
			}
			if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
				t.Fatalf("a late result must not close the turn again: %+v", events)
			}
			if s.TakeToolResultResumed("call_1") {
				t.Fatal("a skipped result must not report a resumed generation")
			}

			// The abandoned turn must not block the next one.
			toolTurn(t, s, false, "get_poll_results")
			if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
				t.Fatalf("SendToolResult() error = %v", err)
			}
			sent := conn.sentEvents()
			if got := sentTypes(sent); len(got) != 2 || got[0] != "conversation.item.create" || got[1] != "response.create" {
				t.Fatalf("the next tool turn must resume the conversation: %v", got)
			}
		})
	}
}

// A result for a call the session never waited on must not reach the socket.
func TestRealtimeSessionSkipsResultForUnknownCall(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if err := s.SendToolResult("call_gone", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("a result for an unknown call must be skipped: %v", sent)
	}
	if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
		t.Fatalf("a skipped result must not close a turn: %+v", events)
	}
	if s.TakeToolResultResumed("call_gone") {
		t.Fatal("a skipped result must not report a resumed generation")
	}
}

// A stale result must not mutate the classification of the live batch.
func TestRealtimeSessionStaleResultKeepsBatchClassification(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	toolTurn(t, s, true, "whiteboard_write_content")
	if err := s.SendToolResult("call_gone", "evaluate_speech", "stale failure", true); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 0 {
		t.Fatalf("a stale result must not reach the socket: %v", sent)
	}
	if err := s.SendToolResult("call_1", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if sent := conn.sentEvents(); len(sent) != 1 {
		t.Fatalf("the genuine batch must still settle silently: %v", sent)
	}
	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 1 || events[0].Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("the genuine batch must still close the turn once: %+v", events)
	}
}

// A cancelled response closes its turn, and a barge-in surfaces as an
// interruption.
func TestRealtimeSessionCancelledResponseAndBargeIn(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_1", "status": "in_progress"},
	}))
	handleServerFrame(t, s, serverFrame(eventSpeechStarted, map[string]any{"item_id": "msg_1"}))
	handleServerFrame(t, s, responseDoneFrame("cancelled", 0))

	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 3 {
		t.Fatalf("expected thinking, interrupted and turn complete, got %+v", events)
	}
	if events[0].Type != insights.RealtimeEventThinking ||
		events[1].Type != insights.RealtimeEventInterrupted ||
		events[2].Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("unexpected events: %+v", events)
	}
}

func TestRealtimeSessionServerErrorEvents(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	handleServerFrame(t, s, serverFrame(eventError, map[string]any{
		"error": map[string]any{"code": "invalid_request_error", "message": "model not available"},
	}))
	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 1 || events[0].Type != insights.RealtimeEventError || events[0].Err == nil {
		t.Fatalf("a server error must surface: %+v", events)
	}
	if !strings.Contains(events[0].Err.Error(), "model not available") {
		t.Fatalf("unexpected error: %v", events[0].Err)
	}

	// A response race stays silent: the deferred queue settles it.
	handleServerFrame(t, s, serverFrame(eventError, map[string]any{
		"error": map[string]any{"message": "Cancellation failed: no active response found"},
	}))
	if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
		t.Fatalf("a recoverable race must not surface: %+v", events)
	}
}

func TestRealtimeSessionSessionReadiness(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if !handleServerFrame(t, s, serverFrame(eventSessionCreated, map[string]any{
		"session": map[string]any{"id": "sess_1", "model": DefaultRealtimeModel},
	})) {
		t.Fatal("the read loop must keep running after session.created")
	}
	if !handleServerFrame(t, s, serverFrame(eventSessionUpdated, map[string]any{
		"session": map[string]any{"id": "sess_1", "voice": DefaultRealtimeVoice},
	})) {
		t.Fatal("the read loop must keep running after session.updated")
	}
	if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
		t.Fatalf("session readiness must not emit events: %+v", events)
	}
}

// Ordinary client text items are counted for the diagnostic per-item fee; tool
// outputs, audio, response requests and the session config never are.
func TestRealtimeSessionTextItemCounting(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if err := s.SendContextText("user", "first", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendContextText("user", "second", true); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendAudio([]byte{1, 2}); err != nil {
		t.Fatalf("SendAudio() error = %v", err)
	}
	if err := s.Interrupt(); err != nil {
		t.Fatalf("Interrupt() error = %v", err)
	}
	if got := s.textItems; got != 2 {
		t.Fatalf("text items = %d, want 2", got)
	}

	// A tool output is not an ordinary text item.
	toolTurn(t, s, false, "get_poll_results")
	if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if got := s.textItems; got != 2 {
		t.Fatalf("a function_call_output must not be counted: text items = %d", got)
	}

	// Queued context is counted only once it really reaches the socket.
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_2", "status": "in_progress"},
	}))
	if err := s.SendContextText("user", "queued", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if got := s.textItems; got != 2 {
		t.Fatalf("a queued item must not be counted before it is sent: text items = %d", got)
	}
	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	if got := s.textItems; got != 3 {
		t.Fatalf("the flushed item must be counted: text items = %d", got)
	}
}

// Non-message events never count as text items, and every successful ordinary
// message is counted once, including context queued until the response ends.
func TestRealtimeSessionTextItemsExcludeNonMessageEvents(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if got := s.totalTextItems(); got != 0 {
		t.Fatalf("text items = %d, want 0", got)
	}
	if err := s.SendAudio([]byte{1, 2}); err != nil {
		t.Fatalf("SendAudio() error = %v", err)
	}
	if err := s.Interrupt(); err != nil {
		t.Fatalf("Interrupt() error = %v", err)
	}
	if err := s.send(outbound{event: buildSessionUpdate(DefaultRealtimeModel, DefaultRealtimeVoice, nil)}); err != nil {
		t.Fatalf("session.update error = %v", err)
	}
	if err := s.send(responseCreateEvent()); err != nil {
		t.Fatalf("response.create error = %v", err)
	}
	toolTurn(t, s, false, "get_poll_results")
	if err := s.SendToolResult("call_1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult() error = %v", err)
	}
	if got := s.totalTextItems(); got != 0 {
		t.Fatalf("excluded events counted as text items: %d", got)
	}

	// Context queued during a response is counted only when it is sent.
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_2", "status": "in_progress"},
	}))
	if err := s.SendContextText("system", "queued", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if got := s.totalTextItems(); got != 0 {
		t.Fatalf("a queued item was counted before it was sent: %d", got)
	}
	handleServerFrame(t, s, responseDoneFrame(responseStatusCompleted, 0))
	if got := s.totalTextItems(); got != 1 {
		t.Fatalf("flushed item count = %d, want 1", got)
	}

	// Multiple ordinary messages, passive and triggered, each count once.
	for i, trigger := range []bool{false, true, false} {
		if err := s.SendContextText("user", fmt.Sprintf("item-%d", i), trigger); err != nil {
			t.Fatalf("SendContextText() error = %v", err)
		}
	}
	if got := s.totalTextItems(); got != 4 {
		t.Fatalf("text items = %d, want 4", got)
	}
}

// failNthConn fails one chosen WriteJSON call so a test can prove an item is
// counted only after its own event reached the socket.
type failNthConn struct {
	*fakeConn
	mu     sync.Mutex
	writes int
	failAt int
}

func (c *failNthConn) WriteJSON(v any) error {
	c.mu.Lock()
	c.writes++
	fail := c.writes == c.failAt
	c.mu.Unlock()
	if fail {
		return errors.New("write failed")
	}
	return c.fakeConn.WriteJSON(v)
}

func (c *failNthConn) setFailAt(n int) {
	c.mu.Lock()
	c.writes = 0
	c.failAt = n
	c.mu.Unlock()
}

func TestRealtimeSessionTextItemCountsOnlySuccessfulSends(t *testing.T) {
	conn := &failNthConn{fakeConn: &fakeConn{}}
	s := newTestRealtimeSession(conn)

	conn.setFailAt(1)
	if err := s.SendContextText("user", "lost", false); err == nil {
		t.Fatal("a failed write must be reported")
	}
	if got := s.totalTextItems(); got != 0 {
		t.Fatalf("a failed send was counted: %d", got)
	}

	conn.setFailAt(0)
	if err := s.SendContextText("user", "kept", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if got := s.totalTextItems(); got != 1 {
		t.Fatalf("text items = %d, want 1", got)
	}

	// The item itself reached the socket, so it counts even when the trailing
	// response.create fails.
	conn.setFailAt(2)
	if err := s.SendContextText("user", "item-then-failed-response", true); err == nil {
		t.Fatal("the failed response.create must be reported")
	}
	if got := s.totalTextItems(); got != 2 {
		t.Fatalf("the sent item must count once: %d", got)
	}

	// A queued item that never flushes is never counted.
	handleServerFrame(t, s, serverFrame(eventResponseCreated, map[string]any{
		"response": map[string]any{"id": "resp_9", "status": "in_progress"},
	}))
	if err := s.SendContextText("system", "still-queued", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if got := s.totalTextItems(); got != 2 {
		t.Fatalf("an unsent queued item was counted: %d", got)
	}
}

// The periodic report and the final one at close each emit only the audio and
// text items not reported yet, so nothing is counted twice.
func TestRealtimeSessionTextItemUsageDeltasAcrossTickerAndClose(t *testing.T) {
	conn := &fakeConn{}
	start := time.Unix(4000, 0)
	var clock atomic.Int64
	clock.Store(start.UnixNano())

	s := newRealtimeSession(conn, testLogger())
	s.now = func() time.Time { return time.Unix(0, clock.Load()) }
	s.startedAt = start

	if err := s.SendContextText("user", "one", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendContextText("user", "two", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	clock.Store(start.Add(30 * time.Second).UnixNano())
	s.reportUsage()

	if err := s.SendContextText("user", "three", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	clock.Store(start.Add(45 * time.Second).UnixNano())
	s.reportUsage()
	s.reportUsage()

	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 2 {
		t.Fatalf("usage reports = %+v, want 2", events)
	}
	var totalAudio, totalItems uint64
	for i, ev := range events {
		if ev.Type != insights.RealtimeEventUsage {
			t.Fatalf("event %d = %+v, want usage", i, ev)
		}
		totalAudio += ev.AudioMillis
		totalItems += ev.TextItems
	}
	if events[0].AudioMillis != 30000 || events[0].TextItems != 2 {
		t.Errorf("first report = %+v, want 30000 ms and 2 items", events[0])
	}
	if events[1].AudioMillis != 15000 || events[1].TextItems != 1 {
		t.Errorf("final report = %+v, want 15000 ms and 1 item", events[1])
	}
	if totalAudio != 45000 || totalItems != 3 {
		t.Errorf("totals = %d ms, %d items, want 45000 ms and 3 items", totalAudio, totalItems)
	}
}

func TestRealtimeSessionReadLoopReportsFinalTextItemsOnce(t *testing.T) {
	conn := &fakeConn{
		block:    make(chan struct{}),
		incoming: []map[string]any{serverFrame(eventSessionCreated, map[string]any{"session": map[string]any{"id": "sess_1"}})},
	}
	start := time.Unix(5000, 0)
	var clock atomic.Int64
	clock.Store(start.UnixNano())

	s := newRealtimeSession(conn, testLogger())
	s.now = func() time.Time { return time.Unix(0, clock.Load()) }
	s.startedAt = start

	s.wg.Add(1)
	go s.readLoop()

	if err := s.SendContextText("user", "one", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	if err := s.SendContextText("user", "two", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	clock.Store(start.Add(60 * time.Second).UnixNano())
	s.reportUsage()

	if err := s.SendContextText("user", "three", false); err != nil {
		t.Fatalf("SendContextText() error = %v", err)
	}
	clock.Store(start.Add(90 * time.Second).UnixNano())
	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}

	var totalAudio, totalItems uint64
	reports := 0
	for _, ev := range drainRealtimeEvents(t, s.Events()) {
		if ev.Type != insights.RealtimeEventUsage {
			continue
		}
		reports++
		totalAudio += ev.AudioMillis
		totalItems += ev.TextItems
	}
	if reports != 2 {
		t.Fatalf("usage reports = %d, want the periodic one and the final one", reports)
	}
	if totalAudio != 90000 || totalItems != 3 {
		t.Fatalf("totals = %d ms, %d items, want 90000 ms and 3 items", totalAudio, totalItems)
	}
}

func TestRealtimeSessionUsageIsReportedWithoutDoubleCounting(t *testing.T) {
	conn := &fakeConn{}
	start := time.Unix(1000, 0)
	var clock atomic.Int64
	clock.Store(start.UnixNano())

	s := newRealtimeSession(conn, testLogger())
	s.now = func() time.Time { return time.Unix(0, clock.Load()) }
	s.startedAt = start

	clock.Store(start.Add(15 * time.Second).UnixNano())
	s.reportUsage()
	clock.Store(start.Add(30 * time.Second).UnixNano())
	s.reportUsage()
	// A repeated report without new time must not count the same span twice.
	s.reportUsage()
	clock.Store(start.Add(45 * time.Second).UnixNano())
	s.reportUsage()

	events := drainRealtimeEvents(t, s.Events())
	if len(events) != 3 {
		t.Fatalf("usage reports = %+v, want 3", events)
	}
	var total uint64
	for i, ev := range events {
		if ev.Type != insights.RealtimeEventUsage {
			t.Fatalf("event %d = %+v, want a usage report", i, ev)
		}
		if ev.AudioMillis != 15000 {
			t.Fatalf("report %d = %d ms, want 15000", i, ev.AudioMillis)
		}
		total += ev.AudioMillis
	}
	if total != 45000 {
		t.Fatalf("reported duration = %d, want 45000", total)
	}
}

// The final usage report covers the time since the last periodic one, so a
// teardown never loses the connected duration or counts it twice.
func TestRealtimeSessionReadLoopReportsFinalUsageOnce(t *testing.T) {
	conn := &fakeConn{
		block:    make(chan struct{}),
		incoming: []map[string]any{serverFrame(eventSessionCreated, map[string]any{"session": map[string]any{"id": "sess_1"}})},
	}
	start := time.Unix(2000, 0)
	var clock atomic.Int64
	clock.Store(start.UnixNano())

	s := newRealtimeSession(conn, testLogger())
	s.now = func() time.Time { return time.Unix(0, clock.Load()) }
	s.startedAt = start

	s.wg.Add(1)
	go s.readLoop()

	clock.Store(start.Add(60 * time.Second).UnixNano())
	s.reportUsage()

	clock.Store(start.Add(90 * time.Second).UnixNano())
	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}

	var total uint64
	reports := 0
	for _, ev := range drainRealtimeEvents(t, s.Events()) {
		if ev.Type == insights.RealtimeEventError {
			t.Fatalf("a session closed by the caller must not report an error: %+v", ev)
		}
		if ev.Type != insights.RealtimeEventUsage {
			continue
		}
		reports++
		total += ev.AudioMillis
	}
	if reports != 2 {
		t.Fatalf("usage reports = %d, want the periodic one and the final one", reports)
	}
	if total != 90000 {
		t.Fatalf("reported duration = %d, want the full 90000 ms", total)
	}
}

func TestRealtimeSessionReadLoopReportsSocketErrors(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)
	s.wg.Add(1)
	go s.readLoop()

	var events []insights.RealtimeEvent
	for ev := range s.Events() {
		events = append(events, ev)
	}
	if len(events) != 1 || events[0].Type != insights.RealtimeEventError || events[0].Err == nil {
		t.Fatalf("an unexpected socket drop must surface: %+v", events)
	}
	if !conn.closed {
		t.Fatal("the read loop must close the socket")
	}
}

func TestRealtimeSessionReadLoopRoutesServerEvents(t *testing.T) {
	conn := &fakeConn{incoming: []map[string]any{
		serverFrame(eventSpeechStarted, map[string]any{"item_id": "msg_1"}),
		serverFrame(eventUserTranscriptCompleted, map[string]any{"item_id": "msg_1", "transcript": "hello"}),
		serverFrame(eventResponseCreated, map[string]any{"response": map[string]any{"id": "resp_1", "status": "in_progress"}}),
		serverFrame(eventAgentAudioDelta, map[string]any{"delta": base64.StdEncoding.EncodeToString([]byte{9, 9})}),
		responseDoneFrame(responseStatusCompleted, 0),
	}}
	s := newTestRealtimeSession(conn)
	s.wg.Add(1)
	go s.readLoop()

	var events []insights.RealtimeEvent
	for ev := range s.Events() {
		events = append(events, ev)
	}
	var types []insights.RealtimeEventType
	for _, ev := range events {
		types = append(types, ev.Type)
	}
	want := []insights.RealtimeEventType{
		insights.RealtimeEventInterrupted,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventThinking,
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventTurnComplete,
		insights.RealtimeEventError,
	}
	if len(types) != len(want) {
		t.Fatalf("events = %v, want %v", types, want)
	}
	for i := range want {
		if types[i] != want[i] {
			t.Fatalf("events = %v, want %v", types, want)
		}
	}
	if events[3].AudioPCM24k[0] != 9 || events[3].AudioPCM24k[1] != 9 {
		t.Fatalf("unexpected audio delta: %+v", events[3])
	}
}

func TestRealtimeSessionCloseAndSendAfterClose(t *testing.T) {
	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if !conn.closed {
		t.Fatal("Close() must close the socket")
	}
	if err := s.SendAudio([]byte{1, 2}); !errors.Is(err, errRealtimeSessionClosed) {
		t.Fatalf("SendAudio() after close error = %v, want errRealtimeSessionClosed", err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("second Close() error = %v, want nil", err)
	}
}

func TestRealtimeSessionSendError(t *testing.T) {
	conn := &fakeConn{writeFail: errors.New("socket is broken")}
	s := newTestRealtimeSession(conn)

	if err := s.SendAudio([]byte{1, 2}); err == nil {
		t.Fatal("send errors must be reported")
	}
}

// A goroutine that emits after the read loop closed the stream must not panic.
func TestRealtimeSessionEmitAfterClose(t *testing.T) {
	conn := &fakeConn{block: make(chan struct{})}
	s := newTestRealtimeSession(conn)
	s.wg.Add(1)
	go s.readLoop()

	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	for range s.Events() {
	}

	if s.emit(insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete}) {
		t.Fatal("emit after close must report the closed stream")
	}
}

func TestRealtimeSessionMaxDurationEmitsGoAway(t *testing.T) {
	conn := &fakeConn{block: make(chan struct{})}
	s := newTestRealtimeSession(conn)
	s.wg.Add(1)
	go s.readLoop()
	go s.supervise(context.Background(), 5*time.Millisecond)

	select {
	case ev := <-s.Events():
		if ev.Type != insights.RealtimeEventGoAway {
			t.Fatalf("expected go_away, got %+v", ev)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for the go_away event")
	}

	for range s.Events() {
	}

	if !conn.closed {
		t.Fatal("max duration must close the socket")
	}
}

// A normal JSON send carries a write deadline, so a stalled socket cannot
// block the caller forever.
func TestRealtimeSessionSendSetsWriteDeadlines(t *testing.T) {
	prevTimeout := realtimeWriteTimeout
	realtimeWriteTimeout = time.Minute
	t.Cleanup(func() { realtimeWriteTimeout = prevTimeout })

	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)

	before := time.Now()
	if err := s.SendAudio([]byte{1, 2}); err != nil {
		t.Fatalf("SendAudio() error = %v", err)
	}

	deadlines := conn.writeDeadlineList()
	if len(deadlines) != 1 {
		t.Fatalf("write deadlines = %d, want one per JSON write", len(deadlines))
	}
	if !deadlines[0].After(before) || deadlines[0].After(before.Add(2*realtimeWriteTimeout)) {
		t.Fatalf("write deadline = %v, want one within %v of the send", deadlines[0], realtimeWriteTimeout)
	}
}

// A keepalive ping shares the write mutex with the JSON sends, so it waits for
// an in-flight send, and carries its own write deadline.
func TestRealtimeSessionPingIsSerializedWithSendsAndHasADeadline(t *testing.T) {
	prevTimeout := realtimeWriteTimeout
	realtimeWriteTimeout = time.Minute
	t.Cleanup(func() { realtimeWriteTimeout = prevTimeout })

	conn := &fakeConn{
		writeEntered: make(chan struct{}),
		writeRelease: make(chan struct{}),
	}
	s := newTestRealtimeSession(conn)

	sendDone := make(chan error, 1)
	go func() { sendDone <- s.SendAudio([]byte{1, 2}) }()
	select {
	case <-conn.writeEntered:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for the JSON send to start")
	}

	pingDone := make(chan error, 1)
	go func() { pingDone <- s.writePing() }()

	select {
	case err := <-pingDone:
		close(conn.writeRelease)
		t.Fatalf("ping wrote while a JSON send was in flight: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	if got := conn.controlCount(); got != 0 {
		close(conn.writeRelease)
		t.Fatalf("control frames = %d while the send is in flight, want none", got)
	}

	close(conn.writeRelease)
	if err := <-sendDone; err != nil {
		t.Fatalf("SendAudio() error = %v", err)
	}
	if err := <-pingDone; err != nil {
		t.Fatalf("writePing() error = %v", err)
	}

	controls := conn.controlMessages()
	if len(controls) != 1 || controls[0].messageType != websocket.PingMessage {
		t.Fatalf("controls = %+v, want one websocket ping", controls)
	}
	if remaining := time.Until(controls[0].deadline); remaining <= 0 || remaining > realtimeWriteTimeout {
		t.Fatalf("ping deadline = %v (remaining %v), want one within %v", controls[0].deadline, remaining, realtimeWriteTimeout)
	}
	if deadlines := conn.writeDeadlineList(); len(deadlines) != 2 {
		t.Fatalf("write deadlines = %d, want one for the send and one for the ping", len(deadlines))
	}
}

// A pong extends the read window, so a server reply keeps an otherwise idle
// socket alive.
func TestRealtimeSessionPongExtendsReadDeadline(t *testing.T) {
	prevWindow := realtimeReadWindow
	realtimeReadWindow = 100 * time.Millisecond
	t.Cleanup(func() { realtimeReadWindow = prevWindow })

	conn := &fakeConn{}
	newTestRealtimeSession(conn)

	handler := conn.pongHandlerFunc()
	if handler == nil {
		t.Fatal("the session installed no pong handler")
	}
	initial := conn.lastReadDeadline()
	if initial.IsZero() {
		t.Fatal("the session set no initial read deadline")
	}

	time.Sleep(5 * time.Millisecond)
	if err := handler("pong"); err != nil {
		t.Fatalf("pong handler error = %v", err)
	}
	refreshed := conn.lastReadDeadline()
	if !refreshed.After(initial) {
		t.Fatalf("read deadline = %v after pong, want it extended past %v", refreshed, initial)
	}
	if remaining := time.Until(refreshed); remaining <= 0 || remaining > realtimeReadWindow {
		t.Fatalf("refreshed read window = %v, want it within %v", remaining, realtimeReadWindow)
	}
}

// A failed keepalive ping reports one go_away and closes the socket; the read
// loop unblocked by the close must not add a second terminal event.
func TestRealtimeSessionPingFailureEmitsOneGoAway(t *testing.T) {
	prevPing := realtimePingInterval
	realtimePingInterval = 10 * time.Millisecond
	t.Cleanup(func() { realtimePingInterval = prevPing })

	conn := &fakeConn{
		block:       make(chan struct{}),
		controlFail: errors.New("ping write failed"),
	}
	s := newTestRealtimeSession(conn)
	s.wg.Add(2)
	go s.readLoop()
	go s.keepAlive()
	t.Cleanup(func() { _ = s.Close() })

	select {
	case ev := <-s.Events():
		if ev.Type != insights.RealtimeEventGoAway {
			t.Fatalf("expected go_away, got %+v", ev)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for the go_away event")
	}

	var rest []insights.RealtimeEvent
	timeout := time.After(2 * time.Second)
drain:
	for {
		select {
		case ev, ok := <-s.Events():
			if !ok {
				break drain
			}
			rest = append(rest, ev)
		case <-timeout:
			t.Fatal("timed out waiting for the event stream to close")
		}
	}
	for _, ev := range rest {
		if ev.Type == insights.RealtimeEventGoAway || ev.Type == insights.RealtimeEventError {
			t.Fatalf("duplicate terminal event after ping failure: %+v", ev)
		}
	}
	if !conn.isClosed() {
		t.Fatal("a failed ping must close the socket")
	}
	if conn.controlAttemptCount() == 0 {
		t.Fatal("the keepalive made no ping attempt")
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
}

// Close stops the keepalive before it returns, and no ping is written after
// the session closed.
func TestRealtimeSessionCloseStopsKeepalive(t *testing.T) {
	prevPing := realtimePingInterval
	realtimePingInterval = 5 * time.Millisecond
	t.Cleanup(func() { realtimePingInterval = prevPing })

	conn := &fakeConn{}
	s := newTestRealtimeSession(conn)
	s.wg.Add(1)
	go s.keepAlive()

	deadline := time.Now().Add(2 * time.Second)
	for conn.controlCount() == 0 && time.Now().Before(deadline) {
		time.Sleep(2 * time.Millisecond)
	}
	if conn.controlCount() == 0 {
		t.Fatal("the keepalive sent no ping")
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	after := conn.controlCount()
	time.Sleep(40 * time.Millisecond)
	if got := conn.controlCount(); got != after {
		t.Fatalf("pings after Close = %d, want %d", got, after)
	}
	if events := drainRealtimeEvents(t, s.Events()); len(events) != 0 {
		t.Fatalf("an intentional Close must emit no terminal event: %+v", events)
	}
}

// A read timeout racing max duration still emits one go_away and closes the
// socket.
func TestRealtimeSessionMaxDurationCoordinatesTerminalEvent(t *testing.T) {
	conn := &fakeConn{readFail: os.ErrDeadlineExceeded}
	s := newTestRealtimeSession(conn)
	s.wg.Add(1)
	go s.readLoop()
	go s.supervise(context.Background(), 5*time.Millisecond)

	var events []insights.RealtimeEvent
	timeout := time.After(2 * time.Second)
drain:
	for {
		select {
		case ev, ok := <-s.Events():
			if !ok {
				break drain
			}
			events = append(events, ev)
		case <-timeout:
			t.Fatal("timed out waiting for the session events to close")
		}
	}
	s.wg.Wait()

	goAways := 0
	for _, ev := range events {
		switch ev.Type {
		case insights.RealtimeEventGoAway:
			goAways++
		case insights.RealtimeEventError:
			t.Fatalf("a read timeout must not report an error: %+v", ev)
		}
	}
	if goAways != 1 {
		t.Fatalf("go_away events = %d, want exactly one: %+v", goAways, events)
	}
	if !conn.isClosed() {
		t.Fatal("the terminal event must close the socket")
	}
}
