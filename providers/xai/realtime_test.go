package xai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
)

// roundTrip normalizes a payload exactly like the websocket codec does.
func roundTrip(t *testing.T, v any) map[string]any {
	t.Helper()
	data, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	return decoded
}

func decodeServerEvent(t *testing.T, raw map[string]any) *serverEvent {
	t.Helper()
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	var msg serverEvent
	if err := json.Unmarshal(data, &msg); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}
	return &msg
}

func TestBuildSessionUpdate(t *testing.T) {
	fullInstruction := "You are a careful tutor. " + strings.Repeat("Never drop a rule. ", 200)
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"verbose": map[string]any{"type": "boolean"},
		},
	}
	event := roundTrip(t, buildSessionUpdate(DefaultRealtimeModel, DefaultRealtimeVoice, &insights.RealtimeSessionOptions{
		SystemInstruction: fullInstruction,
		Voice:             DefaultRealtimeVoice,
		SpeakingRate:      1,
		Tools: []*insights.MCPToolSpec{
			{Name: "get_room_info", Description: "Read the room", InputSchema: schema},
			nil,
			{Name: ""},
		},
	}))

	if event["type"] != "session.update" {
		t.Fatalf("event type = %v, want session.update", event["type"])
	}
	session, ok := event["session"].(map[string]any)
	if !ok {
		t.Fatalf("session payload missing: %v", event)
	}
	if session["model"] != DefaultRealtimeModel {
		t.Fatalf("session model = %v, want %s", session["model"], DefaultRealtimeModel)
	}
	if session["voice"] != DefaultRealtimeVoice {
		t.Fatalf("session voice = %v, want %s", session["voice"], DefaultRealtimeVoice)
	}
	if session["instructions"] != fullInstruction {
		t.Fatalf("the full locked instruction must be preserved: got %d chars, want %d", len(session["instructions"].(string)), len(fullInstruction))
	}
	for _, key := range []string{"output_modalities", "modalities", "truncation", "max_response_output_tokens", "temperature", "tool_choice", "prompt"} {
		if _, ok := session[key]; ok {
			t.Fatalf("unexpected OpenAI-only session field %q", key)
		}
	}
	turn, ok := session["turn_detection"].(map[string]any)
	if !ok {
		t.Fatalf("turn_detection missing: %v", session)
	}
	if len(turn) != 1 || turn["type"] != "server_vad" {
		t.Fatalf("turn_detection = %v, want only the documented server_vad type", turn)
	}

	audio, ok := session["audio"].(map[string]any)
	if !ok {
		t.Fatalf("audio config missing: %v", session)
	}
	input, ok := audio["input"].(map[string]any)
	if !ok {
		t.Fatalf("audio input missing: %v", audio)
	}
	if len(input) != 2 {
		t.Fatalf("audio input carries unexpected fields: %v", input)
	}
	if _, ok := input["noise_reduction"]; ok {
		t.Fatal("noise_reduction is an OpenAI-only input field")
	}
	inputFormat := input["format"].(map[string]any)
	if inputFormat["type"] != "audio/pcm" || inputFormat["rate"] != float64(inputSampleRate) {
		t.Fatalf("input format = %v, want audio/pcm at %d Hz", inputFormat, inputSampleRate)
	}
	transcription := input["transcription"].(map[string]any)
	if len(transcription) != 1 || transcription["model"] != inputTranscriptionModel {
		t.Fatalf("input transcription = %v, want only the model %s", transcription, inputTranscriptionModel)
	}
	if _, ok := transcription["language"]; ok {
		t.Fatal("the transcription language must stay auto-detected")
	}

	output := audio["output"].(map[string]any)
	if len(output) != 2 {
		t.Fatalf("audio output carries unexpected fields: %v", output)
	}
	outputFormat := output["format"].(map[string]any)
	if outputFormat["type"] != "audio/pcm" || outputFormat["rate"] != float64(outputSampleRate) {
		t.Fatalf("output format = %v, want audio/pcm at %d Hz", outputFormat, outputSampleRate)
	}
	if output["speed"] != float64(1) {
		t.Fatalf("output speed = %v, want 1", output["speed"])
	}

	tools, ok := session["tools"].([]any)
	if !ok || len(tools) != 1 {
		t.Fatalf("tools = %v, want the one named tool", session["tools"])
	}
	tool := tools[0].(map[string]any)
	if tool["type"] != "function" || tool["name"] != "get_room_info" || tool["description"] != "Read the room" {
		t.Fatalf("unexpected tool declaration: %v", tool)
	}
	if _, ok := tool["function"]; ok {
		t.Fatal("tool declarations must use the documented flat xAI shape")
	}
	parameters, ok := tool["parameters"].(map[string]any)
	if !ok || parameters["type"] != "object" {
		t.Fatalf("tool schema was not preserved: %v", tool["parameters"])
	}
	if len(parameters["properties"].(map[string]any)) != 1 {
		t.Fatalf("tool schema properties were not preserved: %v", parameters)
	}
}

func TestBuildSessionUpdateDefaults(t *testing.T) {
	event := roundTrip(t, buildSessionUpdate(DefaultRealtimeModel, "", nil))
	session := event["session"].(map[string]any)

	for _, key := range []string{"instructions", "voice", "tools"} {
		if _, ok := session[key]; ok {
			t.Fatalf("unset %s must not be sent: %v", key, session[key])
		}
	}
	output := session["audio"].(map[string]any)["output"].(map[string]any)
	if _, ok := output["speed"]; ok {
		t.Fatalf("an unset speaking rate must not send a speed: %v", output)
	}
}

func TestBuildToolsSkipsIncompleteSpecs(t *testing.T) {
	tools := buildTools([]*insights.MCPToolSpec{
		nil,
		{Description: "no name"},
		{Name: "no_schema"},
	})
	if len(tools) != 1 || tools[0]["name"] != "no_schema" {
		t.Fatalf("tools = %v, want only the named tool", tools)
	}
	if _, ok := tools[0]["parameters"]; ok {
		t.Fatalf("a missing schema must not send parameters: %v", tools[0])
	}
}

func TestOutputSpeed(t *testing.T) {
	tests := map[float32]float64{
		0:     0,
		-1:    0,
		0.2:   0.7,
		0.7:   0.7,
		1:     1,
		1.126: 1.13,
		1.5:   1.5,
		4:     1.5,
	}
	for rate, want := range tests {
		if got := outputSpeed(rate); got != want {
			t.Fatalf("outputSpeed(%v) = %v, want %v", rate, got, want)
		}
	}
}

func TestRealtimeEndpoint(t *testing.T) {
	tests := []struct {
		baseURL string
		model   string
		want    string
	}{
		{baseURL: "", model: DefaultRealtimeModel, want: "wss://api.grok.com/v1/realtime?model=grok-voice-3.0"},
		{baseURL: defaultBaseURL, model: DefaultRealtimeModel, want: "wss://api.grok.com/v1/realtime?model=grok-voice-3.0"},
		{baseURL: "https://api.grok.com/v1/realtime", model: "some-model", want: "wss://api.grok.com/v1/realtime?model=some-model"},
		{baseURL: DefaultRESTBaseURL, model: DefaultRealtimeModel, want: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0"},
		{baseURL: "https://api.x.ai/v1/realtime/", model: DefaultRealtimeModel, want: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0"},
		{baseURL: "http://127.0.0.1:8080/v1/realtime", model: "grok-voice-3.0", want: "ws://127.0.0.1:8080/v1/realtime?model=grok-voice-3.0"},
		{baseURL: "wss://example.test/v1/realtime?region=eu", model: "m", want: "wss://example.test/v1/realtime?model=m&region=eu"},
	}
	for _, tc := range tests {
		got, err := realtimeEndpoint(tc.baseURL, tc.model)
		if err != nil {
			t.Fatalf("realtimeEndpoint(%q, %q) error = %v", tc.baseURL, tc.model, err)
		}
		if got != tc.want {
			t.Fatalf("realtimeEndpoint(%q, %q) = %q, want %q", tc.baseURL, tc.model, got, tc.want)
		}
	}

	for _, bad := range []string{"wss://", "ftp://api.grok.com/v1/realtime", "not a url"} {
		if _, err := realtimeEndpoint(bad, "m"); err == nil {
			t.Fatalf("realtimeEndpoint(%q) must fail", bad)
		}
	}
}

// Any supplied endpoint, official or a custom gateway, resolves to the
// realtime path and the matching REST base.
func TestSuppliedEndpointsResolveToRealtimeAndREST(t *testing.T) {
	tests := []struct {
		endpoint     string
		wantRealtime string
		wantREST     string
	}{
		{endpoint: DefaultRESTBaseURL, wantRealtime: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0", wantREST: DefaultRESTBaseURL},
		{endpoint: "https://api.x.ai/v1/", wantRealtime: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0", wantREST: DefaultRESTBaseURL},
		{endpoint: "https://api.x.ai/v1/realtime", wantRealtime: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0", wantREST: DefaultRESTBaseURL},
		{endpoint: "https://api.x.ai/v1/realtime/", wantRealtime: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0", wantREST: DefaultRESTBaseURL},
		{endpoint: "wss://api.x.ai/v1", wantRealtime: "wss://api.x.ai/v1/realtime?model=grok-voice-3.0", wantREST: DefaultRESTBaseURL},
		{endpoint: DefaultRealtimeEndpoint, wantRealtime: "wss://api.grok.com/v1/realtime?model=grok-voice-3.0", wantREST: "https://api.grok.com/v1"},
		{endpoint: "https://api.grok.com/v1", wantRealtime: "wss://api.grok.com/v1/realtime?model=grok-voice-3.0", wantREST: "https://api.grok.com/v1"},
		{endpoint: "https://api.grok.com/v1/realtime/", wantRealtime: "wss://api.grok.com/v1/realtime?model=grok-voice-3.0", wantREST: "https://api.grok.com/v1"},
		{endpoint: "https://gw.example.com/v1", wantRealtime: "wss://gw.example.com/v1/realtime?model=grok-voice-3.0", wantREST: "https://gw.example.com/v1"},
		{endpoint: "wss://gw.example.com/v1/realtime", wantRealtime: "wss://gw.example.com/v1/realtime?model=grok-voice-3.0", wantREST: "https://gw.example.com/v1"},
	}

	for _, tc := range tests {
		t.Run(tc.endpoint, func(t *testing.T) {
			provider, err := NewProvider(&insights.ProviderAccount{
				ID:          "room_custom_provider_xai",
				Credentials: insights.CredentialsConfig{APIKey: "test-key"},
				Options:     map[string]interface{}{"endpoint": tc.endpoint},
			}, &insights.ServiceConfig{Provider: insights.ProviderXAI}, testLogger())
			if err != nil {
				t.Fatalf("NewProvider() error = %v", err)
			}
			typed := provider.(*XAIProvider)

			got, err := realtimeEndpoint(typed.account.GetOptionsString("endpoint", defaultBaseURL), ResolveRealtimeModel(typed.service))
			if err != nil {
				t.Fatalf("realtimeEndpoint() error = %v", err)
			}
			if got != tc.wantRealtime {
				t.Errorf("realtime endpoint = %q, want %q", got, tc.wantRealtime)
			}
			if rest := restBaseURL(typed.account); rest != tc.wantREST {
				t.Errorf("restBaseURL() = %q, want %q", rest, tc.wantREST)
			}
		})
	}
}

func TestTranslateServerEventAudioAndTranscripts(t *testing.T) {
	pcm := []byte{1, 2, 3, 4}

	tests := []struct {
		name  string
		raw   map[string]any
		check func(t *testing.T, events []insights.RealtimeEvent)
	}{
		{
			name: "speech started is a barge-in",
			raw:  map[string]any{"type": eventSpeechStarted, "item_id": "msg_1", "audio_start_ms": 10},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventInterrupted {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "speech stopped starts the agent turn",
			raw:  map[string]any{"type": eventSpeechStopped, "item_id": "msg_1"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventThinking {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "response started starts the agent turn",
			raw:  map[string]any{"type": eventResponseCreated, "response": map[string]any{"id": "resp_1", "status": "in_progress"}},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventThinking {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "audio delta is decoded",
			raw:  map[string]any{"type": eventAgentAudioDelta, "delta": encodeBase64(pcm)},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventAudioDelta {
					t.Fatalf("unexpected events: %+v", events)
				}
				if string(events[0].AudioPCM24k) != string(pcm) {
					t.Fatalf("audio = %v, want %v", events[0].AudioPCM24k, pcm)
				}
			},
		},
		{
			name: "an undecodable audio delta is dropped",
			raw:  map[string]any{"type": eventAgentAudioDelta, "delta": "%%%"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 0 {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "agent audio transcript delta",
			raw:  map[string]any{"type": eventAgentTranscriptDelta, "delta": "Hello"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventTranscriptAgent || events[0].Text != "Hello" || events[0].Final {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "agent text delta",
			raw:  map[string]any{"type": eventAgentTextDelta, "delta": "Text"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventTranscriptAgent || events[0].Text != "Text" {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "agent text delta under its earlier name",
			raw:  map[string]any{"type": eventAgentTextDeltaLegacy, "delta": "Legacy"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventTranscriptAgent || events[0].Text != "Legacy" {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "agent audio transcript done is final",
			raw:  map[string]any{"type": eventAgentTranscriptDone, "transcript": "Hello there"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventTranscriptAgent || events[0].Text != "Hello there" || !events[0].Final {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "user transcription update is cumulative, not final",
			raw:  map[string]any{"type": eventUserTranscriptUpdated, "item_id": "msg_1", "transcript": "Hello wor"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventTranscriptUser || events[0].Text != "Hello wor" || events[0].Final {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "user transcription completed is final",
			raw:  map[string]any{"type": eventUserTranscriptCompleted, "item_id": "msg_1", "transcript": "Hello world"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventTranscriptUser || events[0].Text != "Hello world" || !events[0].Final {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
		{
			name: "function call arguments done",
			raw: map[string]any{
				"type":      eventToolCallArgumentsDone,
				"call_id":   "call_1",
				"name":      "get_room_info",
				"arguments": `{"verbose":true}`,
			},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventToolCall {
					t.Fatalf("unexpected events: %+v", events)
				}
				if events[0].CallID != "call_1" || events[0].ToolName != "get_room_info" || events[0].ArgsJSON != `{"verbose":true}` {
					t.Fatalf("unexpected tool call: %+v", events[0])
				}
			},
		},
		{
			name: "a tool call without arguments defaults to an empty object",
			raw:  map[string]any{"type": eventToolCallArgumentsDone, "call_id": "call_1", "name": "get_room_info"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].ArgsJSON != "{}" {
					t.Fatalf("unexpected tool call: %+v", events)
				}
			},
		},
		{
			name: "a server error is a session error",
			raw:  map[string]any{"type": eventError, "error": map[string]any{"type": "invalid_request_error", "code": "invalid_request_error", "message": "model not available"}},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 1 || events[0].Type != insights.RealtimeEventError || events[0].Err == nil {
					t.Fatalf("unexpected events: %+v", events)
				}
				if !strings.Contains(events[0].Err.Error(), "model not available") || !strings.Contains(events[0].Err.Error(), "invalid_request_error") {
					t.Fatalf("unexpected error: %v", events[0].Err)
				}
			},
		},
		{
			name: "a cancellation race is recoverable",
			raw:  map[string]any{"type": eventError, "error": map[string]any{"code": "response_cancel_not_active", "message": "Cancellation failed: no active response found"}},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 0 {
					t.Fatalf("a recoverable race must not surface: %+v", events)
				}
			},
		},
		{
			name: "a message-only cancellation race is recoverable",
			raw:  map[string]any{"type": eventError, "error": map[string]any{"message": "Cancellation failed: no active response found"}},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 0 {
					t.Fatalf("a recoverable race must not surface: %+v", events)
				}
			},
		},
		{
			name: "an unknown event is ignored",
			raw:  map[string]any{"type": "rate_limits.updated"},
			check: func(t *testing.T, events []insights.RealtimeEvent) {
				if len(events) != 0 {
					t.Fatalf("unexpected events: %+v", events)
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tc.check(t, translateServerEvent(decodeServerEvent(t, tc.raw)))
		})
	}
}

func TestTranslateResponseDone(t *testing.T) {
	tests := []struct {
		status       string
		hasToolCalls bool
		want         insights.RealtimeEventType
	}{
		{status: responseStatusCompleted, want: insights.RealtimeEventTurnComplete},
		{status: "cancelled", want: insights.RealtimeEventTurnComplete},
		{status: "incomplete", want: insights.RealtimeEventTurnComplete},
		{status: responseStatusCompleted, hasToolCalls: true},
		{status: "cancelled", hasToolCalls: true, want: insights.RealtimeEventTurnComplete},
		{status: "incomplete", hasToolCalls: true, want: insights.RealtimeEventTurnComplete},
		{status: responseStatusFailed, want: insights.RealtimeEventError},
		{status: responseStatusFailed, hasToolCalls: true, want: insights.RealtimeEventError},
	}

	for _, tc := range tests {
		events := translateResponseDone(tc.status, tc.hasToolCalls)
		if tc.want == "" {
			if len(events) != 0 {
				t.Fatalf("translateResponseDone(%q, %v) = %+v, want none", tc.status, tc.hasToolCalls, events)
			}
			continue
		}
		if len(events) != 1 || events[0].Type != tc.want {
			t.Fatalf("translateResponseDone(%q, %v) = %+v, want %s", tc.status, tc.hasToolCalls, events, tc.want)
		}
		if tc.want == insights.RealtimeEventError && events[0].Err == nil {
			t.Fatal("a failed response must carry an error")
		}
	}
}

func TestFormatRealtimeToolOutputJSON(t *testing.T) {
	writeTool := "whiteboard_write_content"

	enriched := formatRealtimeToolOutputJSON(writeTool, `{"ok":true}`, false)
	var payload map[string]any
	if err := json.Unmarshal([]byte(enriched), &payload); err != nil {
		t.Fatalf("the enriched result is not JSON: %v", err)
	}
	if payload["status"] != insights.WriteToolHint || payload["ok"] != true {
		t.Fatalf("write result without the hint: %v", payload)
	}

	tests := map[string]string{
		`{"ok":true,"status":"done"}`: `{"ok":true,"status":"done"}`,
		`not json`:                    `not json`,
	}
	for input, want := range tests {
		if got := formatRealtimeToolOutputJSON(writeTool, input, false); got != want {
			t.Fatalf("formatRealtimeToolOutputJSON(%q) = %q, want %q", input, got, want)
		}
	}

	if got := formatRealtimeToolOutputJSON("get_poll_results", `{"votes":3}`, false); got != `{"votes":3}` {
		t.Fatalf("a read-only result must stay untouched: %s", got)
	}
	if got := formatRealtimeToolOutputJSON(reportOffTopicTool, `{"recorded":true}`, false); got != `{"recorded":true}` {
		t.Fatalf("the off-topic sentinel must stay untouched: %s", got)
	}
	failed := formatRealtimeToolOutputJSON(writeTool, "delegate rejected", true)
	if !strings.Contains(failed, `"error"`) || !strings.Contains(failed, "delegate rejected") || strings.Contains(failed, insights.WriteToolHint) {
		t.Fatalf("a failed result must be wrapped without the write hint: %s", failed)
	}
	if got := formatRealtimeToolOutputJSON(writeTool, ``, false); !strings.Contains(got, insights.WriteToolHint) {
		t.Fatalf("an empty write result must still carry the hint: %s", got)
	}
	if got := formatToolOutputJSON(``, false); got != `{}` {
		t.Fatalf("an empty result = %q, want {}", got)
	}
}

func TestFormatToolOutputJSONWrap(t *testing.T) {
	if got := formatToolOutputJSON("", true); got != `{"error":"tool call failed"}` {
		t.Fatalf("empty failure = %q, want the fallback", got)
	}
	if got := formatToolOutputJSON(`{"a":1}`, false); got != `{"a":1}` {
		t.Fatalf("successful result = %q, want it untouched", got)
	}
}

type fakeRealtimeServer struct {
	server   *httptest.Server
	dials    chan *http.Request
	frames   chan map[string]any
	finished chan struct{}

	finishOnce sync.Once
}

// newFakeRealtimeServer accepts one documented realtime websocket, records the
// handshake, then replays the given server events after session.update.
func newFakeRealtimeServer(t *testing.T, afterUpdate ...map[string]any) *fakeRealtimeServer {
	t.Helper()
	return newFakeRealtimeServerWithSetup(t, nil, afterUpdate...)
}

// newFakeRealtimeServerWithSetup also lets a test adjust the server end of the
// socket before the handshake.
func newFakeRealtimeServerWithSetup(t *testing.T, setup func(*websocket.Conn), afterUpdate ...map[string]any) *fakeRealtimeServer {
	t.Helper()

	fs := &fakeRealtimeServer{
		dials:    make(chan *http.Request, 1),
		frames:   make(chan map[string]any, 1),
		finished: make(chan struct{}),
	}
	upgrader := websocket.Upgrader{}
	fs.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fs.dials <- r.Clone(context.Background())
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() {
			_ = conn.Close()
			fs.finishOnce.Do(func() { close(fs.finished) })
		}()
		if setup != nil {
			setup(conn)
		}

		_ = conn.WriteJSON(map[string]any{"type": eventSessionCreated, "session": map[string]any{"id": "sess_1", "model": DefaultRealtimeModel}})

		var update map[string]any
		if err := conn.ReadJSON(&update); err != nil {
			return
		}
		fs.frames <- update

		_ = conn.WriteJSON(map[string]any{"type": eventSessionUpdated, "session": map[string]any{"id": "sess_1", "model": DefaultRealtimeModel, "voice": DefaultRealtimeVoice}})
		for _, frame := range afterUpdate {
			_ = conn.WriteJSON(frame)
		}
		for {
			var ignored map[string]any
			if err := conn.ReadJSON(&ignored); err != nil {
				return
			}
		}
	}))
	t.Cleanup(fs.server.Close)

	return fs
}

func newTestHTTPProvider(t *testing.T, endpoint string, service *insights.ServiceConfig) *XAIProvider {
	t.Helper()
	provider, err := NewProvider(&insights.ProviderAccount{
		ID:          "xai-test",
		Credentials: insights.CredentialsConfig{APIKey: "test-key"},
		Options:     map[string]interface{}{"endpoint": endpoint},
	}, service, testLogger())
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}
	return provider.(*XAIProvider)
}

func TestCreateRealtimeSessionConfiguresTheDocumentedSession(t *testing.T) {
	fs := newFakeRealtimeServer(t)
	provider := newTestHTTPProvider(t, fs.server.URL+"/v1/realtime", &insights.ServiceConfig{Provider: insights.ProviderXAI})

	const instruction = "Teach the lesson and stop for questions."
	session, err := provider.CreateRealtimeSession(context.Background(), "", &insights.RealtimeSessionOptions{
		SystemInstruction: instruction,
		Tools:             []*insights.MCPToolSpec{{Name: "get_room_info", Description: "Read the room"}},
	})
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })

	request := <-fs.dials
	if request.URL.Path != "/v1/realtime" {
		t.Fatalf("dialed path = %q, want /v1/realtime", request.URL.Path)
	}
	if got := request.URL.Query().Get("model"); got != DefaultRealtimeModel {
		t.Fatalf("dialed model = %q, want the default %s", got, DefaultRealtimeModel)
	}
	if got := request.Header.Get("Authorization"); got != "Bearer test-key" {
		t.Fatalf("Authorization header = %q, want the server-configured key", got)
	}

	frame := <-fs.frames
	if frame["type"] != "session.update" {
		t.Fatalf("first frame = %v, want session.update", frame["type"])
	}
	configured := frame["session"].(map[string]any)
	if configured["model"] != DefaultRealtimeModel || configured["voice"] != DefaultRealtimeVoice {
		t.Fatalf("session = %v, want model %s and voice %s", configured, DefaultRealtimeModel, DefaultRealtimeVoice)
	}
	if configured["instructions"] != instruction {
		t.Fatalf("instructions = %v, want the full instruction", configured["instructions"])
	}
	if tools, ok := configured["tools"].([]any); !ok || len(tools) != 1 {
		t.Fatalf("tools = %v, want one declaration", configured["tools"])
	}

	// The ready events are no session error: the stream stays open and silent.
	select {
	case ev := <-session.Events():
		t.Fatalf("unexpected event after session.updated: %+v", ev)
	case <-time.After(100 * time.Millisecond):
	}
}

// The configured realtime model is executed, and an explicit argument wins over
// it; the voice still resolves.
func TestCreateRealtimeSessionUsesTheConfiguredOrExplicitModelAndResolvesTheVoice(t *testing.T) {
	fs := newFakeRealtimeServer(t)
	provider := newTestHTTPProvider(t, fs.server.URL+"/v1/realtime", &insights.ServiceConfig{
		Provider: insights.ProviderXAI,
		Options: map[string]interface{}{
			"live_model":     "grok-voice-latest",
			"realtime_model": "grok-voice-2.0",
			"model":          "grok-voice-1.0",
			"default_voice":  "ara",
		},
	})

	session, err := provider.CreateRealtimeSession(context.Background(), "", nil)
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })

	if got := (<-fs.dials).URL.Query().Get("model"); got != "grok-voice-2.0" {
		t.Fatalf("dialed model = %q, want the configured grok-voice-2.0", got)
	}
	configured := (<-fs.frames)["session"].(map[string]any)
	if configured["model"] != "grok-voice-2.0" || configured["voice"] != "ara" {
		t.Fatalf("session = %v, want the configured model and the default voice", configured)
	}

	fsExplicit := newFakeRealtimeServer(t)
	explicitProvider := newTestHTTPProvider(t, fsExplicit.server.URL+"/v1/realtime", &insights.ServiceConfig{
		Provider: insights.ProviderXAI,
		Options:  map[string]interface{}{"realtime_model": "grok-voice-2.0"},
	})
	explicitSession, err := explicitProvider.CreateRealtimeSession(context.Background(), "grok-voice-3.0", nil)
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = explicitSession.Close() })
	if got := (<-fsExplicit.dials).URL.Query().Get("model"); got != "grok-voice-3.0" {
		t.Fatalf("dialed model = %q, want the explicit grok-voice-3.0", got)
	}
	if configured := (<-fsExplicit.frames)["session"].(map[string]any); configured["model"] != "grok-voice-3.0" {
		t.Fatalf("session = %v, want the explicit model", configured)
	}

	fsRoom := newFakeRealtimeServer(t)
	roomProvider := newTestHTTPProvider(t, fsRoom.server.URL+"/v1/realtime", &insights.ServiceConfig{
		Provider: insights.ProviderXAI,
		Options:  map[string]interface{}{"default_voice": "ara"},
	})
	roomSession, err := roomProvider.CreateRealtimeSession(context.Background(), "default", &insights.RealtimeSessionOptions{Voice: "leo"})
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = roomSession.Close() })
	if got := (<-fsRoom.dials).URL.Query().Get("model"); got != DefaultRealtimeModel {
		t.Fatalf("dialed model = %q, want the default %s", got, DefaultRealtimeModel)
	}
	if configured := (<-fsRoom.frames)["session"].(map[string]any); configured["voice"] != "leo" || configured["model"] != DefaultRealtimeModel {
		t.Fatalf("session = %v, want the room's voice with the default model", configured)
	}
}

func TestCreateRealtimeSessionReportsServerErrors(t *testing.T) {
	fs := newFakeRealtimeServer(t, map[string]any{
		"type":  eventError,
		"error": map[string]any{"type": "invalid_request_error", "code": "invalid_request_error", "message": "model not available"},
	})
	provider := newTestHTTPProvider(t, fs.server.URL+"/v1/realtime", &insights.ServiceConfig{Provider: insights.ProviderXAI})

	session, err := provider.CreateRealtimeSession(context.Background(), "", nil)
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })

	select {
	case ev := <-session.Events():
		if ev.Type != insights.RealtimeEventError || ev.Err == nil || !strings.Contains(ev.Err.Error(), "model not available") {
			t.Fatalf("unexpected event: %+v", ev)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for the server error")
	}
}

func TestCreateRealtimeSessionRejectsAFailedDial(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
	}))
	defer server.Close()

	provider := newTestHTTPProvider(t, server.URL+"/v1/realtime", &insights.ServiceConfig{Provider: insights.ProviderXAI})
	if _, err := provider.CreateRealtimeSession(context.Background(), "", nil); err == nil || !strings.Contains(err.Error(), "failed to connect to xai realtime session") {
		t.Fatalf("CreateRealtimeSession() error = %v, want a dial failure", err)
	}
}

func TestCreateRealtimeSessionRejectsAnInvalidEndpoint(t *testing.T) {
	provider := newTestHTTPProvider(t, "ftp://example.test/v1/realtime", &insights.ServiceConfig{Provider: insights.ProviderXAI})
	if _, err := provider.CreateRealtimeSession(context.Background(), "", nil); err == nil {
		t.Fatal("CreateRealtimeSession() with an invalid endpoint must fail")
	}
}

// The realtime handshake uses the configured auth header: Authorization sends
// the bearer token, a custom header sends the raw key, and the service-level
// realtime_auth_header wins over the account header.
func TestCreateRealtimeSessionUsesTheResolvedAuthHeader(t *testing.T) {
	tests := []struct {
		name           string
		accountOptions map[string]interface{}
		serviceOptions map[string]interface{}
		wantHeader     string
		wantValue      string
		absentHeader   string
	}{
		{
			name:       "default bearer authorization",
			wantHeader: "Authorization",
			wantValue:  "Bearer test-key",
		},
		{
			name:           "account auth_header carries the raw key",
			accountOptions: map[string]interface{}{"auth_header": "x-api-key"},
			wantHeader:     "x-api-key",
			wantValue:      "test-key",
			absentHeader:   "Authorization",
		},
		{
			name:           "service realtime_auth_header wins over the account header",
			accountOptions: map[string]interface{}{"auth_header": "x-api-key"},
			serviceOptions: map[string]interface{}{"realtime_auth_header": "X-Service-Key"},
			wantHeader:     "X-Service-Key",
			wantValue:      "test-key",
			absentHeader:   "x-api-key",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fs := newFakeRealtimeServer(t)
			accountOptions := map[string]interface{}{"endpoint": fs.server.URL + "/v1/realtime"}
			for key, value := range tc.accountOptions {
				accountOptions[key] = value
			}
			provider, err := NewProvider(&insights.ProviderAccount{
				ID:          "xai-test",
				Credentials: insights.CredentialsConfig{APIKey: "test-key"},
				Options:     accountOptions,
			}, &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: tc.serviceOptions}, testLogger())
			if err != nil {
				t.Fatalf("NewProvider() error = %v", err)
			}
			session, err := provider.CreateRealtimeSession(context.Background(), "", nil)
			if err != nil {
				t.Fatalf("CreateRealtimeSession() error = %v", err)
			}
			t.Cleanup(func() { _ = session.Close() })

			request := <-fs.dials
			if got := request.Header.Get(tc.wantHeader); got != tc.wantValue {
				t.Errorf("%s header = %q, want %q", tc.wantHeader, got, tc.wantValue)
			}
			if tc.absentHeader != "" && request.Header.Get(tc.absentHeader) != "" {
				t.Errorf("%s header = %q, want it absent", tc.absentHeader, request.Header.Get(tc.absentHeader))
			}
		})
	}
}

// Keepalive pings keep an idle session alive past the read window: the
// server's automatic pongs extend the client's read deadline.
func TestRealtimeSessionKeepaliveKeepsIdleSocketAlive(t *testing.T) {
	prevPing, prevWindow := realtimePingInterval, realtimeReadWindow
	realtimePingInterval = 15 * time.Millisecond
	realtimeReadWindow = 100 * time.Millisecond
	t.Cleanup(func() {
		realtimePingInterval, realtimeReadWindow = prevPing, prevWindow
	})

	fs := newFakeRealtimeServer(t)
	provider := newTestHTTPProvider(t, fs.server.URL+"/v1/realtime", &insights.ServiceConfig{Provider: insights.ProviderXAI})
	session, err := provider.CreateRealtimeSession(context.Background(), "", nil)
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })

	// The handshake completed; the session is now idle.
	<-fs.frames

	// Well past the read window: the pongs must have kept it alive.
	select {
	case ev := <-session.Events():
		t.Fatalf("pongs must keep an idle session alive, got %+v", ev)
	case <-time.After(350 * time.Millisecond):
	}
}

// A server that does not answer pings lets the read window expire: the session
// reports one go_away, closes the socket, still reports final usage and leaves
// the caller to redial.
func TestRealtimeSessionReadTimeoutEmitsOneGoAwayAndReportsUsage(t *testing.T) {
	prevPing, prevWindow := realtimePingInterval, realtimeReadWindow
	realtimePingInterval = 25 * time.Millisecond
	realtimeReadWindow = 120 * time.Millisecond
	t.Cleanup(func() {
		realtimePingInterval, realtimeReadWindow = prevPing, prevWindow
	})

	fs := newFakeRealtimeServerWithSetup(t, func(conn *websocket.Conn) {
		// Ignore the client's pings instead of answering with pongs.
		conn.SetPingHandler(func(string) error { return nil })
	})
	provider := newTestHTTPProvider(t, fs.server.URL+"/v1/realtime", &insights.ServiceConfig{Provider: insights.ProviderXAI})
	session, err := provider.CreateRealtimeSession(context.Background(), "", nil)
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })

	<-fs.frames
	started := time.Now()
	var first insights.RealtimeEvent
	select {
	case first = <-session.Events():
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for the read timeout")
	}
	if elapsed := time.Since(started); elapsed > time.Second {
		t.Fatalf("go_away took %v after the handshake, want it within the read window", elapsed)
	}
	if first.Type != insights.RealtimeEventGoAway {
		t.Fatalf("expected go_away, got %+v", first)
	}

	events := []insights.RealtimeEvent{first}
	timeout := time.After(2 * time.Second)
drain:
	for {
		select {
		case ev, ok := <-session.Events():
			if !ok {
				break drain
			}
			events = append(events, ev)
		case <-timeout:
			t.Fatal("timed out waiting for the session events to close")
		}
	}

	goAways := 0
	usage := false
	for _, ev := range events {
		switch ev.Type {
		case insights.RealtimeEventGoAway:
			goAways++
		case insights.RealtimeEventError:
			t.Fatalf("a read timeout must not report an error: %+v", ev)
		case insights.RealtimeEventUsage:
			if ev.AudioMillis > 0 {
				usage = true
			}
		}
	}
	if goAways != 1 {
		t.Fatalf("go_away events = %d, want exactly one: %+v", goAways, events)
	}
	if !usage {
		t.Fatalf("final usage report missing: %+v", events)
	}
	select {
	case <-fs.finished:
	case <-time.After(2 * time.Second):
		t.Fatal("the server connection stayed open after the read timeout")
	}
	if err := session.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
}

func encodeBase64(data []byte) string {
	return base64.StdEncoding.EncodeToString(data)
}
