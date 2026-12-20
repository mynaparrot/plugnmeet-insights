package google

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
	"google.golang.org/genai"
)

// newLiveStub answers the Live handshake and reports the setup message it got,
// so a test can assert the model that reaches the API.
func newLiveStub(t *testing.T, setup chan<- map[string]any) *httptest.Server {
	t.Helper()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := (&websocket.Upgrader{}).Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()

		_, data, err := conn.ReadMessage()
		if err != nil {
			return
		}
		message := map[string]any{}
		if err := json.Unmarshal(data, &message); err != nil {
			t.Errorf("setup message is not json: %v", err)
			return
		}
		setup <- message

		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		// Keep the socket open until the session closes it.
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(server.Close)

	return server
}

// TestCreateRealtimeSessionSendsTheModel verifies the setup message carries the
// resolved model, so a blank or "default" model never reaches the API.
func TestCreateRealtimeSessionSendsTheModel(t *testing.T) {
	tests := []struct {
		name     string
		model    string
		wantName string
	}{
		{name: "unset uses the built-in model", wantName: DefaultLiveModel},
		{name: "falls back on a blank model", model: "   ", wantName: DefaultLiveModel},
		{name: "falls back on the default keyword", model: "default", wantName: DefaultLiveModel},
		{name: "falls back on a mixed case default keyword", model: " DeFaUlT ", wantName: DefaultLiveModel},
		{name: "keeps an explicit model and trims it", model: " gemini-custom-live ", wantName: "gemini-custom-live"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			setup := make(chan map[string]any, 1)
			server := newLiveStub(t, setup)

			provider, err := NewProvider(context.Background(),
				&insights.ProviderAccount{
					Credentials: insights.CredentialsConfig{APIKey: "test-key"},
					Options: map[string]interface{}{
						"endpoint":    "ws" + strings.TrimPrefix(server.URL, "http"),
						"api_version": "v1beta",
					},
				},
				&insights.ServiceConfig{},
				logrus.New().WithField("test", "google-live"))
			if err != nil {
				t.Fatalf("NewProvider() error = %v", err)
			}

			session, err := provider.CreateRealtimeSession(context.Background(), tt.model, nil)
			if err != nil {
				t.Fatalf("CreateRealtimeSession() error = %v", err)
			}
			defer func() { _ = session.Close() }()

			select {
			case message := <-setup:
				setupMessage, ok := message["setup"].(map[string]any)
				if !ok {
					t.Fatalf("setup message = %v, want a setup object", message)
				}
				if got := setupMessage["model"]; got != "models/"+tt.wantName {
					t.Errorf("setup model = %v, want %q", got, "models/"+tt.wantName)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("no Live setup message was sent")
			}
		})
	}
}

func TestCreateRealtimeSessionSendsContextWindowCompression(t *testing.T) {
	setup := make(chan map[string]any, 1)
	server := newLiveStub(t, setup)

	provider, err := NewProvider(context.Background(),
		&insights.ProviderAccount{
			Credentials: insights.CredentialsConfig{APIKey: "test-key"},
			Options: map[string]interface{}{
				"endpoint":    "ws" + strings.TrimPrefix(server.URL, "http"),
				"api_version": "v1beta",
			},
		},
		&insights.ServiceConfig{},
		logrus.New().WithField("test", "google-live"))
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	session, err := provider.CreateRealtimeSession(context.Background(), "", nil)
	if err != nil {
		t.Fatalf("CreateRealtimeSession() error = %v", err)
	}
	defer func() { _ = session.Close() }()

	select {
	case message := <-setup:
		setupMessage, ok := message["setup"].(map[string]any)
		if !ok {
			t.Fatalf("setup message = %v, want a setup object", message)
		}
		compression, ok := setupMessage["contextWindowCompression"].(map[string]any)
		if !ok {
			t.Fatalf("setup compression = %v, want an object", setupMessage["contextWindowCompression"])
		}
		// Options without any envelope keep the legacy 36k/28k window.
		if got := compression["triggerTokens"]; got != "36000" {
			t.Errorf("setup trigger tokens = %v, want %q", got, "36000")
		}
		sliding, ok := compression["slidingWindow"].(map[string]any)
		if !ok {
			t.Fatalf("setup sliding window = %v, want an object", compression["slidingWindow"])
		}
		if got := sliding["targetTokens"]; got != "28000" {
			t.Errorf("setup target tokens = %v, want %q", got, "28000")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no Live setup message was sent")
	}
}

// newTestLiveSession builds a session with a valid logger, matching the entry
// the runtime injects.
func newTestLiveSession(conn liveConn) *liveSession {
	return newLiveSession(conn, logrus.NewEntry(logrus.New()))
}

// fakeConn records writes and replays scripted server messages.
type fakeConn struct {
	mu        sync.Mutex
	incoming  []*genai.LiveServerMessage
	realtime  []genai.LiveRealtimeInput
	contents  []genai.LiveClientContentInput
	tools     []genai.LiveToolResponseInput
	block     chan struct{}
	closed    bool
	writeFail error
	// wire records every write in one global order, so a test can prove where a
	// content, image or tool response reached the socket.
	wire []string
	// onToolResponse runs while a tool response is being written, so a test can
	// inspect the session state the write sees.
	onToolResponse func()
}

func (c *fakeConn) SendRealtimeInput(in genai.LiveRealtimeInput) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.writeFail != nil {
		return c.writeFail
	}
	c.realtime = append(c.realtime, in)
	c.wire = append(c.wire, "realtime:"+realtimeInputKind(in))
	return nil
}

func (c *fakeConn) SendClientContent(in genai.LiveClientContentInput) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.writeFail != nil {
		return c.writeFail
	}
	c.contents = append(c.contents, in)
	c.wire = append(c.wire, "content:"+liveContentText(in))
	return nil
}

func (c *fakeConn) SendToolResponse(in genai.LiveToolResponseInput) error {
	c.mu.Lock()
	if c.writeFail != nil {
		c.mu.Unlock()
		return c.writeFail
	}
	c.tools = append(c.tools, in)
	c.wire = append(c.wire, "tool:"+liveToolResponseName(in))
	hook := c.onToolResponse
	c.mu.Unlock()

	if hook != nil {
		hook()
	}
	return nil
}

// wireLog returns a copy of the global write order.
func (c *fakeConn) wireLog() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.wire...)
}

func realtimeInputKind(in genai.LiveRealtimeInput) string {
	switch {
	case in.Video != nil:
		return "image"
	case in.Audio != nil:
		return "audio"
	case in.Text != "":
		return "text"
	default:
		return "other"
	}
}

func liveContentText(in genai.LiveClientContentInput) string {
	if len(in.Turns) == 0 || in.Turns[0] == nil || len(in.Turns[0].Parts) == 0 || in.Turns[0].Parts[0] == nil {
		return ""
	}
	return in.Turns[0].Parts[0].Text
}

func liveToolResponseName(in genai.LiveToolResponseInput) string {
	if len(in.FunctionResponses) == 0 || in.FunctionResponses[0] == nil {
		return ""
	}
	return in.FunctionResponses[0].Name
}

func assertWire(t *testing.T, conn *fakeConn, want ...string) {
	t.Helper()
	got := conn.wireLog()
	if slices.Equal(got, want) {
		return
	}
	t.Fatalf("wire = %q, want %q", got, want)
}

func (c *fakeConn) Receive() (*genai.LiveServerMessage, error) {
	c.mu.Lock()
	if len(c.incoming) == 0 {
		block := c.block
		c.mu.Unlock()
		if block != nil {
			<-block
		}
		return nil, io.EOF
	}
	msg := c.incoming[0]
	c.incoming = c.incoming[1:]
	c.mu.Unlock()
	return msg, nil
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

func TestBuildLiveConnectConfig(t *testing.T) {
	opts := &insights.RealtimeSessionOptions{
		SystemInstruction: "You are a tutor.",
		Voice:             "Aoede",
		AgentLang:         "en-US",
		Tools: []*insights.MCPToolSpec{
			{
				Name:        "whiteboard_write_content",
				Description: "Write on the board",
				InputSchema: map[string]any{"type": "object"},
			},
			nil,
			{Name: ""},
		},
	}

	cfg := buildLiveConnectConfig(opts, nil)

	if len(cfg.ResponseModalities) != 1 || cfg.ResponseModalities[0] != genai.ModalityAudio {
		t.Fatalf("unexpected response modalities: %v", cfg.ResponseModalities)
	}
	if cfg.InputAudioTranscription == nil || cfg.OutputAudioTranscription == nil {
		t.Fatal("transcriptions must be enabled")
	}
	// A tiny envelope is clamped to the smallest window.
	assertLiveCompression(t, cfg, 20000, 12000)
	if cfg.RealtimeInputConfig == nil || cfg.RealtimeInputConfig.AutomaticActivityDetection == nil {
		t.Fatalf("automatic activity detection not configured: %+v", cfg.RealtimeInputConfig)
	}
	activity := cfg.RealtimeInputConfig.AutomaticActivityDetection
	// The responsive default start detection: a low sensitivity misses short
	// one-word answers ("yes", "B").
	if activity.StartOfSpeechSensitivity != "" {
		t.Fatalf("start sensitivity must stay at the provider default, got %s", activity.StartOfSpeechSensitivity)
	}
	if activity.EndOfSpeechSensitivity != genai.EndSensitivityLow {
		t.Fatalf("unexpected end sensitivity: %s", activity.EndOfSpeechSensitivity)
	}
	if activity.PrefixPaddingMs == nil || *activity.PrefixPaddingMs != 300 {
		t.Fatalf("unexpected prefix padding: %v", activity.PrefixPaddingMs)
	}
	if activity.SilenceDurationMs == nil || *activity.SilenceDurationMs != 1000 {
		t.Fatalf("unexpected silence duration: %v", activity.SilenceDurationMs)
	}
	if cfg.RealtimeInputConfig.TurnCoverage != genai.TurnCoverageTurnIncludesOnlyActivity {
		t.Fatalf("unexpected turn coverage: %s", cfg.RealtimeInputConfig.TurnCoverage)
	}
	if cfg.SystemInstruction == nil || len(cfg.SystemInstruction.Parts) != 1 || cfg.SystemInstruction.Parts[0].Text != "You are a tutor." {
		t.Fatalf("system instruction not mapped: %+v", cfg.SystemInstruction)
	}
	// The agent language describes the explanation flow, so the voice must never
	// lock the phonology of the output.
	if cfg.SpeechConfig == nil || cfg.SpeechConfig.LanguageCode != "" {
		t.Fatalf("the voice must not lock the spoken language: %+v", cfg.SpeechConfig)
	}
	if cfg.SpeechConfig.VoiceConfig == nil || cfg.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig == nil {
		t.Fatalf("voice not mapped: %+v", cfg.SpeechConfig)
	}
	if got := cfg.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName; got != "Aoede" {
		t.Fatalf("unexpected voice: %s", got)
	}
	if len(cfg.Tools) != 1 || len(cfg.Tools[0].FunctionDeclarations) != 1 {
		t.Fatalf("tools not mapped: %+v", cfg.Tools)
	}
	decl := cfg.Tools[0].FunctionDeclarations[0]
	if name := decl.Name; name != "whiteboard_write_content" {
		t.Fatalf("unexpected declaration name: %s", name)
	}
	// A blocking declaration would silence the rest of the turn.
	if decl.Behavior != genai.BehaviorNonBlocking {
		t.Fatalf("write tool behavior = %q, want %q", decl.Behavior, genai.BehaviorNonBlocking)
	}
}

func TestBuildLiveConnectConfigMinimal(t *testing.T) {
	cfg := buildLiveConnectConfig(&insights.RealtimeSessionOptions{}, nil)

	if cfg.SystemInstruction != nil {
		t.Fatal("empty options must not set a system instruction")
	}
	if cfg.SpeechConfig != nil {
		t.Fatal("empty options must not set a speech config")
	}
	if len(cfg.Tools) != 0 {
		t.Fatal("empty options must not declare tools")
	}
	// No envelope at all keeps the legacy window.
	assertLiveCompression(t, cfg, 36000, 28000)

	// An agent language without a voice still has no Live API counterpart.
	agent := buildLiveConnectConfig(&insights.RealtimeSessionOptions{AgentLang: "es-MX"}, nil)
	if agent.SpeechConfig != nil {
		t.Fatalf("an agent language alone must not set a speech config: %+v", agent.SpeechConfig)
	}
}

func TestBuildLiveConnectConfigSilenceDuration(t *testing.T) {
	tests := []struct {
		name    string
		service *insights.ServiceConfig
		want    int32
	}{
		{name: "omitted uses the default", service: nil, want: 1000},
		{name: "empty options use the default", service: &insights.ServiceConfig{}, want: 1000},
		{name: "blank uses the default", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "  "}}, want: 1000},
		{name: "default keyword uses the default", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "default"}}, want: 1000},
		{name: "configured value is honored", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "900"}}, want: 900},
		{name: "zero uses the default", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "0"}}, want: 1000},
		{name: "negative uses the default", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "-100"}}, want: 1000},
		{name: "invalid uses the default", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "fast"}}, want: 1000},
		{name: "above int32 uses the default", service: &insights.ServiceConfig{Options: map[string]interface{}{"silence_duration_ms": "2147483648"}}, want: 1000},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := buildLiveConnectConfig(&insights.RealtimeSessionOptions{SystemInstruction: "You are a tutor.", Voice: "Aoede"}, tt.service)
			activity := cfg.RealtimeInputConfig.AutomaticActivityDetection
			if activity == nil {
				t.Fatal("automatic activity detection not configured")
			}
			if activity.SilenceDurationMs == nil || *activity.SilenceDurationMs != tt.want {
				t.Fatalf("silence duration = %v, want %d", activity.SilenceDurationMs, tt.want)
			}
			if activity.EndOfSpeechSensitivity != genai.EndSensitivityLow {
				t.Fatalf("unexpected end sensitivity: %s", activity.EndOfSpeechSensitivity)
			}
			if activity.PrefixPaddingMs == nil || *activity.PrefixPaddingMs != 300 {
				t.Fatalf("unexpected prefix padding: %v", activity.PrefixPaddingMs)
			}
			if cfg.RealtimeInputConfig.TurnCoverage != genai.TurnCoverageTurnIncludesOnlyActivity {
				t.Fatalf("unexpected turn coverage: %s", cfg.RealtimeInputConfig.TurnCoverage)
			}
		})
	}
}

func assertLiveCompression(t *testing.T, cfg *genai.LiveConnectConfig, wantTrigger, wantTarget int64) {
	t.Helper()
	compression := cfg.ContextWindowCompression
	if compression == nil || compression.TriggerTokens == nil || compression.SlidingWindow == nil || compression.SlidingWindow.TargetTokens == nil {
		t.Fatalf("context window compression not configured: %+v", compression)
	}
	if got := *compression.TriggerTokens; got != wantTrigger {
		t.Errorf("trigger tokens = %d, want %d", got, wantTrigger)
	}
	if got := *compression.SlidingWindow.TargetTokens; got != wantTarget {
		t.Errorf("target tokens = %d, want %d", got, wantTarget)
	}
}

// optionsWithEnvelopeTokens builds session options whose static envelope is
// exactly tokens long, sized the way the estimator sizes it.
func optionsWithEnvelopeTokens(t *testing.T, tokens int, tools []*insights.MCPToolSpec) *insights.RealtimeSessionOptions {
	t.Helper()
	decl, err := json.Marshal(tools)
	if err != nil {
		t.Fatalf("marshal tools: %v", err)
	}
	instructionChars := tokens*4 - len(decl)
	if instructionChars <= 0 {
		t.Fatalf("the tool declarations alone exceed a %d token envelope", tokens)
	}
	return &insights.RealtimeSessionOptions{
		SystemInstruction: strings.Repeat("i", instructionChars),
		Tools:             tools,
	}
}

// The compression thresholds follow the static envelope a session resends on
// every turn, so a session with fewer tools keeps a smaller window instead of a
// fixed oversized one, while a full-capability session keeps today's window.
func TestLiveContextCompressionTokens(t *testing.T) {
	notepadTools := []*insights.MCPToolSpec{
		{Name: "notepad_read", Description: "read the shared notepad"},
		{Name: "notepad_write_content", Description: "write to the shared notepad"},
	}
	fullTools := []*insights.MCPToolSpec{
		{Name: "whiteboard_write_content", Description: "write on the board", InputSchema: map[string]any{"type": "object"}},
		{Name: "whiteboard_capture_snapshot", Description: "capture the board", InputSchema: map[string]any{"type": "object"}},
	}

	tests := []struct {
		name                    string
		opts                    *insights.RealtimeSessionOptions
		wantTrigger, wantTarget int64
	}{
		{name: "nil options keep the legacy window", wantTrigger: 36000, wantTarget: 28000},
		{name: "empty options keep the legacy window", opts: &insights.RealtimeSessionOptions{}, wantTrigger: 36000, wantTarget: 28000},
		{name: "full envelope keeps today's window", opts: optionsWithEnvelopeTokens(t, 17500, fullTools), wantTrigger: 36000, wantTarget: 28000},
		{name: "notepad-only envelope shrinks the window", opts: optionsWithEnvelopeTokens(t, 6500, notepadTools), wantTrigger: 25000, wantTarget: 17000},
		{name: "tiny envelope is clamped to the minimum window", opts: &insights.RealtimeSessionOptions{SystemInstruction: "You are a tutor."}, wantTrigger: 20000, wantTarget: 12000},
		{name: "huge envelope caps the trigger", opts: optionsWithEnvelopeTokens(t, 60000, fullTools), wantTrigger: 64000, wantTarget: 60000},
		{name: "enormous envelope still keeps the target below the trigger", opts: optionsWithEnvelopeTokens(t, 200000, fullTools), wantTrigger: 64000, wantTarget: 60000},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			trigger, target := LiveContextCompressionTokens(tc.opts)
			if trigger != tc.wantTrigger || target != tc.wantTarget {
				t.Fatalf("compression tokens = %d/%d, want %d/%d", trigger, target, tc.wantTrigger, tc.wantTarget)
			}
			if target >= trigger {
				t.Errorf("target %d must stay below the trigger %d", target, trigger)
			}
		})
	}
}

func TestBuildFunctionDeclarations(t *testing.T) {
	decls := buildFunctionDeclarations([]*insights.MCPToolSpec{
		{Name: "a", Description: "first"},
		{Name: "b", InputSchema: map[string]any{"type": "object", "properties": map[string]any{}}},
	})

	if len(decls) != 2 {
		t.Fatalf("expected 2 declarations, got %d", len(decls))
	}
	if decls[0].ParametersJsonSchema != nil {
		t.Fatal("declaration without schema must not set a schema")
	}
	if decls[1].ParametersJsonSchema == nil {
		t.Fatal("schema was not passed through")
	}
	// Behavior belongs to the live protocol only; a plain chat request must not
	// carry it.
	for _, decl := range decls {
		if decl.Behavior != "" {
			t.Fatalf("%s: chat declaration must not set behavior, got %q", decl.Name, decl.Behavior)
		}
	}
}

func TestBuildLiveFunctionDeclarations(t *testing.T) {
	decls := buildLiveFunctionDeclarations([]*insights.MCPToolSpec{
		{Name: "whiteboard_draw_diagram"},
		{Name: "create_poll"},
		{Name: "get_poll_results"},
		{Name: "ext_lookup_school_calendar"},
		{Name: "evaluate_speech"},
	})

	want := map[string]genai.Behavior{
		"whiteboard_draw_diagram":    genai.BehaviorNonBlocking,
		"create_poll":                genai.BehaviorNonBlocking,
		"get_poll_results":           "",
		"ext_lookup_school_calendar": "",
		"evaluate_speech":            "",
	}
	for _, decl := range decls {
		behavior, ok := want[decl.Name]
		if !ok {
			t.Fatalf("unexpected declaration %q", decl.Name)
		}
		if decl.Behavior != behavior {
			t.Errorf("%s: behavior = %q, want %q", decl.Name, decl.Behavior, behavior)
		}
	}
}

func TestIsReadOnlyTool(t *testing.T) {
	readOnly := []string{
		"notepad_read",
		"whiteboard_capture_snapshot",
		"get_poll_results",
		"get_room_info",
		"fetch_external_knowledge",
		"ext_lookup_school_calendar",
		"evaluate_speech",
	}
	for _, name := range readOnly {
		if !insights.IsReadOnlyTool(name) {
			t.Errorf("%s must be read-only", name)
		}
	}
	for _, name := range []string{"notepad_write", "whiteboard_draw_diagram", "create_poll"} {
		if insights.IsReadOnlyTool(name) {
			t.Errorf("%s must not be read-only", name)
		}
	}
}

func TestTranslateServerMessage(t *testing.T) {
	msg := &genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{
			Interrupted:               true,
			InputTranscription:        &genai.Transcription{Text: "hello", Finished: true},
			OutputTranscription:       &genai.Transcription{Text: "hi there", Finished: true},
			InterimInputTranscription: &genai.Transcription{Text: "hel"},
			ModelTurn: &genai.Content{
				Role: genai.RoleModel,
				Parts: []*genai.Part{
					{InlineData: &genai.Blob{MIMEType: "audio/pcm;rate=24000", Data: []byte{1, 2, 3, 4}}},
					nil,
					{Text: "ignored"},
				},
			},
			TurnComplete: true,
		},
		ToolCall: &genai.LiveServerToolCall{
			FunctionCalls: []*genai.FunctionCall{
				{ID: "call-1", Name: "create_quiz_or_poll", Args: map[string]any{"question": "2+2?"}},
				nil,
			},
		},
		UsageMetadata: &genai.UsageMetadata{PromptTokenCount: 11, ResponseTokenCount: 7, CachedContentTokenCount: 4},
		GoAway:        &genai.LiveServerGoAway{TimeLeft: 10 * time.Second},
	}

	events := translateServerMessage(msg)

	var types []insights.RealtimeEventType
	for _, ev := range events {
		types = append(types, ev.Type)

		switch ev.Type {
		case insights.RealtimeEventAudioDelta:
			if string(ev.AudioPCM24k) != string([]byte{1, 2, 3, 4}) {
				t.Fatalf("unexpected audio: %v", ev.AudioPCM24k)
			}
		case insights.RealtimeEventTranscriptUser:
			if ev.Text != "hello" && ev.Text != "hel" {
				t.Fatalf("unexpected user transcript: %q", ev.Text)
			}
		case insights.RealtimeEventTranscriptAgent:
			if ev.Text != "hi there" || !ev.Final {
				t.Fatalf("unexpected agent transcript: %+v", ev)
			}
		case insights.RealtimeEventToolCall:
			if ev.CallID != "call-1" || ev.ToolName != "create_quiz_or_poll" {
				t.Fatalf("unexpected tool call: %+v", ev)
			}
			var args map[string]any
			if err := json.Unmarshal([]byte(ev.ArgsJSON), &args); err != nil {
				t.Fatalf("args are not JSON: %v", err)
			}
			if args["question"] != "2+2?" {
				t.Fatalf("unexpected args: %v", args)
			}
		case insights.RealtimeEventUsage:
			if ev.InputTokens != 11 || ev.OutputTokens != 7 || ev.CachedInputTokens != 4 {
				t.Fatalf("unexpected usage: %+v", ev)
			}
		}
	}

	want := []insights.RealtimeEventType{
		insights.RealtimeEventInterrupted,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventThinking,
		insights.RealtimeEventTranscriptAgent,
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventTurnComplete,
		insights.RealtimeEventToolCall,
		insights.RealtimeEventUsage,
		insights.RealtimeEventGoAway,
	}
	if len(types) != len(want) {
		t.Fatalf("expected %d events, got %d: %v", len(want), len(types), types)
	}
	for i := range want {
		if types[i] != want[i] {
			t.Fatalf("event %d: expected %s, got %s", i, want[i], types[i])
		}
	}
}

func TestTranslateUsageMetadata(t *testing.T) {
	// Text, audio and video input, the cached subset of text and audio, an
	// audio-only response, plus thinking and tool result tokens, which Gemini
	// reports beside the prompt and the response counts.
	ev := translateUsageMetadata(&genai.UsageMetadata{
		PromptTokenCount:        100,
		CachedContentTokenCount: 40,
		ResponseTokenCount:      20,
		ThoughtsTokenCount:      5,
		ToolUsePromptTokenCount: 8,
		PromptTokensDetails: []*genai.ModalityTokenCount{
			{Modality: genai.MediaModalityText, TokenCount: 60},
			{Modality: genai.MediaModalityAudio, TokenCount: 25},
			{Modality: genai.MediaModalityVideo, TokenCount: 15},
			nil,
		},
		ToolUsePromptTokensDetails: []*genai.ModalityTokenCount{
			{Modality: genai.MediaModalityText, TokenCount: 8},
		},
		CacheTokensDetails: []*genai.ModalityTokenCount{
			{Modality: genai.MediaModalityText, TokenCount: 30},
			{Modality: genai.MediaModalityAudio, TokenCount: 10},
		},
		ResponseTokensDetails: []*genai.ModalityTokenCount{
			{Modality: genai.MediaModalityAudio, TokenCount: 20},
		},
	})

	if ev.Type != insights.RealtimeEventUsage {
		t.Fatalf("unexpected event type: %s", ev.Type)
	}
	// Tool results are input and thinking tokens are output.
	if ev.InputTokens != 108 || ev.OutputTokens != 25 || ev.CachedInputTokens != 40 {
		t.Errorf("totals = (%d, %d, %d), want (108, 25, 40)", ev.InputTokens, ev.OutputTokens, ev.CachedInputTokens)
	}
	if ev.ToolUsePromptTokens != 8 {
		t.Errorf("tool use prompt tokens = %d, want 8", ev.ToolUsePromptTokens)
	}
	if ev.TextInputTokens != 68 || ev.AudioInputTokens != 25 || ev.ImageInputTokens != 15 {
		t.Errorf("input split = (%d, %d, %d), want (68, 25, 15)",
			ev.TextInputTokens, ev.AudioInputTokens, ev.ImageInputTokens)
	}
	if ev.CachedTextInputTokens != 30 || ev.CachedAudioInputTokens != 10 || ev.CachedImageInputTokens != 0 {
		t.Errorf("cached split = (%d, %d, %d), want (30, 10, 0)",
			ev.CachedTextInputTokens, ev.CachedAudioInputTokens, ev.CachedImageInputTokens)
	}
	if ev.TextOutputTokens != 5 || ev.AudioOutputTokens != 20 || ev.ThinkingOutputTokens != 5 {
		t.Errorf("output split = (%d, %d, thinking %d), want (5, 20, thinking 5)",
			ev.TextOutputTokens, ev.AudioOutputTokens, ev.ThinkingOutputTokens)
	}

	// A text turn reports no detail at all: everything is text.
	text := translateUsageMetadata(&genai.UsageMetadata{PromptTokenCount: 12, ResponseTokenCount: 7})
	if text.InputTokens != 12 || text.OutputTokens != 7 || text.TextOutputTokens != 7 {
		t.Errorf("unexpected text usage: %+v", text)
	}
	if text.AudioInputTokens != 0 || text.ImageInputTokens != 0 || text.ThinkingOutputTokens != 0 {
		t.Errorf("a text turn must not report audio, image or thinking tokens: %+v", text)
	}
}

// Gemini attaches the same usageMetadata to more than one message of one
// generation, so the same counts must be billed once per turn.
func TestTranslateServerMessageDropsRepeatedUsageInOneTurn(t *testing.T) {
	countUsage := func(events []insights.RealtimeEvent) int {
		n := 0
		for _, ev := range events {
			if ev.Type == insights.RealtimeEventUsage {
				n++
			}
		}
		return n
	}

	var tr liveTranscripts
	usage := func() *genai.UsageMetadata {
		return &genai.UsageMetadata{PromptTokenCount: 11, ResponseTokenCount: 7}
	}

	first := translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)
	if got := countUsage(first); got != 1 {
		t.Fatalf("first usage events = %d, want 1", got)
	}
	repeat := translateServerMessageWithState(&genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{TurnComplete: true},
		UsageMetadata: usage(),
	}, &tr)
	if got := countUsage(repeat); got != 0 {
		t.Fatalf("a repeated usage report must be billed once, got %d events", got)
	}

	// The next turn bills its own report again, even with the same counts.
	next := translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)
	if got := countUsage(next); got != 1 {
		t.Fatalf("next turn usage events = %d, want 1", got)
	}
}

// A DISTINCT report inside one turn is a cumulative or corrected update, so it
// must reach the accounting: only a report that bills the very same counters is
// a duplicate.
func TestTranslateServerMessageKeepsDistinctUsageInOneTurn(t *testing.T) {
	var tr liveTranscripts
	usageEvents := func(events []insights.RealtimeEvent) []insights.RealtimeEvent {
		var out []insights.RealtimeEvent
		for _, ev := range events {
			if ev.Type == insights.RealtimeEventUsage {
				out = append(out, ev)
			}
		}
		return out
	}

	first := usageEvents(translateServerMessageWithState(&genai.LiveServerMessage{
		UsageMetadata: &genai.UsageMetadata{PromptTokenCount: 100, ResponseTokenCount: 10},
	}, &tr))
	// The same generation updates its response count and adds tool use tokens.
	second := usageEvents(translateServerMessageWithState(&genai.LiveServerMessage{
		UsageMetadata: &genai.UsageMetadata{PromptTokenCount: 100, ResponseTokenCount: 25, ToolUsePromptTokenCount: 12},
	}, &tr))
	// A cumulative prompt update is a new report too.
	third := usageEvents(translateServerMessageWithState(&genai.LiveServerMessage{
		UsageMetadata: &genai.UsageMetadata{PromptTokenCount: 140, ResponseTokenCount: 25, ToolUsePromptTokenCount: 12},
	}, &tr))

	if len(first) != 1 || len(second) != 1 || len(third) != 1 {
		t.Fatalf("usage events = %d/%d/%d, want one per distinct report", len(first), len(second), len(third))
	}
	if second[0].OutputTokens != 25 || third[0].InputTokens != 152 {
		t.Errorf("distinct reports = %+v / %+v", second[0], third[0])
	}
}

// Gemini repeats one report in a different message shape (extra zero modality
// details, another order), which must still count as the same billing.
func TestTranslateServerMessageDropsSameCountsInAnotherShape(t *testing.T) {
	var tr liveTranscripts
	countUsage := func(events []insights.RealtimeEvent) int {
		n := 0
		for _, ev := range events {
			if ev.Type == insights.RealtimeEventUsage {
				n++
			}
		}
		return n
	}

	um := &genai.UsageMetadata{
		PromptTokenCount:   100,
		ResponseTokenCount: 20,
		PromptTokensDetails: []*genai.ModalityTokenCount{
			{Modality: genai.MediaModalityAudio, TokenCount: 30},
		},
	}
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: um}, &tr)); got != 1 {
		t.Fatalf("first usage events = %d, want 1", got)
	}

	// The same counts, reported again with the details split into another order
	// and one zero entry: the billed numbers did not change.
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{
		UsageMetadata: &genai.UsageMetadata{
			PromptTokenCount:   100,
			ResponseTokenCount: 20,
			PromptTokensDetails: []*genai.ModalityTokenCount{
				{Modality: genai.MediaModalityText, TokenCount: 0},
				{Modality: genai.MediaModalityAudio, TokenCount: 30},
			},
		},
	}, &tr)); got != 0 {
		t.Fatalf("a repeated report in another shape billed %d events, want 0", got)
	}
}

// A report that only corrects one modality's cache-write counter is not a
// repeat: every billable counter the event carries must take part in the
// duplicate check. Gemini leaves the per-modality cache writes at zero today,
// but a future correction must not be dropped silently.
func TestUsageEventEmitsModalityOnlyCacheWriteCorrection(t *testing.T) {
	um := &genai.UsageMetadata{PromptTokenCount: 100, ResponseTokenCount: 20, CachedContentTokenCount: 40}
	corrections := map[string]func(ev *insights.RealtimeEvent){
		"text":  func(ev *insights.RealtimeEvent) { ev.CacheWriteTextInputTokens = 25 },
		"audio": func(ev *insights.RealtimeEvent) { ev.CacheWriteAudioInputTokens = 25 },
		"image": func(ev *insights.RealtimeEvent) { ev.CacheWriteImageInputTokens = 25 },
	}
	for name, correct := range corrections {
		tr := liveTranscripts{}
		// The report already billed in this turn, before the modality detail
		// arrived.
		previous := translateUsageMetadata(um)
		correct(&previous)
		tr.lastUsage = &previous

		if _, ok := tr.usageEvent(um); !ok {
			t.Errorf("a %s cache-write correction was dropped as a duplicate", name)
		}
	}
}

// The dedup state must be a copy: a provider that reuses its usage struct must
// still see its updated counts billed.
func TestTranslateServerMessageUsageStateIsCopied(t *testing.T) {
	var tr liveTranscripts
	um := &genai.UsageMetadata{PromptTokenCount: 100, ResponseTokenCount: 20}
	if events := translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: um}, &tr); len(events) != 1 {
		t.Fatalf("first usage events = %d, want 1", len(events))
	}

	// The provider reuses the same struct for the next report of the turn.
	um.ResponseTokenCount = 45
	events := translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: um}, &tr)
	if len(events) != 1 || events[0].Type != insights.RealtimeEventUsage || events[0].OutputTokens != 45 {
		t.Fatalf("updated usage events = %+v, want the new count billed", events)
	}
}

// The silent turn of a model that stays waiting ends the same way, so the next
// generation bills its own report even with the same counters.
func TestTranslateServerMessageResetsUsageOnWaitingForInput(t *testing.T) {
	var tr liveTranscripts
	usage := func() *genai.UsageMetadata {
		return &genai.UsageMetadata{PromptTokenCount: 11, ResponseTokenCount: 0}
	}
	countUsage := func(events []insights.RealtimeEvent) int {
		n := 0
		for _, ev := range events {
			if ev.Type == insights.RealtimeEventUsage {
				n++
			}
		}
		return n
	}

	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)); got != 1 {
		t.Fatalf("first usage events = %d, want 1", got)
	}
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{WaitingForInput: true},
		UsageMetadata: usage(),
	}, &tr)); got != 0 {
		t.Fatalf("the report of the silent turn billed %d events, want 0", got)
	}
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)); got != 1 {
		t.Fatalf("usage after the silent turn billed %d events, want 1", got)
	}
}

// A barge-in ends the generation the same way a completed turn does, so the
// next generation bills its own report again.
func TestTranslateServerMessageResetsUsageOnInterruption(t *testing.T) {
	var tr liveTranscripts
	usage := func() *genai.UsageMetadata {
		return &genai.UsageMetadata{PromptTokenCount: 11, ResponseTokenCount: 7}
	}
	countUsage := func(events []insights.RealtimeEvent) int {
		n := 0
		for _, ev := range events {
			if ev.Type == insights.RealtimeEventUsage {
				n++
			}
		}
		return n
	}

	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)); got != 1 {
		t.Fatalf("first usage events = %d, want 1", got)
	}
	interrupted := translateServerMessageWithState(&genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{Interrupted: true},
		UsageMetadata: usage(),
	}, &tr)
	if got := countUsage(interrupted); got != 0 {
		t.Fatalf("the report closing the interrupted turn billed %d events, want 0", got)
	}
	// The participant spoke over the reply, so the next generation is billed in
	// full even when it reports the same counters.
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)); got != 1 {
		t.Fatalf("usage after the interruption billed %d events, want 1", got)
	}
}

// GenerationComplete ends only the generation, not the turn, so it must not
// reset the duplicate tracking: a repeated report stays a duplicate.
func TestTranslateServerMessageKeepsUsageDedupAcrossGenerationComplete(t *testing.T) {
	var tr liveTranscripts
	usage := func() *genai.UsageMetadata {
		return &genai.UsageMetadata{PromptTokenCount: 11, ResponseTokenCount: 7}
	}
	countUsage := func(events []insights.RealtimeEvent) int {
		n := 0
		for _, ev := range events {
			if ev.Type == insights.RealtimeEventUsage {
				n++
			}
		}
		return n
	}

	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)); got != 1 {
		t.Fatalf("first usage events = %d, want 1", got)
	}
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{GenerationComplete: true},
		UsageMetadata: usage(),
	}, &tr)); got != 0 {
		t.Fatalf("a repeated report after GenerationComplete billed %d events, want 0", got)
	}
	if got := countUsage(translateServerMessageWithState(&genai.LiveServerMessage{UsageMetadata: usage()}, &tr)); got != 0 {
		t.Fatalf("GenerationComplete must not reset the dedup state, got %d events", got)
	}
}

// Same-message ordering observed from Gemini: TurnComplete is delivered before
// UsageMetadata, so the service turn correlation must account for it.
func TestTranslateServerMessageTurnCompletePrecedesSameMessageUsage(t *testing.T) {
	events := translateServerMessage(&genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{TurnComplete: true},
		UsageMetadata: &genai.UsageMetadata{PromptTokenCount: 5, ResponseTokenCount: 2},
	})
	turnIdx, usageIdx := -1, -1
	for i, ev := range events {
		switch ev.Type {
		case insights.RealtimeEventTurnComplete:
			turnIdx = i
		case insights.RealtimeEventUsage:
			usageIdx = i
		}
	}
	if turnIdx < 0 || usageIdx < 0 || turnIdx > usageIdx {
		t.Fatalf("event order = %v, want TurnComplete before its same-message usage", events)
	}
}

// The resumption flag follows the scheduling the session already chose, without
// changing it: a silent result claims no generation and a resuming one does.
func TestLiveSessionTakeToolResultResumedFollowsScheduling(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	// The model spoke before calling the write tool, so its result stays silent.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent("whiteboard_write_content"))
	if err := s.SendToolResult("call-whiteboard_write_content", "whiteboard_write_content", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Fatalf("narrated write scheduling = %s, want silent", got)
	}
	if s.TakeToolResultResumed("call-whiteboard_write_content") {
		t.Error("a silent result must not report a resumed generation")
	}

	// A read tool feeds the answer, so its result resumes generation.
	s.translateMessage(toolCallEvent("get_poll_results"))
	if err := s.SendToolResult("call-get_poll_results", "get_poll_results", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("read tool scheduling = %s, want when_idle", got)
	}
	if !s.TakeToolResultResumed("call-get_poll_results") {
		t.Error("a resuming result must report the generation it opened")
	}

	// A failed call resumes so the model can recover out loud.
	s.translateMessage(toolCallEvent("whiteboard_write_content"))
	if err := s.SendToolResult("call-whiteboard_write_content", "whiteboard_write_content", `{"error":"boom"}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if !s.TakeToolResultResumed("call-whiteboard_write_content") {
		t.Error("a failed result must report the generation it opened")
	}
}

func TestTranslateServerMessageEmpty(t *testing.T) {
	if events := translateServerMessage(nil); len(events) != 0 {
		t.Fatalf("nil message must not emit events, got %d", len(events))
	}
	if events := translateServerMessage(&genai.LiveServerMessage{SetupComplete: &genai.LiveServerSetupComplete{}}); len(events) != 0 {
		t.Fatalf("setup complete must not emit events, got %d", len(events))
	}
}

func TestFunctionResponsePayload(t *testing.T) {
	ok := functionResponsePayload("create_poll", `{"ok":true}`, false)
	if _, hasError := ok["error"]; hasError {
		t.Fatal("success must not use the error key")
	}
	if parsed, isMap := ok["output"].(map[string]any); !isMap || parsed["ok"] != true {
		t.Fatalf("output was not parsed as JSON: %v", ok["output"])
	}
	// A finished write must tell the model the action is done, otherwise the
	// bare acknowledgement makes it call the same tool again.
	if ok["status"] != insights.WriteToolHint {
		t.Fatalf("successful write status = %v, want the write hint", ok["status"])
	}
	if _, hasError := ok["error"]; hasError {
		t.Fatal("successful write must not carry an error")
	}

	failed := functionResponsePayload("create_poll", `{"reason":"no_delegate"}`, true)
	if _, isMap := failed["error"].(map[string]any); !isMap {
		t.Fatalf("error payload was not parsed as JSON: %v", failed["error"])
	}
	if failed["status"] != insights.ErrorToolHint {
		t.Fatalf("error status = %v, want the recovery hint", failed["status"])
	}
	if _, hasOutput := failed["output"]; hasOutput {
		t.Fatal("an error result must not use the output key")
	}

	// The off-topic sentinel's redirect_hint already drives the refusal, so its
	// success carries no visible-write status and the structured hint survives.
	sentinel := functionResponsePayload(reportOffTopicTool, `{"recorded":true,"strikes":1,"redirect_hint":"Stay on fractions."}`, false)
	if _, hasStatus := sentinel["status"]; hasStatus {
		t.Fatalf("successful off-topic sentinel must not carry a status: %v", sentinel)
	}
	if parsed, isMap := sentinel["output"].(map[string]any); !isMap || parsed["redirect_hint"] != "Stay on fractions." {
		t.Fatalf("sentinel output was not preserved: %v", sentinel["output"])
	}
	if failedSentinel := functionResponsePayload(reportOffTopicTool, `{"error":"boom"}`, true); failedSentinel["status"] != insights.ErrorToolHint {
		t.Fatalf("failed sentinel status = %v, want the recovery hint", failedSentinel["status"])
	}

	// A read tool returns the answer itself, which needs no status hint.
	if _, hasStatus := functionResponsePayload("get_poll_results", `{"votes":3}`, false)["status"]; hasStatus {
		t.Fatal("a read result must not carry the write status")
	}

	raw := functionResponsePayload("notepad_write", "not json", false)
	if raw["output"] != "not json" {
		t.Fatalf("invalid JSON must be forwarded as a string: %v", raw["output"])
	}
}

func TestLiveSessionSend(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	if err := s.SendAudio([]byte{1, 2}); err != nil {
		t.Fatalf("SendAudio: %v", err)
	}
	if len(conn.realtime) != 1 || conn.realtime[0].Audio == nil {
		t.Fatalf("audio not forwarded: %+v", conn.realtime)
	}
	if got := conn.realtime[0].Audio.MIMEType; got != liveAudioMIMEType {
		t.Fatalf("unexpected audio mime type: %s", got)
	}

	if err := s.SendImage("image/webp", []byte("img"), "look here"); err != nil {
		t.Fatalf("SendImage: %v", err)
	}
	if len(conn.realtime) != 2 || conn.realtime[1].Video == nil || conn.realtime[1].Video.MIMEType != "image/webp" {
		t.Fatalf("image not forwarded: %+v", conn.realtime)
	}
	if len(conn.contents) != 1 || conn.contents[0].Turns[0].Parts[0].Text != "look here" {
		t.Fatalf("caption not forwarded: %+v", conn.contents)
	}
	if conn.contents[0].TurnComplete == nil || *conn.contents[0].TurnComplete {
		t.Fatal("caption must not trigger a response")
	}

	if err := s.SendContextText("", "poll submitted", true); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	// A triggered context rides the realtime input timeline: a clientContent turn
	// would stay in the history and repeat on the next voice turn.
	if len(conn.contents) != 1 {
		t.Fatalf("a triggered context must not become a clientContent turn: %+v", conn.contents)
	}
	if len(conn.realtime) != 3 || conn.realtime[2].Text != "poll submitted" {
		t.Fatalf("triggered context not sent as realtime input: %+v", conn.realtime)
	}

	if err := s.SendContextText("", "the poll is closed", false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	if len(conn.contents) != 2 || conn.contents[1].Turns[0].Parts[0].Text != "the poll is closed" {
		t.Fatalf("passive context not forwarded: %+v", conn.contents)
	}
	if role := conn.contents[1].Turns[0].Role; role != genai.RoleUser {
		t.Fatalf("empty role must default to user, got %s", role)
	}
	if conn.contents[1].TurnComplete == nil || *conn.contents[1].TurnComplete {
		t.Fatal("a passive context must not complete the turn")
	}

	s.translateMessage(&genai.LiveServerMessage{ToolCall: &genai.LiveServerToolCall{
		FunctionCalls: []*genai.FunctionCall{{ID: "call-1", Name: "get_poll_results"}},
	}})
	if err := s.SendToolResult("call-1", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 1 || len(conn.tools[0].FunctionResponses) != 1 {
		t.Fatalf("tool result not forwarded: %+v", conn.tools)
	}
	response := conn.tools[0].FunctionResponses[0]
	if response.ID != "call-1" || response.Name != "get_poll_results" {
		t.Fatalf("unexpected function response: %+v", response)
	}
	if _, ok := response.Response["output"]; !ok {
		t.Fatalf("function response payload missing output: %+v", response.Response)
	}

	if err := s.SendToolResult("call-2", "", "{}", true); err == nil {
		t.Fatal("a tool result without a tool name must fail")
	}

	if err := s.Interrupt(); err != nil {
		t.Fatalf("Interrupt must be a no-op: %v", err)
	}

	if err := s.SendContextText("user", "", true); err != nil {
		t.Fatalf("empty context text must be a no-op: %v", err)
	}
	if len(conn.contents) != 2 {
		t.Fatalf("empty context text must not be forwarded: %+v", conn.contents)
	}
}

func TestLiveSessionSendAfterClose(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := s.SendAudio([]byte{1}); !errors.Is(err, errLiveSessionClosed) {
		t.Fatalf("expected errLiveSessionClosed, got %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("second Close must be a no-op: %v", err)
	}
}

func TestLiveSessionSendError(t *testing.T) {
	conn := &fakeConn{writeFail: errors.New("socket is broken")}
	s := newTestLiveSession(conn)

	if err := s.SendAudio([]byte{1}); err == nil {
		t.Fatal("send errors must be reported")
	}
}

// A passive context that arrives while the model speaks would make Gemini
// interrupt its own reply, so it waits for the turn to complete and goes out
// before the read loop reports that end.
func TestLiveSessionPassiveContextWaitsForTurnEnd(t *testing.T) {
	activeMessages := map[string]*genai.LiveServerMessage{
		"input transcription": {ServerContent: &genai.LiveServerContent{
			InputTranscription: &genai.Transcription{Text: "what is a fraction"},
		}},
		"model turn": {ServerContent: &genai.LiveServerContent{
			ModelTurn: &genai.Content{Parts: []*genai.Part{
				{InlineData: &genai.Blob{MIMEType: "audio/pcm;rate=24000", Data: []byte{1, 2}}},
			}},
		}},
	}

	for name, active := range activeMessages {
		t.Run(name, func(t *testing.T) {
			conn := &fakeConn{}
			s := newTestLiveSession(conn)

			s.translateMessage(active)
			if err := s.SendContextText("user", "the poll is closed", false); err != nil {
				t.Fatalf("SendContextText: %v", err)
			}
			if len(conn.contents) != 0 {
				t.Fatalf("passive context must not interrupt the running turn: %+v", conn.contents)
			}

			s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})
			if len(conn.contents) != 1 || conn.contents[0].Turns[0].Parts[0].Text != "the poll is closed" {
				t.Fatalf("the finished turn must flush the deferred context: %+v", conn.contents)
			}
			if conn.contents[0].TurnComplete == nil || *conn.contents[0].TurnComplete {
				t.Fatal("the flushed context must not complete the turn")
			}
		})
	}
}

// A silent write tool starts no follow-up turn, so the passive context held
// during it goes out once the call settles. A WHEN_IDLE call generates a turn
// instead, so the context waits for that turn's TurnComplete.
func TestLiveSessionDeferredContextSurvivesToolCalls(t *testing.T) {
	t.Run("silent write tool flushes on settle", func(t *testing.T) {
		conn := &fakeConn{}
		s := newTestLiveSession(conn)

		s.translateMessage(spokenEvent())
		s.translateMessage(toolCallEvent("notepad_write"))
		if err := s.SendContextText("user", "the board is locked", false); err != nil {
			t.Fatalf("SendContextText: %v", err)
		}
		// The turn ended, but its call still waits for the result.
		s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})
		if len(conn.contents) != 0 {
			t.Fatalf("a pending tool call must hold the context back: %+v", conn.contents)
		}

		if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":true}`, false); err != nil {
			t.Fatalf("SendToolResult: %v", err)
		}
		if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
			t.Fatalf("a narrated write must stay silent, got %s", got)
		}
		if len(conn.contents) != 1 || conn.contents[0].Turns[0].Parts[0].Text != "the board is locked" {
			t.Fatalf("a silent write must flush the deferred context: %+v", conn.contents)
		}
	})

	t.Run("when idle tool keeps the context for its turn", func(t *testing.T) {
		conn := &fakeConn{}
		s := newTestLiveSession(conn)

		s.translateMessage(toolCallEvent("notepad_write"))
		if err := s.SendContextText("user", "the board is locked", false); err != nil {
			t.Fatalf("SendContextText: %v", err)
		}

		if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":true}`, false); err != nil {
			t.Fatalf("SendToolResult: %v", err)
		}
		if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
			t.Fatalf("an unnarrated write must resume generation, got %s", got)
		}
		if len(conn.contents) != 0 {
			t.Fatalf("the follow-up turn must hold the context back: %+v", conn.contents)
		}

		s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})
		if len(conn.contents) != 1 || conn.contents[0].Turns[0].Parts[0].Text != "the board is locked" {
			t.Fatalf("the follow-up turn must flush the deferred context: %+v", conn.contents)
		}
	})
}

// The whiteboard capture result resumes the generation that has to see the
// snapshot it describes. Its passive prelude (session state anchor and image
// caption) arrived while the call was pending, so the result releases that
// prelude ahead of the response: left for the answer's TurnComplete it would
// never reach the visual answer it belongs to.
func TestLiveSessionCaptureResultReleasesPreludeBeforeResponse(t *testing.T) {
	const captureTool = "whiteboard_capture_snapshot"
	const anchor = "[SYSTEM CONTEXT — session_state]\nanchor before the capture"
	const caption = "the attached image is the whiteboard just described"

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent(captureTool))
	// The service sends the fresh anchor, the capture image and its caption
	// while the call is pending.
	if err := s.SendContextText("user", anchor, false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	if err := s.SendImage("image/webp", []byte("RIFF....WEBP"), caption); err != nil {
		t.Fatalf("SendImage: %v", err)
	}
	// The image is realtime input and reaches the socket at once; the passive
	// anchor and caption wait for the result.
	assertWire(t, conn, "realtime:image")

	if err := s.SendToolResult("call-"+captureTool, captureTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("a capture result must resume generation, got %s", got)
	}
	assertWire(t, conn,
		"realtime:image",
		"content:"+anchor,
		"content:"+caption,
		"tool:"+captureTool,
	)

	// Nothing is left to flush once the answer turn completes: the image, anchor
	// and caption each travelled once and ahead of the result.
	s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})
	assertWire(t, conn,
		"realtime:image",
		"content:"+anchor,
		"content:"+caption,
		"tool:"+captureTool,
	)
}

// A failed capture result still resumes the generation that carries the
// recovery, so its prelude travels ahead of the error response too.
func TestLiveSessionFailedCaptureResultReleasesPrelude(t *testing.T) {
	const captureTool = "whiteboard_capture_snapshot"
	const anchor = "[SYSTEM CONTEXT — session_state]\nanchor before the capture"

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent(captureTool))
	if err := s.SendContextText("user", anchor, false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	if err := s.SendToolResult("call-"+captureTool, captureTool, `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("a failed capture result must resume generation, got %s", got)
	}
	assertWire(t, conn, "content:"+anchor, "tool:"+captureTool)
}

// Only the capture's own prelude is released early: context deferred before the
// capture call belongs to another turn and keeps waiting for that turn to end.
func TestLiveSessionCaptureResultLeavesOlderDeferredContext(t *testing.T) {
	const captureTool = "whiteboard_capture_snapshot"

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(spokenEvent())
	if err := s.SendContextText("user", "older context", false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	s.translateMessage(toolCallEvent(captureTool))
	if err := s.SendContextText("user", "capture anchor", false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	if err := s.SendToolResult("call-"+captureTool, captureTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	assertWire(t, conn, "content:capture anchor", "tool:"+captureTool)

	// The older context was not part of the capture prelude, so it waits for the
	// answer turn to end.
	s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})
	assertWire(t, conn, "content:capture anchor", "tool:"+captureTool, "content:older context")
}

// A second result for an already answered capture call is ignored: the prelude
// went out once and is never sent twice.
func TestLiveSessionDuplicateCaptureResultDoesNotResendPrelude(t *testing.T) {
	const captureTool = "whiteboard_capture_snapshot"

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent(captureTool))
	if err := s.SendContextText("user", "capture anchor", false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	if err := s.SendToolResult("call-"+captureTool, captureTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	assertWire(t, conn, "content:capture anchor", "tool:"+captureTool)

	if err := s.SendToolResult("call-"+captureTool, captureTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("duplicate SendToolResult: %v", err)
	}
	assertWire(t, conn, "content:capture anchor", "tool:"+captureTool)
}

// The non-capture control: a write tool result keeps the existing deferral, so
// its follow-up turn still flushes the passive context only at TurnComplete.
func TestLiveSessionNonCaptureResultKeepsDeferredContext(t *testing.T) {
	const anchor = "the board is locked"

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent("notepad_write"))
	if err := s.SendContextText("user", anchor, false); err != nil {
		t.Fatalf("SendContextText: %v", err)
	}
	if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("an unnarrated write must resume generation, got %s", got)
	}
	assertWire(t, conn, "tool:notepad_write")

	s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})
	assertWire(t, conn, "tool:notepad_write", "content:"+anchor)
}

// A turn can complete before its tool call is answered. The WHEN_IDLE result then
// starts a new turn, which the session has to own before the write: otherwise the
// window it leaves (no pending call, no active turn) lets a passive context slip
// out as the model begins generating the tool answer.
func TestLiveSessionWhenIdleResultClaimsTurnBeforeWrite(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent("notepad_write"))
	s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}})

	activeDuringWrite := false
	conn.onToolResponse = func() {
		s.toolMu.Lock()
		defer s.toolMu.Unlock()
		activeDuringWrite = s.turnActive
	}

	if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("an unnarrated write must resume generation, got %s", got)
	}
	if !activeDuringWrite {
		t.Fatal("the result must claim the turn before it reaches the socket")
	}
}

func TestLiveSessionReadLoop(t *testing.T) {
	conn := &fakeConn{incoming: []*genai.LiveServerMessage{
		{ServerContent: &genai.LiveServerContent{ModelTurn: &genai.Content{
			Parts: []*genai.Part{{InlineData: &genai.Blob{Data: []byte{9, 9}}}},
		}}},
		{ServerContent: &genai.LiveServerContent{TurnComplete: true}},
	}}
	s := newTestLiveSession(conn)
	s.wg.Add(1)
	go s.readLoop()

	var events []insights.RealtimeEvent
	for ev := range s.Events() {
		events = append(events, ev)
	}

	if len(events) != 3 {
		t.Fatalf("expected 3 events, got %d: %+v", len(events), events)
	}
	if events[0].Type != insights.RealtimeEventAudioDelta || len(events[0].AudioPCM24k) != 2 {
		t.Fatalf("unexpected first event: %+v", events[0])
	}
	if events[1].Type != insights.RealtimeEventTurnComplete {
		t.Fatalf("unexpected second event: %+v", events[1])
	}
	if events[2].Type != insights.RealtimeEventError || events[2].Err == nil {
		t.Fatalf("a read error must be reported: %+v", events[2])
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestLiveSessionMaxDurationEmitsGoAway(t *testing.T) {
	conn := &fakeConn{block: make(chan struct{})}
	s := newTestLiveSession(conn)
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

func TestToolResponseScheduling(t *testing.T) {
	const (
		silent   = genai.FunctionResponseSchedulingSilent
		whenIdle = genai.FunctionResponseSchedulingWhenIdle
	)

	// A write tool whose turn already narrated it keeps its result silent:
	// resuming generation there makes Gemini re-run the same tool.
	writeTools := []string{
		"notepad_write",
		"whiteboard_write_content",
		"whiteboard_draw_diagram",
		"whiteboard_laser_point",
		"create_quiz",
		"create_poll",
		"close_poll",
		"send_ai_chat_message",
	}
	for _, name := range writeTools {
		if got := toolResponseScheduling(name, false, true, true); got != silent {
			t.Errorf("%s: narrated write scheduling = %s, want %s", name, got, silent)
		}
		// Called in a silent turn, the result is the only thing the model can
		// explain from, so it has to resume generation.
		if got := toolResponseScheduling(name, false, false, true); got != whenIdle {
			t.Errorf("%s: unnarrated write scheduling = %s, want %s", name, got, whenIdle)
		}
	}

	// Read tools carry the answer, so the model must speak after them.
	for _, name := range []string{
		"notepad_read",
		"whiteboard_capture_snapshot",
		"get_poll_results",
		"get_room_info",
		"fetch_external_knowledge",
		"ext_lookup_school_calendar",
		"evaluate_speech",
	} {
		if got := toolResponseScheduling(name, false, false, true); got != whenIdle {
			t.Errorf("%s: scheduling = %s, want %s", name, got, whenIdle)
		}
	}

	// A failure must be able to recover out loud, whatever the tool does.
	if got := toolResponseScheduling("notepad_write", true, true, true); got != whenIdle {
		t.Errorf("failed write: scheduling = %s, want %s", got, whenIdle)
	}

	// A sibling call is still running: resuming here would start a second
	// generation beside the one the last result triggers.
	for _, name := range []string{"notepad_write", "notepad_read", "get_poll_results"} {
		if got := toolResponseScheduling(name, false, false, false); got != silent {
			t.Errorf("%s: unsettled scheduling = %s, want %s", name, got, silent)
		}
	}
}

func TestToolResponseSchedulingInvisibleTools(t *testing.T) {
	const (
		silent   = genai.FunctionResponseSchedulingSilent
		whenIdle = genai.FunctionResponseSchedulingWhenIdle
	)
	const clockTool = "manage_user_wait_clock"

	if !insights.IsInvisibleTool(clockTool) || !insights.IsInvisibleTool(reportOffTopicTool) {
		t.Fatal("the wait clock and off-topic sentinel must be invisible tools")
	}

	// The wait clock leaves nothing to explain, so its success stays silent
	// whether or not its turn narrated it.
	for _, narrated := range []bool{false, true} {
		if got := toolResponseScheduling(clockTool, false, narrated, true); got != silent {
			t.Errorf("wait clock narrated=%v scheduling = %s, want %s", narrated, got, silent)
		}
	}

	// The off-topic sentinel must resume an unnarrated turn so Gemini speaks the
	// refusal from redirect_hint; a narrated turn or an unsettled sibling stays
	// silent to avoid duplicate speech.
	if got := toolResponseScheduling(reportOffTopicTool, false, false, true); got != whenIdle {
		t.Errorf("unnarrated off-topic sentinel scheduling = %s, want %s", got, whenIdle)
	}
	if got := toolResponseScheduling(reportOffTopicTool, false, true, true); got != silent {
		t.Errorf("narrated off-topic sentinel scheduling = %s, want %s", got, silent)
	}
	if got := toolResponseScheduling(reportOffTopicTool, false, false, false); got != silent {
		t.Errorf("unsettled off-topic sentinel scheduling = %s, want %s", got, silent)
	}

	// A failure still has to recover out loud.
	for _, name := range []string{clockTool, reportOffTopicTool} {
		if got := toolResponseScheduling(name, true, false, true); got != whenIdle {
			t.Errorf("%s: failed invisible scheduling = %s, want %s", name, got, whenIdle)
		}
	}
}

func TestLiveSessionInvisibleToolResumption(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	// The model calls the wait clock without speaking, so the call is
	// registered and unnarrated.
	s.translateMessage(toolCallEvent("manage_user_wait_clock"))
	s.toolMu.Lock()
	_, unnarrated := s.unnarrated["call-manage_user_wait_clock"]
	s.toolMu.Unlock()
	if !unnarrated {
		t.Fatal("the wait-clock call must be registered as unnarrated")
	}

	if err := s.SendToolResult("call-manage_user_wait_clock", "manage_user_wait_clock", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Errorf("unnarrated invisible scheduling = %s, want silent", got)
	}
	if s.TakeToolResultResumed("call-manage_user_wait_clock") {
		t.Error("a silent invisible result must not report a resumed generation")
	}

	// A failure of an invisible tool resumes so the model can recover.
	s.translateMessage(toolCallEvent("manage_user_wait_clock"))
	if err := s.SendToolResult("call-manage_user_wait_clock", "manage_user_wait_clock", `{"error":"boom"}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Errorf("failed invisible scheduling = %s, want when_idle", got)
	}
	if !s.TakeToolResultResumed("call-manage_user_wait_clock") {
		t.Error("a failed invisible result must report the generation it opened")
	}
}

func TestLiveSessionReportOffTopicSentinelResumption(t *testing.T) {
	const (
		tool   = reportOffTopicTool
		result = `{"recorded":true,"strikes":1,"redirect_hint":"Let us stay on fractions."}`
	)

	tests := []struct {
		name     string
		messages []*genai.LiveServerMessage
		isError  bool
		want     genai.FunctionResponseScheduling
		resumed  bool
	}{
		{
			name:     "unnarrated success resumes the refusal turn",
			messages: []*genai.LiveServerMessage{toolCallEvent(tool)},
			want:     genai.FunctionResponseSchedulingWhenIdle,
			resumed:  true,
		},
		{
			name:     "speech before the call stays silent",
			messages: []*genai.LiveServerMessage{spokenEvent(), toolCallEvent(tool)},
			want:     genai.FunctionResponseSchedulingSilent,
		},
		{
			name:     "speech after the call stays silent",
			messages: []*genai.LiveServerMessage{toolCallEvent(tool), spokenEvent()},
			want:     genai.FunctionResponseSchedulingSilent,
		},
		{
			name:     "failure resumes recovery",
			messages: []*genai.LiveServerMessage{toolCallEvent(tool)},
			isError:  true,
			want:     genai.FunctionResponseSchedulingWhenIdle,
			resumed:  true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			conn := &fakeConn{}
			s := newTestLiveSession(conn)
			for _, msg := range tt.messages {
				s.translateMessage(msg)
			}
			if err := s.SendToolResult("call-"+tool, tool, result, tt.isError); err != nil {
				t.Fatalf("SendToolResult: %v", err)
			}
			if got := scheduleOf(conn); got != tt.want {
				t.Errorf("scheduling = %s, want %s", got, tt.want)
			}
			if got := s.TakeToolResultResumed("call-" + tool); got != tt.resumed {
				t.Errorf("TakeToolResultResumed = %v, want %v", got, tt.resumed)
			}
			if tt.resumed {
				select {
				case ev := <-s.Events():
					if ev.Type != insights.RealtimeEventThinking {
						t.Errorf("resumption event = %s, want %s", ev.Type, insights.RealtimeEventThinking)
					}
				default:
					t.Error("a resuming result must emit THINKING")
				}
				return
			}
			select {
			case ev := <-s.Events():
				t.Errorf("a silent result must not emit an event: %+v", ev)
			default:
			}
		})
	}
}

func TestLiveSessionProgressOnlyTurnResumes(t *testing.T) {
	// Gemini praises the finished sentence, then only records progress: nothing
	// visible explains that result, so it must resume generation with the next
	// exercise instead of leaving the participant waiting.
	conn := &fakeConn{}
	s := newTestLiveSession(conn)
	s.trackNarration([]insights.RealtimeEvent{
		{Type: insights.RealtimeEventTranscriptAgent, Text: "That's perfect! Your sentence is complete."},
		{Type: insights.RealtimeEventToolCall, CallID: "call-1", ToolName: "record_learning_progress"},
	})

	if err := s.SendToolResult("call-1", "record_learning_progress", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 1 {
		t.Fatalf("expected 1 tool response, got %d", len(conn.tools))
	}
	if got := conn.tools[0].FunctionResponses[0].Scheduling; got != genai.FunctionResponseSchedulingWhenIdle {
		t.Errorf("progress-only scheduling = %s, want %s", got, genai.FunctionResponseSchedulingWhenIdle)
	}
}

func TestLiveSessionProgressWithActionTurnStaysSilent(t *testing.T) {
	// The same turn also writes to the board, so the progress result is no
	// longer the only thing to act on and must stay silent.
	const writeID = "call-write"
	for _, order := range [][]string{{writeID, "call-1"}, {"call-1", writeID}} {
		conn := &fakeConn{}
		s := newTestLiveSession(conn)
		s.trackNarration([]insights.RealtimeEvent{
			{Type: insights.RealtimeEventTranscriptAgent, Text: "Nice work, let me save that and show you the next one."},
			{Type: insights.RealtimeEventToolCall, CallID: "call-1", ToolName: "record_learning_progress"},
			{Type: insights.RealtimeEventToolCall, CallID: writeID, ToolName: "whiteboard_write_content"},
		})
		for _, id := range order {
			name := "record_learning_progress"
			if id == writeID {
				name = "whiteboard_write_content"
			}
			if err := s.SendToolResult(id, name, `{"ok":true}`, false); err != nil {
				t.Fatalf("SendToolResult(%s): %v", name, err)
			}
		}
		for i, resp := range conn.tools {
			if got := resp.FunctionResponses[0].Scheduling; got != genai.FunctionResponseSchedulingSilent {
				t.Errorf("order %v response %d: scheduling = %s, want %s", order, i, got, genai.FunctionResponseSchedulingSilent)
			}
		}
	}
}

func TestLiveSessionSendToolResultScheduling(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	results := []struct {
		callID   string
		toolName string
		isError  bool
	}{
		{"call-1", "notepad_write", false},
		{"call-2", "get_poll_results", false},
		{"call-3", "create_quiz", true},
	}
	for _, r := range results {
		// The call belongs to a turn that already explained the action.
		s.trackNarration([]insights.RealtimeEvent{
			{Type: insights.RealtimeEventTranscriptAgent, Text: "here it is"},
			{Type: insights.RealtimeEventToolCall, CallID: r.callID, ToolName: r.toolName},
		})
		if err := s.SendToolResult(r.callID, r.toolName, `{"ok":true}`, r.isError); err != nil {
			t.Fatalf("SendToolResult(%s): %v", r.toolName, err)
		}
	}

	want := []genai.FunctionResponseScheduling{
		genai.FunctionResponseSchedulingSilent,
		genai.FunctionResponseSchedulingWhenIdle,
		genai.FunctionResponseSchedulingWhenIdle,
	}
	if len(conn.tools) != len(want) {
		t.Fatalf("expected %d tool responses, got %d", len(want), len(conn.tools))
	}
	for i, w := range want {
		if got := conn.tools[i].FunctionResponses[0].Scheduling; got != w {
			t.Errorf("response %d: scheduling = %s, want %s", i, got, w)
		}
	}
}

// spokenEvent builds the model audio that marks a turn as narrated.
func spokenEvent() *genai.LiveServerMessage {
	return &genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{
		ModelTurn: &genai.Content{Parts: []*genai.Part{
			{InlineData: &genai.Blob{MIMEType: "audio/pcm;rate=24000", Data: []byte{1, 2}}},
		}},
	}}
}

func toolCallEvent(names ...string) *genai.LiveServerMessage {
	calls := make([]*genai.FunctionCall, 0, len(names))
	for _, name := range names {
		calls = append(calls, &genai.FunctionCall{ID: "call-" + name, Name: name})
	}
	return &genai.LiveServerMessage{ToolCall: &genai.LiveServerToolCall{FunctionCalls: calls}}
}

// scheduleOf returns the scheduling the last sent tool response carried.
func scheduleOf(conn *fakeConn) genai.FunctionResponseScheduling {
	return conn.tools[len(conn.tools)-1].FunctionResponses[0].Scheduling
}

func TestLiveSessionToolSchedulingFollowsNarration(t *testing.T) {
	callID := func(tool string) string { return "call-" + tool }

	tests := []struct {
		name     string
		tool     string
		messages []*genai.LiveServerMessage
		want     genai.FunctionResponseScheduling
	}{
		{
			// Gemini calls a write tool without speaking and explains it once
			// the result arrives.
			name:     "write tool called in a silent turn resumes generation",
			tool:     "notepad_write",
			messages: []*genai.LiveServerMessage{toolCallEvent("notepad_write")},
			want:     genai.FunctionResponseSchedulingWhenIdle,
		},
		{
			name: "write tool called after the model spoke stays silent",
			tool: "notepad_write",
			messages: []*genai.LiveServerMessage{
				spokenEvent(),
				toolCallEvent("notepad_write"),
			},
			want: genai.FunctionResponseSchedulingSilent,
		},
		{
			// The model can also explain the action right after calling it.
			name: "speech after the call answers it",
			tool: "notepad_write",
			messages: []*genai.LiveServerMessage{
				toolCallEvent("notepad_write"),
				{ServerContent: &genai.LiveServerContent{OutputTranscription: &genai.Transcription{Text: " writing it down"}}},
			},
			want: genai.FunctionResponseSchedulingSilent,
		},
		{
			// A new turn starts silent, so its own call needs a follow-up.
			name: "a narrated turn that already ended does not silence the next one",
			tool: "notepad_write",
			messages: []*genai.LiveServerMessage{
				spokenEvent(),
				{ServerContent: &genai.LiveServerContent{TurnComplete: true}},
				toolCallEvent("notepad_write"),
			},
			want: genai.FunctionResponseSchedulingWhenIdle,
		},
		{
			// The read payload is the answer, so the model speaks after it.
			name:     "read tool always resumes generation",
			tool:     "get_poll_results",
			messages: []*genai.LiveServerMessage{toolCallEvent("get_poll_results")},
			want:     genai.FunctionResponseSchedulingWhenIdle,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			conn := &fakeConn{}
			s := newTestLiveSession(conn)
			for _, msg := range tt.messages {
				s.translateMessage(msg)
			}
			if err := s.SendToolResult(callID(tt.tool), tt.tool, `{"ok":true}`, false); err != nil {
				t.Fatalf("SendToolResult: %v", err)
			}
			if got := scheduleOf(conn); got != tt.want {
				t.Fatalf("scheduling = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestLiveSessionOnlyTheLastToolResultResumesGeneration(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	// The board is being drawn while the workspace lock is still opening: both
	// calls are in flight, and only the result that settles the group may speak.
	s.translateMessage(toolCallEvent("whiteboard_draw_diagram", "set_workspace_lock"))

	if err := s.SendToolResult("call-whiteboard_draw_diagram", "whiteboard_draw_diagram", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	// The sibling is still running, so resuming here would start a second
	// generation beside the one the last result triggers.
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Errorf("first result: scheduling = %s, want %s", got, genai.FunctionResponseSchedulingSilent)
	}

	if err := s.SendToolResult("call-set_workspace_lock", "set_workspace_lock", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Errorf("settling result: scheduling = %s, want %s", got, genai.FunctionResponseSchedulingWhenIdle)
	}

	// Only the settling result asks the caller to show the thinking status.
	ev := <-s.Events()
	if ev.Type != insights.RealtimeEventThinking {
		t.Fatalf("expected a single thinking event, got %+v", ev)
	}
	select {
	case extra := <-s.Events():
		t.Fatalf("unexpected second status event: %+v", extra)
	default:
	}
}

func TestLiveSessionRetryAfterErrorResumes(t *testing.T) {
	// The board is cold, so the first draw times out. Gemini apologises in a
	// short turn and retries the same tool: the successful retry must resume
	// generation, because the lesson's explanation and question were postponed.
	const tool = "whiteboard_draw_diagram"
	const apology = "Let's try that again so you can see the main areas of our tour today."
	turnComplete := &genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}}

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	// Turn 1: the model announces the tour, calls the tool and the draw fails.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(tool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the failure must resume generation, got %s", got)
	}

	// Turn 2: only a retry line, then the same call again. The turn completes
	// before the result arrives, which must not drop the retry.
	s.translateMessage(spokenEvent())
	s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{
		OutputTranscription: &genai.Transcription{Text: apology},
	}})
	s.translateMessage(toolCallEvent(tool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the successful retry must continue the lesson, got %s", got)
	}

	// Turn 3: a narrated write turn is back to normal, so its result is silent.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(tool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Fatalf("a narrated turn after the retry must stay silent, got %s", got)
	}
}

// The retry state belongs to the failed tool, not to the session: an unrelated
// successful result that settles in between must keep its normal scheduling, and
// only a settled successful retry of the same tool resumes generation. This is
// the session-80a86666 sequence: a failed whiteboard_move_elements, then a
// successful manage_user_wait_clock, then the same-tool retry.
func TestLiveSessionRetryStateIsScopedToTheFailedTool(t *testing.T) {
	const moveTool = "whiteboard_move_elements"
	const clockTool = "manage_user_wait_clock"
	turnComplete := &genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}}

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	// Turn 1: the move fails, so its result resumes generation for the retry.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(moveTool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+moveTool, moveTool, `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the failure must resume generation, got %s", got)
	}

	// Turn 2: an unrelated, narrated clock call succeeds. It must not consume the
	// move retry, or a silent-action result would be turned into a follow-up turn.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(clockTool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+clockTool, clockTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Fatalf("an unrelated successful tool must keep its silent scheduling, got %s", got)
	}

	// Turn 3: the same tool is retried and succeeds, so the recovery still resumes.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(moveTool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+moveTool, moveTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the same-tool retry must continue the lesson, got %s", got)
	}

	// A newer failure replaces the failed-tool state: the earlier tool no longer
	// consumes the retry, and only the newest tool does.
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(moveTool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+moveTool, moveTool, `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent("notepad_write"))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}

	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(moveTool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+moveTool, moveTool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Fatalf("a replaced retry must not resume generation, got %s", got)
	}

	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent("notepad_write"))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the newest failed tool's retry must continue the lesson, got %s", got)
	}
}

func TestLiveSessionUserSpeechClearsRetryPending(t *testing.T) {
	const tool = "whiteboard_draw_diagram"

	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(tool))
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}

	// The participant speaks instead of waiting: the next narrated turn is a
	// normal one again.
	s.translateMessage(&genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{
		InputTranscription: &genai.Transcription{Text: "Should I go ahead?"},
	}})
	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(tool))
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingSilent {
		t.Fatalf("a new user turn ends the retry, got %s", got)
	}
}

func TestLiveSessionCancelledToolCallDoesNotBlockScheduling(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent("whiteboard_draw_diagram"))
	s.translateMessage(&genai.LiveServerMessage{
		ToolCallCancellation: &genai.LiveServerToolCallCancellation{IDs: []string{"call-whiteboard_draw_diagram"}},
	})
	s.translateMessage(toolCallEvent("notepad_write"))

	if err := s.SendToolResult("call-notepad_write", "notepad_write", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("a cancelled call must not keep the session pending: %s", got)
	}
}

// A call the provider cancelled can no longer be answered, so a late result is
// dropped instead of restarting a turn that is over.
func TestLiveSessionSkipsToolResultForCancelledCall(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent("whiteboard_draw_diagram"))
	s.translateMessage(&genai.LiveServerMessage{
		ToolCallCancellation: &genai.LiveServerToolCallCancellation{IDs: []string{"call-whiteboard_draw_diagram"}},
	})

	if err := s.SendToolResult("call-whiteboard_draw_diagram", "whiteboard_draw_diagram", `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 0 {
		t.Fatalf("a cancelled call must not be answered: %+v", conn.tools)
	}
	select {
	case ev := <-s.Events():
		t.Fatalf("a skipped result must not emit thinking or close the turn: %+v", ev)
	default:
	}
	if s.TakeToolResultResumed("call-whiteboard_draw_diagram") {
		t.Fatal("a skipped result must not report the generation it opened")
	}
}

func TestLiveSessionSkipsToolResultForUnknownCall(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	if err := s.SendToolResult("call-unknown", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 0 {
		t.Fatalf("a result for an unknown call must not be answered: %+v", conn.tools)
	}
	select {
	case ev := <-s.Events():
		t.Fatalf("a skipped result must not emit thinking or close the turn: %+v", ev)
	default:
	}
	if s.TakeToolResultResumed("call-unknown") {
		t.Fatal("a skipped result must not report the generation it opened")
	}
}

// A duplicate result is dropped, but it must not clear the resumption recorded
// for the genuine result that was just sent.
func TestLiveSessionDuplicateResultKeepsRecordedResumption(t *testing.T) {
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent("get_poll_results"))
	if err := s.SendToolResult("call-get_poll_results", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if err := s.SendToolResult("call-get_poll_results", "get_poll_results", `{"votes":3}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 1 {
		t.Fatalf("a duplicate result must not reach the provider: %+v", conn.tools)
	}
	if !s.TakeToolResultResumed("call-get_poll_results") {
		t.Fatal("a skipped duplicate must not clear the genuine resumption")
	}
}

func TestLiveSessionDuplicateToolResultDoesNotDisturbSiblings(t *testing.T) {
	const first = "whiteboard_draw_diagram"
	const second = "set_workspace_lock"
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(toolCallEvent(first, second))
	if err := s.SendToolResult("call-"+first, first, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	// The sibling is still running, so the first result stays silent.
	select {
	case ev := <-s.Events():
		t.Fatalf("an unsettled sibling must stay silent: %+v", ev)
	default:
	}

	if err := s.SendToolResult("call-"+first, first, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 1 {
		t.Fatalf("a duplicate result must not reach the provider: %+v", conn.tools)
	}
	select {
	case ev := <-s.Events():
		t.Fatalf("a duplicate result must not emit an event: %+v", ev)
	default:
	}

	if err := s.SendToolResult("call-"+second, second, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 2 {
		t.Fatalf("the genuine sibling must still be answered: %+v", conn.tools)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the genuine sibling must still resume generation: %s", got)
	}
	if ev := <-s.Events(); ev.Type != insights.RealtimeEventThinking {
		t.Fatalf("expected the settling result to claim its turn: %+v", ev)
	}
	select {
	case extra := <-s.Events():
		t.Fatalf("unexpected second status event: %+v", extra)
	default:
	}
}

// A stale success after a genuine failure must not consume retryPendingTool:
// the real retry still resumes generation for the postponed lesson step.
func TestLiveSessionStaleSuccessAfterErrorKeepsRetryPending(t *testing.T) {
	const tool = "whiteboard_draw_diagram"
	turnComplete := &genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{TurnComplete: true}}
	conn := &fakeConn{}
	s := newTestLiveSession(conn)

	s.translateMessage(spokenEvent())
	s.translateMessage(toolCallEvent(tool))
	s.translateMessage(turnComplete)
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":false}`, true); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the failure must resume generation, got %s", got)
	}
	if ev := <-s.Events(); ev.Type != insights.RealtimeEventThinking {
		t.Fatalf("the failure must claim its turn: %+v", ev)
	}
	if !s.TakeToolResultResumed("call-" + tool) {
		t.Fatal("a pending error must report the generation it opened")
	}

	if err := s.SendToolResult("call-stale-"+tool, tool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 1 {
		t.Fatalf("a stale result must not reach the provider: %+v", conn.tools)
	}
	select {
	case ev := <-s.Events():
		t.Fatalf("a stale result must not emit an event: %+v", ev)
	default:
	}
	s.toolMu.Lock()
	retryPending := s.retryPendingTool
	s.toolMu.Unlock()
	if retryPending != tool {
		t.Fatalf("retryPendingTool = %q, want %q after a stale result", retryPending, tool)
	}

	s.translateMessage(toolCallEvent(tool))
	if err := s.SendToolResult("call-"+tool, tool, `{"ok":true}`, false); err != nil {
		t.Fatalf("SendToolResult: %v", err)
	}
	if len(conn.tools) != 2 {
		t.Fatalf("the genuine retry must be answered: %+v", conn.tools)
	}
	if got := scheduleOf(conn); got != genai.FunctionResponseSchedulingWhenIdle {
		t.Fatalf("the genuine retry must continue the lesson, got %s", got)
	}
	if !s.TakeToolResultResumed("call-" + tool) {
		t.Fatal("the genuine retry must report the generation it opened")
	}
}

func TestLiveSessionReadLoopFlushesStreamedTranscripts(t *testing.T) {
	conn := &fakeConn{incoming: []*genai.LiveServerMessage{
		{ServerContent: &genai.LiveServerContent{InputTranscription: &genai.Transcription{Text: "what is "}}},
		{ServerContent: &genai.LiveServerContent{InputTranscription: &genai.Transcription{Text: "a fraction"}}},
		{ServerContent: &genai.LiveServerContent{OutputTranscription: &genai.Transcription{Text: "a part "}}},
		{ServerContent: &genai.LiveServerContent{OutputTranscription: &genai.Transcription{Text: "of a whole"}}},
		{ServerContent: &genai.LiveServerContent{TurnComplete: true}},
	}}
	s := newTestLiveSession(conn)
	s.wg.Add(1)
	go s.readLoop()

	var (
		events         []insights.RealtimeEvent
		userFinal      []string
		agentFinal     []string
		turnCompleteAt = -1
	)
	for ev := range s.Events() {
		events = append(events, ev)
		switch {
		case ev.Type == insights.RealtimeEventTranscriptUser && ev.Final:
			userFinal = append(userFinal, ev.Text)
		case ev.Type == insights.RealtimeEventTranscriptAgent && ev.Final:
			agentFinal = append(agentFinal, ev.Text)
		case ev.Type == insights.RealtimeEventTurnComplete:
			turnCompleteAt = len(events) - 1
		}
	}

	if len(userFinal) != 1 || userFinal[0] != "what is a fraction" {
		t.Fatalf("streamed user transcription was not joined: %v", userFinal)
	}
	if len(agentFinal) != 1 || agentFinal[0] != "a part of a whole" {
		t.Fatalf("streamed agent transcription was not joined: %v", agentFinal)
	}
	if turnCompleteAt < 0 {
		t.Fatalf("turn complete was not emitted: %+v", events)
	}
	// The agent transcript has to reach the consumer before the turn ends.
	if prev := events[turnCompleteAt-1]; prev.Type != insights.RealtimeEventTranscriptAgent || !prev.Final {
		t.Fatalf("the agent transcript must precede the turn complete: %+v", events)
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestLiveSessionReadLoopFlushesOnGenerationComplete(t *testing.T) {
	conn := &fakeConn{incoming: []*genai.LiveServerMessage{
		{ServerContent: &genai.LiveServerContent{InputTranscription: &genai.Transcription{Text: "hello "}}},
		{ServerContent: &genai.LiveServerContent{OutputTranscription: &genai.Transcription{Text: "hi "}}},
		{ServerContent: &genai.LiveServerContent{GenerationComplete: true, OutputTranscription: &genai.Transcription{Text: "there"}}},
	}}
	s := newTestLiveSession(conn)
	s.wg.Add(1)
	go s.readLoop()

	var finals []insights.RealtimeEvent
	for ev := range s.Events() {
		if ev.Final && (ev.Type == insights.RealtimeEventTranscriptUser || ev.Type == insights.RealtimeEventTranscriptAgent) {
			finals = append(finals, ev)
		}
	}

	if len(finals) != 2 {
		t.Fatalf("expected 2 final transcripts, got %d: %+v", len(finals), finals)
	}
	if finals[0].Type != insights.RealtimeEventTranscriptUser || finals[0].Text != "hello " {
		t.Fatalf("unexpected user transcript: %+v", finals[0])
	}
	if finals[1].Type != insights.RealtimeEventTranscriptAgent || finals[1].Text != "hi there" {
		t.Fatalf("unexpected agent transcript: %+v", finals[1])
	}

	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

// translateTurn replays a whole turn through one shared transcript state.
func translateTurn(msgs ...*genai.LiveServerMessage) []insights.RealtimeEvent {
	var tr liveTranscripts
	var events []insights.RealtimeEvent
	for _, msg := range msgs {
		events = append(events, translateServerMessageWithState(msg, &tr)...)
	}
	return events
}

func assertEventTypes(t *testing.T, events []insights.RealtimeEvent, want ...insights.RealtimeEventType) {
	t.Helper()
	var got []insights.RealtimeEventType
	for _, ev := range events {
		got = append(got, ev.Type)
	}
	if len(got) != len(want) {
		t.Fatalf("expected %v, got %v", want, got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("event %d: expected %s, got %s (%v)", i, want[i], got[i], got)
		}
	}
}

func serverContent(sc *genai.LiveServerContent) *genai.LiveServerMessage {
	return &genai.LiveServerMessage{ServerContent: sc}
}

// The participant is told the model is composing as soon as VAD closes the
// speech segment, long before the first audio frame arrives.
func TestInputTranscriptionMarksThinking(t *testing.T) {
	for _, finished := range []bool{false, true} {
		events := translateTurn(serverContent(&genai.LiveServerContent{
			InputTranscription: &genai.Transcription{Text: "what is a fraction", Finished: finished},
		}))

		assertEventTypes(t, events, insights.RealtimeEventTranscriptUser, insights.RealtimeEventThinking)
	}
}

// The whole turn reports THINKING once: the fragments after it, the flushed
// utterance and the audio that answers it must not repeat it.
func TestThinkingIsEmittedOncePerTurn(t *testing.T) {
	events := translateTurn(
		serverContent(&genai.LiveServerContent{
			InputTranscription: &genai.Transcription{Text: "what is "},
		}),
		serverContent(&genai.LiveServerContent{
			InputTranscription: &genai.Transcription{Text: "a fraction", Finished: true},
		}),
		serverContent(&genai.LiveServerContent{
			ModelTurn: &genai.Content{Parts: []*genai.Part{{InlineData: &genai.Blob{Data: []byte{1, 2}}}}},
		}),
		serverContent(&genai.LiveServerContent{
			OutputTranscription: &genai.Transcription{Text: "a part"},
		}),
	)

	assertEventTypes(t, events,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventThinking,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventAudioDelta,
		insights.RealtimeEventTranscriptAgent,
	)
}

// Gemini streams its reasoning as text before the audio it produces.
func TestModelTurnTextPartMarksThinking(t *testing.T) {
	for _, part := range []*genai.Part{
		{Thought: true, Text: "the participant asked about halves"},
		{Text: "a fraction is"},
	} {
		events := translateTurn(
			serverContent(&genai.LiveServerContent{
				ModelTurn: &genai.Content{Parts: []*genai.Part{part, {InlineData: &genai.Blob{Data: []byte{1}}}}},
			}),
		)

		assertEventTypes(t, events, insights.RealtimeEventThinking, insights.RealtimeEventAudioDelta)
	}
}

// Proactive audio lets the model stay silent: the pending utterance is closed
// and the turn ends, so the agent leaves THINKING instead of timing out.
func TestWaitingForInputEndsTurn(t *testing.T) {
	events := translateTurn(
		serverContent(&genai.LiveServerContent{
			InputTranscription: &genai.Transcription{Text: "just thinking out loud"},
		}),
		serverContent(&genai.LiveServerContent{WaitingForInput: true}),
		serverContent(&genai.LiveServerContent{
			InputTranscription: &genai.Transcription{Text: "never mind"},
		}),
	)

	assertEventTypes(t, events,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventThinking,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventTurnComplete,
		insights.RealtimeEventTranscriptUser,
		insights.RealtimeEventThinking,
	)
	if ev := events[2]; !ev.Final || ev.Text != "just thinking out loud" {
		t.Fatalf("the pending utterance must be flushed as final: %+v", ev)
	}
}

// A message that only closes the turn must not report thinking again.
func TestTranslateServerMessageNoThinkingWithoutPendingUtterance(t *testing.T) {
	msg := &genai.LiveServerMessage{
		ServerContent: &genai.LiveServerContent{TurnComplete: true},
	}

	for _, ev := range translateServerMessage(msg) {
		if ev.Type == insights.RealtimeEventThinking {
			t.Fatalf("a turn complete without speech must not mark thinking: %+v", ev)
		}
	}
}
