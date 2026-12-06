package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
	sdk "github.com/openai/openai-go/v3"
	"github.com/sirupsen/logrus"
)

// Legacy Audio.Speech: explicit and custom models keep /audio/speech.

// newTTSTestProvider points a provider at a stub answering with PCM audio and
// reporting the model the request named.
func newTTSTestProvider(t *testing.T, serviceOptions map[string]interface{}, requests *[]string) *OpenAIProvider {
	t.Helper()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/audio/speech" {
			t.Errorf("request path = %q, want /audio/speech", r.URL.Path)
		}
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request: %v", err)
		}
		var body struct {
			Model  string `json:"model"`
			Format string `json:"response_format"`
		}
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("request body is not json: %v", err)
		}
		if body.Format != "pcm" {
			t.Errorf("response_format = %q, want pcm", body.Format)
		}
		*requests = append(*requests, body.Model)

		w.Header().Set("Content-Type", "application/octet-stream")
		_, _ = w.Write([]byte{1, 2, 3, 4})
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(),
		testProviderAccount("sk-test", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{Options: serviceOptions},
		logrus.New().WithField("test", "openai-tts"), nil)
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	return provider.(*OpenAIProvider)
}

// TestSynthesizeTextModelSelection asserts the models that keep the Speech
// endpoint; the built-in model streams over Realtime, see the Realtime cases below.
func TestSynthesizeTextModelSelection(t *testing.T) {
	tests := []struct {
		name      string
		options   map[string]interface{}
		wantModel string
	}{
		{name: "keeps an explicit model and trims it", options: map[string]interface{}{"model": " gpt-4o-mini-tts "}, wantModel: "gpt-4o-mini-tts"},
		{name: "keeps a self-hosted model", options: map[string]interface{}{"model": "speaches-tts"}, wantModel: "speaches-tts"},
		{name: "keeps a realtime name of another vendor", options: map[string]interface{}{"model": "my-realtime-tts"}, wantModel: "my-realtime-tts"},
		{name: "keeps an explicitly configured legacy model", options: map[string]interface{}{"model": string(sdk.SpeechModelGPT4oMiniTTS)}, wantModel: string(sdk.SpeechModelGPT4oMiniTTS)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			provider := newTTSTestProvider(t, tt.options, &requests)

			audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"a part of a whole"}`))
			if err != nil {
				t.Fatalf("SynthesizeText() error = %v", err)
			}
			defer func() { _ = audio.Close() }()

			pcm, err := io.ReadAll(audio)
			if err != nil {
				t.Fatalf("read audio: %v", err)
			}
			if len(pcm) != 4 {
				t.Errorf("audio = %v, want the stub bytes", pcm)
			}
			if len(requests) != 1 || requests[0] != tt.wantModel {
				t.Fatalf("request models = %v, want %q", requests, tt.wantModel)
			}
		})
	}
}

// One-shot Realtime synthesis: one websocket exchange per SynthesizeText call.

// ttsRealtimeTestServer serves the Realtime socket of a synthesis request and
// counts the legacy speech requests that reach it.
type ttsRealtimeTestServer struct {
	t  *testing.T
	mu sync.Mutex

	srv        *httptest.Server
	conn       *websocket.Conn
	messages   chan map[string]any
	speechHits atomic.Int32
	dials      atomic.Int32
	pings      atomic.Int32
	gone       chan struct{}
	goneOnce   sync.Once

	model    string
	onClient func(conn *websocket.Conn, msg map[string]any)
}

func newTTSRealtimeTestServer(t *testing.T) *ttsRealtimeTestServer {
	t.Helper()

	s := &ttsRealtimeTestServer{
		t:        t,
		messages: make(chan map[string]any, 64),
		gone:     make(chan struct{}),
	}
	upgrader := websocket.Upgrader{}

	s.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/audio/speech" {
			s.speechHits.Add(1)
			_, _ = w.Write([]byte{1, 2, 3, 4})
			return
		}
		if r.URL.Path != "/realtime" {
			t.Errorf("unexpected path %q", r.URL.Path)
			return
		}

		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		s.dials.Add(1)
		defer func() {
			_ = conn.Close()
			s.goneOnce.Do(func() { close(s.gone) })
		}()

		conn.SetPingHandler(func(data string) error {
			s.pings.Add(1)
			return conn.WriteControl(websocket.PongMessage, []byte(data), time.Now().Add(time.Second))
		})

		s.mu.Lock()
		s.conn = conn
		s.model = r.URL.Query().Get("model")
		onClient := s.onClient
		s.mu.Unlock()

		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			msg := map[string]any{}
			if err := json.Unmarshal(data, &msg); err != nil {
				continue
			}
			s.messages <- msg
			if onClient != nil {
				onClient(conn, msg)
			}
		}
	}))

	t.Cleanup(s.srv.Close)

	return s
}

func (s *ttsRealtimeTestServer) setOnClient(fn func(conn *websocket.Conn, msg map[string]any)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.onClient = fn
}

func (s *ttsRealtimeTestServer) dialedModel() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.model
}

func (s *ttsRealtimeTestServer) send(payload string) {
	s.mu.Lock()
	conn := s.conn
	s.mu.Unlock()
	if conn == nil {
		s.t.Error("no realtime client connected")
		return
	}
	if err := conn.WriteMessage(websocket.TextMessage, []byte(payload)); err != nil {
		s.t.Logf("test server write failed: %v", err)
	}
}

func (s *ttsRealtimeTestServer) closeClient() {
	s.mu.Lock()
	conn := s.conn
	s.mu.Unlock()
	if conn != nil {
		_ = conn.Close()
	}
}

func (s *ttsRealtimeTestServer) nextMessage(within time.Duration) (map[string]any, bool) {
	s.t.Helper()

	select {
	case msg := <-s.messages:
		return msg, true
	case <-time.After(within):
		return nil, false
	}
}

// nextMessages returns the next messages the client sent.
func (s *ttsRealtimeTestServer) nextMessages(count int) []map[string]any {
	s.t.Helper()

	messages := make([]map[string]any, 0, count)
	for i := 0; i < count; i++ {
		msg, ok := s.nextMessage(2 * time.Second)
		if !ok {
			s.t.Fatalf("only %d of %d messages were sent", i, count)
		}
		messages = append(messages, msg)
	}

	return messages
}

// newTTSRealtimeTestProvider points a provider at the test server.
func newTTSRealtimeTestProvider(t *testing.T, serverURL string, serviceOptions map[string]interface{}) *OpenAIProvider {
	t.Helper()

	provider, err := NewProvider(context.Background(),
		testProviderAccount("sk-test", map[string]interface{}{"endpoint": serverURL}),
		&insights.ServiceConfig{Provider: insights.ProviderOpenAI, Options: serviceOptions},
		testLog(), nil)
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	return provider.(*OpenAIProvider)
}

// audioOutputOf reads the audio configuration of a session update or a response.
func audioOutputOf(t *testing.T, msg map[string]any) map[string]any {
	t.Helper()

	container, ok := msg["session"].(map[string]any)
	if !ok {
		container, ok = msg["response"].(map[string]any)
	}
	if !ok {
		t.Fatalf("message carries neither a session nor a response: %v", msg)
	}

	audio, _ := container["audio"].(map[string]any)
	output, _ := audio["output"].(map[string]any)
	if output == nil {
		t.Fatalf("message carries no audio output: %v", msg)
	}

	return output
}

// assertRealtimeOutput asserts the 24kHz PCM and the voice the consumer contract
// depends on.
func assertRealtimeOutput(t *testing.T, msg map[string]any, wantVoice string) {
	t.Helper()

	output := audioOutputOf(t, msg)

	format, _ := output["format"].(map[string]any)
	if format["type"] != realtimeAudioFormatPCM {
		t.Errorf("audio format = %v, want %q", format["type"], realtimeAudioFormatPCM)
	}
	if rate, _ := format["rate"].(float64); int(rate) != defaultRealtimeSampleRate {
		t.Errorf("audio rate = %v, want %d", format["rate"], defaultRealtimeSampleRate)
	}
	if voice, _ := output["voice"].(string); voice != wantVoice {
		t.Errorf("voice = %q, want %q", voice, wantVoice)
	}
}

// requestTextOf reads the inline text of a response.create.
func requestTextOf(t *testing.T, msg map[string]any) string {
	t.Helper()

	input, _ := msg["response"].(map[string]any)["input"].([]any)
	if len(input) != 1 {
		t.Fatalf("response.create carries %d input items, want 1: %v", len(input), msg)
	}
	content, _ := input[0].(map[string]any)["content"].([]any)
	if len(content) != 1 {
		t.Fatalf("input item carries %d contents, want 1: %v", len(content), msg)
	}
	item, _ := content[0].(map[string]any)
	if item["type"] != "input_text" {
		t.Errorf("input content type = %v, want input_text", item["type"])
	}

	text, _ := item["text"].(string)

	return text
}

// readWithin reads n bytes without letting a bug hang the test.
func readWithin(t *testing.T, r io.Reader, n int) []byte {
	t.Helper()

	type result struct {
		data []byte
		err  error
	}
	done := make(chan result, 1)
	go func() {
		buf := make([]byte, n)
		read, err := io.ReadFull(r, buf)
		done <- result{data: buf[:read], err: err}
	}()

	select {
	case res := <-done:
		if res.err != nil {
			t.Fatalf("read %d bytes: %v", n, res.err)
		}
		return res.data
	case <-time.After(3 * time.Second):
		t.Fatalf("read blocked, no %d bytes arrived", n)
		return nil
	}
}

// readErrorWithin reads until the stream fails and returns the error.
func readErrorWithin(t *testing.T, r io.Reader) error {
	t.Helper()

	done := make(chan error, 1)
	go func() {
		_, err := io.ReadAll(r)
		done <- err
	}()

	select {
	case err := <-done:
		return err
	case <-time.After(3 * time.Second):
		t.Fatal("read blocked, the stream never ended")
		return nil
	}
}

func audioDeltaOf(t *testing.T, pcm []byte) string {
	t.Helper()

	return `{"type":"response.output_audio.delta","delta":"` + base64.StdEncoding.EncodeToString(pcm) + `"}`
}

// The built-in model must stream over Realtime, never over the Speech endpoint.
func TestSynthesizeTextDefaultModelStreamsOverRealtime(t *testing.T) {
	tests := []struct {
		name    string
		options map[string]interface{}
	}{
		{name: "unset uses the built-in model"},
		{name: "blank uses the built-in model", options: map[string]interface{}{"model": "   "}},
		{name: "the default keyword uses the built-in model", options: map[string]interface{}{"model": "default"}},
		{name: "a mixed case default keyword uses the built-in model", options: map[string]interface{}{"model": " DeFaUlT "}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := newTTSRealtimeTestServer(t)
			provider := newTTSRealtimeTestProvider(t, srv.srv.URL, tt.options)

			audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"a part of a whole"}`))
			if err != nil {
				t.Fatalf("SynthesizeText() error = %v", err)
			}
			defer func() { _ = audio.Close() }()

			messages := srv.nextMessages(2)

			if DefaultSynthesisModel != "gpt-realtime-2.1-mini" {
				t.Fatalf("built-in model = %q, want gpt-realtime-2.1-mini", DefaultSynthesisModel)
			}
			if got := srv.dialedModel(); got != DefaultSynthesisModel {
				t.Errorf("dialed model = %q, want %q", got, DefaultSynthesisModel)
			}

			session, _ := messages[0]["session"].(map[string]any)
			if messages[0]["type"] != "session.update" {
				t.Fatalf("first message = %v, want session.update", messages[0]["type"])
			}
			if session["model"] != DefaultSynthesisModel {
				t.Errorf("session model = %v, want %q", session["model"], DefaultSynthesisModel)
			}
			if modalities, _ := session["output_modalities"].([]any); len(modalities) != 1 || modalities[0] != "audio" {
				t.Errorf("session output modalities = %v, want [audio]", session["output_modalities"])
			}
			assertRealtimeOutput(t, messages[0], "alloy")

			response, _ := messages[1]["response"].(map[string]any)
			if messages[1]["type"] != "response.create" {
				t.Fatalf("second message = %v, want response.create", messages[1]["type"])
			}
			if response["conversation"] != "none" {
				t.Errorf("conversation = %v, want none", response["conversation"])
			}
			if modalities, _ := response["output_modalities"].([]any); len(modalities) != 1 || modalities[0] != "audio" {
				t.Errorf("response output modalities = %v, want [audio]", response["output_modalities"])
			}
			assertRealtimeOutput(t, messages[1], "alloy")
			if instructions, _ := response["instructions"].(string); !strings.Contains(instructions, "verbatim") {
				t.Errorf("instructions = %q, want them to ask for the text verbatim", instructions)
			}
			if text := requestTextOf(t, messages[1]); text != "a part of a whole" {
				t.Errorf("inline text = %q, want the request text", text)
			}

			if hits := srv.speechHits.Load(); hits != 0 {
				t.Errorf("the legacy speech endpoint was called %d times", hits)
			}
		})
	}
}

// An explicit Realtime model keeps its name, and the configured voice and
// language travel to both messages.
func TestSynthesizeTextRealtimeKeepsExplicitModelAndVoice(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, map[string]interface{}{
		"model":         "gpt-realtime-2.1",
		"default_voice": "cedar",
	})

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello","language":"German"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	messages := srv.nextMessages(2)

	if got := srv.dialedModel(); got != "gpt-realtime-2.1" {
		t.Errorf("dialed model = %q, want the explicit model", got)
	}
	session, _ := messages[0]["session"].(map[string]any)
	if session["model"] != "gpt-realtime-2.1" {
		t.Errorf("session model = %v, want the explicit model", session["model"])
	}
	assertRealtimeOutput(t, messages[0], "cedar")
	assertRealtimeOutput(t, messages[1], "cedar")

	instructions, _ := messages[1]["response"].(map[string]any)["instructions"].(string)
	if !strings.Contains(instructions, "German") {
		t.Errorf("instructions = %q, want the language", instructions)
	}
	if text := requestTextOf(t, messages[1]); text != "hello" {
		t.Errorf("inline text = %q, want the request text", text)
	}
}

// An explicit voice is passed through as configured.
func TestSynthesizeTextRealtimePassesTheVoiceThrough(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello","voice":"nova"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	for _, msg := range srv.nextMessages(2) {
		assertRealtimeOutput(t, msg, "nova")
	}
}

// The deltas of the response must reach the consumer as exact PCM, and the
// completed response must end the stream and report its usage.
func TestSynthesizeTextRealtimeStreamsPCMAndUsage(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"a part of a whole"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	srv.nextMessages(2)
	srv.send(audioDeltaOf(t, []byte{1, 2, 3}))
	srv.send(audioDeltaOf(t, []byte{4, 5}))
	srv.send(`{"type":"response.done","response":{"status":"completed","usage":{` +
		`"input_tokens":12,"output_tokens":40,` +
		`"input_token_details":{"cached_tokens":4},` +
		`"output_token_details":{"text_tokens":8,"audio_tokens":32}}}}`)

	if pcm := readWithin(t, audio, 5); string(pcm) != string([]byte{1, 2, 3, 4, 5}) {
		t.Errorf("pcm = %v, want the decoded deltas", pcm)
	}
	if _, err := audio.Read(make([]byte, 4)); err != io.EOF {
		t.Errorf("read after response.done = %v, want io.EOF", err)
	}

	reporter, ok := audio.(insights.SynthesisUsageReporter)
	if !ok {
		t.Fatal("the realtime stream must report its usage")
	}
	usage, ok := reporter.SynthesisUsage()
	if !ok {
		t.Fatal("the completed response reported no usage")
	}
	want := insights.SynthesizedSpeechUsage{
		Model:             DefaultSynthesisModel,
		InputTokens:       12,
		CachedInputTokens: 4,
		TextOutputTokens:  8,
		AudioOutputTokens: 32,
	}
	if *usage != want {
		t.Errorf("usage = %+v, want %+v", *usage, want)
	}
}

// A server error event must surface as a read error.
func TestSynthesizeTextRealtimeErrorEventSurfacesReadError(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	srv.setOnClient(func(_ *websocket.Conn, msg map[string]any) {
		if msg["type"] == "response.create" {
			srv.send(`{"type":"error","error":{"message":"invalid voice","code":"invalid_value"}}`)
		}
	})
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	readErr := readErrorWithin(t, audio)
	if readErr == nil || !strings.Contains(readErr.Error(), "invalid voice") {
		t.Fatalf("read error = %v, want the server message", readErr)
	}
	if usage, ok := audio.(insights.SynthesisUsageReporter).SynthesisUsage(); ok {
		t.Errorf("a failed request reported usage %+v", usage)
	}
}

// A response that did not complete must surface as a read error, and its usage
// must stay reported because the tokens were spent.
func TestSynthesizeTextRealtimeNonCompletedResponseSurfacesReadError(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	srv.nextMessages(2)
	srv.send(`{"type":"response.done","response":{"status":"failed",` +
		`"status_details":{"type":"failed","error":{"message":"the model is overloaded"}},` +
		`"usage":{"input_tokens":6,"output_tokens":0}}}`)

	readErr := readErrorWithin(t, audio)
	if readErr == nil || !strings.Contains(readErr.Error(), "overloaded") {
		t.Fatalf("read error = %v, want the status details", readErr)
	}
	usage, ok := audio.(insights.SynthesisUsageReporter).SynthesisUsage()
	if !ok || usage.InputTokens != 6 {
		t.Errorf("usage = %+v, want the tokens the failed response spent", usage)
	}
}

// A dropped socket must surface as a read error.
func TestSynthesizeTextRealtimeReceiveErrorSurfacesReadError(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	srv.nextMessages(2)
	srv.closeClient()

	readErr := readErrorWithin(t, audio)
	if readErr == nil || !strings.Contains(readErr.Error(), "receive failed") {
		t.Fatalf("read error = %v, want a receive error", readErr)
	}
}

// Close must unblock a pending read, abort the socket and be idempotent.
func TestSynthesizeTextRealtimeCloseUnblocksRead(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}

	srv.nextMessages(2)

	readDone := make(chan error, 1)
	go func() {
		_, err := audio.Read(make([]byte, 8))
		readDone <- err
	}()

	if err := audio.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if err := audio.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}

	select {
	case err := <-readDone:
		if err == nil {
			t.Fatal("read must fail after Close")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not unblock the read")
	}

	select {
	case <-srv.gone:
	case <-time.After(3 * time.Second):
		t.Fatal("Close did not abort the dedicated socket")
	}
}

// Cancelling the context must unblock a pending read and abort the socket.
func TestSynthesizeTextRealtimeContextCancellationUnblocksRead(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	audio, err := provider.SynthesizeText(ctx, []byte(`{"text":"hello"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	srv.nextMessages(2)

	readDone := make(chan error, 1)
	go func() {
		_, err := io.ReadAll(audio)
		readDone <- err
	}()

	cancel()

	select {
	case err := <-readDone:
		if err == nil {
			t.Fatal("read must fail after the cancellation")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the cancellation did not unblock the read")
	}

	select {
	case <-srv.gone:
	case <-time.After(3 * time.Second):
		t.Fatal("the cancellation did not abort the dedicated socket")
	}
}

func TestSynthesizeTextRealtimeRequiresText(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	if _, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"   "}`)); err == nil {
		t.Fatal("an empty text must be refused")
	}
}

// An output token the details do not attribute is audio, as this stream asks for
// audio only; the reported details are kept as they are.
func TestRealtimeOutputTokensAttributesTheRemainder(t *testing.T) {
	tests := []struct {
		name      string
		total     int64
		text      int64
		audio     int64
		wantText  int64
		wantAudio int64
	}{
		{name: "only a total reports audio", total: 40, wantAudio: 40},
		{name: "the reported details are kept", total: 40, text: 8, audio: 32, wantText: 8, wantAudio: 32},
		{name: "an unattributed remainder is audio", total: 40, text: 8, wantText: 8, wantAudio: 32},
		{name: "negative details count as none", total: 40, text: -8, audio: -32, wantAudio: 40},
		{name: "details beyond the total are kept", total: 40, text: 8, audio: 40, wantText: 8, wantAudio: 40},
		{name: "a response without a total keeps the details", text: 8, audio: 32, wantText: 8, wantAudio: 32},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			usage := &ttsRealtimeUsage{OutputTokens: tt.total}
			usage.OutputTokenDetails.TextTokens = tt.text
			usage.OutputTokenDetails.AudioTokens = tt.audio

			text, audio := realtimeOutputTokens(usage)
			if text != tt.wantText || audio != tt.wantAudio {
				t.Errorf("tokens = %d text, %d audio, want %d text, %d audio", text, audio, tt.wantText, tt.wantAudio)
			}
		})
	}
}

// A response that reports only its total output tokens must still bill them, as
// the stream asks for audio only.
func TestSynthesizeTextRealtimeAttributesUnattributedOutputTokens(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"a part of a whole"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()

	srv.nextMessages(2)
	srv.send(`{"type":"response.done","response":{"status":"completed","usage":{"input_tokens":12,"output_tokens":40}}}`)

	if _, err := audio.Read(make([]byte, 4)); err != io.EOF {
		t.Errorf("read after response.done = %v, want io.EOF", err)
	}

	usage, ok := audio.(insights.SynthesisUsageReporter).SynthesisUsage()
	if !ok {
		t.Fatal("the completed response reported no usage")
	}
	want := insights.SynthesizedSpeechUsage{
		Model:             DefaultSynthesisModel,
		InputTokens:       12,
		AudioOutputTokens: 40,
	}
	if *usage != want {
		t.Errorf("usage = %+v, want %+v", *usage, want)
	}
}

// Persistent sessions: one socket and one session.update serve many texts.

// openTestSynthesisSession opens the session of a provider pointed at the test server.
func openTestSynthesisSession(t *testing.T, provider *OpenAIProvider, ctx context.Context, language, voice string) insights.SynthesisSession {
	t.Helper()

	session, err := provider.OpenSynthesisSession(ctx, language, voice)
	if err != nil {
		t.Fatalf("OpenSynthesisSession() error = %v", err)
	}

	return session
}

// expectRequest asserts the messages of one text: the session.update of a fresh
// connection, when wanted, and the response.create of the text.
func expectRequest(t *testing.T, srv *ttsRealtimeTestServer, text, wantVoice string, wantUpdate bool) {
	t.Helper()

	if wantUpdate {
		update := srv.nextMessages(1)[0]
		if update["type"] != "session.update" {
			t.Fatalf("message = %v, want session.update", update["type"])
		}
		assertRealtimeOutput(t, update, wantVoice)
	}

	create := srv.nextMessages(1)[0]
	if create["type"] != "response.create" {
		t.Fatalf("message = %v, want response.create", create["type"])
	}
	if got := requestTextOf(t, create); got != text {
		t.Errorf("inline text = %q, want %q", got, text)
	}
	assertRealtimeOutput(t, create, wantVoice)
}

// completeResponse answers the request in flight with one PCM delta and a
// completed response that reports its usage.
func completeResponse(t *testing.T, srv *ttsRealtimeTestServer, pcm []byte, inputTokens, outputTokens int64) {
	t.Helper()

	srv.send(audioDeltaOf(t, pcm))
	srv.send(fmt.Sprintf(`{"type":"response.done","response":{"status":"completed","usage":{`+
		`"input_tokens":%d,"output_tokens":%d,"output_token_details":{"audio_tokens":%d}}}}`,
		inputTokens, outputTokens, outputTokens))
}

// readAudio asserts the exact PCM of a request and its end of stream.
func readAudio(t *testing.T, stream io.Reader, want []byte) {
	t.Helper()

	if pcm := readWithin(t, stream, len(want)); string(pcm) != string(want) {
		t.Errorf("pcm = %v, want %v", pcm, want)
	}
	if _, err := stream.Read(make([]byte, 4)); err != io.EOF {
		t.Errorf("read after response.done = %v, want io.EOF", err)
	}
}

// usageOf asserts the usage a request reports.
func usageOf(t *testing.T, stream io.Reader, want insights.SynthesizedSpeechUsage) {
	t.Helper()

	reporter, ok := stream.(insights.SynthesisUsageReporter)
	if !ok {
		t.Fatal("the realtime request must report its usage")
	}
	usage, ok := reporter.SynthesisUsage()
	if !ok {
		t.Fatal("the completed request reported no usage")
	}
	if *usage != want {
		t.Errorf("usage = %+v, want %+v", *usage, want)
	}
}

// The whole point of a session: consecutive texts share one dialed socket and one
// session.update, and each keeps its own audio and usage.
func TestSynthesisSessionReusesOneConnection(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, map[string]interface{}{"default_voice": "cedar"})
	session := openTestSynthesisSession(t, provider, context.Background(), "German", "cedar")
	defer func() { _ = session.Close() }()

	first, err := session.Synthesize("first part")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "first part", "cedar", true)
	completeResponse(t, srv, []byte{1, 2, 3}, 12, 40)
	readAudio(t, first, []byte{1, 2, 3})
	usageOf(t, first, insights.SynthesizedSpeechUsage{
		Model:             DefaultSynthesisModel,
		InputTokens:       12,
		AudioOutputTokens: 40,
	})
	_ = first.Close()

	second, err := session.Synthesize("second part")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "second part", "cedar", false)
	completeResponse(t, srv, []byte{4, 5, 6, 7}, 21, 60)
	readAudio(t, second, []byte{4, 5, 6, 7})
	usageOf(t, second, insights.SynthesizedSpeechUsage{
		Model:             DefaultSynthesisModel,
		InputTokens:       21,
		AudioOutputTokens: 60,
	})
	_ = second.Close()

	// A text after a clean completion still uses the same socket.
	third, err := session.Synthesize("third part")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "third part", "cedar", false)
	completeResponse(t, srv, []byte{8}, 4, 10)
	readAudio(t, third, []byte{8})
	_ = third.Close()

	if dials := srv.dials.Load(); dials != 1 {
		t.Errorf("the session dialed %d sockets, want 1", dials)
	}
	if model := srv.dialedModel(); model != DefaultSynthesisModel {
		t.Errorf("dialed model = %q, want %q", model, DefaultSynthesisModel)
	}
	if msg, ok := srv.nextMessage(200 * time.Millisecond); ok {
		t.Errorf("the session sent an unexpected message %v", msg)
	}
}

// The fixed language reaches the instructions of every request.
func TestSynthesisSessionKeepsItsLanguage(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "German", "")
	defer func() { _ = session.Close() }()

	stream, err := session.Synthesize("hello")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	defer func() { _ = stream.Close() }()

	update := srv.nextMessages(1)[0]
	if update["type"] != "session.update" {
		t.Fatalf("first message = %v, want session.update", update["type"])
	}
	create := srv.nextMessages(1)[0]
	instructions, _ := create["response"].(map[string]any)["instructions"].(string)
	if !strings.Contains(instructions, "German") {
		t.Errorf("instructions = %q, want the fixed language", instructions)
	}
}

// Only one request may be in flight, as the worker is sequential.
func TestSynthesisSessionRefusesASecondRequestInFlight(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()

	if _, err := session.Synthesize("first"); err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	if _, err := session.Synthesize("second"); !errors.Is(err, errTTSRealtimeSessionBusy) {
		t.Fatalf("second Synthesize() error = %v, want the busy error", err)
	}
}

// A dropped socket must fail its request, and the next text must redial with a
// fresh session.update.
func TestSynthesisSessionReconnectsAfterSocketDrop(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()

	first, err := session.Synthesize("first")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "first", "alloy", true)
	srv.closeClient()

	readErr := readErrorWithin(t, first)
	if readErr == nil || !strings.Contains(readErr.Error(), "receive failed") {
		t.Fatalf("read error = %v, want a receive error", readErr)
	}
	_ = first.Close()

	second, err := session.Synthesize("second")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "second", "alloy", true)
	completeResponse(t, srv, []byte{9}, 3, 5)
	readAudio(t, second, []byte{9})
	_ = second.Close()

	if dials := srv.dials.Load(); dials != 2 {
		t.Errorf("the session dialed %d sockets, want 2", dials)
	}
}

// An API error must fail its request and retire its socket.
func TestSynthesisSessionReconnectsAfterAPIError(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	srv.setOnClient(func(_ *websocket.Conn, msg map[string]any) {
		if msg["type"] == "response.create" {
			srv.send(`{"type":"error","error":{"message":"invalid voice","code":"invalid_value"}}`)
		}
	})
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "cedar")
	defer func() { _ = session.Close() }()

	first, err := session.Synthesize("first")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	readErr := readErrorWithin(t, first)
	if readErr == nil || !strings.Contains(readErr.Error(), "invalid voice") {
		t.Fatalf("read error = %v, want the server message", readErr)
	}
	_ = first.Close()

	srv.setOnClient(nil)
	if _, err := session.Synthesize("second"); err != nil {
		t.Fatalf("Synthesize() after the error = %v", err)
	}
	// The error event may arrive before the expectation, so drain up to the create.
	if dials := srv.dials.Load(); dials != 2 {
		t.Errorf("the session dialed %d sockets, want 2", dials)
	}
}

// A response that did not complete must fail its request, keep the tokens it
// spent, and retire its socket.
func TestSynthesisSessionReconnectsAfterNonCompletedResponse(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()

	first, err := session.Synthesize("first")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "first", "alloy", true)
	srv.send(`{"type":"response.done","response":{"status":"failed",` +
		`"status_details":{"type":"failed","error":{"message":"the model is overloaded"}},` +
		`"usage":{"input_tokens":6,"output_tokens":0}}}`)

	readErr := readErrorWithin(t, first)
	if readErr == nil || !strings.Contains(readErr.Error(), "overloaded") {
		t.Fatalf("read error = %v, want the status details", readErr)
	}
	usageOf(t, first, insights.SynthesizedSpeechUsage{
		Model:       DefaultSynthesisModel,
		InputTokens: 6,
	})
	_ = first.Close()

	second, err := session.Synthesize("second")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "second", "alloy", true)
	completeResponse(t, srv, []byte{7}, 2, 3)
	readAudio(t, second, []byte{7})
	_ = second.Close()

	if dials := srv.dials.Load(); dials != 2 {
		t.Errorf("the session dialed %d sockets, want 2", dials)
	}
}

// An early consumer Close may abort the socket; the next text must redial.
func TestSynthesisSessionReconnectsAfterAnEarlyClose(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()

	first, err := session.Synthesize("first")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "first", "alloy", true)
	if err := first.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}

	second, err := session.Synthesize("second")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "second", "alloy", true)
	completeResponse(t, srv, []byte{5}, 1, 2)
	readAudio(t, second, []byte{5})
	_ = second.Close()

	if dials := srv.dials.Load(); dials != 2 {
		t.Errorf("the session dialed %d sockets, want 2", dials)
	}
}

// Closing the session unblocks a pending read, aborts the socket and stops every
// further dial.
func TestSynthesisSessionCloseUnblocksReadAndStopsDialing(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")

	stream, err := session.Synthesize("hello")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "hello", "alloy", true)

	readDone := make(chan error, 1)
	go func() {
		_, err := io.ReadAll(stream)
		readDone <- err
	}()

	if err := session.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if err := session.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}

	select {
	case err := <-readDone:
		if err == nil {
			t.Fatal("the read must fail after the session Close")
		}
	case <-time.After(3 * time.Second):
		t.Fatal("the session Close did not unblock the read")
	}

	select {
	case <-srv.gone:
	case <-time.After(3 * time.Second):
		t.Fatal("the session Close did not abort the socket")
	}

	if _, err := session.Synthesize("after close"); err == nil {
		t.Fatal("a closed session must refuse a text")
	}
	if dials := srv.dials.Load(); dials != 1 {
		t.Errorf("the session dialed %d sockets, want 1", dials)
	}
}

// A cancelled context closes the session, so nothing dials afterwards.
func TestSynthesisSessionContextCancellationStopsDialing(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	ctx, cancel := context.WithCancel(context.Background())
	session := openTestSynthesisSession(t, provider, ctx, "", "")
	cancel()

	if _, err := session.Synthesize("hello"); err == nil {
		t.Fatal("a cancelled session must refuse a text")
	}
	if dials := srv.dials.Load(); dials != 0 {
		t.Errorf("a cancelled session dialed %d sockets, want 0", dials)
	}

	_ = session.Close()
}

// Closing a session while its response completes must neither deadlock nor leak
// the goroutines of its connections.
func TestSynthesisSessionCloseRacesResponseDone(t *testing.T) {
	before := runtime.NumGoroutine()

	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	for i := 0; i < 20; i++ {
		session := openTestSynthesisSession(t, provider, context.Background(), "", "")
		stream, err := session.Synthesize("hello")
		if err != nil {
			t.Fatalf("Synthesize() error = %v", err)
		}
		expectRequest(t, srv, "hello", "alloy", true)

		finished := make(chan struct{})
		go func() {
			defer close(finished)

			var wg sync.WaitGroup
			wg.Add(3)
			go func() {
				defer wg.Done()
				_, _ = io.ReadAll(stream)
			}()
			go func() {
				defer wg.Done()
				srv.send(`{"type":"response.done","response":{"status":"completed",` +
					`"usage":{"input_tokens":1,"output_tokens":2}}}`)
			}()
			go func() {
				defer wg.Done()
				_ = session.Close()
			}()
			wg.Wait()
		}()

		select {
		case <-finished:
		case <-time.After(5 * time.Second):
			t.Fatalf("iteration %d deadlocked", i)
		}
		_ = stream.Close()
	}

	// The sessions of the loop are closed, so their goroutines must be gone.
	deadline := time.Now().Add(3 * time.Second)
	for runtime.NumGoroutine() > before+16 && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before+16 {
		t.Errorf("goroutines = %d, want at most %d", after, before+16)
	}
}

// Liveness: keepalive pings, the read window and the response timeout.

// fakeTTSRealtimeConn records the writes of a synthetic socket and reports a
// write that overlapped another one.
type fakeTTSRealtimeConn struct {
	mu       sync.Mutex
	writes   []int
	overlaps int
	deadline time.Time
	inWrite  atomic.Int32
}

func (f *fakeTTSRealtimeConn) ReadMessage() (int, []byte, error) { return 0, nil, io.EOF }

func (f *fakeTTSRealtimeConn) WriteMessage(messageType int, data []byte) error {
	if f.inWrite.Add(1) > 1 {
		f.mu.Lock()
		f.overlaps++
		f.mu.Unlock()
	}
	defer f.inWrite.Add(-1)

	// Give a second writer the chance to enter while this one is inside.
	time.Sleep(time.Millisecond)

	f.mu.Lock()
	f.writes = append(f.writes, messageType)
	f.mu.Unlock()

	return nil
}

func (f *fakeTTSRealtimeConn) SetReadDeadline(t time.Time) error { return nil }

func (f *fakeTTSRealtimeConn) SetWriteDeadline(t time.Time) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.deadline = t
	return nil
}

func (f *fakeTTSRealtimeConn) SetPongHandler(func(appData string) error) {}

func (f *fakeTTSRealtimeConn) Close() error { return nil }

func (f *fakeTTSRealtimeConn) written() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.writes)
}

// Every write of one connection shares one mutex and sets a write deadline, and
// a closed connection refuses to write at all.
func TestTTSRealtimeConnectionSerializesWrites(t *testing.T) {
	raw := &fakeTTSRealtimeConn{}
	conn := &ttsRealtimeConnection{conn: raw, done: make(chan struct{})}

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := conn.write(websocket.TextMessage, []byte("ping")); err != nil {
				t.Errorf("write() error = %v", err)
			}
		}()
	}
	wg.Wait()

	raw.mu.Lock()
	overlaps, deadline := raw.overlaps, raw.deadline
	raw.mu.Unlock()

	if overlaps != 0 {
		t.Errorf("%d writes overlapped, want them serialized", overlaps)
	}
	if got := raw.written(); got != 8 {
		t.Errorf("the connection wrote %d messages, want 8", got)
	}
	if deadline.IsZero() {
		t.Error("a write must set a write deadline")
	}

	conn.close()
	before := raw.written()
	if err := conn.write(websocket.TextMessage, []byte("after close")); !errors.Is(err, errTTSRealtimeConnectionClosed) {
		t.Errorf("write after close = %v, want the closed-connection error", err)
	}
	if after := raw.written(); after != before {
		t.Errorf("the closed connection wrote %d messages", after-before)
	}
}

// Pings keep an idle session alive: the socket outlives the read window and the
// next text still reuses it.
func TestSynthesisSessionKeepaliveKeepsTheSocketAlive(t *testing.T) {
	prevPing, prevWindow := realtimePingInterval, realtimeReadWindow
	realtimePingInterval = 10 * time.Millisecond
	realtimeReadWindow = 150 * time.Millisecond
	t.Cleanup(func() {
		realtimePingInterval, realtimeReadWindow = prevPing, prevWindow
	})

	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()

	first, err := session.Synthesize("first")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "first", "alloy", true)
	completeResponse(t, srv, []byte{1, 2, 3}, 6, 12)
	readAudio(t, first, []byte{1, 2, 3})
	_ = first.Close()

	deadline := time.Now().Add(2 * time.Second)
	for srv.pings.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	if pings := srv.pings.Load(); pings == 0 {
		t.Fatal("the session sent no keepalive ping")
	}

	// Well past the read window: the pongs must have kept the socket open.
	time.Sleep(400 * time.Millisecond)

	second, err := session.Synthesize("second")
	if err != nil {
		t.Fatalf("Synthesize() after the idle window error = %v", err)
	}
	expectRequest(t, srv, "second", "alloy", false)
	completeResponse(t, srv, []byte{4, 5}, 7, 14)
	readAudio(t, second, []byte{4, 5})
	_ = second.Close()

	if dials := srv.dials.Load(); dials != 1 {
		t.Errorf("the session dialed %d sockets, want 1", dials)
	}
}

// A request the server accepted but never answered must time out, fail only its
// own request and retire only its own connection. The next text redials and the
// timed-out text is never replayed.
func TestSynthesisSessionTimesOutAnUnansweredRequest(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	var creates atomic.Int32
	srv.setOnClient(func(_ *websocket.Conn, msg map[string]any) {
		if msg["type"] != "response.create" {
			return
		}
		// The first request stays unanswered, like a lost server response.
		if creates.Add(1) < 2 {
			return
		}
		srv.send(audioDeltaOf(t, []byte{7, 8}))
		srv.send(`{"type":"response.done","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":4}}}`)
	})

	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()
	session.(*ttsRealtimeSession).responseTimeout = 100 * time.Millisecond

	first, err := session.Synthesize("first")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "first", "alloy", true)

	if err := readErrorWithin(t, first); !errors.Is(err, errTTSRealtimeResponseTimeout) {
		t.Fatalf("read error = %v, want the response timeout", err)
	}
	if dials := srv.dials.Load(); dials != 1 {
		t.Errorf("the session dialed %d sockets before the timeout, want 1", dials)
	}

	second, err := session.Synthesize("second")
	if err != nil {
		t.Fatalf("Synthesize() after the timeout error = %v", err)
	}
	// A fresh socket carries the next text, never the timed-out one.
	expectRequest(t, srv, "second", "alloy", true)
	readAudio(t, second, []byte{7, 8})
	_ = second.Close()

	if dials := srv.dials.Load(); dials != 2 {
		t.Errorf("the session dialed %d sockets, want 2", dials)
	}
	if msg, ok := srv.nextMessage(200 * time.Millisecond); ok {
		t.Errorf("the timed-out text was replayed as %v", msg)
	}
}

// The timeout bounds the silence of a response, not its length: audio that keeps
// arriving pushes the deadline back, so a long response completes on the socket it
// started on.
func TestSynthesisSessionLongResponseOutlivesTheResponseTimeout(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)
	session := openTestSynthesisSession(t, provider, context.Background(), "", "")
	defer func() { _ = session.Close() }()

	const timeout = 250 * time.Millisecond
	session.(*ttsRealtimeSession).responseTimeout = timeout

	stream, err := session.Synthesize("long")
	if err != nil {
		t.Fatalf("Synthesize() error = %v", err)
	}
	expectRequest(t, srv, "long", "alloy", true)

	// Three gaps of 100ms outlast the timeout, so a timer on the total duration
	// would fail the request long before its last delta.
	chunks := [][]byte{{1, 2}, {3, 4}, {5, 6}, {7, 8}}
	for i, chunk := range chunks {
		srv.send(audioDeltaOf(t, chunk))
		if i == len(chunks)-1 {
			break
		}
		if pcm := readWithin(t, stream, len(chunk)); string(pcm) != string(chunk) {
			t.Fatalf("pcm %d = %v, want %v", i, pcm, chunk)
		}
		time.Sleep(100 * time.Millisecond)
	}

	srv.send(`{"type":"response.done","response":{"status":"completed","usage":{"input_tokens":2,"output_tokens":4}}}`)
	readAudio(t, stream, chunks[len(chunks)-1])
	usageOf(t, stream, insights.SynthesizedSpeechUsage{
		Model:             DefaultSynthesisModel,
		InputTokens:       2,
		AudioOutputTokens: 4,
	})

	if dials := srv.dials.Load(); dials != 1 {
		t.Errorf("the session dialed %d sockets, want 1", dials)
	}
}

// A response that completes while its timeout fires must neither deadlock nor
// leak the goroutines of its connection.
func TestSynthesisSessionTimeoutRacesResponseDone(t *testing.T) {
	before := runtime.NumGoroutine()

	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	for i := 0; i < 20; i++ {
		session := openTestSynthesisSession(t, provider, context.Background(), "", "")
		session.(*ttsRealtimeSession).responseTimeout = time.Millisecond

		stream, err := session.Synthesize("hello")
		if err != nil {
			t.Fatalf("Synthesize() error = %v", err)
		}
		expectRequest(t, srv, "hello", "alloy", true)

		finished := make(chan struct{})
		go func() {
			defer close(finished)

			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				_, _ = io.ReadAll(stream)
			}()
			go func() {
				defer wg.Done()
				srv.send(`{"type":"response.done","response":{"status":"completed","usage":{"input_tokens":1,"output_tokens":2}}}`)
			}()
			wg.Wait()
		}()

		select {
		case <-finished:
		case <-time.After(5 * time.Second):
			t.Fatalf("iteration %d deadlocked", i)
		}
		_ = stream.Close()
		_ = session.Close()
	}

	deadline := time.Now().Add(3 * time.Second)
	for runtime.NumGoroutine() > before+16 && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before+16 {
		t.Errorf("goroutines = %d, want at most %d", after, before+16)
	}
}

// The keepalive of a session stops with it: a closed session leaves no goroutine
// behind and writes nothing more.
func TestSynthesisSessionCloseStopsKeepalive(t *testing.T) {
	prevPing := realtimePingInterval
	realtimePingInterval = 5 * time.Millisecond
	t.Cleanup(func() { realtimePingInterval = prevPing })

	before := runtime.NumGoroutine()

	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, nil)

	for i := 0; i < 10; i++ {
		session := openTestSynthesisSession(t, provider, context.Background(), "", "")
		stream, err := session.Synthesize("hello")
		if err != nil {
			t.Fatalf("Synthesize() error = %v", err)
		}
		expectRequest(t, srv, "hello", "alloy", true)
		completeResponse(t, srv, []byte{1}, 3, 4)
		readAudio(t, stream, []byte{1})
		_ = stream.Close()

		// The idle session is pinging while it is closed.
		time.Sleep(20 * time.Millisecond)
		if err := session.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
	}

	deadline := time.Now().Add(3 * time.Second)
	for runtime.NumGoroutine() > before+8 && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > before+8 {
		t.Errorf("goroutines = %d, want at most %d", after, before+8)
	}
}

// A legacy or custom model keeps the Speech endpoint and has no session.
func TestOpenSynthesisSessionIsUnsupportedForLegacyModels(t *testing.T) {
	srv := newTTSRealtimeTestServer(t)
	provider := newTTSRealtimeTestProvider(t, srv.srv.URL, map[string]interface{}{"model": "gpt-4o-mini-tts"})

	session, err := provider.OpenSynthesisSession(context.Background(), "German", "cedar")
	if !errors.Is(err, insights.ErrSynthesisSessionUnsupported) {
		t.Fatalf("OpenSynthesisSession() error = %v, want the unsupported error", err)
	}
	if session != nil {
		t.Error("an unsupported session must be nil")
	}
	if dials := srv.dials.Load(); dials != 0 {
		t.Errorf("an unsupported session dialed %d sockets", dials)
	}

	audio, err := provider.SynthesizeText(context.Background(), []byte(`{"text":"hello"}`))
	if err != nil {
		t.Fatalf("SynthesizeText() error = %v", err)
	}
	defer func() { _ = audio.Close() }()
	if hits := srv.speechHits.Load(); hits != 1 {
		t.Errorf("the Speech endpoint was called %d times, want 1", hits)
	}
	if dials := srv.dials.Load(); dials != 0 {
		t.Errorf("a legacy model dialed %d realtime sockets", dials)
	}
}
