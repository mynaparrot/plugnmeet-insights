package xai

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	sdk "github.com/openai/openai-go/v3"
)

type restRequest struct {
	path   string
	header http.Header
	body   map[string]any
}

type restStub struct {
	mu        sync.Mutex
	requests  []restRequest
	content   string
	usage     string
	choices   string
	status    int
	errorBody string
}

func (s *restStub) serve(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request: %v", err)
		}
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("request is not json: %v", err)
		}
		s.mu.Lock()
		s.requests = append(s.requests, restRequest{path: r.URL.Path, header: r.Header.Clone(), body: body})
		s.mu.Unlock()

		if s.status != 0 {
			errorBody := s.errorBody
			if errorBody == "" {
				errorBody = `{"error":{"message":"upstream failed"}}`
			}
			http.Error(w, errorBody, s.status)
			return
		}
		choices := s.choices
		if choices == "" {
			encoded, _ := json.Marshal(s.content)
			choices = `[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":` + string(encoded) + `}}]`
		}
		usage := s.usage
		if usage == "" {
			usage = `{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}`
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":` + choices + `,"usage":` + usage + `}`))
	}))
	t.Cleanup(server.Close)
	return server
}

func (s *restStub) last(t *testing.T) restRequest {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.requests) == 0 {
		t.Fatal("no REST request was recorded")
	}
	return s.requests[len(s.requests)-1]
}

func (s *restStub) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.requests)
}

func newRESTTestProvider(t *testing.T, stub *restStub, service *insights.ServiceConfig) *XAIProvider {
	t.Helper()
	server := stub.serve(t)
	provider, err := NewProvider(&insights.ProviderAccount{
		ID:          "xai-test",
		Credentials: insights.CredentialsConfig{APIKey: "test-key"},
		Options:     map[string]interface{}{"endpoint": server.URL},
	}, service, testLogger())
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}
	return provider.(*XAIProvider)
}

func TestAIChatTextSummarizeUsesTheXAIRESTEndpoint(t *testing.T) {
	stub := &restStub{content: "the lesson covered fractions"}
	provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})

	history := []*plugnmeet.InsightsAITextChatContent{
		{Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER, Text: "what is a fraction?"},
	}
	text, promptTokens, completionTokens, err := provider.AIChatTextSummarize(context.Background(), "", history)
	if err != nil {
		t.Fatalf("AIChatTextSummarize() error = %v", err)
	}
	if text != "the lesson covered fractions" || promptTokens != 7 || completionTokens != 3 {
		t.Errorf("answer = (%q, %d, %d), want the content and usage", text, promptTokens, completionTokens)
	}

	req := stub.last(t)
	if req.path != "/chat/completions" {
		t.Errorf("request path = %q, want /chat/completions", req.path)
	}
	if got := req.header.Get("Authorization"); got != "Bearer test-key" {
		t.Errorf("Authorization header = %q, want the bearer api key", got)
	}
	if got := req.body["model"]; got != DefaultAuxModel {
		t.Errorf("model = %v, want the shared default %q", got, DefaultAuxModel)
	}
	found := false
	for _, rawMessage := range req.body["messages"].([]any) {
		if message, ok := rawMessage.(map[string]any); ok {
			if content, ok := message["content"].(string); ok && strings.Contains(content, "Summarize the preceding conversation") {
				found = true
			}
		}
	}
	if !found {
		t.Error("the summarize request is missing the default prompt")
	}
}

func TestAIChatTextSummarizeResolvesExplicitModels(t *testing.T) {
	tests := []struct {
		name      string
		service   *insights.ServiceConfig
		requested string
		want      string
	}{
		{name: "a default keyword uses grok-4.7", service: &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"summarize_model": "default"}}, want: DefaultAuxModel},
		{name: "a configured summarize model wins", service: &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"summarize_model": "grok-summarize"}}, want: "grok-summarize"},
		{name: "the explicit argument wins", service: &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"summarize_model": "grok-summarize"}}, requested: "grok-requested", want: "grok-requested"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stub := &restStub{content: "summary"}
			provider := newRESTTestProvider(t, stub, tt.service)
			if _, _, _, err := provider.AIChatTextSummarize(context.Background(), tt.requested, nil); err != nil {
				t.Fatalf("AIChatTextSummarize() error = %v", err)
			}
			if got := stub.last(t).body["model"]; got != tt.want {
				t.Errorf("model = %v, want %q", got, tt.want)
			}
		})
	}
}

func TestEvaluateSpeechUsesTheXAIRESTEndpoint(t *testing.T) {
	stub := &restStub{
		content: `{"verdict":"acceptable"}`,
		usage:   `{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"audio_tokens":80,"cached_tokens":40,"cache_write_tokens":10},"completion_tokens_details":{"reasoning_tokens":5}}`,
	}
	provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"speech_eval_model": "grok-speech"}})

	answer, usage, err := provider.EvaluateSpeech(context.Background(), insights.SpeechEvalRequest{
		WAVAudio:     []byte("RIFF...."),
		Language:     "English",
		ExpectedText: "hello",
	})
	if err != nil {
		t.Fatalf("EvaluateSpeech() error = %v", err)
	}
	if answer != `{"verdict":"acceptable"}` {
		t.Errorf("answer = %q, want the verdict", answer)
	}
	want := insights.SpeechEvalUsage{
		PromptTokens:             100,
		AudioPromptTokens:        80,
		CachedPromptTokens:       40,
		CachedAudioPromptTokens:  20,
		CacheWritePromptTokens:   10,
		CompletionTokens:         20,
		ThinkingCompletionTokens: 5,
	}
	if usage != want {
		t.Errorf("usage = %+v, want %+v", usage, want)
	}

	req := stub.last(t)
	if req.path != "/chat/completions" {
		t.Errorf("request path = %q, want /chat/completions", req.path)
	}
	if got := req.header.Get("Authorization"); got != "Bearer test-key" {
		t.Errorf("Authorization header = %q, want the bearer api key", got)
	}
	if got := req.body["model"]; got != "grok-speech" {
		t.Errorf("model = %v, want the configured examiner model", got)
	}
}

func TestEvaluateSpeechDefaultsToGrokAndHonorsNone(t *testing.T) {
	tests := []struct {
		name    string
		options map[string]interface{}
	}{
		{name: "no option uses the shared default"},
		{name: "the default keyword uses the shared default", options: map[string]interface{}{"speech_eval_model": "default"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stub := &restStub{content: `{"verdict":"native_like"}`}
			provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: tt.options})
			if _, _, err := provider.EvaluateSpeech(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF")}); err != nil {
				t.Fatalf("EvaluateSpeech() error = %v", err)
			}
			if got := stub.last(t).body["model"]; got != DefaultAuxModel {
				t.Errorf("model = %v, want the shared default %q", got, DefaultAuxModel)
			}
		})
	}

	disabled := newRESTTestProvider(t, &restStub{}, &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"speech_eval_model": "none"}})
	if _, _, err := disabled.EvaluateSpeech(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF")}); err == nil || !strings.Contains(err.Error(), "disabled") {
		t.Errorf("error = %v, want the disabled examiner refused", err)
	}
}

func TestTranscribeImageUsesTheXAIRESTEndpoint(t *testing.T) {
	stub := &restStub{content: "Fractions on the board"}
	provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"vision_model": "grok-vision"}})

	text, promptTokens, completionTokens, err := provider.TranscribeImage(context.Background(), []byte("png"), "image/png")
	if err != nil {
		t.Fatalf("TranscribeImage() error = %v", err)
	}
	if text != "Fractions on the board" || promptTokens != 7 || completionTokens != 3 {
		t.Errorf("answer = (%q, %d, %d), want the content and usage", text, promptTokens, completionTokens)
	}

	req := stub.last(t)
	if req.path != "/chat/completions" {
		t.Errorf("request path = %q, want /chat/completions", req.path)
	}
	if got := req.header.Get("Authorization"); got != "Bearer test-key" {
		t.Errorf("Authorization header = %q, want the bearer api key", got)
	}
	if got := req.body["model"]; got != "grok-vision" {
		t.Errorf("model = %v, want the configured vision model", got)
	}
}

func TestTranscribeImageDefaultsToGrokAndHonorsNone(t *testing.T) {
	stub := &restStub{content: "text"}
	provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
	if _, _, _, err := provider.TranscribeImage(context.Background(), []byte("png"), "image/png"); err != nil {
		t.Fatalf("TranscribeImage() error = %v", err)
	}
	if got := stub.last(t).body["model"]; got != DefaultAuxModel {
		t.Errorf("model = %v, want the shared default %q", got, DefaultAuxModel)
	}

	disabled := newRESTTestProvider(t, &restStub{}, &insights.ServiceConfig{Provider: insights.ProviderXAI, Options: map[string]interface{}{"vision_model": "none"}})
	if _, _, _, err := disabled.TranscribeImage(context.Background(), []byte("png"), "image/png"); err == nil || !strings.Contains(err.Error(), "disabled") {
		t.Errorf("error = %v, want the disabled vision model refused", err)
	}
}

func TestXAIRESTErrorsArePropagated(t *testing.T) {
	t.Run("summarize", func(t *testing.T) {
		stub := &restStub{choices: "[]"}
		provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
		if _, _, _, err := provider.AIChatTextSummarize(context.Background(), "", nil); err == nil || !strings.Contains(err.Error(), "no summary content") {
			t.Errorf("error = %v, want the empty response refusal", err)
		}
	})

	t.Run("speech evaluation keeps the reported usage", func(t *testing.T) {
		stub := &restStub{
			choices: "[]",
			usage:   `{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"audio_tokens":8}}`,
		}
		provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
		_, usage, err := provider.EvaluateSpeech(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF")})
		if err == nil || !strings.Contains(err.Error(), "no speech evaluation content") {
			t.Errorf("error = %v, want the empty response refusal", err)
		}
		if usage.PromptTokens != 10 || usage.AudioPromptTokens != 8 || usage.CompletionTokens != 2 {
			t.Errorf("usage = %+v, want the reported usage on the error path", usage)
		}
	})

	t.Run("image transcription keeps the reported usage", func(t *testing.T) {
		stub := &restStub{choices: "[]", usage: `{"prompt_tokens":9,"completion_tokens":1,"total_tokens":10}`}
		provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
		_, promptTokens, completionTokens, err := provider.TranscribeImage(context.Background(), []byte("png"), "image/png")
		if err == nil || !strings.Contains(err.Error(), "no image transcription content") {
			t.Errorf("error = %v, want the empty response refusal", err)
		}
		if promptTokens != 9 || completionTokens != 1 {
			t.Errorf("tokens = (%d, %d), want the reported usage on the error path", promptTokens, completionTokens)
		}
	})

	t.Run("upstream error", func(t *testing.T) {
		stub := &restStub{status: http.StatusInternalServerError}
		provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
		if _, _, _, err := provider.AIChatTextSummarize(context.Background(), "", nil); err == nil || !strings.Contains(err.Error(), "failed to execute summarize request") {
			t.Errorf("error = %v, want the provider error propagated", err)
		}
	})

	t.Run("invalid_image keeps the status and provider message", func(t *testing.T) {
		const message = "The image data is not a valid image"
		stub := &restStub{
			status:    http.StatusBadRequest,
			errorBody: `{"code":"invalid_image","error":"The image data is not a valid image"}`,
		}
		provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
		_, _, _, err := provider.TranscribeImage(context.Background(), []byte("png"), "image/png")
		assertXAIAPIError(t, err, http.StatusBadRequest, "invalid_image", message)
		if got := stub.count(); got != 1 {
			t.Errorf("requests = %d, want no extra request", got)
		}
	})

	t.Run("permission-denied keeps the status and provider message", func(t *testing.T) {
		const message = "Your team is not allowed to access audio inputs"
		stub := &restStub{
			status:    http.StatusForbidden,
			errorBody: `{"code":"permission-denied","error":"Your team is not allowed to access audio inputs"}`,
		}
		provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{Provider: insights.ProviderXAI})
		_, _, err := provider.EvaluateSpeech(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF")})
		assertXAIAPIError(t, err, http.StatusForbidden, "permission-denied", message)
		if got := stub.count(); got != 1 {
			t.Errorf("requests = %d, want no extra request", got)
		}
	})
}

func assertXAIAPIError(t *testing.T, err error, status int, code, message string) {
	t.Helper()
	if err == nil {
		t.Fatal("error = nil, want the provider error")
	}
	var apiErr *sdk.Error
	if !errors.As(err, &apiErr) {
		t.Fatalf("error = %v, want *sdk.Error", err)
	}
	if apiErr.StatusCode != status {
		t.Errorf("status = %d, want %d", apiErr.StatusCode, status)
	}
	if apiErr.Code != code {
		t.Errorf("code = %q, want %q", apiErr.Code, code)
	}
	if apiErr.Message != message {
		t.Errorf("message = %q, want %q", apiErr.Message, message)
	}
}

func TestRestBaseURL(t *testing.T) {
	tests := []struct {
		name     string
		account  *insights.ProviderAccount
		endpoint string
		want     string
	}{
		{name: "no account", want: DefaultRESTBaseURL},
		{name: "no endpoint", account: &insights.ProviderAccount{}, want: DefaultRESTBaseURL},
		{name: "unusable endpoint", endpoint: "ftp://gw.example.com/v1", want: DefaultRESTBaseURL},
		{name: "realtime websocket endpoint", endpoint: DefaultRealtimeEndpoint, want: "https://api.grok.com/v1"},
		{name: "realtime https endpoint", endpoint: "https://api.grok.com/v1/realtime", want: "https://api.grok.com/v1"},
		{name: "realtime endpoint with trailing slash", endpoint: "https://api.grok.com/v1/realtime/", want: "https://api.grok.com/v1"},
		{name: "custom gateway endpoint", endpoint: "https://gw.example.com/v1", want: "https://gw.example.com/v1"},
		{name: "custom gateway websocket endpoint", endpoint: "wss://gw.example.com/v1/realtime", want: "https://gw.example.com/v1"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			account := tc.account
			if tc.endpoint != "" {
				account = &insights.ProviderAccount{Options: map[string]interface{}{"endpoint": tc.endpoint}}
			}
			if got := restBaseURL(account); got != tc.want {
				t.Errorf("restBaseURL() = %q, want %q", got, tc.want)
			}
		})
	}
}

// The REST request uses the supplied endpoint and resolved auth header:
// Authorization sends the bearer token, a custom header sends the raw key, and
// the service-level realtime_auth_header wins over the account header.
func TestXAIRESTUsesTheSuppliedEndpointAndAuthHeader(t *testing.T) {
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
			stub := &restStub{content: "summary"}
			server := stub.serve(t)
			accountOptions := map[string]interface{}{"endpoint": server.URL + "/v1/realtime"}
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

			if _, _, _, err := provider.AIChatTextSummarize(context.Background(), "", nil); err != nil {
				t.Fatalf("AIChatTextSummarize() error = %v", err)
			}
			req := stub.last(t)
			if req.path != "/v1/chat/completions" {
				t.Errorf("request path = %q, want /v1/chat/completions", req.path)
			}
			if got := req.header.Get(tc.wantHeader); got != tc.wantValue {
				t.Errorf("%s header = %q, want %q", tc.wantHeader, got, tc.wantValue)
			}
			if tc.absentHeader != "" && req.header.Get(tc.absentHeader) != "" {
				t.Errorf("%s header = %q, want it absent", tc.absentHeader, req.header.Get(tc.absentHeader))
			}
		})
	}
}

func TestTranscribeImageFallsBackOnTheSummarizeModel(t *testing.T) {
	stub := &restStub{content: "text"}
	provider := newRESTTestProvider(t, stub, &insights.ServiceConfig{
		Provider: insights.ProviderXAI,
		Options:  map[string]interface{}{"summarize_model": "grok-summary"},
	})
	if _, _, _, err := provider.TranscribeImage(context.Background(), []byte("png"), "image/png"); err != nil {
		t.Fatalf("TranscribeImage() error = %v", err)
	}
	if got := stub.last(t).body["model"]; got != "grok-summary" {
		t.Errorf("model = %v, want the summarize model fallback", got)
	}
}
