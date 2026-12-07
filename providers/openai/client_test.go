package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	sdk "github.com/openai/openai-go/v3"
	"github.com/sirupsen/logrus"
)

func testProviderAccount(apiKey string, options map[string]interface{}) *insights.ProviderAccount {
	return &insights.ProviderAccount{
		Credentials: insights.CredentialsConfig{APIKey: apiKey},
		Options:     options,
	}
}

func TestResolveAuthHeader(t *testing.T) {
	tests := []struct {
		name    string
		account *insights.ProviderAccount
		service *insights.ServiceConfig
		want    string
	}{
		{
			name:    "defaults to Authorization without configuration",
			account: testProviderAccount("key", nil),
			want:    "Authorization",
		},
		{
			name: "handles a nil service config",
			want: "Authorization",
		},
		{
			name:    "uses the account auth_header",
			account: testProviderAccount("key", map[string]interface{}{"auth_header": "api-key"}),
			service: &insights.ServiceConfig{},
			want:    "api-key",
		},
		{
			name:    "prefers the service realtime_auth_header",
			account: testProviderAccount("key", map[string]interface{}{"auth_header": "api-key"}),
			service: &insights.ServiceConfig{Options: map[string]interface{}{"realtime_auth_header": "X-Service-Key"}},
			want:    "X-Service-Key",
		},
		{
			name:    "ignores blank values and trims whitespace",
			account: testProviderAccount("key", map[string]interface{}{"auth_header": "  X-Account-Key  "}),
			service: &insights.ServiceConfig{Options: map[string]interface{}{"realtime_auth_header": "   "}},
			want:    "X-Account-Key",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveAuthHeader(tt.account, tt.service); got != tt.want {
				t.Errorf("resolveAuthHeader() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestNewProviderAppliesAuthHeaderAndEndpointToREST(t *testing.T) {
	tests := []struct {
		name           string
		accountOptions map[string]interface{}
		serviceOptions map[string]interface{}
		wantHeaders    map[string]string
		absentHeaders  []string
	}{
		{
			name:        "defaults to bearer authorization",
			wantHeaders: map[string]string{"Authorization": "Bearer sk-test"},
		},
		{
			name:           "uses the account auth_header",
			accountOptions: map[string]interface{}{"auth_header": "api-key"},
			wantHeaders:    map[string]string{"api-key": "sk-test"},
			absentHeaders:  []string{"Authorization"},
		},
		{
			name:           "uses the service realtime_auth_header",
			accountOptions: map[string]interface{}{"auth_header": "api-key"},
			serviceOptions: map[string]interface{}{"realtime_auth_header": "X-Service-Key"},
			wantHeaders:    map[string]string{"X-Service-Key": "sk-test"},
			absentHeaders:  []string{"Authorization", "api-key"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var gotPath string
			var gotHeader http.Header

			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				gotPath = r.URL.Path
				gotHeader = r.Header.Clone()
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{}`))
			}))
			defer server.Close()

			accountOptions := map[string]interface{}{"endpoint": server.URL + "/custom/v1"}
			for key, value := range tt.accountOptions {
				accountOptions[key] = value
			}

			provider, err := NewProvider(
				context.Background(),
				testProviderAccount("sk-test", accountOptions),
				&insights.ServiceConfig{Options: tt.serviceOptions},
				logrus.New().WithField("test", "openai-client"),
				nil,
			)
			if err != nil {
				t.Fatalf("NewProvider() error = %v", err)
			}

			openAiProvider, ok := provider.(*OpenAIProvider)
			if !ok {
				t.Fatalf("NewProvider() returned %T, want *OpenAIProvider", provider)
			}

			if err := openAiProvider.openAiClient.Get(context.Background(), "/models", nil, nil); err != nil {
				t.Fatalf("REST request failed: %v", err)
			}

			if gotPath != "/custom/v1/models" {
				t.Errorf("request path = %q, want %q", gotPath, "/custom/v1/models")
			}
			for key, want := range tt.wantHeaders {
				if got := gotHeader.Get(key); got != want {
					t.Errorf("header %q = %q, want %q", key, got, want)
				}
			}
			for _, key := range tt.absentHeaders {
				if got := gotHeader.Get(key); got != "" {
					t.Errorf("header %q = %q, want it to be absent", key, got)
				}
			}
		})
	}
}

func TestRealtimeHandshakeUsesResolvedAuthHeader(t *testing.T) {
	tests := []struct {
		name           string
		accountOptions map[string]interface{}
		serviceOptions map[string]interface{}
		wantHeaders    map[string]string
		absentHeaders  []string
	}{
		{
			name:        "defaults to bearer authorization",
			wantHeaders: map[string]string{"Authorization": "Bearer sk-test"},
		},
		{
			name:           "uses the account auth_header",
			accountOptions: map[string]interface{}{"auth_header": "api-key"},
			wantHeaders:    map[string]string{"api-key": "sk-test"},
			absentHeaders:  []string{"Authorization"},
		},
		{
			name:           "prefers the service realtime_auth_header",
			accountOptions: map[string]interface{}{"auth_header": "api-key"},
			serviceOptions: map[string]interface{}{"realtime_auth_header": "X-Service-Key"},
			wantHeaders:    map[string]string{"X-Service-Key": "sk-test"},
			absentHeaders:  []string{"Authorization", "api-key"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rc, err := newRealtimeClient(
				testProviderAccount("sk-test", tt.accountOptions),
				&insights.ServiceConfig{Options: tt.serviceOptions},
				logrus.New().WithField("test", "openai-realtime"),
				nil,
			)
			if err != nil {
				t.Fatalf("newRealtimeClient() error = %v", err)
			}

			header := http.Header{}
			setOpenAIRealtimeHeaders(header, "sk-test", rc.authHeader())

			for key, want := range tt.wantHeaders {
				if got := header.Get(key); got != want {
					t.Errorf("header %q = %q, want %q", key, got, want)
				}
			}
			for _, key := range tt.absentHeaders {
				if got := header.Get(key); got != "" {
					t.Errorf("header %q = %q, want it to be absent", key, got)
				}
			}
		})
	}
}

// Service options reach the REST request of the text and file endpoints:
// an unset, blank or "default" model falls back to the built-in one.

// newTranslateTestProvider points a provider at a stub answering with a
// translation, reporting the model the request named and, unless usage is
// empty, the usage block given as raw JSON.
func newTranslateTestProvider(t *testing.T, serviceOptions map[string]interface{}, requests *[]string, usage string) *OpenAIProvider {
	t.Helper()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Errorf("request path = %q, want /chat/completions", r.URL.Path)
		}
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read request: %v", err)
		}
		var body struct {
			Model string `json:"model"`
		}
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("request body is not json: %v", err)
		}
		*requests = append(*requests, body.Model)

		answer := `{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,` +
			`"finish_reason":"stop","message":{"role":"assistant","content":` + quoteJSON(`{"es":"hola"}`) + `}}]`
		if usage != "" {
			answer += `,"usage":` + usage
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(answer + `}`))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(),
		testProviderAccount("sk-test", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{Options: serviceOptions},
		logrus.New().WithField("test", "openai-reply"), nil)
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	return provider.(*OpenAIProvider)
}

func TestTranslateTextModelSelection(t *testing.T) {
	tests := []struct {
		name      string
		options   map[string]interface{}
		wantModel string
	}{
		{name: "unset uses the built-in model", wantModel: string(sdk.ChatModelGPT5_4Mini)},
		{name: "blank uses the built-in model", options: map[string]interface{}{"model": "   "}, wantModel: string(sdk.ChatModelGPT5_4Mini)},
		{name: "the default keyword uses the built-in model", options: map[string]interface{}{"model": "default"}, wantModel: string(sdk.ChatModelGPT5_4Mini)},
		{name: "a mixed case default keyword uses the built-in model", options: map[string]interface{}{"model": " DEFAULT "}, wantModel: string(sdk.ChatModelGPT5_4Mini)},
		{name: "keeps an explicit model and trims it", options: map[string]interface{}{"model": " gpt-5.4 "}, wantModel: "gpt-5.4"},
		{name: "prefers the translate role key", options: map[string]interface{}{"translate_model": "gpt-5.4-mini", "model": "gpt-5.4"}, wantModel: "gpt-5.4-mini"},
		{name: "falls back on the service model when the role key is the default", options: map[string]interface{}{"translate_model": "default", "model": "gpt-5.4"}, wantModel: "gpt-5.4"},
		{name: "a default role key keeps the built-in model", options: map[string]interface{}{"translate_model": "DEFAULT"}, wantModel: string(sdk.ChatModelGPT5_4Mini)},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			provider := newTranslateTestProvider(t, tt.options, &requests, translateTestUsage)

			result, err := provider.TranslateText(context.Background(), "a part of a whole", "en", []string{"es"})
			if err != nil {
				t.Fatalf("TranslateText() error = %v", err)
			}
			if result.Translations["es"] != "hola" {
				t.Errorf("translations = %v, want the model answer", result.Translations)
			}
			if len(requests) != 1 || requests[0] != tt.wantModel {
				t.Fatalf("request models = %v, want %q", requests, tt.wantModel)
			}
		})
	}
}

// The usage of one translation request: the cached input is a subset of the
// prompt, and the reasoning tokens are already part of the completion count.
func TestTranslateTextWithUsageReportsTheUsage(t *testing.T) {
	tests := []struct {
		name  string
		usage string
		want  *insights.TextTranslationUsage
	}{
		{
			name: "reads the input, the cached subset and the output",
			usage: `{"prompt_tokens":120,"completion_tokens":30,"total_tokens":150,` +
				`"prompt_tokens_details":{"cached_tokens":40},"completion_tokens_details":{"reasoning_tokens":7}}`,
			want: &insights.TextTranslationUsage{
				Model:             "gpt-5.4-mini",
				InputTokens:       120,
				CachedInputTokens: 40,
				OutputTokens:      30,
			},
		},
		{
			name:  "an endpoint without a usage report reports none",
			usage: "",
			want:  nil,
		},
		{
			name:  "a zero usage reports none",
			usage: `{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}`,
			want:  nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			provider := newTranslateTestProvider(t, map[string]interface{}{"translate_model": "gpt-5.4-mini"}, &requests, tt.usage)

			result, usage, err := provider.TranslateTextWithUsage(context.Background(), "good morning", "en", []string{"es"})
			if err != nil {
				t.Fatalf("TranslateTextWithUsage() error = %v", err)
			}
			if result.Translations["es"] != "hola" {
				t.Errorf("translations = %v, want the stub answer", result.Translations)
			}
			if tt.want == nil {
				if usage != nil {
					t.Fatalf("usage = %+v, want none", usage)
				}
				return
			}
			if usage == nil || *usage != *tt.want {
				t.Fatalf("usage = %+v, want %+v", usage, tt.want)
			}
		})
	}
}

// translateTestUsage is a usage block of a translation answer.
const translateTestUsage = `{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}`

// newTranscribeFileTestProvider points a provider at a stub answering with a
// transcript and reporting the model the upload named.
func newTranscribeFileTestProvider(t *testing.T, serviceOptions map[string]interface{}, requests *[]string) *OpenAIProvider {
	t.Helper()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/audio/transcriptions" {
			t.Errorf("request path = %q, want /audio/transcriptions", r.URL.Path)
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Errorf("parse multipart form: %v", err)
		}
		*requests = append(*requests, r.FormValue("model"))

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"a part of a whole"}`))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(),
		testProviderAccount("sk-test", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{Options: serviceOptions},
		logrus.New().WithField("test", "openai-reply"), nil)
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	return provider.(*OpenAIProvider)
}

func TestTranscribeFileModelSelection(t *testing.T) {
	tests := []struct {
		name      string
		options   map[string]interface{}
		wantModel string
	}{
		{name: "unset uses the built-in model", wantModel: string(sdk.AudioModelGPTTranscribe)},
		{name: "blank uses the built-in model", options: map[string]interface{}{"transcription_model": "   "}, wantModel: string(sdk.AudioModelGPTTranscribe)},
		{name: "the default keyword uses the built-in model", options: map[string]interface{}{"transcription_model": "default"}, wantModel: string(sdk.AudioModelGPTTranscribe)},
		{name: "a mixed case default keyword uses the built-in model", options: map[string]interface{}{"transcription_model": " DEFAULT "}, wantModel: string(sdk.AudioModelGPTTranscribe)},
		{name: "keeps an explicit model and trims it", options: map[string]interface{}{"transcription_model": " whisper-1 "}, wantModel: "whisper-1"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			provider := newTranscribeFileTestProvider(t, tt.options, &requests)

			path := filepath.Join(t.TempDir(), "meeting.wav")
			if err := os.WriteFile(path, []byte("RIFF....WAVEfmt "), 0o600); err != nil {
				t.Fatalf("write test file: %v", err)
			}

			transcript, _, err := provider.transcribeFile(context.Background(), path)
			if err != nil {
				t.Fatalf("transcribeFile() error = %v", err)
			}
			if transcript != "a part of a whole" {
				t.Errorf("transcript = %q, want the stub answer", transcript)
			}
			if len(requests) != 1 || requests[0] != tt.wantModel {
				t.Fatalf("request models = %v, want %q", requests, tt.wantModel)
			}
		})
	}
}
