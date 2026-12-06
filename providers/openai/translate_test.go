package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	sdk "github.com/openai/openai-go/v3"
	"github.com/sirupsen/logrus"
)

// newTranslateTestProvider points a provider at a stub answering with a
// translation and reporting the model the request named.
func newTranslateTestProvider(t *testing.T, serviceOptions map[string]interface{}, requests *[]string) *OpenAIProvider {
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

		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,` +
			`"finish_reason":"stop","message":{"role":"assistant","content":` + quoteJSON(`{"es":"hola"}`) +
			`}}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(),
		testProviderAccount("sk-test", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{Options: serviceOptions},
		logrus.New().WithField("test", "openai-translate"), nil)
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
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			provider := newTranslateTestProvider(t, tt.options, &requests)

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
