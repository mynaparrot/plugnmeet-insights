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

func TestSynthesizeTextModelSelection(t *testing.T) {
	tests := []struct {
		name      string
		options   map[string]interface{}
		wantModel string
	}{
		{name: "unset uses the built-in model", wantModel: string(sdk.SpeechModelGPT4oMiniTTS)},
		{name: "blank uses the built-in model", options: map[string]interface{}{"model": "   "}, wantModel: string(sdk.SpeechModelGPT4oMiniTTS)},
		{name: "the default keyword uses the built-in model", options: map[string]interface{}{"model": "default"}, wantModel: string(sdk.SpeechModelGPT4oMiniTTS)},
		{name: "a mixed case default keyword uses the built-in model", options: map[string]interface{}{"model": " DeFaUlT "}, wantModel: string(sdk.SpeechModelGPT4oMiniTTS)},
		{name: "keeps an explicit model and trims it", options: map[string]interface{}{"model": " gpt-4o-mini-tts "}, wantModel: "gpt-4o-mini-tts"},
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
