package openai

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	sdk "github.com/openai/openai-go/v3"
	"github.com/sirupsen/logrus"
)

// newTranscribeTestProvider points a provider at a stub answering with a
// transcript and reporting the model the upload named.
func newTranscribeTestProvider(t *testing.T, serviceOptions map[string]interface{}, requests *[]string) *OpenAIProvider {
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
		logrus.New().WithField("test", "openai-summarization"), nil)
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
		{name: "unset uses the built-in model", wantModel: string(sdk.AudioModelGPT4oTranscribe)},
		{name: "blank uses the built-in model", options: map[string]interface{}{"transcription_model": "   "}, wantModel: string(sdk.AudioModelGPT4oTranscribe)},
		{name: "the default keyword uses the built-in model", options: map[string]interface{}{"transcription_model": "default"}, wantModel: string(sdk.AudioModelGPT4oTranscribe)},
		{name: "a mixed case default keyword uses the built-in model", options: map[string]interface{}{"transcription_model": " DEFAULT "}, wantModel: string(sdk.AudioModelGPT4oTranscribe)},
		{name: "keeps an explicit model and trims it", options: map[string]interface{}{"transcription_model": " whisper-1 "}, wantModel: "whisper-1"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var requests []string
			provider := newTranscribeTestProvider(t, tt.options, &requests)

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
