package google

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
)

func TestResolveTranslateModel(t *testing.T) {
	tests := []struct {
		name    string
		options map[string]interface{}
		want    string
	}{
		{
			name: "defaults without a service config",
			want: DefaultTranslateModel,
		},
		{
			name:    "uses an explicit translate model",
			options: map[string]interface{}{"translate_model": "gemini-3.5-flash-lite", "model": "gemini-3.1-pro"},
			want:    "gemini-3.5-flash-lite",
		},
		{
			name:    "uses the generic model option for text models",
			options: map[string]interface{}{"model": "gemini-3.7-flash"},
			want:    "gemini-3.7-flash",
		},
		{
			name:    "never uses the transcription model",
			options: map[string]interface{}{"model": "gemini-3.5-transcribe-live"},
			want:    DefaultTranslateModel,
		},
		{
			name:    "never uses a batch transcription model",
			options: map[string]interface{}{"model": "gemini-3.5-transcribe"},
			want:    DefaultTranslateModel,
		},
		{
			name:    "never uses the tts model",
			options: map[string]interface{}{"model": "gemini-3.8-flash-tts"},
			want:    DefaultTranslateModel,
		},
		{
			name:    "never uses a live model",
			options: map[string]interface{}{"model": "gemini-3.8-live"},
			want:    DefaultTranslateModel,
		},
		{
			name:    "prefers the translate model over a speech model",
			options: map[string]interface{}{"model": "gemini-3.8-flash-tts", "translate_model": "gemini-3.1-flash-lite"},
			want:    "gemini-3.1-flash-lite",
		},
		{
			name:    "trims an explicitly configured model",
			options: map[string]interface{}{"translate_model": "  gemini-3.5-flash-lite "},
			want:    "gemini-3.5-flash-lite",
		},
		{
			name:    "falls back on the default keyword",
			options: map[string]interface{}{"translate_model": "default"},
			want:    DefaultTranslateModel,
		},
		{
			name:    "falls back on a mixed case default keyword in every option",
			options: map[string]interface{}{"translate_model": " DeFaUlT ", "model": " DEFAULT "},
			want:    DefaultTranslateModel,
		},
		{
			name:    "falls back to the generic model when the translate model is the default",
			options: map[string]interface{}{"translate_model": "default", "model": "gemini-3.7-flash"},
			want:    "gemini-3.7-flash",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var service *insights.ServiceConfig
			if tt.options != nil {
				service = &insights.ServiceConfig{Options: tt.options}
			}

			if got := ResolveTranslateModel(service); got != tt.want {
				t.Fatalf("ResolveTranslateModel() = %q, want %q", got, tt.want)
			}
		})
	}

	if DefaultTranslateModel != "gemini-3.1-flash-lite" {
		t.Fatalf("default model = %q, want gemini-3.1-flash-lite", DefaultTranslateModel)
	}
}

func TestCleanTargetLangs(t *testing.T) {
	got := cleanTargetLangs([]string{"es-419", " fr-FR ", "es-419", "", "ES-419"})
	want := []string{"es-419", "fr-FR"}

	if len(got) != len(want) {
		t.Fatalf("cleanTargetLangs() = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("cleanTargetLangs() = %v, want %v", got, want)
		}
	}
}

func TestTranslateTextSkipsEmptyInput(t *testing.T) {
	tests := []struct {
		name    string
		text    string
		targets []string
	}{
		{name: "blank text", text: "   ", targets: []string{"es-419"}},
		{name: "no target language", text: "hello", targets: nil},
		{name: "blank targets", text: "hello", targets: []string{" "}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// A nil client proves no API call is made.
			result, usage, err := translateTextWithUsage(context.Background(), nil, nil, tt.text, "en", tt.targets)
			if err != nil {
				t.Fatalf("translateTextWithUsage() error = %v", err)
			}
			if result == nil {
				t.Fatal("translateTextWithUsage() = nil, want an empty result")
			}
			if len(result.Translations) != 0 {
				t.Fatalf("translations = %v, want none", result.Translations)
			}
			if usage != nil {
				t.Fatalf("usage = %+v, want none for a skipped request", usage)
			}
		})
	}
}

// The usage of one translation request is read from the response metadata: the
// cached input is reported apart and the thinking tokens count as output.
func TestTranslateTextWithUsageCapturesTheUsage(t *testing.T) {
	var requests int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"{\"es-419\":\"buenos días\"}"}]},"finishReason":"STOP"}],` +
			`"usageMetadata":{"promptTokenCount":120,"cachedContentTokenCount":40,"candidatesTokenCount":20,"thoughtsTokenCount":7,"totalTokenCount":147}}`))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(), testProviderAccount("test-key", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{Options: map[string]interface{}{"translate_model": "gemini-3.5-flash-lite"}},
		logrus.New().WithField("test", "google-translate"))
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	result, usage, err := provider.(*GoogleProvider).TranslateTextWithUsage(context.Background(), "good morning", "en", []string{"es-419"})
	if err != nil {
		t.Fatalf("TranslateTextWithUsage() error = %v", err)
	}
	if got := result.GetTranslations()["es-419"]; got != "buenos días" {
		t.Errorf("translation = %q, want buenos días", got)
	}
	if usage == nil {
		t.Fatal("usage = nil, want the response usage")
	}
	if usage.Model != "gemini-3.5-flash-lite" {
		t.Errorf("usage model = %q, want the resolved model", usage.Model)
	}
	if usage.InputTokens != 120 || usage.CachedInputTokens != 40 {
		t.Errorf("usage input = (%d, cached %d), want (120, 40)", usage.InputTokens, usage.CachedInputTokens)
	}
	// The candidates and the thinking tokens are both billed as output.
	if usage.OutputTokens != 27 {
		t.Errorf("usage output = %d, want 27", usage.OutputTokens)
	}
	if requests != 1 {
		t.Errorf("requests = %d, want 1", requests)
	}
}

// TranslateText keeps its signature and simply drops the usage.
func TestTranslateTextDropsTheUsage(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"{\"fr-FR\":\"bonjour\"}"}]}}],` +
			`"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}`))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(), testProviderAccount("test-key", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{}, logrus.New().WithField("test", "google-translate"))
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	result, err := provider.TranslateText(context.Background(), "good morning", "en", []string{"fr-FR"})
	if err != nil {
		t.Fatalf("TranslateText() error = %v", err)
	}
	if got := result.GetTranslations()["fr-FR"]; got != "bonjour" {
		t.Errorf("translation = %q, want bonjour", got)
	}
}

func TestParseTranslations(t *testing.T) {
	t.Run("keeps only the requested languages", func(t *testing.T) {
		raw := `{"es-419":"buenos días","fr-FR":"bonjour","de-DE":"guten Tag"}`

		got, err := parseTranslations(raw, []string{"es-419", "fr-FR"})
		if err != nil {
			t.Fatalf("parseTranslations() error = %v", err)
		}
		if len(got) != 2 || got["es-419"] != "buenos días" || got["fr-FR"] != "bonjour" {
			t.Fatalf("translations = %v", got)
		}
	})

	t.Run("matches keys case-insensitively", func(t *testing.T) {
		raw := `{"ES-419":"buenos días","fr-fr":"bonjour"}`

		got, err := parseTranslations(raw, []string{"es-419", "fr-FR"})
		if err != nil {
			t.Fatalf("parseTranslations() error = %v", err)
		}
		if got["es-419"] != "buenos días" || got["fr-FR"] != "bonjour" {
			t.Fatalf("translations = %v", got)
		}
	})

	t.Run("strips a markdown fence", func(t *testing.T) {
		raw := "```json\n{\"ja-JP\":\"こんにちは\"}\n```"

		got, err := parseTranslations(raw, []string{"ja-JP"})
		if err != nil {
			t.Fatalf("parseTranslations() error = %v", err)
		}
		if got["ja-JP"] != "こんにちは" {
			t.Fatalf("translations = %v", got)
		}
	})

	t.Run("handles the translated_text fallback shape", func(t *testing.T) {
		raw := `{"language_code":"es-419","translated_text":"buenos días"}`

		got, err := parseTranslations(raw, []string{"es-419"})
		if err != nil {
			t.Fatalf("parseTranslations() error = %v", err)
		}
		if got["es-419"] != "buenos días" {
			t.Fatalf("translations = %v", got)
		}
	})

	t.Run("reports missing target languages", func(t *testing.T) {
		if _, err := parseTranslations(`{"it-IT":"ciao"}`, []string{"es-419"}); err == nil {
			t.Fatal("parseTranslations() error = nil, want a missing translation error")
		}
	})

	t.Run("reports invalid json", func(t *testing.T) {
		if _, err := parseTranslations("not json", []string{"es-419"}); err == nil {
			t.Fatal("parseTranslations() error = nil, want a parse error")
		}
	})
}

func TestBuildTranslatePrompt(t *testing.T) {
	prompt := buildTranslatePrompt("hello", "en", []string{"es-419", "fr-FR"})

	for _, want := range []string{"Translate from en", "es-419, fr-FR", "hello"} {
		if !strings.Contains(prompt, want) {
			t.Errorf("prompt %q misses %q", prompt, want)
		}
	}

	if !strings.Contains(buildTranslatePrompt("hello", "", []string{"es"}), "the detected language") {
		t.Error("prompt must name the detected language when the source is unknown")
	}
}
