package xai

import (
	"context"
	"errors"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
)

func testLogger() *logrus.Entry {
	l := logrus.New()
	l.SetLevel(logrus.PanicLevel)
	return logrus.NewEntry(l)
}

func newTestProvider(t *testing.T, service *insights.ServiceConfig) *XAIProvider {
	t.Helper()
	provider, err := NewProvider(&insights.ProviderAccount{
		ID:          "xai-test",
		Credentials: insights.CredentialsConfig{APIKey: "test-key"},
	}, service, testLogger())
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}
	typed, ok := provider.(*XAIProvider)
	if !ok {
		t.Fatalf("NewProvider() returned %T, want *XAIProvider", provider)
	}
	return typed
}

func TestNewProviderRequiresAnAPIKey(t *testing.T) {
	service := &insights.ServiceConfig{Provider: insights.ProviderXAI}

	if _, err := NewProvider(nil, service, testLogger()); err == nil {
		t.Fatal("NewProvider() without an account must fail")
	}
	if _, err := NewProvider(&insights.ProviderAccount{ID: "xai"}, service, testLogger()); err == nil {
		t.Fatal("NewProvider() without an api key must fail")
	}
	if _, err := NewProvider(&insights.ProviderAccount{ID: "xai", Credentials: insights.CredentialsConfig{APIKey: "   "}}, service, testLogger()); err == nil {
		t.Fatal("NewProvider() with a blank api key must fail")
	}
}

// The realtime model is configured like the other providers: the realtime
// option, then the generic model, else the default Grok Voice model.
func TestResolveRealtimeModel(t *testing.T) {
	tests := []struct {
		name    string
		service *insights.ServiceConfig
		want    string
	}{
		{name: "no service", want: DefaultRealtimeModel},
		{name: "empty service", service: &insights.ServiceConfig{}, want: DefaultRealtimeModel},
		{name: "the default keyword", service: &insights.ServiceConfig{Options: map[string]interface{}{"realtime_model": " default "}}, want: DefaultRealtimeModel},
		{name: "a configured realtime model", service: &insights.ServiceConfig{Options: map[string]interface{}{"realtime_model": " grok-voice-2.0 "}}, want: "grok-voice-2.0"},
		{name: "a configured generic model", service: &insights.ServiceConfig{Options: map[string]interface{}{"model": "grok-voice-2.0"}}, want: "grok-voice-2.0"},
		{
			name: "the realtime model wins over the generic model",
			service: &insights.ServiceConfig{Options: map[string]interface{}{
				"realtime_model": "grok-voice-2.0",
				"model":          "grok-voice-1.0",
			}},
			want: "grok-voice-2.0",
		},
		{name: "a live model option does not change the model", service: &insights.ServiceConfig{Options: map[string]interface{}{"live_model": "grok-voice-latest"}}, want: DefaultRealtimeModel},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolveRealtimeModel(tc.service); got != tc.want {
				t.Fatalf("ResolveRealtimeModel() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestUnsupportedCapabilities(t *testing.T) {
	provider := newTestProvider(t, &insights.ServiceConfig{Provider: insights.ProviderXAI})
	ctx := context.Background()

	if _, err := provider.CreateTranscription(ctx, "room", "user", nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("CreateTranscription() error = %v, want ErrUnsupported", err)
	}
	if _, err := provider.TranslateText(ctx, "hi", "en", []string{"fr"}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("TranslateText() error = %v, want ErrUnsupported", err)
	}
	if _, err := provider.SynthesizeText(ctx, nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("SynthesizeText() error = %v, want ErrUnsupported", err)
	}
	if _, err := provider.AITextChatStream(ctx, "grok", nil); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("AITextChatStream() error = %v, want ErrUnsupported", err)
	}
	if _, _, err := provider.StartBatchSummarizeAudioFile(ctx, "file", "grok", ""); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("StartBatchSummarizeAudioFile() error = %v, want ErrUnsupported", err)
	}
	if _, err := provider.CheckBatchJobStatus(ctx, "job"); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("CheckBatchJobStatus() error = %v, want ErrUnsupported", err)
	}
	if langs := provider.GetSupportedLanguages(insights.ServiceTypeTranscription); len(langs) != 0 {
		t.Fatalf("GetSupportedLanguages() = %v, want none", langs)
	}
	if err := provider.DeleteUploadedFile(ctx, "file"); err != nil {
		t.Fatalf("DeleteUploadedFile() error = %v, want nil", err)
	}
	var capabilities insights.Provider = provider
	if _, ok := capabilities.(insights.ToolTextChatProvider); ok {
		t.Error("xai must not expose the tool text chat capability")
	}
	if _, ok := capabilities.(insights.TextDigestProvider); ok {
		t.Error("xai must not expose the knowledge text digest capability")
	}
}
