package insights

import (
	"testing"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
)

func TestResolveOptionDefault(t *testing.T) {
	tests := []struct {
		name     string
		value    string
		fallback string
		want     string
	}{
		{name: "unset falls back", value: "", fallback: "gemini-3.8-flash", want: "gemini-3.8-flash"},
		{name: "blank falls back", value: "   ", fallback: "gemini-3.8-flash", want: "gemini-3.8-flash"},
		{name: "default keyword falls back", value: "default", fallback: "gemini-3.8-flash", want: "gemini-3.8-flash"},
		{name: "mixed case keyword falls back", value: " DeFaUlT ", fallback: "gemini-3.8-flash", want: "gemini-3.8-flash"},
		{name: "trims an explicit value", value: "  gemini-3.8-Flash  ", fallback: "gpt-5.4-mini", want: "gemini-3.8-Flash"},
		{name: "keeps a name that only starts with the keyword", value: "default-voice", fallback: "alloy", want: "default-voice"},
		{name: "keeps none", value: "none", fallback: "gpt-transcribe", want: "none"},
		{name: "keeps an empty fallback", value: "default", fallback: "", want: ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := ResolveOptionDefault(tt.value, tt.fallback); got != tt.want {
				t.Fatalf("ResolveOptionDefault(%q, %q) = %q, want %q", tt.value, tt.fallback, got, tt.want)
			}
		})
	}
}

func TestAIAgentServiceTypeRoundTrip(t *testing.T) {
	serviceType, err := ToServiceType(plugnmeet.InsightsServiceType_INSIGHTS_SERVICE_TYPE_AI_AGENT)
	if err != nil {
		t.Fatalf("ToServiceType: %v", err)
	}
	if serviceType != ServiceTypeAIAgent {
		t.Fatalf("expected %q, got %q", ServiceTypeAIAgent, serviceType)
	}

	protoType, err := FromServiceType(ServiceTypeAIAgent)
	if err != nil {
		t.Fatalf("FromServiceType: %v", err)
	}
	if protoType != plugnmeet.InsightsServiceType_INSIGHTS_SERVICE_TYPE_AI_AGENT {
		t.Fatalf("expected the AI agent enum, got %s", protoType)
	}
}

func TestInsightsConfigValidate(t *testing.T) {
	aiAgentConfig := func(provider ProviderType, options map[string]interface{}) *InsightsConfig {
		return &InsightsConfig{
			Enabled: true,
			Providers: map[ProviderType][]ProviderAccount{
				ProviderOpenAI: {{ID: "account-1"}},
				ProviderGoogle: {{ID: "account-1"}},
			},
			Services: map[ServiceType]*ServiceConfig{
				ServiceTypeAIAgent: {Provider: provider, ID: "account-1", Options: options},
			},
		}
	}

	summarizeConfig := func(provider ProviderType, options map[string]interface{}) *InsightsConfig {
		cfg := aiAgentConfig(provider, nil)
		cfg.Services[ServiceTypeMeetingSummarizing] = &ServiceConfig{Provider: provider, ID: "account-1", Options: options}
		return cfg
	}

	tests := []struct {
		name    string
		config  *InsightsConfig
		wantErr bool
	}{
		{"nil config", nil, false},
		{"disabled insights", func() *InsightsConfig {
			cfg := aiAgentConfig(ProviderOpenAI, map[string]interface{}{"realtime_model": "gpt-live-1"})
			cfg.Enabled = false
			return cfg
		}(), false},
		{"no ai_agent service", &InsightsConfig{
			Enabled:   true,
			Providers: map[ProviderType][]ProviderAccount{ProviderOpenAI: {{ID: "account-1"}}},
		}, false},
		{"non live model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{"realtime_model": "gpt-realtime-2.1-mini"}), false},
		{"live model without delegation", aiAgentConfig(ProviderOpenAI, map[string]interface{}{"realtime_model": "gpt-live-1"}), true},
		{"live_model option without delegation", aiAgentConfig(ProviderOpenAI, map[string]interface{}{"live_model": "gpt-live-1"}), true},
		{"live model with delegation", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"realtime_model":   "gpt-live-1",
			"delegation_model": "gpt-5.4-mini",
		}), false},
		// The runtime resolves "default" to the built-in realtime model, so that
		// keyword must not require a delegation model.
		{"live_model default uses the built-in realtime model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"live_model": "default",
		}), false},
		{"realtime_model default uses the built-in realtime model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"realtime_model": " DEFAULT ",
		}), false},
		// A live model with a "default" or blank delegation model has none at
		// runtime, so startup must refuse it.
		{"live model with a default delegation model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"live_model":       "gpt-live-1.1",
			"delegation_model": "default",
		}), true},
		{"live model with a blank delegation model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"live_model":       "gpt-live-1.1",
			"delegation_model": "   ",
		}), true},
		{"live_model wins over realtime_model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"live_model":     "gpt-realtime-2.1-mini",
			"realtime_model": "gpt-live-1",
		}), false},
		{"live_model default wins over a live realtime_model", aiAgentConfig(ProviderOpenAI, map[string]interface{}{
			"live_model":     "default",
			"realtime_model": "gpt-live-1",
		}), false},
		{"other provider is not validated", aiAgentConfig(ProviderGoogle, map[string]interface{}{"realtime_model": "gpt-live-1"}), false},
		{"meeting summarizing without a mode", summarizeConfig(ProviderGoogle, nil), false},
		{"meeting summarizing batch mode", summarizeConfig(ProviderGoogle, map[string]interface{}{"summarize_mode": "batch"}), false},
		{"meeting summarizing standard mode", summarizeConfig(ProviderGoogle, map[string]interface{}{"summarize_mode": " Standard "}), false},
		{"meeting summarizing unknown mode", summarizeConfig(ProviderGoogle, map[string]interface{}{"summarize_mode": "realtime"}), true},
		{"meeting summarizing mode is not validated for other providers", summarizeConfig(ProviderOpenAI, map[string]interface{}{"summarize_mode": "realtime"}), false},
		{"meeting summarizing without a service block", func() *InsightsConfig {
			cfg := aiAgentConfig(ProviderGoogle, nil)
			cfg.Services[ServiceTypeMeetingSummarizing] = nil
			return cfg
		}(), false},
		{"unknown provider account", &InsightsConfig{
			Enabled:   true,
			Providers: map[ProviderType][]ProviderAccount{ProviderOpenAI: {{ID: "another-account"}}},
			Services: map[ServiceType]*ServiceConfig{
				ServiceTypeAIAgent: {Provider: ProviderOpenAI, ID: "account-1"},
			},
		}, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.config.Validate()
			if tt.wantErr && err == nil {
				t.Fatal("expected an error")
			}
			if !tt.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestSummarizeMode(t *testing.T) {
	tests := []struct {
		name    string
		service *ServiceConfig
		want    string
	}{
		{"no service", nil, SummarizeModeBatch},
		{"unset mode", &ServiceConfig{}, SummarizeModeBatch},
		{"batch mode", &ServiceConfig{Options: map[string]interface{}{"summarize_mode": " Batch "}}, SummarizeModeBatch},
		{"standard mode", &ServiceConfig{Options: map[string]interface{}{"summarize_mode": " STANDARD "}}, SummarizeModeStandard},
		{"unknown mode", &ServiceConfig{Options: map[string]interface{}{"summarize_mode": "realtime"}}, SummarizeModeBatch},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := SummarizeMode(tt.service); got != tt.want {
				t.Fatalf("SummarizeMode() = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestNeedsDefaultSummarizePrompt locks in when a provider may append its own
// "summarize the conversation" demand: a running summary is context, while any
// other SYSTEM message already says how to summarize.
func TestNeedsDefaultSummarizePrompt(t *testing.T) {
	system := func(text string) *plugnmeet.InsightsAITextChatContent {
		return &plugnmeet.InsightsAITextChatContent{
			Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_SYSTEM,
			Text: text,
		}
	}
	user := &plugnmeet.InsightsAITextChatContent{
		Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
		Text: "what is a fraction?",
	}

	tests := []struct {
		name    string
		history []*plugnmeet.InsightsAITextChatContent
		want    bool
	}{
		{name: "an empty history needs the default", history: nil, want: true},
		{name: "a bare conversation needs the default", history: []*plugnmeet.InsightsAITextChatContent{user}, want: true},
		{name: "nil entries are skipped", history: []*plugnmeet.InsightsAITextChatContent{nil, user}, want: true},
		{
			name:    "the running summary is context only",
			history: []*plugnmeet.InsightsAITextChatContent{system("This is the running summary of the session so far: halves."), user},
			want:    true,
		},
		{
			name:    "an empty system message does not count",
			history: []*plugnmeet.InsightsAITextChatContent{system("   "), user},
			want:    true,
		},
		{
			name:    "a JSON overlay instruction replaces the default",
			history: []*plugnmeet.InsightsAITextChatContent{system(`Reply with one JSON object: {"evaluation":{}}`), user},
			want:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := NeedsDefaultSummarizePrompt(tt.history); got != tt.want {
				t.Errorf("NeedsDefaultSummarizePrompt() = %v, want %v", got, tt.want)
			}
		})
	}
}
