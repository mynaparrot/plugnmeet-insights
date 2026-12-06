package insights

import (
	"testing"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
)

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
		{"other provider is not validated", aiAgentConfig(ProviderGoogle, map[string]interface{}{"realtime_model": "gpt-live-1"}), false},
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
