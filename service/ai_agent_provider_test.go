package insightsservice

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"

	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
)

func ptrTo[T any](v T) *T { return &v }

func TestNormalizeAIAgentCustomProvider(t *testing.T) {
	longModel := strings.Repeat("m", AIAgentCustomProviderMaxModel+20)
	in := &plugnmeet.InsightsAIAgentCustomProvider{
		Provider:       "  OpenAI  ",
		ApiKey:         "  sk-secret  ",
		Endpoint:       ptrTo("  https://gw.example.com/v1  "),
		AuthHeader:     ptrTo("   "),
		RealtimeModel:  ptrTo("  gpt-live-1  "),
		SummarizeModel: ptrTo(longModel),
	}

	out := NormalizeAIAgentCustomProvider(in)
	if out.GetProvider() != "openai" {
		t.Errorf("provider = %q, want it lowercased and trimmed", out.GetProvider())
	}
	if out.GetApiKey() != "sk-secret" {
		t.Errorf("api key = %q, want it trimmed", out.GetApiKey())
	}
	if out.GetEndpoint() != "https://gw.example.com/v1" {
		t.Errorf("endpoint = %q", out.GetEndpoint())
	}
	// an optional field left blank is dropped, never sent empty
	if out.Endpoint == nil || out.AuthHeader != nil {
		t.Errorf("auth header = %v, want nil", out.AuthHeader)
	}
	if out.GetRealtimeModel() != "gpt-live-1" {
		t.Errorf("realtime model = %q", out.GetRealtimeModel())
	}
	if got := len([]rune(out.GetSummarizeModel())); got != AIAgentCustomProviderMaxModel {
		t.Errorf("summarize model length = %d, want the cap of %d", got, AIAgentCustomProviderMaxModel)
	}
	if in.GetProvider() != "  OpenAI  " || in.GetApiKey() != "  sk-secret  " {
		t.Error("the host's request must not be mutated")
	}
	if NormalizeAIAgentCustomProvider(nil) != nil {
		t.Error("a missing provider must stay nil")
	}
}

func TestNormalizeAIAgentCustomProviderDeepgramDelegation(t *testing.T) {
	in := &plugnmeet.InsightsAIAgentCustomProvider{
		Provider:           "  DeepGram  ",
		ApiKey:             "  dg-secret  ",
		DelegationProvider: ptrTo("  Custom-LLM  "),
		DelegationModel:    ptrTo("  custom-think-1  "),
		SummarizeModel:     ptrTo("  custom-summary-1  "),
	}

	out := NormalizeAIAgentCustomProvider(in)
	if out.GetProvider() != "deepgram" {
		t.Errorf("provider = %q, want deepgram", out.GetProvider())
	}
	if out.GetDelegationProvider() != "custom-llm" {
		t.Errorf("delegation provider = %q, want lowercased and trimmed", out.GetDelegationProvider())
	}
	if out.GetDelegationModel() != "custom-think-1" {
		t.Errorf("delegation model = %q, want trimmed", out.GetDelegationModel())
	}
	if out.GetSummarizeModel() != "custom-summary-1" {
		t.Errorf("summarize model = %q, want trimmed", out.GetSummarizeModel())
	}
	if in.GetDelegationProvider() != "  Custom-LLM  " {
		t.Error("the host's request must not be mutated")
	}
}

func TestValidateAIAgentCustomProviderRules(t *testing.T) {
	valid := func() *plugnmeet.InsightsAIAgentCustomProvider {
		return &plugnmeet.InsightsAIAgentCustomProvider{Provider: "openai", ApiKey: "sk-secret"}
	}

	cases := []struct {
		name string
		mut  func(cp *plugnmeet.InsightsAIAgentCustomProvider)
		ok   bool
	}{
		{name: "minimal", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {}, ok: true},
		{name: "google", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Provider = "google" }, ok: true},
		{name: "deepgram minimal", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Provider = "deepgram" }, ok: true},
		{name: "deepgram arbitrary delegation settings", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Provider = "deepgram"
			cp.DelegationProvider = ptrTo("acme-llm")
			cp.DelegationModel = ptrTo("custom-think-1")
		}, ok: true},
		{name: "deepgram refuses a summarize model", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Provider = "deepgram"
			cp.SummarizeModel = ptrTo("custom-summary-1")
		}},
		{name: "deepgram refuses an endpoint", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Provider = "deepgram"
			cp.Endpoint = ptrTo("https://dg.example.com")
		}},
		{name: "deepgram refuses an auth header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Provider = "deepgram"
			cp.AuthHeader = ptrTo("x-api-key")
		}},
		{name: "deepgram refuses a realtime model", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Provider = "deepgram"
			cp.RealtimeModel = ptrTo("nova-3")
		}},
		{name: "unknown provider", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Provider = "azure" }},
		{name: "empty key", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.ApiKey = "   " }},
		{name: "key with a trailing newline", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.ApiKey = "sk-secret\n" }, ok: true},
		{name: "key with an injected header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.ApiKey = "sk-secret\r\nX-Evil: 1" }},
		{
			name: "https gateway endpoint",
			mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
				cp.Endpoint = ptrTo("https://gw.example.com:8443/v1")
			},
			ok: true,
		},
		{name: "http endpoint", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Endpoint = ptrTo("http://gw.example.com/v1") }},
		{name: "endpoint with userinfo", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Endpoint = ptrTo("https://u:p@gw.example.com/v1")
		}},
		{name: "endpoint with query", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Endpoint = ptrTo("https://gw.example.com/v1?key=1")
		}},
		{name: "endpoint with fragment", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Endpoint = ptrTo("https://gw.example.com/v1#x") }},
		{name: "loopback endpoint", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Endpoint = ptrTo("https://127.0.0.1/v1") }},
		{name: "private endpoint", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.Endpoint = ptrTo("https://10.0.0.5/v1") }},
		{name: "endpoint with a bad port", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
			cp.Endpoint = ptrTo("https://gw.example.com:99999/v1")
		}},
		{name: "custom header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.AuthHeader = ptrTo("x-api-key") }, ok: true},
		{name: "space in header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.AuthHeader = ptrTo("x api key") }},
		{name: "pseudo header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.AuthHeader = ptrTo(":authority") }},
		{name: "forbidden header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.AuthHeader = ptrTo("Cookie") }},
		{name: "hop-by-hop header", mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.AuthHeader = ptrTo("transfer-encoding") }},
		{
			// the provider default fills the delegation model a gpt-live session needs
			name: "gpt-live without a delegation model",
			mut:  func(cp *plugnmeet.InsightsAIAgentCustomProvider) { cp.RealtimeModel = ptrTo("gpt-live-1") },
			ok:   true,
		},
		{
			name: "gpt-live with a delegation model",
			mut: func(cp *plugnmeet.InsightsAIAgentCustomProvider) {
				cp.RealtimeModel = ptrTo("GPT-Live-1")
				cp.DelegationModel = ptrTo("gpt-5.4-mini")
			},
			ok: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cp := valid()
			tc.mut(cp)
			err := ValidateAIAgentCustomProvider(cp, logrus.NewEntry(logrus.New()))
			if tc.ok && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !tc.ok && err == nil {
				t.Fatal("the provider must be refused")
			}
		})
	}
}

func TestCustomProviderServiceOptions(t *testing.T) {
	serverGoogle := &insights.ServiceConfig{
		Provider: insights.ProviderGoogle,
		ID:       "google-server",
		Options: map[string]interface{}{
			"live_model":       "server-live",
			"realtime_model":   "server-google-live",
			"model":            "server-google-live",
			"delegation_model": "server-google-text",
			"summarize_model":  "server-google-summary",
			"context_window":   "10",
		},
	}
	cfg := &insights.InsightsConfig{
		Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderGoogle: {{ID: "google-server"}},
		},
		Services: map[insights.ServiceType]*insights.ServiceConfig{
			insights.ServiceTypeAIAgent: serverGoogle,
		},
	}

	t.Run("google custom overrides keep existing provider behavior", func(t *testing.T) {
		custom := &insightsstore.AIAgentCustomProviderConfig{
			Provider:        "google",
			APIKey:          "room-key",
			RealtimeModel:   "room-live",
			DelegationModel: "room-text",
			SummarizeModel:  "room-summary",
			AuthHeader:      "x-api-key",
		}
		got := customProviderServiceOptions(cfg, insights.ProviderGoogle, custom)
		want := map[string]string{
			"realtime_model":       "room-live",
			"model":                "room-live",
			"delegation_model":     "room-text",
			"summarize_model":      "room-summary",
			"realtime_auth_header": "x-api-key",
			"context_window":       "10",
		}
		for key, value := range want {
			if got[key] != value {
				t.Errorf("%s = %v, want %q", key, got[key], value)
			}
		}
		if _, ok := got["live_model"]; ok {
			t.Error("a host realtime override must drop live_model")
		}
	})

	t.Run("deepgram custom inherits only the server summary options when providers differ", func(t *testing.T) {
		custom := &insightsstore.AIAgentCustomProviderConfig{
			Provider:           "deepgram",
			APIKey:             "dg-key",
			DelegationProvider: " Custom-LLM ",
			DelegationModel:    " custom-think ",
			SummarizeModel:     " custom-summary ",
		}
		got := customProviderServiceOptions(cfg, insights.ProviderDeepgram, custom)
		// The server Google service has a custom summarize_model without an
		// explicit provider, so the inherited pair names Google.
		want := map[string]string{
			"delegation_provider": "custom-llm",
			"delegation_model":    "custom-think",
			"summarize_provider":  "google",
			"summarize_model":     "server-google-summary",
		}
		for key, value := range want {
			if got[key] != value {
				t.Errorf("%s = %v, want %q", key, got[key], value)
			}
		}
		if _, ok := got["summarize_account_id"]; ok {
			t.Errorf("summarize_account_id = %v, want it omitted when the server has none", got["summarize_account_id"])
		}
		for _, key := range []string{"live_model", "realtime_model", "model", "context_window", "realtime_auth_header"} {
			if _, ok := got[key]; ok {
				t.Errorf("%s = %v, another provider's server option must not leak", key, got[key])
			}
		}
		if got["delegation_provider"] != "custom-llm" {
			t.Errorf("delegation_provider = %v, want the host override", got["delegation_provider"])
		}
	})

	t.Run("deepgram custom inherits an openai server summary pair", func(t *testing.T) {
		openaiCfg := &insights.InsightsConfig{
			Providers: map[insights.ProviderType][]insights.ProviderAccount{
				insights.ProviderOpenAI: {{ID: "openai-server"}},
			},
			Services: map[insights.ServiceType]*insights.ServiceConfig{
				insights.ServiceTypeAIAgent: {
					Provider: insights.ProviderOpenAI,
					ID:       "openai-server",
					Options: map[string]interface{}{
						"summarize_model":        "gpt-5.4",
						"summarize_account_id":   "openai-server",
						"realtime_model":         "gpt-realtime",
						"delegation_provider":    "google",
						"speech_eval_provider":   "azure",
						"speech_eval_account_id": "azure-1",
					},
				},
			},
		}
		custom := &insightsstore.AIAgentCustomProviderConfig{Provider: "deepgram", APIKey: "dg-key"}
		got := customProviderServiceOptions(openaiCfg, insights.ProviderDeepgram, custom)
		if got["summarize_provider"] != "openai" || got["summarize_model"] != "gpt-5.4" || got["summarize_account_id"] != "openai-server" {
			t.Fatalf("options = %v, want the inherited openai summary pair", got)
		}
		for _, key := range []string{"realtime_model", "delegation_provider", "speech_eval_provider", "speech_eval_account_id"} {
			if _, ok := got[key]; ok {
				t.Errorf("%s = %v, a server realtime/delegation/speech option must not be copied", key, got[key])
			}
		}
	})

	t.Run("deepgram custom never applies a host summarize model", func(t *testing.T) {
		custom := &insightsstore.AIAgentCustomProviderConfig{
			Provider:       "deepgram",
			APIKey:         "dg-key",
			SummarizeModel: "host-summary",
		}
		got := customProviderServiceOptions(&insights.InsightsConfig{}, insights.ProviderDeepgram, custom)
		if _, ok := got["summarize_model"]; ok {
			t.Fatalf("options = %v, want no host summarize_model", got)
		}
	})

	t.Run("deepgram custom leaves unset defaults to the provider", func(t *testing.T) {
		got := customProviderServiceOptions(&insights.InsightsConfig{}, insights.ProviderDeepgram, &insightsstore.AIAgentCustomProviderConfig{
			Provider: "deepgram",
			APIKey:   "dg-key",
		})
		if len(got) != 0 {
			t.Fatalf("options = %v, want no materialized defaults", got)
		}
	})

	t.Run("deepgram custom inherits its own server options", func(t *testing.T) {
		dgCfg := &insights.InsightsConfig{
			Providers: map[insights.ProviderType][]insights.ProviderAccount{
				insights.ProviderDeepgram: {{ID: "dg-server"}},
			},
			Services: map[insights.ServiceType]*insights.ServiceConfig{
				insights.ServiceTypeAIAgent: {
					Provider: insights.ProviderDeepgram,
					ID:       "dg-server",
					Options: map[string]interface{}{
						"delegation_provider": "server-llm",
						"delegation_model":    "server-think",
						"summarize_provider":  "google",
						"summarize_model":     "server-summary",
						"api_version":         "v1beta",
					},
				},
			},
		}
		custom := &insightsstore.AIAgentCustomProviderConfig{
			Provider:           "deepgram",
			APIKey:             "dg-key",
			DelegationProvider: "host-llm",
			DelegationModel:    "host-think",
		}
		got := customProviderServiceOptions(dgCfg, insights.ProviderDeepgram, custom)
		want := map[string]string{
			"delegation_provider": "host-llm",
			"delegation_model":    "host-think",
			"summarize_provider":  "google",
			"summarize_model":     "server-summary",
			"api_version":         "v1beta",
		}
		for key, value := range want {
			if got[key] != value {
				t.Errorf("%s = %v, want %q", key, got[key], value)
			}
		}
	})
}

func TestResolveAIAgentSummaryTarget(t *testing.T) {
	realtimeAccount := &insights.ProviderAccount{ID: "room-custom-deepgram"}
	deepgramService := func(options map[string]interface{}) *insights.ServiceConfig {
		return &insights.ServiceConfig{Provider: insights.ProviderDeepgram, Options: options}
	}
	accountCfg := func() *insights.InsightsConfig {
		return &insights.InsightsConfig{Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderGoogle: {{ID: "google-1"}, {ID: "google-named"}},
			insights.ProviderOpenAI: {{ID: "openai-1"}, {ID: "openai-named"}},
		}}
	}

	t.Run("no options prefer server google and its default model", func(t *testing.T) {
		cfg := accountCfg()
		provider, account, model, err := ResolveAIAgentSummaryTarget(cfg, realtimeAccount, deepgramService(map[string]interface{}{
			"delegation_provider": "openai",
		}), "")
		if err != nil {
			t.Fatalf("ResolveAIAgentSummaryTarget: %v", err)
		}
		if provider != insights.ProviderGoogle || account == nil || account.ID != "google-1" {
			t.Fatalf("resolved = (%q, %+v), want the first server google account", provider, account)
		}
		if want := AIAgentSummaryDefaultModel(insights.ProviderGoogle); model != want {
			t.Fatalf("model = %q, want the google default %q", model, want)
		}
	})

	t.Run("no options fall back to server openai when no google account exists", func(t *testing.T) {
		cfg := accountCfg()
		delete(cfg.Providers, insights.ProviderGoogle)
		provider, account, model, err := ResolveAIAgentSummaryTarget(cfg, realtimeAccount, deepgramService(map[string]interface{}{
			"delegation_provider": "google",
		}), "")
		if err != nil {
			t.Fatalf("ResolveAIAgentSummaryTarget: %v", err)
		}
		if provider != insights.ProviderOpenAI || account == nil || account.ID != "openai-1" {
			t.Fatalf("resolved = (%q, %+v), want the first server openai account", provider, account)
		}
		if want := AIAgentSummaryDefaultModel(insights.ProviderOpenAI); model != want {
			t.Fatalf("model = %q, want the openai default %q", model, want)
		}
	})

	t.Run("no server summary account fails with provider missing", func(t *testing.T) {
		cfg := &insights.InsightsConfig{Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderDeepgram: {{ID: "dg"}},
			insights.ProviderAzure:    {{ID: "azure-1"}},
		}}
		if _, _, _, err := ResolveAIAgentSummaryTarget(cfg, nil, deepgramService(nil), ""); !errors.Is(err, insights.ErrAIAgentProviderMissing) {
			t.Fatalf("err = %v, want %v", err, insights.ErrAIAgentProviderMissing)
		}
	})

	t.Run("selecting a provider without a model uses its default", func(t *testing.T) {
		cases := []struct {
			provider insights.ProviderType
			account  string
			model    string
		}{
			{provider: insights.ProviderGoogle, account: "google-1", model: AIAgentSummaryDefaultModel(insights.ProviderGoogle)},
			{provider: insights.ProviderOpenAI, account: "openai-1", model: AIAgentSummaryDefaultModel(insights.ProviderOpenAI)},
		}
		for _, tc := range cases {
			service := deepgramService(map[string]interface{}{
				insights.OptionSummarizeProvider: string(tc.provider),
				"delegation_provider":            "other-provider",
			})
			provider, account, model, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, service, "  ")
			if err != nil {
				t.Fatalf("%s: ResolveAIAgentSummaryTarget: %v", tc.provider, err)
			}
			if provider != tc.provider || account == nil || account.ID != tc.account || model != tc.model {
				t.Fatalf("%s resolved = (%q, %+v, %q), want (%q, %s, %q)", tc.provider, provider, account, model, tc.provider, tc.account, tc.model)
			}
		}
	})

	t.Run("a named summarize account selects it", func(t *testing.T) {
		service := deepgramService(map[string]interface{}{
			insights.OptionSummarizeProvider:  "openai",
			insights.OptionSummarizeAccountID: "openai-named",
		})
		provider, account, model, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, service, "default")
		if err != nil {
			t.Fatalf("ResolveAIAgentSummaryTarget: %v", err)
		}
		if provider != insights.ProviderOpenAI || account == nil || account.ID != "openai-named" || model != AIAgentSummaryDefaultModel(insights.ProviderOpenAI) {
			t.Fatalf("resolved = (%q, %+v, %q), want the named openai account default", provider, account, model)
		}
	})

	t.Run("a custom model with a provider keeps the model and account", func(t *testing.T) {
		service := deepgramService(map[string]interface{}{
			insights.OptionSummarizeProvider:  "google",
			insights.OptionSummarizeAccountID: "google-named",
		})
		provider, account, model, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, service, "custom-summary")
		if err != nil {
			t.Fatalf("ResolveAIAgentSummaryTarget: %v", err)
		}
		if provider != insights.ProviderGoogle || account == nil || account.ID != "google-named" || model != "custom-summary" {
			t.Fatalf("resolved = (%q, %+v, %q), want the named google account with the custom model", provider, account, model)
		}
	})

	t.Run("a custom service option needs a provider and is never inferred", func(t *testing.T) {
		service := deepgramService(map[string]interface{}{"summarize_model": "custom-summary"})
		if _, _, _, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, service, ""); err == nil || !strings.Contains(err.Error(), "summarize_provider") {
			t.Fatalf("err = %v, want a summarize_provider requirement", err)
		}
		if _, _, _, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, deepgramService(nil), "custom-summary"); err == nil || !strings.Contains(err.Error(), "summarize_provider") {
			t.Fatalf("err = %v, want a summarize_provider requirement", err)
		}
	})

	t.Run("summarize_account_id requires summarize_provider", func(t *testing.T) {
		service := deepgramService(map[string]interface{}{insights.OptionSummarizeAccountID: "google-named"})
		if _, _, _, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, service, ""); err == nil || !strings.Contains(err.Error(), insights.OptionSummarizeProvider) {
			t.Fatalf("err = %v, want a summarize_provider requirement", err)
		}
	})

	t.Run("an unsupported summarize_provider fails", func(t *testing.T) {
		service := deepgramService(map[string]interface{}{insights.OptionSummarizeProvider: "azure"})
		if _, _, _, err := ResolveAIAgentSummaryTarget(accountCfg(), realtimeAccount, service, ""); err == nil || !strings.Contains(err.Error(), "unsupported") {
			t.Fatalf("err = %v, want an unsupported summarize_provider", err)
		}
	})

	t.Run("a missing selected provider account fails", func(t *testing.T) {
		service := deepgramService(map[string]interface{}{insights.OptionSummarizeProvider: "google"})
		cfg := accountCfg()
		delete(cfg.Providers, insights.ProviderGoogle)
		if _, _, _, err := ResolveAIAgentSummaryTarget(cfg, realtimeAccount, service, ""); err == nil || !strings.Contains(err.Error(), "google") {
			t.Fatalf("err = %v, want the missing google account", err)
		}
	})

	t.Run("non-deepgram keeps its realtime account and model", func(t *testing.T) {
		account := &insights.ProviderAccount{ID: "room-custom-google"}
		service := &insights.ServiceConfig{
			Provider: insights.ProviderGoogle,
			Options:  map[string]interface{}{insights.OptionSummarizeProvider: "openai"},
		}
		provider, gotAccount, model, err := ResolveAIAgentSummaryTarget(nil, account, service, " room-model ")
		if err != nil || provider != insights.ProviderGoogle || gotAccount != account || model != "room-model" {
			t.Fatalf("resolved = (%q, %+v, %q, %v), want the unchanged realtime account and model", provider, gotAccount, model, err)
		}
		if _, _, blank, err := ResolveAIAgentSummaryTarget(nil, account, service, ""); err != nil || blank != "" {
			t.Fatalf("blank model = %q (err %v), want unchanged empty model", blank, err)
		}
	})
}

func TestValidateAIAgentFeaturesCustomDeepgramNeedsSummaryAccount(t *testing.T) {
	log := logrus.NewEntry(logrus.New())
	features := &plugnmeet.InsightsAIAgentFeatures{
		IsAllow:      true,
		SystemPrompt: "teach fractions",
		Topic:        "fractions",
		CustomProvider: &plugnmeet.InsightsAIAgentCustomProvider{
			Provider: "deepgram",
			ApiKey:   "dg-key",
		},
	}

	cases := []struct {
		name    string
		cfg     *insights.InsightsConfig
		wantErr bool
	}{
		{name: "no server config", cfg: nil, wantErr: true},
		{name: "no google or openai account", cfg: &insights.InsightsConfig{Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderDeepgram: {{ID: "dg"}},
			insights.ProviderAzure:    {{ID: "azure"}},
		}}, wantErr: true},
		{name: "google account satisfies the summary", cfg: &insights.InsightsConfig{Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderGoogle: {{ID: "google-1"}},
		}}},
		{name: "openai account satisfies the summary", cfg: &insights.InsightsConfig{Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderOpenAI: {{ID: "openai-1"}},
		}}},
		{name: "inherited google summary model uses the server google provider", cfg: &insights.InsightsConfig{
			Providers: map[insights.ProviderType][]insights.ProviderAccount{
				insights.ProviderGoogle: {{ID: "google-1"}},
			},
			Services: map[insights.ServiceType]*insights.ServiceConfig{
				insights.ServiceTypeAIAgent: {
					Provider: insights.ProviderGoogle,
					ID:       "google-1",
					Options:  map[string]interface{}{"summarize_model": "gemini-3.1-pro"},
				},
			},
		}},
		{name: "inherited openai summary model uses the server openai provider", cfg: &insights.InsightsConfig{
			Providers: map[insights.ProviderType][]insights.ProviderAccount{
				insights.ProviderOpenAI: {{ID: "openai-1"}},
			},
			Services: map[insights.ServiceType]*insights.ServiceConfig{
				insights.ServiceTypeAIAgent: {
					Provider: insights.ProviderOpenAI,
					ID:       "openai-1",
					Options:  map[string]interface{}{"summarize_model": "gpt-5.4"},
				},
			},
		}},
		{name: "inherited named summary account must exist", cfg: &insights.InsightsConfig{
			Providers: map[insights.ProviderType][]insights.ProviderAccount{
				insights.ProviderGoogle: {{ID: "google-1"}},
			},
			Services: map[insights.ServiceType]*insights.ServiceConfig{
				insights.ServiceTypeAIAgent: {
					Provider: insights.ProviderGoogle,
					ID:       "google-1",
					Options: map[string]interface{}{
						"summarize_provider":   "openai",
						"summarize_account_id": "missing",
					},
				},
			},
		}, wantErr: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidateAIAgentFeatures(context.Background(), tc.cfg, nil, "", "", log, features, nil, true, false)
			if tc.wantErr && !errors.Is(err, insights.ErrAIAgentProviderMissing) {
				t.Fatalf("err = %v, want %v", err, insights.ErrAIAgentProviderMissing)
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}

	// A custom Google room still needs no server ai_agent configuration at all.
	features.CustomProvider = &plugnmeet.InsightsAIAgentCustomProvider{Provider: "google", ApiKey: "google-key"}
	if err := ValidateAIAgentFeatures(context.Background(), &insights.InsightsConfig{}, nil, "", "", log, features, nil, true, false); err != nil {
		t.Fatalf("custom google room refused: %v", err)
	}

	// A custom Deepgram room cannot choose its server-paid summary model.
	features.CustomProvider = &plugnmeet.InsightsAIAgentCustomProvider{
		Provider:       "deepgram",
		ApiKey:         "dg-key",
		SummarizeModel: ptrTo("host-summary"),
	}
	if err := ValidateAIAgentFeatures(context.Background(), &insights.InsightsConfig{Providers: map[insights.ProviderType][]insights.ProviderAccount{
		insights.ProviderGoogle: {{ID: "google-1"}},
	}}, nil, "", "", log, features, nil, true, false); !errors.Is(err, insights.ErrAIAgentInvalidRequest) {
		t.Fatalf("err = %v, want %v", err, insights.ErrAIAgentInvalidRequest)
	}
}

func TestAIAgentCustomProviderTTL(t *testing.T) {
	// an unknown session length is left to the store default, which is what a
	// zero duration resolves to
	if got := AIAgentCustomProviderTTL(0); got != 0 {
		t.Errorf("ttl = %s, want 0 to fall back to the default", got)
	}
	if got := AIAgentCustomProviderTTL(1800); got != 90*time.Minute {
		t.Errorf("ttl = %s, want the session plus the buffer of 1h30m", got)
	}
	if got := AIAgentCustomProviderTTL(7200); got != 3*time.Hour {
		t.Errorf("ttl = %s, want 3h", got)
	}
	// a very long session must still be capped to a day
	if got := AIAgentCustomProviderTTL(uint32((48 * time.Hour).Seconds())); got != aiAgentCustomProviderKeyTTL {
		t.Errorf("ttl = %s, want the cap of %s", got, aiAgentCustomProviderKeyTTL)
	}
}

// fakeSpeechEvaluatorProvider answers EvaluateSpeech from fixed values, so the
// adapter can be tested without a model.
type fakeSpeechEvaluatorProvider struct {
	fakeSummaryProvider
	answer string
	usage  insights.SpeechEvalUsage
	err    error
}

func (f *fakeSpeechEvaluatorProvider) EvaluateSpeech(context.Context, insights.SpeechEvalRequest) (string, insights.SpeechEvalUsage, error) {
	return f.answer, f.usage, f.err
}

func TestAgentSpeechEvaluatorBooksTheUsageAndTheVerdict(t *testing.T) {
	provider := &fakeSpeechEvaluatorProvider{
		answer: "{}",
		usage:  insights.SpeechEvalUsage{PromptTokens: 100, AudioPromptTokens: 100, CompletionTokens: 10},
	}

	var usages []insights.SpeechEvalUsage
	var answers []string
	evaluate := AgentSpeechEvaluator(provider,
		func(usage insights.SpeechEvalUsage) { usages = append(usages, usage) },
		func(_ insights.SpeechEvalRequest, answer string) { answers = append(answers, answer) })

	if _, err := evaluate(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF"), SpeakerUserID: "u1"}); err != nil {
		t.Fatalf("EvaluateSpeech() error = %v", err)
	}
	if len(usages) != 1 || usages[0].AudioPromptTokens != 100 {
		t.Errorf("usages = %+v, want the reported audio tokens", usages)
	}
	if len(answers) != 1 || answers[0] != "{}" {
		t.Errorf("answers = %+v, want the verdict", answers)
	}

	// A failed call is still billed, but it never records a verdict.
	provider.err = errors.New("no verdict")
	usages, answers = nil, nil
	if _, err := evaluate(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF")}); err == nil {
		t.Fatal("a failed evaluation must be reported")
	}
	if len(usages) != 1 {
		t.Errorf("usages = %+v, want the billed call booked on the error path", usages)
	}
	if len(answers) != 0 {
		t.Errorf("answers = %+v, want no verdict from a failed call", answers)
	}
}

func TestAgentSpeechEvaluatorBooksDurationOnlyUsage(t *testing.T) {
	provider := &fakeSpeechEvaluatorProvider{
		answer: "{}",
		usage:  insights.SpeechEvalUsage{AudioMillis: 2500},
	}

	var usages []insights.SpeechEvalUsage
	evaluate := AgentSpeechEvaluator(provider, func(usage insights.SpeechEvalUsage) {
		usages = append(usages, usage)
	}, nil)

	if _, err := evaluate(context.Background(), insights.SpeechEvalRequest{WAVAudio: []byte("RIFF")}); err != nil {
		t.Fatalf("EvaluateSpeech() error = %v", err)
	}
	if len(usages) != 1 || usages[0].AudioMillis != 2500 || usages[0].Total() != 0 {
		t.Errorf("usages = %+v, want the duration-only usage booked", usages)
	}
}

func TestAgentSpeechEvaluatorNeedsAnAudioProvider(t *testing.T) {
	if AgentSpeechEvaluator(&fakeProviderWithoutAudio{}, nil, nil) != nil {
		t.Error("a provider without audio input must not offer the speech evaluator")
	}
}

func newSpeechEvalResolverConfig() (*insights.InsightsConfig, *insights.ServiceConfig) {
	cfg := &insights.InsightsConfig{
		Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderGoogle: {{ID: "google-main"}},
			insights.ProviderAzure:  {{ID: "azure-first"}, {ID: "azure-named"}},
		},
		Services: map[insights.ServiceType]*insights.ServiceConfig{
			insights.ServiceTypeAIAgent: {
				Provider: insights.ProviderGoogle,
				ID:       "google-main",
				Options:  map[string]interface{}{},
			},
		},
	}
	return cfg, cfg.Services[insights.ServiceTypeAIAgent]
}

func TestResolveAIAgentSpeechEvalProvider(t *testing.T) {
	cfg, service := newSpeechEvalResolverConfig()
	account := &cfg.Providers[insights.ProviderGoogle][0]

	t.Run("unset keeps the realtime provider", func(t *testing.T) {
		provider, gotAccount, gotService, err := resolveAIAgentSpeechEvalProvider(cfg, insights.ProviderGoogle, account, service, false)
		if err != nil || provider != insights.ProviderGoogle || gotAccount != account || gotService != service {
			t.Fatalf("resolved = (%q, %+v, %+v, %v), want the realtime provider", provider, gotAccount, gotService, err)
		}
	})

	t.Run("same provider keeps the realtime account", func(t *testing.T) {
		service.Options["speech_eval_provider"] = "google"
		service.Options["speech_eval_account_id"] = "missing"
		defer delete(service.Options, "speech_eval_provider")
		defer delete(service.Options, "speech_eval_account_id")

		provider, gotAccount, _, err := resolveAIAgentSpeechEvalProvider(cfg, insights.ProviderGoogle, account, service, false)
		if err != nil || provider != insights.ProviderGoogle || gotAccount != account {
			t.Fatalf("resolved = (%q, %+v, %v), want the realtime account", provider, gotAccount, err)
		}
	})

	t.Run("azure selects the first account", func(t *testing.T) {
		service.Options["speech_eval_provider"] = " AZURE "
		provider, gotAccount, gotService, err := resolveAIAgentSpeechEvalProvider(cfg, insights.ProviderGoogle, account, service, false)
		if err != nil || provider != insights.ProviderAzure || gotAccount.ID != "azure-first" || gotService != service {
			t.Fatalf("resolved = (%q, %+v, %+v, %v)", provider, gotAccount, gotService, err)
		}
	})

	t.Run("azure selects the named account", func(t *testing.T) {
		service.Options["speech_eval_provider"] = "azure"
		service.Options["speech_eval_account_id"] = "azure-named"
		provider, gotAccount, _, err := resolveAIAgentSpeechEvalProvider(cfg, insights.ProviderGoogle, account, service, false)
		if err != nil || provider != insights.ProviderAzure || gotAccount.ID != "azure-named" {
			t.Fatalf("resolved = (%q, %+v, %v)", provider, gotAccount, err)
		}
	})

	t.Run("missing account fails clearly", func(t *testing.T) {
		service.Options["speech_eval_provider"] = "azure"
		service.Options["speech_eval_account_id"] = "missing"
		if _, _, _, err := resolveAIAgentSpeechEvalProvider(cfg, insights.ProviderGoogle, account, service, false); err == nil || !strings.Contains(err.Error(), "missing") {
			t.Fatalf("error = %v, want the missing account", err)
		}
	})

	t.Run("unsupported override fails clearly", func(t *testing.T) {
		service.Options["speech_eval_provider"] = "openai"
		if _, _, _, err := resolveAIAgentSpeechEvalProvider(cfg, insights.ProviderGoogle, account, service, false); err == nil || !strings.Contains(err.Error(), "unsupported") {
			t.Fatalf("error = %v, want an unsupported override refusal", err)
		}
	})
}

func TestResolveAIAgentSpeechEvalProviderBypassesBYOP(t *testing.T) {
	cfg, service := newSpeechEvalResolverConfig()
	// The host runs the same provider as the server, so the copied service
	// options carry the platform override.
	service.Options["speech_eval_provider"] = "azure"
	service.Options["speech_eval_account_id"] = "azure-named"

	custom := &insightsstore.AIAgentCustomProviderConfig{Provider: "google", APIKey: "room-key"}
	customAccount, customService := buildCustomProviderConfig(cfg, custom)
	if customService.Options["speech_eval_provider"] != "azure" {
		t.Fatalf("precondition: the copied options must carry the override: %+v", customService.Options)
	}

	provider, gotAccount, gotService, err := resolveAIAgentSpeechEvalProvider(cfg, customService.Provider, customAccount, customService, true)
	if err != nil || provider != insights.ProviderGoogle || gotAccount != customAccount || gotService != customService {
		t.Fatalf("resolved = (%q, %+v, %+v, %v), want the room provider", provider, gotAccount, gotService, err)
	}
	if gotAccount.ID == "azure-named" || gotAccount.Credentials.APIKey != "room-key" {
		t.Errorf("account = %+v, the platform Azure account must never serve BYOP", gotAccount)
	}
}

func TestNewAIAgentSpeechEvalProviderDisabledBypassesResolution(t *testing.T) {
	log := logrus.NewEntry(logrus.New())
	args := &AIAgentArgs{ServiceConfig: &insights.ServiceConfig{Options: map[string]interface{}{"speech_eval_model": "none"}}}
	if provider, err := newAIAgentSpeechEvalProvider(args, nil, log); err != nil || provider != nil {
		t.Fatalf("disabled provider = (%v, %v), want no provider and no resolution", provider, err)
	}

	args.ServiceConfig.Options["speech_eval_model"] = "gpt-audio-1.5"
	realtime := &fakeSpeechEvaluatorProvider{}
	if provider, err := newAIAgentSpeechEvalProvider(args, realtime, log); err != nil || provider != realtime {
		t.Fatalf("default provider = (%v, %v), want the realtime provider", provider, err)
	}

	args.ServiceConfig.Options["speech_eval_provider"] = "azure"
	if _, err := newAIAgentSpeechEvalProvider(args, realtime, log); err == nil {
		t.Fatal("a configured override without a usable account must fail instead of falling back silently")
	}
}

// fakeProviderWithoutAudio implements insights.Provider only.
type fakeProviderWithoutAudio struct{ fakeSummaryProvider }
