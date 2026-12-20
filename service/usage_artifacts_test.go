package insightsservice

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/sirupsen/logrus"
)

// newChatPricingConfig prices an ai_text_chat service with the given options.
func newChatPricingConfig(options map[string]interface{}, pricing map[string]insights.ModelPricing) *insights.InsightsConfig {
	return &insights.InsightsConfig{
		Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderOpenAI: {{ID: "account-1"}},
		},
		Services: map[insights.ServiceType]*insights.ServiceConfig{
			insights.ServiceTypeAITextChat: {
				Provider: insights.ProviderOpenAI,
				ID:       "account-1",
				Options:  options,
				Pricing:  pricing,
			},
		},
	}
}

// newSummaryPricingConfig prices a meeting_summarizing service with the given options.
func newSummaryPricingConfig(options map[string]interface{}, pricing map[string]insights.ModelPricing) *insights.InsightsConfig {
	return &insights.InsightsConfig{
		Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderGoogle: {{ID: "account-1"}},
		},
		Services: map[insights.ServiceType]*insights.ServiceConfig{
			insights.ServiceTypeMeetingSummarizing: {
				Provider: insights.ProviderGoogle,
				ID:       "account-1",
				Options:  options,
				Pricing:  pricing,
			},
		},
	}
}

// newProviderSummaryPricingConfig prices a meeting_summarizing service of any provider.
func newProviderSummaryPricingConfig(provider insights.ProviderType, options map[string]interface{}, pricing map[string]insights.ModelPricing) *insights.InsightsConfig {
	cfg := newSummaryPricingConfig(options, pricing)
	cfg.Providers = map[insights.ProviderType][]insights.ProviderAccount{provider: {{ID: "account-1"}}}
	cfg.Services[insights.ServiceTypeMeetingSummarizing].Provider = provider

	return cfg
}

// newProviderServicePricingConfig prices one service of any provider.
func newProviderServicePricingConfig(provider insights.ProviderType, serviceType insights.ServiceType, options map[string]interface{}, pricing map[string]insights.ModelPricing) *insights.InsightsConfig {
	return &insights.InsightsConfig{
		Providers: map[insights.ProviderType][]insights.ProviderAccount{
			provider: {{ID: "account-1"}},
		},
		Services: map[insights.ServiceType]*insights.ServiceConfig{
			serviceType: {
				Provider: provider,
				ID:       "account-1",
				Options:  options,
				Pricing:  pricing,
			},
		},
	}
}

// A million prompt and half a million completion tokens make the rates read as costs.
const (
	testPromptTokens     = 1000000
	testCompletionTokens = 500000
)

func TestBuildAITextChatUsageMetadataPricingKeys(t *testing.T) {
	tests := []struct {
		name      string
		options   map[string]interface{}
		pricing   map[string]insights.ModelPricing
		taskType  insights.AITaskType
		wantCosts [2]float64 // prompt, completion
	}{
		{
			name:      "the role key prices a model without a key of its own",
			options:   map[string]interface{}{"chat_model": "gemini-3.1-flash"},
			pricing:   map[string]insights.ModelPricing{"chat_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "the model key prices a concrete model",
			options:   map[string]interface{}{"chat_model": "gemini-3.1-flash"},
			pricing:   map[string]insights.ModelPricing{"gemini-3.1-flash": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6}},
			wantCosts: [2]float64{3, 3},
		},
		{
			name:      "the default price covers an unpriced model",
			options:   map[string]interface{}{"chat_model": "unpriced-model"},
			pricing:   map[string]insights.ModelPricing{"default": {InputPricePerMillionTokens: 5, OutputPricePerMillionTokens: 10}},
			wantCosts: [2]float64{5, 5},
		},
		{
			name:    "the role key wins over the model and the default",
			options: map[string]interface{}{"chat_model": "gemini-3.1-flash"},
			pricing: map[string]insights.ModelPricing{
				"chat_model":       {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4},
				"gemini-3.1-flash": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6},
				"default":          {InputPricePerMillionTokens: 5, OutputPricePerMillionTokens: 10},
			},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "two roles sharing one model keep their own rates",
			options:   map[string]interface{}{"chat_model": "shared-model", "summarize_model": "shared-model"},
			pricing:   map[string]insights.ModelPricing{"chat_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}, "summarize_model": {InputPricePerMillionTokens: 7, OutputPricePerMillionTokens: 9}},
			taskType:  insights.AITaskTypeChat,
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "the summarize role keeps its own rate for the same model",
			options:   map[string]interface{}{"chat_model": "shared-model", "summarize_model": "shared-model"},
			pricing:   map[string]insights.ModelPricing{"chat_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}, "summarize_model": {InputPricePerMillionTokens: 7, OutputPricePerMillionTokens: 9}},
			taskType:  insights.AITaskTypeSummarize,
			wantCosts: [2]float64{7, 4.5},
		},
		{
			name:      "a blank model option still uses the role key",
			options:   map[string]interface{}{"chat_model": "   "},
			pricing:   map[string]insights.ModelPricing{"chat_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "no key matches and there is no default",
			options:   map[string]interface{}{"chat_model": "unpriced-model"},
			pricing:   map[string]insights.ModelPricing{"other_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{0, 0},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			taskType := tt.taskType
			if taskType == "" {
				taskType = insights.AITaskTypeChat
			}
			usage := map[string]int64{
				fmt.Sprintf(insightsstore.AiTextChatTotalPromptTokenFields, taskType):     testPromptTokens,
				fmt.Sprintf(insightsstore.AiTextChatTotalCompletionTokenFields, taskType): testCompletionTokens,
				fmt.Sprintf(insightsstore.AiTextChatTotalTokenFields, taskType):           testPromptTokens + testCompletionTokens,
			}

			metadata, _ := BuildAITextChatUsageMetadata(newChatPricingConfig(tt.options, tt.pricing), usage, taskType, testLogger())
			if metadata == nil {
				t.Fatal("expected usage metadata")
			}

			tokenUsage := metadata.GetTokenUsage()
			if got := tokenUsage.GetPromptTokensEstimatedCost(); !floatEquals(got, tt.wantCosts[0]) {
				t.Errorf("prompt cost = %v, want %v", got, tt.wantCosts[0])
			}
			if got := tokenUsage.GetCompletionTokensEstimatedCost(); !floatEquals(got, tt.wantCosts[1]) {
				t.Errorf("completion cost = %v, want %v", got, tt.wantCosts[1])
			}
			if got, want := tokenUsage.GetTotalTokensEstimatedCost(), tt.wantCosts[0]+tt.wantCosts[1]; !floatEquals(got, want) {
				t.Errorf("total cost = %v, want %v", got, want)
			}
		})
	}
}

func TestBuildMeetingSummaryUsageMetadataPricingKeys(t *testing.T) {
	tests := []struct {
		name      string
		provider  insights.ProviderType
		options   map[string]interface{}
		pricing   map[string]insights.ModelPricing
		wantCosts [2]float64 // prompt, completion
	}{
		{
			name:      "the role key prices the configured model",
			options:   map[string]interface{}{"summarize_model": "gemini-3.1-pro"},
			pricing:   map[string]insights.ModelPricing{"summarize_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "the model key prices a concrete model",
			options:   map[string]interface{}{"summarize_model": "gemini-3.1-pro"},
			pricing:   map[string]insights.ModelPricing{"gemini-3.1-pro": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6}},
			wantCosts: [2]float64{3, 3},
		},
		{
			name:      "the default price covers a missing option",
			options:   map[string]interface{}{},
			pricing:   map[string]insights.ModelPricing{"default": {InputPricePerMillionTokens: 5, OutputPricePerMillionTokens: 10}},
			wantCosts: [2]float64{5, 5},
		},
		{
			name:    "the role key wins over the model and the default",
			options: map[string]interface{}{"summarize_model": "gemini-3.1-pro"},
			pricing: map[string]insights.ModelPricing{
				"summarize_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4},
				"gemini-3.1-pro":  {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6},
				"default":         {InputPricePerMillionTokens: 5, OutputPricePerMillionTokens: 10},
			},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "a blank model option still uses the role key",
			options:   map[string]interface{}{"summarize_model": "  "},
			pricing:   map[string]insights.ModelPricing{"summarize_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "no key matches and there is no default",
			options:   map[string]interface{}{"summarize_model": "unpriced-model"},
			pricing:   map[string]insights.ModelPricing{"other_model": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{0, 0},
		},
		// An unset or "default" model runs on the provider's built-in model, so a
		// config that prices only that model must still price the summary.
		{
			name:      "an unset option prices the built-in google model",
			options:   map[string]interface{}{},
			pricing:   map[string]insights.ModelPricing{"gemini-3.8-flash": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6}},
			wantCosts: [2]float64{3, 3},
		},
		{
			name:      "the default keyword prices the built-in google model",
			options:   map[string]interface{}{"summarize_model": " DeFaUlT "},
			pricing:   map[string]insights.ModelPricing{"gemini-3.8-flash": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6}},
			wantCosts: [2]float64{3, 3},
		},
		{
			name:    "the built-in model key wins over the default price",
			options: map[string]interface{}{},
			pricing: map[string]insights.ModelPricing{
				"gemini-3.8-flash": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6},
				"default":          {InputPricePerMillionTokens: 5, OutputPricePerMillionTokens: 10},
			},
			wantCosts: [2]float64{3, 3},
		},
		{
			name:    "the role key wins over the built-in model",
			options: map[string]interface{}{},
			pricing: map[string]insights.ModelPricing{
				"summarize_model":  {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4},
				"gemini-3.8-flash": {InputPricePerMillionTokens: 3, OutputPricePerMillionTokens: 6},
			},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "an unset option prices the built-in openai model",
			provider:  insights.ProviderOpenAI,
			options:   map[string]interface{}{},
			pricing:   map[string]insights.ModelPricing{"gpt-5.4-mini": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:      "the default keyword prices the built-in openai model",
			provider:  insights.ProviderOpenAI,
			options:   map[string]interface{}{"summarize_model": "default"},
			pricing:   map[string]insights.ModelPricing{"gpt-5.4-mini": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4}},
			wantCosts: [2]float64{2, 2},
		},
		{
			name:     "an explicit model keeps its own price",
			provider: insights.ProviderOpenAI,
			options:  map[string]interface{}{"summarize_model": "gpt-5.4"},
			pricing: map[string]insights.ModelPricing{
				"gpt-5.4":      {InputPricePerMillionTokens: 9, OutputPricePerMillionTokens: 18},
				"gpt-5.4-mini": {InputPricePerMillionTokens: 2, OutputPricePerMillionTokens: 4},
			},
			wantCosts: [2]float64{9, 9},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := tt.provider
			if provider == "" {
				provider = insights.ProviderGoogle
			}
			metadata := BuildMeetingSummaryUsageMetadata(newProviderSummaryPricingConfig(provider, tt.options, tt.pricing),
				testPromptTokens, testCompletionTokens, testPromptTokens+testCompletionTokens, "job-1", "files/abc", nil, testLogger())
			if metadata == nil {
				t.Fatal("expected usage metadata")
			}

			tokenUsage := metadata.GetTokenUsage()
			if got := tokenUsage.GetPromptTokensEstimatedCost(); !floatEquals(got, tt.wantCosts[0]) {
				t.Errorf("prompt cost = %v, want %v", got, tt.wantCosts[0])
			}
			if got := tokenUsage.GetCompletionTokensEstimatedCost(); !floatEquals(got, tt.wantCosts[1]) {
				t.Errorf("completion cost = %v, want %v", got, tt.wantCosts[1])
			}
		})
	}
}

// The effective model is the one a role really runs: the configured option, else
// the built-in model of the provider, else nothing priceable at all.
func TestEffectiveModel(t *testing.T) {
	tests := []struct {
		name        string
		provider    insights.ProviderType
		serviceType insights.ServiceType
		options     map[string]interface{}
		roleKey     string
		want        string
	}{
		{name: "google transcription defaults to the live model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranscription, roleKey: "model", want: "gemini-3.5-transcribe-live"},
		{name: "google transcription reads the default keyword", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranscription, options: map[string]interface{}{"model": "default"}, roleKey: "model", want: "gemini-3.5-transcribe-live"},
		{name: "google transcription keeps an explicit model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranscription, options: map[string]interface{}{"model": " gemini-custom-transcribe "}, roleKey: "model", want: "gemini-custom-transcribe"},
		{name: "google tts defaults to the tts model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeSpeechSynthesis, roleKey: "model", want: "gemini-3.8-flash-tts"},
		{name: "google tts keeps an explicit model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeSpeechSynthesis, options: map[string]interface{}{"model": "gemini-custom-tts"}, roleKey: "model", want: "gemini-custom-tts"},
		{name: "google translation defaults to the text model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranslation, roleKey: "translate_model", want: "gemini-3.1-flash-lite"},
		{name: "google translation keeps a configured translate model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranslation, options: map[string]interface{}{"translate_model": "gemini-3.1-pro"}, roleKey: "translate_model", want: "gemini-3.1-pro"},
		{name: "google translation never runs a speech-only model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranslation, options: map[string]interface{}{"translate_model": "default", "model": "gemini-3.8-flash-tts"}, roleKey: "translate_model", want: "gemini-3.1-flash-lite"},
		{name: "google translation keeps a text model of the service", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeTranslation, options: map[string]interface{}{"model": "gemini-3.1-pro"}, roleKey: "translate_model", want: "gemini-3.1-pro"},
		{name: "openai translation defaults to the mini text model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranslation, roleKey: "translate_model", want: "gpt-5.4-mini"},
		{name: "openai translation reads the default keyword", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranslation, options: map[string]interface{}{"translate_model": "default"}, roleKey: "translate_model", want: "gpt-5.4-mini"},
		{name: "openai translation keeps a configured translate model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranslation, options: map[string]interface{}{"translate_model": " gpt-5.4 "}, roleKey: "translate_model", want: "gpt-5.4"},
		{name: "openai translation falls back on the service model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranslation, options: map[string]interface{}{"model": "gpt-5.4"}, roleKey: "translate_model", want: "gpt-5.4"},
		{name: "google live defaults to the live model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentRealtimePricingKey, want: "gemini-3.8-live"},
		{name: "google live reads the default keyword", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"realtime_model": "default"}, roleKey: aiAgentRealtimePricingKey, want: "gemini-3.8-live"},
		{name: "google live keeps an explicit realtime model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"realtime_model": "gemini-3.8-live"}, roleKey: aiAgentRealtimePricingKey, want: "gemini-3.8-live"},
		{name: "google live falls back on the service model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"model": "gemini-custom-live"}, roleKey: aiAgentRealtimePricingKey, want: "gemini-custom-live"},
		{name: "google chat defaults to the chat model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAITextChat, options: map[string]interface{}{"chat_model": "default"}, roleKey: "chat_model", want: "gemini-3.8-flash"},
		{name: "google summarize defaults to the chat model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAITextChat, roleKey: "summarize_model", want: "gemini-3.8-flash"},
		{name: "google speech eval defaults to the examiner model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentSpeechEvalPricingKey, want: "gemini-3.8-flash"},
		{name: "google agent summarize defaults to the chat model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentSummarizePricingKey, want: "gemini-3.8-flash"},
		{name: "google chat keeps an explicit model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAITextChat, options: map[string]interface{}{"chat_model": "gemini-3.1-pro"}, roleKey: "chat_model", want: "gemini-3.1-pro"},
		{name: "openai transcription defaults to the realtime transcription model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranscription, roleKey: "model", want: "gpt-realtime-whisper"},
		{name: "openai transcription reads its own option", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranscription, options: map[string]interface{}{"realtime_transcription_model": "gpt-4o-transcribe"}, roleKey: "model", want: "gpt-4o-transcribe"},
		{name: "openai transcription ignores the shared model role of the pricing", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranscription, options: map[string]interface{}{"model": "gpt-custom", "realtime_transcription_model": "gpt-4o-transcribe"}, roleKey: "model", want: "gpt-4o-transcribe"},
		{name: "openai transcription never runs a model named only by the shared role", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeTranscription, options: map[string]interface{}{"model": "gpt-custom"}, roleKey: "model", want: "gpt-realtime-whisper"},
		{name: "openai chat defaults to gpt-5.4", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAITextChat, roleKey: "chat_model", want: "gpt-5.4"},
		{name: "openai chat reads the default keyword", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAITextChat, options: map[string]interface{}{"chat_model": "DEFAULT"}, roleKey: "chat_model", want: "gpt-5.4"},
		{name: "openai summarize defaults to gpt-5.4-mini", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAITextChat, roleKey: "summarize_model", want: "gpt-5.4-mini"},
		{name: "openai meeting summary defaults to gpt-5.4-mini", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeMeetingSummarizing, roleKey: meetingSummaryModelKey, want: "gpt-5.4-mini"},
		{name: "openai realtime session defaults to the realtime model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentRealtimePricingKey, want: "gpt-realtime-2.1-mini"},
		{name: "openai realtime session keeps a configured live model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"live_model": "gpt-live-1.1"}, roleKey: aiAgentRealtimePricingKey, want: "gpt-live-1.1"},
		{name: "openai delegation has no invented default", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"live_model": "gpt-live-1.1"}, roleKey: aiAgentDelegationPricingKey, want: "default"},
		{name: "openai agent summarize defaults to gpt-5.4-mini", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentSummarizePricingKey, want: "gpt-5.4-mini"},
		{name: "openai speech eval defaults to the examiner model", provider: insights.ProviderOpenAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentSpeechEvalPricingKey, want: "gpt-audio-1.5"},
		{name: "xai live defaults to the default model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentRealtimePricingKey, want: "grok-voice-3.0"},
		{name: "xai live reads the default keyword", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"realtime_model": " DEFAUlT "}, roleKey: aiAgentRealtimePricingKey, want: "grok-voice-3.0"},
		{name: "xai live keeps a configured realtime model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"realtime_model": "grok-voice-2.0"}, roleKey: aiAgentRealtimePricingKey, want: "grok-voice-2.0"},
		{name: "xai live falls back on the generic model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"model": "grok-voice-2.0"}, roleKey: aiAgentRealtimePricingKey, want: "grok-voice-2.0"},
		{name: "xai summarize defaults to grok-4.7", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentSummarizePricingKey, want: "grok-4.7"},
		{name: "xai summarize reads the default keyword", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"summarize_model": " DEFAUlT "}, roleKey: aiAgentSummarizePricingKey, want: "grok-4.7"},
		{name: "xai summarize keeps an explicit model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"summarize_model": " grok-custom "}, roleKey: aiAgentSummarizePricingKey, want: "grok-custom"},
		{name: "xai speech eval defaults to grok-4.7", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentSpeechEvalPricingKey, want: "grok-4.7"},
		{name: "xai speech eval reads the default keyword", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"speech_eval_model": " DEFAUlT "}, roleKey: aiAgentSpeechEvalPricingKey, want: "grok-4.7"},
		{name: "xai speech eval keeps an explicit model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"speech_eval_model": "grok-audio"}, roleKey: aiAgentSpeechEvalPricingKey, want: "grok-audio"},
		{name: "xai vision defaults to grok-4.7", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, roleKey: aiAgentVisionPricingKey, want: "grok-4.7"},
		{name: "xai vision reads the default keyword", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"vision_model": "default"}, roleKey: aiAgentVisionPricingKey, want: "grok-4.7"},
		{name: "xai vision falls back on the summarize model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"summarize_model": "grok-custom"}, roleKey: aiAgentVisionPricingKey, want: "grok-custom"},
		{name: "xai vision keeps an explicit model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeAIAgent, options: map[string]interface{}{"vision_model": "grok-vision"}, roleKey: aiAgentVisionPricingKey, want: "grok-vision"},
		{name: "xai transcription has no built-in model", provider: insights.ProviderXAI, serviceType: insights.ServiceTypeTranscription, roleKey: "model", want: "default"},
		{name: "azure transcription has no built-in model", provider: insights.ProviderAzure, serviceType: insights.ServiceTypeTranscription, roleKey: "model", want: "default"},
		{name: "azure tts has no built-in model", provider: insights.ProviderAzure, serviceType: insights.ServiceTypeSpeechSynthesis, roleKey: "model", want: "default"},
		{name: "an unknown role has no built-in model", provider: insights.ProviderGoogle, serviceType: insights.ServiceTypeAIAgent, roleKey: "unknown_model", want: "default"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := newProviderServicePricingConfig(tt.provider, tt.serviceType, tt.options, nil)
			if got := EffectiveModel(cfg, tt.serviceType, tt.roleKey); got != tt.want {
				t.Errorf("EffectiveModel() = %q, want %q", got, tt.want)
			}
		})
	}

	if got := EffectiveModel(&insights.InsightsConfig{}, insights.ServiceTypeTranscription, "model"); got != "default" {
		t.Errorf("EffectiveModel() without a service = %q, want default", got)
	}
	if got := EffectiveModel(nil, insights.ServiceTypeTranscription, "model"); got != "default" {
		t.Errorf("EffectiveModel() without a config = %q, want default", got)
	}
}

// The transcribed seconds are priced at the model that transcribes, so a config
// that prices only that model still bills the room.
func TestBuildSpeechTranscriptionUsageMetadataPricingKeys(t *testing.T) {
	usage := map[string]int64{insightsstore.TotalUsageField: 3600}

	tests := []struct {
		name     string
		provider insights.ProviderType
		options  map[string]interface{}
		pricing  map[string]insights.ModelPricing
		wantCost float64
	}{
		{
			name:     "the model key prices the configured model",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "gemini-3.5-transcribe-live"},
			pricing:  map[string]insights.ModelPricing{"gemini-3.5-transcribe-live": {PricePerHour: 0.6}},
			wantCost: 0.6,
		},
		{
			name:     "the default keyword prices the built-in model",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "default"},
			pricing:  map[string]insights.ModelPricing{"gemini-3.5-transcribe-live": {PricePerHour: 0.6}},
			wantCost: 0.6,
		},
		{
			name:     "an unset option prices the built-in model",
			provider: insights.ProviderGoogle,
			pricing:  map[string]insights.ModelPricing{"gemini-3.5-transcribe-live": {PricePerHour: 0.6}},
			wantCost: 0.6,
		},
		{
			name:     "the openai built-in transcription model is priced by name",
			provider: insights.ProviderOpenAI,
			pricing:  map[string]insights.ModelPricing{"gpt-realtime-whisper": {PricePerHour: 0.9}},
			wantCost: 0.9,
		},
		{
			name:     "the role key wins over the model and the default",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "gemini-3.5-transcribe-live"},
			pricing: map[string]insights.ModelPricing{
				"model":                      {PricePerHour: 2},
				"gemini-3.5-transcribe-live": {PricePerHour: 0.6},
				"default":                    {PricePerHour: 1},
			},
			wantCost: 2,
		},
		{
			name:     "an unpriced model keeps the default rate",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "gemini-custom-transcribe"},
			pricing:  map[string]insights.ModelPricing{"default": {PricePerHour: 1}},
			wantCost: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := newProviderServicePricingConfig(tt.provider, insights.ServiceTypeTranscription, tt.options, tt.pricing)
			metadata, totalSec := BuildSpeechTranscriptionUsageMetadata(cfg, usage, nil, testLogger())
			if totalSec != 3600 {
				t.Fatalf("totalSec = %d, want 3600", totalSec)
			}
			if got := metadata.GetDurationUsage().GetDurationSecEstimatedCost(); !floatEquals(got, tt.wantCost) {
				t.Errorf("duration cost = %v, want %v", got, tt.wantCost)
			}
		})
	}
}

// The synthesized characters are priced at the model that synthesizes them.
func TestBuildSynthesizedSpeechUsageMetadataPricingKeys(t *testing.T) {
	usage := map[string]int64{insightsstore.TotalUsageField: 1000000}

	tests := []struct {
		name     string
		provider insights.ProviderType
		options  map[string]interface{}
		pricing  map[string]insights.ModelPricing
		wantCost float64
	}{
		{
			name:     "the model key prices the configured model",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "gemini-3.8-flash-tts"},
			pricing:  map[string]insights.ModelPricing{"gemini-3.8-flash-tts": {PricePerMillionCharacters: 15}},
			wantCost: 15,
		},
		{
			name:     "the default keyword prices the built-in model",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "default"},
			pricing:  map[string]insights.ModelPricing{"gemini-3.8-flash-tts": {PricePerMillionCharacters: 15}},
			wantCost: 15,
		},
		{
			name:     "the role key wins over the model and the default",
			provider: insights.ProviderGoogle,
			pricing: map[string]insights.ModelPricing{
				"model":                {PricePerMillionCharacters: 18},
				"gemini-3.8-flash-tts": {PricePerMillionCharacters: 15},
				"default":              {PricePerMillionCharacters: 16},
			},
			wantCost: 18,
		},
		{
			name:     "an unpriced model keeps the default character rate",
			provider: insights.ProviderAzure,
			pricing:  map[string]insights.ModelPricing{"default": {PricePerMillionCharacters: 16}},
			wantCost: 16,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := newProviderServicePricingConfig(tt.provider, insights.ServiceTypeSpeechSynthesis, tt.options, tt.pricing)
			metadata, totalChars := BuildSynthesizedSpeechUsageMetadata(cfg, usage, testLogger())
			if totalChars != 1000000 {
				t.Fatalf("totalChars = %d, want 1000000", totalChars)
			}
			if got := metadata.GetCharacterCountUsage().GetTotalCharactersEstimatedCost(); !floatEquals(got, tt.wantCost) {
				t.Errorf("character cost = %v, want %v", got, tt.wantCost)
			}
		})
	}
}

// Synthesized speech is priced per token of its Realtime model, never per
// character, and its artifact reports what the live cost booked.

// newSynthesisPricingConfig prices a speech-synthesis service with the given options and rates.
func newSynthesisPricingConfig(options map[string]interface{}, pricing map[string]insights.ModelPricing) *insights.InsightsConfig {
	return &insights.InsightsConfig{
		Providers: map[insights.ProviderType][]insights.ProviderAccount{
			insights.ProviderOpenAI: {{ID: "account-1"}},
		},
		Services: map[insights.ServiceType]*insights.ServiceConfig{
			insights.ServiceTypeSpeechSynthesis: {
				Provider: insights.ProviderOpenAI,
				ID:       "account-1",
				Options:  options,
				Pricing:  pricing,
			},
		},
	}
}

// realtimeSynthesisPricing is the rate matrix a Realtime model is billed with.
func realtimeSynthesisPricing() map[string]insights.ModelPricing {
	return map[string]insights.ModelPricing{
		"gpt-realtime-2.1-mini": {
			InputPricePerMillionTokens:       4,
			CachedInputPricePerMillionTokens: 0.4,
			OutputPricePerMillionTokens:      16,
			AudioOutputPricePerMillionTokens: 64,
		},
	}
}

// testRealtimeSynthesisUsage is a million prompt tokens, a quarter of them cached,
// and half a million output tokens, four fifths of them audio.
func testRealtimeSynthesisUsage() *insights.SynthesizedSpeechUsage {
	return &insights.SynthesizedSpeechUsage{
		Model:             "gpt-realtime-2.1-mini",
		InputTokens:       1000000,
		CachedInputTokens: 250000,
		TextOutputTokens:  100000,
		AudioOutputTokens: 400000,
	}
}

// The speech-synthesis rates price a Realtime request per modality.
func TestSynthesizedSpeechCostPricesTokens(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, realtimeSynthesisPricing())

	promptCost, completionCost := synthesizedSpeechCost(cfg, testRealtimeSynthesisUsage(), testLogger())

	if promptCost != 3.1 {
		t.Errorf("prompt cost = %v, want 3.1", promptCost)
	}
	if completionCost != 27.2 {
		t.Errorf("completion cost = %v, want 27.2", completionCost)
	}
}

// A config that only prices characters must never charge Realtime tokens as
// characters; the request costs nothing until token rates are configured.
func TestSynthesizedSpeechCostDoesNotPriceCharacters(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {PricePerMillionCharacters: 16},
	})

	promptCost, completionCost := synthesizedSpeechCost(cfg, testRealtimeSynthesisUsage(), testLogger())

	if promptCost != 0 {
		t.Errorf("prompt cost = %v, want 0", promptCost)
	}
	if completionCost != 0 {
		t.Errorf("completion cost = %v, want 0", completionCost)
	}
}

// A character-only pricing of Realtime TTS warns once when the task starts, never
// once per request, while the requests keep costing nothing.
func TestSynthesizedSpeechCostWarnsOncePerTask(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {PricePerMillionCharacters: 16},
	})

	logs := &bytes.Buffer{}
	logger := logrus.New()
	logger.SetOutput(logs)
	logger.SetLevel(logrus.WarnLevel)
	log := logrus.NewEntry(logger)

	warnSynthesisTokenPricing(cfg, testRealtimeSynthesisUsage().Model, log)

	for i := 0; i < 3; i++ {
		promptCost, completionCost := synthesizedSpeechCost(cfg, testRealtimeSynthesisUsage(), log)
		if promptCost != 0 || completionCost != 0 {
			t.Errorf("request %d cost = %v/%v, want 0/0", i, promptCost, completionCost)
		}
	}

	if got := strings.Count(logs.String(), "configures no token rate"); got != 1 {
		t.Errorf("the missing token rate warned %d times, want once: %s", got, logs.String())
	}
}

// The cost of a model without a pricing block of its own falls back to default.
func TestSynthesizedSpeechCostFallsBackToTheDefaultRate(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {InputPricePerMillionTokens: 1, OutputPricePerMillionTokens: 2},
	})

	promptCost, completionCost := synthesizedSpeechCost(cfg, testRealtimeSynthesisUsage(), testLogger())

	if promptCost != 1 {
		t.Errorf("prompt cost = %v, want 1", promptCost)
	}
	if completionCost != 1 {
		t.Errorf("completion cost = %v, want 1", completionCost)
	}
}

// A Realtime room must report the tokens and the price its requests booked.
func TestBuildSynthesizedSpeechUsageMetadataRealtimeTokens(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	cfg := newSynthesisPricingConfig(nil, realtimeSynthesisPricing())

	usage := testRealtimeSynthesisUsage()
	bookRealtimeSynthesisUsage(ctx, store, cfg, "room-1", usage, testLogger())

	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	if got := liveCosts[insightsstore.LiveCostFieldTTS]; got != 30.3 {
		t.Errorf("live tts cost = %v, want 30.3", got)
	}

	usageMap, err := store.GetTTSServiceRoomUsage(ctx, "room-1", false)
	if err != nil {
		t.Fatal(err)
	}
	if usageMap[insightsstore.TTSUsageRealtimeRequests] != 1 {
		t.Errorf("requests = %d, want 1", usageMap[insightsstore.TTSUsageRealtimeRequests])
	}
	if usageMap[insightsstore.TTSUsageRealtimeInputTokens] != 1000000 {
		t.Errorf("input tokens = %d, want 1000000", usageMap[insightsstore.TTSUsageRealtimeInputTokens])
	}
	if usageMap[insightsstore.TTSUsageRealtimeCachedInputTokens] != 250000 {
		t.Errorf("cached input tokens = %d, want 250000", usageMap[insightsstore.TTSUsageRealtimeCachedInputTokens])
	}
	if usageMap[insightsstore.TTSUsageRealtimeAudioOutputTokens] != 400000 {
		t.Errorf("audio output tokens = %d, want 400000", usageMap[insightsstore.TTSUsageRealtimeAudioOutputTokens])
	}
	if usageMap[insightsstore.TTSUsageRealtimeTextOutputTokens] != 100000 {
		t.Errorf("text output tokens = %d, want 100000", usageMap[insightsstore.TTSUsageRealtimeTextOutputTokens])
	}

	metadata, totalChars := BuildSynthesizedSpeechUsageMetadata(cfg, usageMap, testLogger())
	tokenUsage := metadata.GetTokenUsage()
	if tokenUsage == nil {
		t.Fatalf("metadata carries no token usage: %v", metadata)
	}
	if totalChars != 0 {
		t.Errorf("total chars = %d, want 0", totalChars)
	}
	if tokenUsage.GetPromptTokens() != 1000000 || tokenUsage.GetCompletionTokens() != 500000 || tokenUsage.GetTotalTokens() != 1500000 {
		t.Errorf("tokens = %+v, want the booked totals", tokenUsage)
	}
	if got := tokenUsage.GetPromptTokensEstimatedCost(); got != 3.1 {
		t.Errorf("prompt cost = %v, want 3.1", got)
	}
	if got := tokenUsage.GetCompletionTokensEstimatedCost(); got != 27.2 {
		t.Errorf("completion cost = %v, want 27.2", got)
	}
	// The artifact must price what the live cost booked, never the characters.
	if got := tokenUsage.GetTotalTokensEstimatedCost(); got != liveCosts[insightsstore.LiveCostFieldTTS] {
		t.Errorf("artifact cost = %v, want the live cost %v", got, liveCosts[insightsstore.LiveCostFieldTTS])
	}
}

// A room without a Realtime request keeps its character usage artifact.
func TestBuildSynthesizedSpeechUsageMetadataKeepsCharacterRecords(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {PricePerMillionCharacters: 16},
	})
	usageMap := map[string]int64{
		insightsstore.TotalUsageField: 2500000,
		"lang:en":                     2500000,
	}

	metadata, totalChars := BuildSynthesizedSpeechUsageMetadata(cfg, usageMap, testLogger())
	characterUsage := metadata.GetCharacterCountUsage()
	if characterUsage == nil {
		t.Fatalf("metadata carries no character usage: %v", metadata)
	}
	if totalChars != 2500000 {
		t.Errorf("total chars = %d, want 2500000", totalChars)
	}
	if got := characterUsage.GetTotalCharactersEstimatedCost(); got != 40 {
		t.Errorf("cost = %v, want 40", got)
	}
}

// A Realtime request without usage must book nothing.
func TestBookRealtimeSynthesisUsageBooksNothingWithoutUsage(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	cfg := newSynthesisPricingConfig(nil, realtimeSynthesisPricing())

	bookRealtimeSynthesisUsage(ctx, store, cfg, "room-1", nil, testLogger())

	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	if cost, ok := liveCosts[insightsstore.LiveCostFieldTTS]; ok {
		t.Errorf("live tts cost = %v, want none", cost)
	}
	usageMap, err := store.GetTTSServiceRoomUsage(ctx, "room-1", false)
	if err != nil {
		t.Fatal(err)
	}
	if len(usageMap) != 0 {
		t.Errorf("usage = %v, want none", usageMap)
	}
}

// The artifact of a mixed room still reports the characters of the room.
func TestBuildSynthesizedSpeechUsageMetadataKeepsTheCharacterTotals(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, realtimeSynthesisPricing())
	usageMap := map[string]int64{
		insightsstore.TotalUsageField:                      120,
		"lang:en":                                          120,
		insightsstore.TTSUsageRealtimeRequests:             1,
		insightsstore.TTSUsageRealtimeInputTokens:          10,
		insightsstore.TTSUsageRealtimeAudioOutputTokens:    20,
		insightsstore.TTSUsageRealtimePromptCostMicros:     100,
		insightsstore.TTSUsageRealtimeCompletionCostMicros: 200,
	}

	metadata, totalChars := BuildSynthesizedSpeechUsageMetadata(cfg, usageMap, testLogger())
	if totalChars != 120 {
		t.Errorf("total chars = %d, want 120", totalChars)
	}
	tokenUsage := metadata.GetTokenUsage()
	if tokenUsage == nil {
		t.Fatalf("metadata carries no token usage: %v", metadata)
	}
	if tokenUsage.GetBreakdown()["lang:en"] != 120 {
		t.Errorf("breakdown = %v, want the character counts", tokenUsage.GetBreakdown())
	}
	if got := tokenUsage.GetTotalTokensEstimatedCost(); got != 0.0003 {
		t.Errorf("cost = %v, want the booked price", got)
	}
	if metadata.GetCharacterCountUsage() != nil {
		t.Errorf("a realtime room must not report a character usage artifact: %v", metadata)
	}
}

// A Realtime room recorded before the marker existed still reports its tokens.
func TestBuildSynthesizedSpeechUsageMetadataKeepsOldRealtimeRecords(t *testing.T) {
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {PricePerMillionCharacters: 16},
	})
	usageMap := map[string]int64{
		insightsstore.TotalUsageField:                      500,
		insightsstore.TTSUsageRealtimeRequests:             1,
		insightsstore.TTSUsageRealtimeInputTokens:          100,
		insightsstore.TTSUsageRealtimeAudioOutputTokens:    200,
		insightsstore.TTSUsageRealtimePromptCostMicros:     1000,
		insightsstore.TTSUsageRealtimeCompletionCostMicros: 2000,
	}

	metadata, totalChars := BuildSynthesizedSpeechUsageMetadata(cfg, usageMap, testLogger())
	if totalChars != 500 {
		t.Errorf("total chars = %d, want 500", totalChars)
	}
	if metadata.GetCharacterCountUsage() != nil {
		t.Fatalf("an old realtime record must not report a character usage artifact: %v", metadata)
	}
	tokenUsage := metadata.GetTokenUsage()
	if tokenUsage == nil {
		t.Fatalf("metadata carries no token usage: %v", metadata)
	}
	if tokenUsage.GetPromptTokens() != 100 || tokenUsage.GetCompletionTokens() != 200 || tokenUsage.GetTotalTokens() != 300 {
		t.Errorf("tokens = %+v, want the recorded totals", tokenUsage)
	}
	if got := tokenUsage.GetTotalTokensEstimatedCost(); got != 0.003 {
		t.Errorf("cost = %v, want the booked price", got)
	}
}

// tokenBilledTranslationPricing prices the translation role key per token, next
// to a character price a token-billed request must never be charged.
func tokenBilledTranslationPricing() map[string]insights.ModelPricing {
	return map[string]insights.ModelPricing{
		translateModelKey: {
			InputPricePerMillionTokens:       0.10,
			CachedInputPricePerMillionTokens: 0.025,
			OutputPricePerMillionTokens:      0.40,
			PricePerMillionCharacters:        10,
		},
		"default": {PricePerMillionCharacters: 10},
	}
}

// testTranslationUsage spends 750k uncached and 250k cached input tokens plus
// 100k output tokens.
func testTranslationUsage() *insights.TextTranslationUsage {
	return &insights.TextTranslationUsage{
		Model:             "gemini-3.1-flash-lite",
		InputTokens:       1000000,
		CachedInputTokens: 250000,
		OutputTokens:      100000,
	}
}

// A token-billed request is booked once, by its tokens, and its characters are
// kept as metrics without being charged a second time.
func TestBookChatTranslationUsageBooksTokensOnce(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	cfg := newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeTranslation,
		nil, tokenBilledTranslationPricing())

	BookChatTranslationUsage(ctx, cfg, store, "room-1", "user-1", 1200, testTranslationUsage(), testLogger())

	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	// 750k uncached input at 0.10, 250k cached at 0.025 and 100k output at 0.40.
	if got, want := liveCosts[insightsstore.LiveCostFieldChatTranslation], 0.12125; !floatEquals(got, want) {
		t.Errorf("live chat translation cost = %v, want the token price %v", got, want)
	}

	usageMap, err := store.GetChatTranslationRoomUsage(ctx, "room-1", false)
	if err != nil {
		t.Fatal(err)
	}
	if usageMap["user-1"] != 1200 || usageMap[insightsstore.TotalUsageField] != 1200 {
		t.Errorf("character metrics = %v, want the 1200 translated characters per user and in total", usageMap)
	}
	if usageMap[insightsstore.ChatTranslationUsageRequests] != 1 {
		t.Errorf("requests = %d, want 1", usageMap[insightsstore.ChatTranslationUsageRequests])
	}
	if usageMap[insightsstore.ChatTranslationUsageInputTokens] != 1000000 || usageMap[insightsstore.ChatTranslationUsageCachedInputTokens] != 250000 ||
		usageMap[insightsstore.ChatTranslationUsageOutputTokens] != 100000 {
		t.Errorf("token usage = %v, want the reported tokens", usageMap)
	}
	if usageMap[insightsstore.ChatTranslationUsageTokenPriced] != 1 {
		t.Error("the room must be marked token priced")
	}
	if usageMap[insightsstore.ChatTranslationUsagePromptCostMicros] != 81250 || usageMap[insightsstore.ChatTranslationUsageCompletionCostMicros] != 40000 {
		t.Errorf("stored cost = %v, want 81250 and 40000 micros", usageMap)
	}
}

// A provider without a usage report is billed per character, at the model it
// resolved through its role key.
func TestBookChatTranslationUsageChargesCharactersWithoutUsage(t *testing.T) {
	tests := []struct {
		name     string
		provider insights.ProviderType
		options  map[string]interface{}
		pricing  map[string]insights.ModelPricing
		want     float64
	}{
		{
			name:     "the role key prices the characters",
			provider: insights.ProviderAzure,
			pricing: map[string]insights.ModelPricing{
				translateModelKey: {PricePerMillionCharacters: 20},
				"default":         {PricePerMillionCharacters: 10},
			},
			want: 0.02,
		},
		{
			name:     "an unpriced service keeps the default rate",
			provider: insights.ProviderAzure,
			pricing:  map[string]insights.ModelPricing{"default": {PricePerMillionCharacters: 10}},
			want:     0.01,
		},
		{
			name:     "a text translation service prices its built-in model",
			provider: insights.ProviderOpenAI,
			pricing:  map[string]insights.ModelPricing{"gpt-5.4-mini": {PricePerMillionCharacters: 4}},
			want:     0.004,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			store := newLiveCostStore(t)
			ctx := context.Background()
			cfg := newProviderServicePricingConfig(tt.provider, insights.ServiceTypeTranslation,
				tt.options, tt.pricing)

			BookChatTranslationUsage(ctx, cfg, store, "room-1", "user-1", 1000, nil, testLogger())

			liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
			if err != nil {
				t.Fatal(err)
			}
			if got := liveCosts[insightsstore.LiveCostFieldChatTranslation]; !floatEquals(got, tt.want) {
				t.Errorf("live chat translation cost = %v, want the character price %v", got, tt.want)
			}

			usageMap, err := store.GetChatTranslationRoomUsage(ctx, "room-1", false)
			if err != nil {
				t.Fatal(err)
			}
			if usageMap[insightsstore.TotalUsageField] != 1000 {
				t.Errorf("total characters = %d, want 1000", usageMap[insightsstore.TotalUsageField])
			}
			if usageMap[insightsstore.ChatTranslationUsageTokenPriced] != 0 || usageMap[insightsstore.ChatTranslationUsageRequests] != 0 {
				t.Errorf("usage = %v, want no token record of a character-priced room", usageMap)
			}
		})
	}
}

// The token price resolves the role key first, then the concrete model, then the
// default, exactly like the character price of a legacy room.
func TestTextTranslationCostPricingPrecedence(t *testing.T) {
	usage := testTranslationUsage()
	rate := func(in float64) insights.ModelPricing {
		return insights.ModelPricing{InputPricePerMillionTokens: in}
	}

	tests := []struct {
		name     string
		provider insights.ProviderType
		options  map[string]interface{}
		pricing  map[string]insights.ModelPricing
		want     float64
	}{
		{
			name:     "the role key wins over the model and the default",
			provider: insights.ProviderGoogle,
			pricing: map[string]insights.ModelPricing{
				translateModelKey:       rate(1),
				"gemini-3.1-flash-lite": rate(2),
				"default":               rate(3),
			},
			want: 1,
		},
		{
			name:     "the model the request reported prices an unpriced role key",
			provider: insights.ProviderGoogle,
			pricing: map[string]insights.ModelPricing{
				"gemini-3.1-flash-lite": rate(2),
				"default":               rate(3),
			},
			want: 2,
		},
		{
			name:     "an unpriced model keeps the default rate",
			provider: insights.ProviderGoogle,
			pricing:  map[string]insights.ModelPricing{"default": rate(3)},
			want:     3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := newProviderServicePricingConfig(tt.provider, insights.ServiceTypeTranslation,
				tt.options, tt.pricing)
			promptCost, _ := textTranslationCost(cfg, insights.ServiceTypeTranslation, usage, testLogger())
			// Without a cached rate of its own, every input token pays the input
			// rate: a missing cached rate never implies a discount.
			if !floatEquals(promptCost, tt.want) {
				t.Errorf("prompt cost = %v, want %v", promptCost, tt.want)
			}
		})
	}
}

// warnRecorder keeps the warnings a test logger fires.
type warnRecorder struct {
	messages []string
}

func (r *warnRecorder) Levels() []logrus.Level { return []logrus.Level{logrus.WarnLevel} }

func (r *warnRecorder) Fire(entry *logrus.Entry) error {
	r.messages = append(r.messages, entry.Message)
	return nil
}

// A character-only price leaves the reported tokens uncharged and warns once per
// service and model, however many requests the room makes.
func TestTextTranslationCostWarnsOnceForCharacterOnlyPricing(t *testing.T) {
	recorder := &warnRecorder{}
	logger := logrus.New()
	logger.SetLevel(logrus.WarnLevel)
	logger.SetOutput(io.Discard)
	logger.AddHook(recorder)

	cfg := newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeTranslation,
		nil, map[string]insights.ModelPricing{"default": {PricePerMillionCharacters: 10}})
	// The warning is remembered for the whole process, so the model is unique to
	// this run and a repeated run is not the run that already warned.
	model := fmt.Sprintf("gemini-3.1-flash-lite-character-only-%d", time.Now().UnixNano())
	usage := &insights.TextTranslationUsage{Model: model, InputTokens: 1000, OutputTokens: 500}

	for i := 0; i < 2; i++ {
		promptCost, completionCost := textTranslationCost(cfg, insights.ServiceTypeTranslation, usage, logrus.NewEntry(logger))
		if promptCost != 0 || completionCost != 0 {
			t.Fatalf("request %d cost = %v/%v, want the zero cost of a character-only price", i+1, promptCost, completionCost)
		}
	}

	if len(recorder.messages) != 1 {
		t.Errorf("warnings = %v, want exactly one for model %q", recorder.messages, model)
	}
}

// The artifact of a token-billed room reports the tokens and the price the
// requests booked, while a character-priced room keeps its character usage.
func TestBuildChatTranslationUsageMetadata(t *testing.T) {
	t.Run("a token-billed room", func(t *testing.T) {
		store := newLiveCostStore(t)
		ctx := context.Background()
		cfg := newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeTranslation,
			nil, tokenBilledTranslationPricing())
		BookChatTranslationUsage(ctx, cfg, store, "room-1", "user-1", 1200, testTranslationUsage(), testLogger())

		liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
		if err != nil {
			t.Fatal(err)
		}
		usageMap, err := store.GetChatTranslationRoomUsage(ctx, "room-1", false)
		if err != nil {
			t.Fatal(err)
		}

		metadata, totalChars := BuildChatTranslationUsageMetadata(cfg, usageMap, testLogger())
		if totalChars != 1200 {
			t.Errorf("totalChars = %d, want the translated characters 1200", totalChars)
		}
		tokenUsage := metadata.GetTokenUsage()
		if tokenUsage == nil {
			t.Fatalf("metadata carries no token usage: %v", metadata)
		}
		if tokenUsage.GetPromptTokens() != 1000000 || tokenUsage.GetCompletionTokens() != 100000 ||
			tokenUsage.GetTotalTokens() != 1100000 {
			t.Errorf("tokens = (%d, %d, %d), want (1000000, 100000, 1100000)",
				tokenUsage.GetPromptTokens(), tokenUsage.GetCompletionTokens(), tokenUsage.GetTotalTokens())
		}
		if got := tokenUsage.GetPromptTokensEstimatedCost(); !floatEquals(got, 0.08125) {
			t.Errorf("prompt cost = %v, want 0.08125", got)
		}
		// The artifact must price what the live cost booked, never the characters.
		if got := tokenUsage.GetTotalTokensEstimatedCost(); !floatEquals(got, liveCosts[insightsstore.LiveCostFieldChatTranslation]) {
			t.Errorf("artifact cost = %v, want the live cost %v", got, liveCosts[insightsstore.LiveCostFieldChatTranslation])
		}
		if got := tokenUsage.GetBreakdown()["user-1"]; got != 1200 {
			t.Errorf("breakdown keeps the per-user characters, got %d", got)
		}
	})

	t.Run("a room mixing both billing modes", func(t *testing.T) {
		store := newLiveCostStore(t)
		ctx := context.Background()
		cfg := newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeTranslation,
			nil, tokenBilledTranslationPricing())
		// One request reports its tokens, the next one is billed per character.
		BookChatTranslationUsage(ctx, cfg, store, "room-1", "user-1", 1200, testTranslationUsage(), testLogger())
		BookChatTranslationUsage(ctx, cfg, store, "room-1", "user-1", 250000, nil, testLogger())

		liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
		if err != nil {
			t.Fatal(err)
		}
		// 750k uncached input at 0.10, 250k cached at 0.025 and 100k output at
		// 0.40, plus 250k characters at 10.00 per million.
		if got, want := liveCosts[insightsstore.LiveCostFieldChatTranslation], 0.12125+2.5; !floatEquals(got, want) {
			t.Errorf("live cost = %v, want the token and character price %v", got, want)
		}

		usageMap, err := store.GetChatTranslationRoomUsage(ctx, "room-1", false)
		if err != nil {
			t.Fatal(err)
		}
		metadata, totalChars := BuildChatTranslationUsageMetadata(cfg, usageMap, testLogger())
		if totalChars != 251200 {
			t.Errorf("totalChars = %d, want the translated characters 251200", totalChars)
		}
		tokenUsage := metadata.GetTokenUsage()
		if tokenUsage == nil {
			t.Fatalf("metadata carries no token usage: %v", metadata)
		}
		// The artifact reports both booked prices, so it matches the live cost.
		if got := tokenUsage.GetTotalTokensEstimatedCost(); !floatEquals(got, liveCosts[insightsstore.LiveCostFieldChatTranslation]) {
			t.Errorf("artifact cost = %v, want the live cost %v", got, liveCosts[insightsstore.LiveCostFieldChatTranslation])
		}
		// The token rates keep pricing the tokens only.
		if got := tokenUsage.GetPromptTokensEstimatedCost(); !floatEquals(got, 0.08125) {
			t.Errorf("prompt cost = %v, want the token-only 0.08125", got)
		}
		if got := tokenUsage.GetCompletionTokensEstimatedCost(); !floatEquals(got, 0.04) {
			t.Errorf("completion cost = %v, want the token-only 0.04", got)
		}
		if got := usageMap[insightsstore.ChatTranslationUsageCharacterCostMicros]; got != 2500000 {
			t.Errorf("booked character cost = %d micros, want 2500000", got)
		}
		if got := tokenUsage.GetBreakdown()[insightsstore.ChatTranslationUsageCharacterCostMicros]; got != 2500000 {
			t.Errorf("breakdown keeps the booked character cost, got %d", got)
		}
	})

	t.Run("a character-priced room", func(t *testing.T) {
		cfg := newProviderServicePricingConfig(insights.ProviderAzure, insights.ServiceTypeTranslation,
			nil, map[string]insights.ModelPricing{
				"default": {PricePerMillionCharacters: 10},
			})
		usageMap := map[string]int64{insightsstore.TotalUsageField: 2500000, "user-1": 2500000}

		metadata, totalChars := BuildChatTranslationUsageMetadata(cfg, usageMap, testLogger())
		if totalChars != 2500000 {
			t.Errorf("totalChars = %d, want 2500000", totalChars)
		}
		characterUsage := metadata.GetCharacterCountUsage()
		if characterUsage == nil {
			t.Fatalf("metadata carries no character usage: %v", metadata)
		}
		if got := characterUsage.GetTotalCharactersEstimatedCost(); !floatEquals(got, 25) {
			t.Errorf("cost = %v, want 25", got)
		}
	})

	t.Run("an old record keeps its character usage", func(t *testing.T) {
		cfg := newProviderServicePricingConfig(insights.ProviderAzure, insights.ServiceTypeTranslation,
			nil, map[string]insights.ModelPricing{
				"default": {PricePerMillionCharacters: 10},
			})
		// A record written before the token counters existed.
		usageMap := map[string]int64{insightsstore.TotalUsageField: 500, "user-1": 300, "user-2": 200}

		metadata, totalChars := BuildChatTranslationUsageMetadata(cfg, usageMap, testLogger())
		if totalChars != 500 {
			t.Errorf("totalChars = %d, want 500", totalChars)
		}
		if metadata.GetCharacterCountUsage() == nil {
			t.Fatalf("an old record must keep its character usage: %v", metadata)
		}
	})
}
