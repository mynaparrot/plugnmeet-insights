package insightsservice

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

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
