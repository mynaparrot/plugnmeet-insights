package insightsservice

import (
	"fmt"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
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
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metadata := BuildMeetingSummaryUsageMetadata(newSummaryPricingConfig(tt.options, tt.pricing),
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
