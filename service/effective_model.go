package insightsservice

import (
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/providers/deepgram"
	"github.com/mynaparrot/plugnmeet-insights/providers/google"
	"github.com/mynaparrot/plugnmeet-insights/providers/openai"
)

// EffectiveModel returns the model a role of a service actually runs: the
// configured role option, else the built-in model of the provider. A provider or
// role without a built-in model returns "default", so only the role or the
// default price applies. The live roles of an AI agent always resolve through the
// provider, which may ignore their option at execution.
func EffectiveModel(insightsCfg *insights.InsightsConfig, serviceType insights.ServiceType, roleKey string) string {
	_, service, err := insightsCfg.GetProviderAccountForService(serviceType)
	if err != nil || service == nil {
		return "default"
	}
	// OpenAI transcribes with realtime_transcription_model alone, so the generic
	// "model" pricing role must not name a model the provider never runs.
	if service.Provider == insights.ProviderOpenAI && serviceType == insights.ServiceTypeTranscription && roleKey == transcriptionModelKey {
		return openai.ResolveRealtimeTranscriptionModel(service)
	}
	// The live roles resolve through the provider instead of their own option: a
	// provider that ignores an option at execution must not be priced by it.
	if serviceType == insights.ServiceTypeAIAgent && (roleKey == aiAgentRealtimePricingKey || roleKey == aiAgentLivePricingKey) {
		if model := builtInModel(insightsCfg, service, serviceType, roleKey); model != "" {
			return model
		}
		return "default"
	}
	if model := insights.ResolveOptionDefault(service.GetOptionsString(roleKey, ""), ""); model != "" {
		return model
	}
	if model := builtInModel(insightsCfg, service, serviceType, roleKey); model != "" {
		return model
	}

	return "default"
}

// builtInModel is the model a provider runs for a role when the role option is
// blank or "default", "" when the provider has none.
func builtInModel(insightsCfg *insights.InsightsConfig, service *insights.ServiceConfig, serviceType insights.ServiceType, roleKey string) string {
	switch service.Provider {
	case insights.ProviderGoogle:
		switch serviceType {
		case insights.ServiceTypeTranscription:
			return google.ResolveTranscriptionModel(service)
		case insights.ServiceTypeTranslation:
			return google.ResolveTranslateModel(service)
		case insights.ServiceTypeSpeechSynthesis:
			return google.ResolveTTSModel(service)
		case insights.ServiceTypeAITextChat, insights.ServiceTypeMeetingSummarizing:
			return google.DefaultChatModel
		case insights.ServiceTypeAIAgent:
			switch roleKey {
			case aiAgentRealtimePricingKey, aiAgentLivePricingKey:
				return google.ResolveLiveModel(service)
			case aiAgentSummarizePricingKey:
				return google.DefaultChatModel
			case aiAgentSpeechEvalPricingKey:
				return google.DefaultSpeechEvalModel
			}
		}
	case insights.ProviderDeepgram:
		if serviceType != insights.ServiceTypeAIAgent {
			break
		}
		switch roleKey {
		case aiAgentRealtimePricingKey, aiAgentLivePricingKey:
			return deepgram.ResolveAgentModel(service)
		case aiAgentSummarizePricingKey:
			_, _, model, err := ResolveAIAgentSummaryTarget(insightsCfg, nil, service, service.GetOptionsString("summarize_model", ""))
			if err != nil {
				return ""
			}
			return model
		}
	case insights.ProviderOpenAI:
		switch serviceType {
		case insights.ServiceTypeTranscription:
			return openai.ResolveRealtimeTranscriptionModel(service)
		case insights.ServiceTypeTranslation:
			return openai.ResolveTranslateModel(service)
		case insights.ServiceTypeSpeechSynthesis:
			return openai.ResolveSynthesisModel(service)
		case insights.ServiceTypeAITextChat, insights.ServiceTypeMeetingSummarizing:
			if roleKey == meetingSummaryModelKey {
				return openai.DefaultSummarizeModel
			}
			return openai.DefaultChatModel
		case insights.ServiceTypeAIAgent:
			switch roleKey {
			case aiAgentRealtimePricingKey, aiAgentLivePricingKey:
				return openai.ResolveRealtimeModel(service)
			case aiAgentSummarizePricingKey:
				return openai.DefaultSummarizeModel
			case aiAgentSpeechEvalPricingKey:
				return openai.DefaultSpeechEvalModel
			}
		}
	}

	return ""
}

// AIAgentSummaryDefaultModel returns the built-in summary model of a provider,
// "" when it has none.
func AIAgentSummaryDefaultModel(provider insights.ProviderType) string {
	switch provider {
	case insights.ProviderGoogle:
		return google.DefaultChatModel
	case insights.ProviderOpenAI:
		return openai.DefaultSummarizeModel
	}
	return ""
}
