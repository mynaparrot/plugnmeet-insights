package insightsservice

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
)

// meetingSummaryModelKey is the role key of the meeting summary pricing.
const meetingSummaryModelKey = "summarize_model"

// transcriptionModelKey is the role key of the transcription and the
// speech-synthesis pricing: both run one model for the whole service.
const transcriptionModelKey = "model"

// translateModelKey is the role key of the text translation pricing: chat
// translation and the inline translation of a transcript both run a text model.
const translateModelKey = "translate_model"

// warnedTranslationPricing holds the service and model pairs already reported as
// uncharged, so a room that translates on every turn warns once per process.
var warnedTranslationPricing sync.Map

// BuildAITextChatUsageMetadata prices the usage of one ai_text_chat task type ("chat" or "summarize").
// The metadata is nil when that task recorded no usage.
func BuildAITextChatUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, taskType insights.AITaskType, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalTokens int64) {
	totalTokens = usageMap[fmt.Sprintf(insightsstore.AiTextChatTotalTokenFields, taskType)]
	if totalTokens <= 0 {
		return nil, 0
	}

	promptTokens := uint32(usageMap[fmt.Sprintf(insightsstore.AiTextChatTotalPromptTokenFields, taskType)])
	completionTokens := uint32(usageMap[fmt.Sprintf(insightsstore.AiTextChatTotalCompletionTokenFields, taskType)])

	// The role key prices the task type, the model that runs narrows it, "default" is the fallback.
	roleKey := fmt.Sprintf("%s_model", taskType)
	modelName := EffectiveModel(insightsCfg, insights.ServiceTypeAITextChat, roleKey)

	var promptCost, completionCost, totalCost float64
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeAITextChat, roleKey, modelName)
	if err == nil {
		promptCost = (float64(promptTokens) / 1000000) * pricing.InputPricePerMillionTokens
		completionCost = (float64(completionTokens) / 1000000) * pricing.OutputPricePerMillionTokens
		totalCost = promptCost + completionCost
	} else {
		log.WithError(err).Warnf("could not calculate cost for ai_text_chat %s, model %q", roleKey, modelName)
	}

	breakdown := make(map[string]int64)
	for k, v := range usageMap {
		if strings.Contains(k, string(taskType)) {
			breakdown[k] = v
		}
	}

	return &plugnmeet.RoomArtifactMetadata{
		UsageDetails: &plugnmeet.RoomArtifactMetadata_TokenUsage{
			TokenUsage: &plugnmeet.RoomArtifactTokenUsage{
				PromptTokens:                  promptTokens,
				CompletionTokens:              completionTokens,
				TotalTokens:                   uint32(totalTokens),
				Breakdown:                     breakdown,
				PromptTokensEstimatedCost:     roundAndPointer(promptCost, 6),
				CompletionTokensEstimatedCost: roundAndPointer(completionCost, 6),
				TotalTokensEstimatedCost:      roundAndPointer(totalCost, 6),
			},
		},
	}, totalTokens
}

// BuildChatTranslationUsageMetadata prices the chat translation of a room: the
// token usage its requests booked, or the characters of a character-priced one.
func BuildChatTranslationUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalChars int64) {
	totalChars, _ = usageMap[insightsstore.TotalUsageField]

	// A token-priced room carries the usage and the price its requests booked, so
	// the artifact matches the live cost without pricing the characters again.
	if tokenUsage := chatTranslationTokenUsage(usageMap); tokenUsage != nil {
		return &plugnmeet.RoomArtifactMetadata{
			UsageDetails: &plugnmeet.RoomArtifactMetadata_TokenUsage{
				TokenUsage: tokenUsage,
			},
		}, totalChars
	}

	var cost float64
	modelName := EffectiveModel(insightsCfg, insights.ServiceTypeTranslation, translateModelKey)
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeTranslation, translateModelKey, modelName)
	if err == nil {
		// price is per million characters
		cost = (float64(totalChars) / 1000000) * pricing.PricePerMillionCharacters
	} else {
		log.WithError(err).Warnf("could not calculate cost for translation, model %q", modelName)
	}

	return &plugnmeet.RoomArtifactMetadata{
		UsageDetails: &plugnmeet.RoomArtifactMetadata_CharacterCountUsage{
			CharacterCountUsage: &plugnmeet.RoomArtifactCharacterCountUsage{
				TotalCharacters:              uint32(totalChars),
				Breakdown:                    usageMap,
				TotalCharactersEstimatedCost: roundAndPointer(cost, 6),
			},
		},
	}, totalChars
}

// chatTranslationTokenUsage reads the token usage and the booked price of the
// chat translation requests of a room, nil when it bills per character only. The
// character-billed requests of a mixed room add their booked price to the total
// only, while the prompt and completion costs stay token-only.
func chatTranslationTokenUsage(usageMap map[string]int64) *plugnmeet.RoomArtifactTokenUsage {
	// A token-priced room keeps its token usage even when no request reported
	// one; a token-billed request is never also charged per character, while
	// mixed character costs are tracked separately. A room of the old records
	// has neither the marker nor a request counter.
	if usageMap[insightsstore.ChatTranslationUsageTokenPriced] <= 0 && usageMap[insightsstore.ChatTranslationUsageRequests] <= 0 {
		return nil
	}

	promptTokens := usageMap[insightsstore.ChatTranslationUsageInputTokens]
	completionTokens := usageMap[insightsstore.ChatTranslationUsageOutputTokens]
	promptCost := float64(usageMap[insightsstore.ChatTranslationUsagePromptCostMicros]) / 1000000
	completionCost := float64(usageMap[insightsstore.ChatTranslationUsageCompletionCostMicros]) / 1000000
	// The character-billed requests of a mixed room booked their own price.
	characterCost := float64(usageMap[insightsstore.ChatTranslationUsageCharacterCostMicros]) / 1000000

	return &plugnmeet.RoomArtifactTokenUsage{
		PromptTokens:                  clampToUint32(uint64(max(promptTokens, 0))),
		CompletionTokens:              clampToUint32(uint64(max(completionTokens, 0))),
		TotalTokens:                   clampToUint32(uint64(max(promptTokens+completionTokens, 0))),
		Breakdown:                     usageMap,
		PromptTokensEstimatedCost:     roundAndPointer(promptCost, 6),
		CompletionTokensEstimatedCost: roundAndPointer(completionCost, 6),
		TotalTokensEstimatedCost:      roundAndPointer(promptCost+completionCost+characterCost, 6),
	}
}

// BuildSynthesizedSpeechUsageMetadata prices the synthesized speech of a room: the token usage of its Realtime requests,
// or the characters of a character-priced one.
func BuildSynthesizedSpeechUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalChars int64) {
	totalChars, _ = usageMap[insightsstore.TotalUsageField]

	// A Realtime room carries the usage and the price its requests booked, so the
	// artifact matches the live cost without pricing the characters again.
	if tokenUsage := synthesizedSpeechTokenUsage(usageMap); tokenUsage != nil {
		return &plugnmeet.RoomArtifactMetadata{
			UsageDetails: &plugnmeet.RoomArtifactMetadata_TokenUsage{
				TokenUsage: tokenUsage,
			},
		}, totalChars
	}

	var cost float64
	modelName := EffectiveModel(insightsCfg, insights.ServiceTypeSpeechSynthesis, transcriptionModelKey)
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeSpeechSynthesis, transcriptionModelKey, modelName)
	if err == nil {
		// price is per million characters
		cost = (float64(totalChars) / 1000000) * pricing.PricePerMillionCharacters
	} else {
		log.WithError(err).Warnf("could not calculate cost for speech-synthesis, model %q", modelName)
	}

	return &plugnmeet.RoomArtifactMetadata{
		UsageDetails: &plugnmeet.RoomArtifactMetadata_CharacterCountUsage{
			CharacterCountUsage: &plugnmeet.RoomArtifactCharacterCountUsage{
				TotalCharacters:              uint32(totalChars),
				Breakdown:                    usageMap,
				TotalCharactersEstimatedCost: roundAndPointer(cost, 6),
			},
		},
	}, totalChars
}

// synthesizedSpeechTokenUsage reads the token usage and the booked price of the
// Realtime synthesis requests of a room, nil when it bills per character.
func synthesizedSpeechTokenUsage(usageMap map[string]int64) *plugnmeet.RoomArtifactTokenUsage {
	// A token-priced room keeps its token usage even when no request reported
	// one; a token-billed request is never also charged per character, while
	// mixed character costs are tracked separately. A room of the old records
	// has the request counter only, a character-priced room neither.
	if usageMap[insightsstore.TTSUsageRealtimeTokenPriced] <= 0 && usageMap[insightsstore.TTSUsageRealtimeRequests] <= 0 {
		return nil
	}

	promptTokens := usageMap[insightsstore.TTSUsageRealtimeInputTokens]
	completionTokens := usageMap[insightsstore.TTSUsageRealtimeTextOutputTokens] +
		usageMap[insightsstore.TTSUsageRealtimeAudioOutputTokens]
	promptCost := float64(usageMap[insightsstore.TTSUsageRealtimePromptCostMicros]) / 1000000
	completionCost := float64(usageMap[insightsstore.TTSUsageRealtimeCompletionCostMicros]) / 1000000

	return &plugnmeet.RoomArtifactTokenUsage{
		PromptTokens:                  clampToUint32(uint64(max(promptTokens, 0))),
		CompletionTokens:              clampToUint32(uint64(max(completionTokens, 0))),
		TotalTokens:                   clampToUint32(uint64(max(promptTokens+completionTokens, 0))),
		Breakdown:                     usageMap,
		PromptTokensEstimatedCost:     roundAndPointer(promptCost, 6),
		CompletionTokensEstimatedCost: roundAndPointer(completionCost, 6),
		TotalTokensEstimatedCost:      roundAndPointer(promptCost+completionCost, 6),
	}
}

// synthesizedSpeechCost prices one Realtime synthesis request with the token
// rates of its model, per modality. A Realtime request is never billed per
// character, so a config that prices characters only charges nothing.
func synthesizedSpeechCost(insightsCfg *insights.InsightsConfig, usage *insights.SynthesizedSpeechUsage, log *logrus.Entry) (promptCost, completionCost float64) {
	if usage == nil {
		return 0, 0
	}

	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeSpeechSynthesis, transcriptionModelKey, usage.Model)
	if err != nil {
		// The synthesis task reported a pricing problem once when it started.
		log.WithError(err).Debugf("could not calculate the cost for speech-synthesis model %q", usage.Model)
		return 0, 0
	}

	rates, ok := resolveAIAgentRates(pricing)
	if !ok {
		// Realtime usage never uses character pricing, so a pricing without a
		// token rate charges nothing. The synthesis task reported it once when it
		// started, so a request stays silent.
		return 0, 0
	}

	counts := aiAgentTokenCounts{
		input:       uint64(usage.InputTokens),
		output:      uint64(usage.TextOutputTokens) + uint64(usage.AudioOutputTokens),
		cachedInput: uint64(usage.CachedInputTokens),
		audioOutput: uint64(usage.AudioOutputTokens),
	}.clamped()
	return rates.cost(counts.modalities())
}

// warnSynthesisTokenPricing reports, once per synthesis task, that the pricing of
// the effective model has no token rate. Realtime usage never uses character
// pricing, so such a model is charged nothing; the requests themselves stay
// silent about it.
func warnSynthesisTokenPricing(insightsCfg *insights.InsightsConfig, model string, log *logrus.Entry) {
	if log == nil {
		log = logrus.NewEntry(logrus.StandardLogger())
	}

	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeSpeechSynthesis, transcriptionModelKey, model)
	if err != nil {
		log.WithError(err).Warnf("could not price speech-synthesis model %q; its Realtime token usage is not charged", model)
		return
	}
	if _, ok := resolveAIAgentRates(pricing); !ok {
		log.Warnf("the speech-synthesis pricing of model %q configures no token rate; its Realtime token usage is not charged (character prices do not apply)", model)
	}
}

// bookRealtimeSynthesisUsage books the usage of one completed Realtime synthesis
// request exactly once: its live cost and the usage its artifact prices.
func bookRealtimeSynthesisUsage(ctx context.Context, store *insightsstore.Store, insightsCfg *insights.InsightsConfig, roomId string, usage *insights.SynthesizedSpeechUsage, log *logrus.Entry) {
	if store == nil || usage == nil {
		return
	}
	if log == nil {
		log = logrus.NewEntry(logrus.StandardLogger())
	}

	promptCost, completionCost := synthesizedSpeechCost(insightsCfg, usage, log)
	promptCost, completionCost = roundCost(promptCost), roundCost(completionCost)

	if err := store.AddTTSServiceTokenUsage(ctx, roomId, insightsstore.TTSServiceTokenUsage{
		InputTokens:       int64(usage.InputTokens),
		CachedInputTokens: int64(usage.CachedInputTokens),
		TextOutputTokens:  int64(usage.TextOutputTokens),
		AudioOutputTokens: int64(usage.AudioOutputTokens),
		PromptCost:        promptCost,
		CompletionCost:    completionCost,
	}); err != nil {
		log.WithError(err).Error("failed to update the TTS token usage")
	}

	if total := promptCost + completionCost; total > 0 {
		if err := store.IncrInsightsLiveCost(ctx, roomId, insightsstore.LiveCostFieldTTS, total); err != nil {
			log.WithError(err).Error("failed to update TTS live cost")
		}
	}
}

// roundCost keeps a booked price at the precision the artifacts report.
func roundCost(cost float64) float64 {
	return math.Round(cost*1000000) / 1000000
}

// textTranslationCost prices one translation request with the token rates of its
// service: the translate role key, then the model the request reported, then the
// default price. A request of a service with character prices only is charged
// nothing, because a token is never billed per character; it is warned about
// once instead.
func textTranslationCost(insightsCfg *insights.InsightsConfig, serviceType insights.ServiceType, usage *insights.TextTranslationUsage, log *logrus.Entry) (promptCost, completionCost float64) {
	if insightsCfg == nil || usage == nil || usage.Total() == 0 {
		return 0, 0
	}

	// The usage is stored and the artifact reports what was booked, so an
	// unpriced service charges nothing; the room is warned about it once.
	model := strings.TrimSpace(usage.Model)
	pricing, err := insightsCfg.GetServiceModelPricing(serviceType, translateModelKey, model)
	if err != nil {
		warnTranslationTokenPricingOnce(serviceType, model, log, err)
		return 0, 0
	}
	rates, ok := resolveAIAgentRates(pricing)
	if !ok {
		warnTranslationTokenPricingOnce(serviceType, model, log, nil)
		return 0, 0
	}

	// The prompt counts the cached input too: those tokens are billed at the
	// cached rate when it is configured, at the normal input rate otherwise.
	counts := aiAgentTokenCounts{
		input:       uint64(usage.InputTokens),
		output:      uint64(usage.OutputTokens),
		cachedInput: uint64(usage.CachedInputTokens),
	}.clamped()
	return rates.cost(counts.modalities())
}

// warnTranslationTokenPricingOnce reports that the reported translation tokens
// are not charged, once per service and model for the whole process: a room that
// translates on every turn warns once, while its later requests stay quiet. The
// cost of the requests themselves stays zero.
func warnTranslationTokenPricingOnce(serviceType insights.ServiceType, model string, log *logrus.Entry, cause error) {
	if _, warned := warnedTranslationPricing.LoadOrStore(string(serviceType)+"|"+model, struct{}{}); warned {
		return
	}
	if log == nil {
		log = logrus.NewEntry(logrus.StandardLogger())
	}

	if cause != nil {
		log.WithError(cause).Warnf("could not price the %s translation usage of model %q; its token usage is not charged", serviceType, model)
		return
	}
	log.Warnf("the %s pricing of model %q configures no token rate; its translation token usage is not charged (character prices do not apply)", serviceType, model)
}

// BookChatTranslationUsage books one chat translation request exactly once: the
// translated characters of the room and of the user, always, plus the token
// usage and its live cost when the provider reported one. A token-billed request
// is never charged per character as well.
func BookChatTranslationUsage(ctx context.Context, insightsCfg *insights.InsightsConfig, store *insightsstore.Store, roomId, userId string, charCount int, usage *insights.TextTranslationUsage, log *logrus.Entry) {
	if store == nil {
		return
	}
	if log == nil {
		log = logrus.NewEntry(logrus.StandardLogger())
	}

	// The character metrics stay the source of truth of a room's translation
	// volume, whatever the request was billed by. A request without a usage
	// report is charged per character, and that price is booked next to them so
	// the artifact of a room mixing both billing modes reports it.
	charCost := chatTranslationCharacterCost(insightsCfg, charCount, usage != nil)
	if err := store.UpdateChatTranslationUsageAndCost(ctx, roomId, userId, charCount, charCost); err != nil {
		log.WithError(err).Error("failed to update chat translation usage")
	}

	if usage != nil {
		bookChatTranslationTokenUsage(ctx, insightsCfg, store, roomId, usage, log)
		return
	}

	if charCost <= 0 {
		return
	}
	if err := store.IncrInsightsLiveCost(ctx, roomId, insightsstore.LiveCostFieldChatTranslation, charCost); err != nil {
		log.WithError(err).Error("failed to update chat translation live cost")
	}
}

// chatTranslationCharacterCost prices the characters of a request that reported
// no usage, at the model it resolved: the role key first, then the effective
// model, then the default. A token-billed or empty request charges nothing per
// character.
func chatTranslationCharacterCost(insightsCfg *insights.InsightsConfig, charCount int, tokenBilled bool) float64 {
	if tokenBilled || charCount <= 0 {
		return 0
	}
	modelName := EffectiveModel(insightsCfg, insights.ServiceTypeTranslation, translateModelKey)
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeTranslation, translateModelKey, modelName)
	if err != nil || pricing.PricePerMillionCharacters <= 0 {
		return 0
	}
	return (float64(charCount) / 1000000) * pricing.PricePerMillionCharacters
}

// bookChatTranslationTokenUsage books the token usage of one translation request:
// its stored usage and its live cost.
func bookChatTranslationTokenUsage(ctx context.Context, insightsCfg *insights.InsightsConfig, store *insightsstore.Store, roomId string, usage *insights.TextTranslationUsage, log *logrus.Entry) {
	promptCost, completionCost := textTranslationCost(insightsCfg, insights.ServiceTypeTranslation, usage, log)
	promptCost, completionCost = roundCost(promptCost), roundCost(completionCost)

	if err := store.AddChatTranslationTokenUsage(ctx, roomId, insightsstore.ChatTranslationTokenUsage{
		InputTokens:       int64(usage.InputTokens),
		CachedInputTokens: int64(usage.CachedInputTokens),
		OutputTokens:      int64(usage.OutputTokens),
		PromptCost:        promptCost,
		CompletionCost:    completionCost,
	}); err != nil {
		log.WithError(err).Error("failed to update the chat translation token usage")
	}

	if total := promptCost + completionCost; total > 0 {
		if err := store.IncrInsightsLiveCost(ctx, roomId, insightsstore.LiveCostFieldChatTranslation, total); err != nil {
			log.WithError(err).Error("failed to update chat translation live cost")
		}
	}
}

// transcriptionTranslationCost reads the price the inline translation of a
// transcript booked, so the transcription artifact adds it to the duration cost.
func transcriptionTranslationCost(usageMap map[string]int64) float64 {
	promptCost := float64(usageMap[insightsstore.TranscriptionUsageTranslationPromptCostMicros]) / 1000000
	completionCost := float64(usageMap[insightsstore.TranscriptionUsageTranslationCompletionCostMicros]) / 1000000
	return promptCost + completionCost
}

// BuildSpeechTranscriptionUsageMetadata prices the transcribed seconds of a room
// plus the inline translation of its transcripts, and links the usage to the VTT
// file artifact.
func BuildSpeechTranscriptionUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, fileArtifactId *string, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalSec int64) {
	totalSec, _ = usageMap[insightsstore.TotalUsageField]

	var cost float64
	modelName := EffectiveModel(insightsCfg, insights.ServiceTypeTranscription, transcriptionModelKey)
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeTranscription, transcriptionModelKey, modelName)
	if err == nil {
		// Convert the hourly price to a per-second price first for a clean calculation.
		pricePerSecond := pricing.PricePerHour / 3600
		cost = float64(totalSec) * pricePerSecond
	} else {
		log.WithError(err).Warnf("could not calculate cost for transcription, model %q", modelName)
	}
	// The inline translations booked their own price, which the live cost already
	// carries: the artifact adds it to the duration cost instead of pricing the
	// translated characters again.
	cost += transcriptionTranslationCost(usageMap)

	return &plugnmeet.RoomArtifactMetadata{
		UsageDetails: &plugnmeet.RoomArtifactMetadata_DurationUsage{
			DurationUsage: &plugnmeet.RoomArtifactDurationUsage{
				DurationSec:              uint32(totalSec),
				Breakdown:                usageMap,
				DurationSecEstimatedCost: roundAndPointer(cost, 6),
			},
		},
		// Link this usage artifact back to the file artifact.
		ReferenceArtifactId: fileArtifactId,
	}, totalSec
}

// BuildMeetingSummaryUsageMetadata prices the tokens the summarization spent and
// links the usage to the summary file artifact.
func BuildMeetingSummaryUsageMetadata(insightsCfg *insights.InsightsConfig, promptTokens, completionTokens, totalTokens uint32, providerJobId, providerFileName string, fileArtifactId *string, log *logrus.Entry) *plugnmeet.RoomArtifactMetadata {
	var promptCost, completionCost, totalCost float64
	// A blank or "default" model option runs on the provider's built-in model,
	// so its pricing must be looked up with that model too.
	modelName := EffectiveModel(insightsCfg, insights.ServiceTypeMeetingSummarizing, meetingSummaryModelKey)
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeMeetingSummarizing, meetingSummaryModelKey, modelName)
	if err == nil {
		promptCost = (float64(promptTokens) / 1000000) * pricing.InputPricePerMillionTokens
		completionCost = (float64(completionTokens) / 1000000) * pricing.OutputPricePerMillionTokens
		totalCost = promptCost + completionCost
	} else {
		log.WithError(err).Warnf("could not calculate cost for meeting_summarizing %s, model %q", meetingSummaryModelKey, modelName)
	}

	return &plugnmeet.RoomArtifactMetadata{
		ProviderJobInfo: &plugnmeet.RoomArtifactProviderJobInfo{
			JobId:    providerJobId,
			FileName: providerFileName,
		},
		UsageDetails: &plugnmeet.RoomArtifactMetadata_TokenUsage{
			TokenUsage: &plugnmeet.RoomArtifactTokenUsage{
				PromptTokens:                  promptTokens,
				CompletionTokens:              completionTokens,
				TotalTokens:                   totalTokens,
				PromptTokensEstimatedCost:     roundAndPointer(promptCost, 6),
				CompletionTokensEstimatedCost: roundAndPointer(completionCost, 6),
				TotalTokensEstimatedCost:      roundAndPointer(totalCost, 6),
			},
		},
		// Link this usage artifact back to the file artifact.
		ReferenceArtifactId: fileArtifactId,
	}
}

// FormatTranscriptionVTT renders the stored transcription chunks of a room as a
// WebVTT document, "" when no chunk could be rendered.
func FormatTranscriptionVTT(roomId string, chunks map[string]string) string {
	// Sort keys chronologically.
	keys := make([]string, 0, len(chunks))
	for k := range chunks {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		// Convert string keys to int64 for proper numerical comparison.
		ts1, err1 := strconv.ParseInt(keys[i], 10, 64)
		ts2, err2 := strconv.ParseInt(keys[j], 10, 64)
		// If there's a parsing error, treat the key as "less" to avoid panics,
		// though in practice, these keys should always be valid timestamps.
		if err1 != nil || err2 != nil {
			return keys[i] < keys[j]
		}
		return ts1 < ts2
	})

	var fileContent strings.Builder
	fileContent.WriteString("WEBVTT\n\n")
	fileContent.WriteString(fmt.Sprintf("NOTE Transcription for meeting: %s\n\n", roomId))

	var firstTimestamp int64 = -1
	var previousEndTime time.Duration
	var cue int

	for _, key := range keys {
		var chunk insightsstore.TranscriptionChunk
		if err := json.Unmarshal([]byte(chunks[key]), &chunk); err != nil {
			continue // Skip corrupted data
		}

		ts, _ := strconv.ParseInt(key, 10, 64)
		if firstTimestamp == -1 {
			firstTimestamp = ts
		}

		elapsedTime := time.Duration(ts - firstTimestamp)
		var startTime time.Duration
		if cue > 0 {
			startTime = previousEndTime
		}

		fileContent.WriteString(fmt.Sprintf("%d\n", cue+1))
		fileContent.WriteString(fmt.Sprintf("%s --> %s\n", formatVTTTimestamp(startTime), formatVTTTimestamp(elapsedTime)))
		fileContent.WriteString(fmt.Sprintf("<v %s>%s\n\n", chunk.Name, chunk.Text))

		previousEndTime = elapsedTime
		cue++
	}

	if cue == 0 {
		return ""
	}
	return fileContent.String()
}

// formatVTTTimestamp converts a duration into the required HH:MM:SS.mmm format.
func formatVTTTimestamp(d time.Duration) string {
	totalSeconds := int(d.Seconds())
	hours := totalSeconds / 3600
	minutes := (totalSeconds % 3600) / 60
	seconds := totalSeconds % 60
	milliseconds := int(d.Milliseconds() % 1000)
	return fmt.Sprintf("%02d:%02d:%02d.%03d", hours, minutes, seconds, milliseconds)
}
