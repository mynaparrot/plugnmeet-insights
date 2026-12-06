package insightsservice

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/providers/google"
	"github.com/mynaparrot/plugnmeet-insights/providers/openai"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
)

// meetingSummaryModelKey is the role key of the meeting summary pricing.
const meetingSummaryModelKey = "summarize_model"

// meetingSummaryDefaultModel is the model a provider summarizes with when
// summarize_model is blank or "default", so a config that prices only that model
// still prices the summary.
func meetingSummaryDefaultModel(provider insights.ProviderType) string {
	switch provider {
	case insights.ProviderGoogle:
		return google.DefaultChatModel
	case insights.ProviderOpenAI:
		return openai.DefaultSummarizeModel
	}
	return ""
}

// BuildAITextChatUsageMetadata prices the usage of one ai_text_chat task type ("chat" or "summarize").
// The metadata is nil when that task recorded no usage.
func BuildAITextChatUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, taskType insights.AITaskType, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalTokens int64) {
	totalTokens = usageMap[fmt.Sprintf(insightsstore.AiTextChatTotalTokenFields, taskType)]
	if totalTokens <= 0 {
		return nil, 0
	}

	promptTokens := uint32(usageMap[fmt.Sprintf(insightsstore.AiTextChatTotalPromptTokenFields, taskType)])
	completionTokens := uint32(usageMap[fmt.Sprintf(insightsstore.AiTextChatTotalCompletionTokenFields, taskType)])

	// The role key prices the task type, the model option narrows it, "default" is the fallback.
	roleKey := fmt.Sprintf("%s_model", taskType)
	modelName := ""
	if _, service, err := insightsCfg.GetProviderAccountForService(insights.ServiceTypeAITextChat); err != nil {
		log.WithError(err).Debug("could not get service config for ai_text_chat")
	} else {
		modelName = strings.TrimSpace(service.GetOptionsString(roleKey, ""))
	}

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

// BuildChatTranslationUsageMetadata prices the translated characters of a room.
func BuildChatTranslationUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalChars int64) {
	totalChars, _ = usageMap[insightsstore.TotalUsageField]

	var cost float64
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeTranslation, "default")
	if err == nil {
		// price is per million characters
		cost = (float64(totalChars) / 1000000) * pricing.PricePerMillionCharacters
	} else {
		log.WithError(err).Warn("could not calculate cost for translation")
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
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeSpeechSynthesis, "default")
	if err == nil {
		// price is per million characters
		cost = (float64(totalChars) / 1000000) * pricing.PricePerMillionCharacters
	} else {
		log.WithError(err).Warn("could not calculate cost for speech-synthesis")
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
	// one, so its characters are never charged. A room of the old records has
	// the request counter only, a character-priced room neither.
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

	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeSpeechSynthesis, usage.Model)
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

	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeSpeechSynthesis, model)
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

// BuildSpeechTranscriptionUsageMetadata prices the transcribed seconds of a room
// and links the usage to the VTT file artifact.
func BuildSpeechTranscriptionUsageMetadata(insightsCfg *insights.InsightsConfig, usageMap map[string]int64, fileArtifactId *string, log *logrus.Entry) (metadata *plugnmeet.RoomArtifactMetadata, totalSec int64) {
	totalSec, _ = usageMap[insightsstore.TotalUsageField]

	var cost float64
	pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeTranscription, "default")
	if err == nil {
		// Convert the hourly price to a per-second price first for a clean calculation.
		pricePerSecond := pricing.PricePerHour / 3600
		cost = float64(totalSec) * pricePerSecond
	} else {
		log.WithError(err).Warn("could not calculate cost for transcription")
	}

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
	_, service, err := insightsCfg.GetProviderAccountForService(insights.ServiceTypeMeetingSummarizing)
	if err != nil {
		log.WithError(err).Error("could not get service config for meeting_summarizing")
	} else {
		// A blank or "default" model option runs on the provider's built-in model,
		// so its pricing must be looked up with that model too.
		modelName := insights.ResolveOptionDefault(service.GetOptionsString(meetingSummaryModelKey, ""), meetingSummaryDefaultModel(service.Provider))
		pricing, err := insightsCfg.GetServiceModelPricing(insights.ServiceTypeMeetingSummarizing, meetingSummaryModelKey, modelName)
		if err == nil {
			promptCost = (float64(promptTokens) / 1000000) * pricing.InputPricePerMillionTokens
			completionCost = (float64(completionTokens) / 1000000) * pricing.OutputPricePerMillionTokens
			totalCost = promptCost + completionCost
		} else {
			log.WithError(err).Warnf("could not calculate cost for meeting_summarizing %s, model %q", meetingSummaryModelKey, modelName)
		}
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
