package insightsservice

import (
	"encoding/json"
	"math"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
)

// Cost diagnostics. Everything here only logs: per generation how much prompt
// the provider billed and what triggered it, and how large the static envelope
// and the injected notes are, because a live model resends its whole context
// on every generation.
//
// The per-generation, per-note and rolling-summary lines stay behind
// services.ai_agent.options cost_diag, because they are only wanted while a
// session is being audited. The session delta stays unconditional: it is the
// one line that says what a restart in the same room actually added on top of
// the earlier session.

// noteGenerationTrigger records what is about to make the model generate, so
// the usage report that follows can name it. A cause that arrives while another
// one is still waiting to be billed keeps that cause for the pending generation
// and names the following one instead. A newer cause replaces an older deferred
// one, so a single slot stays bounded and nothing queues up.
func (a *AIAgent) noteGenerationTrigger(trigger string) {
	a.triggerMu.Lock()
	if a.lastTrigger == "" {
		a.lastTrigger = trigger
	} else {
		a.deferredTrigger = trigger
	}
	a.triggerMu.Unlock()
}

// noteGenerationTriggerIfEmpty records the trigger only when none is pending, so
// a stream of speech transcripts cannot overwrite the explicit cause of a turn.
func (a *AIAgent) noteGenerationTriggerIfEmpty(trigger string) {
	a.triggerMu.Lock()
	if a.lastTrigger == "" {
		a.lastTrigger = trigger
	}
	a.triggerMu.Unlock()
}

// takeGenerationTrigger returns the trigger of the generation that just billed
// and clears it, so a stale trigger is reported as unknown. A deferred cause
// becomes the next generation's trigger once this one has consumed its own.
func (a *AIAgent) takeGenerationTrigger() string {
	a.triggerMu.Lock()
	defer a.triggerMu.Unlock()
	trigger := a.lastTrigger
	a.lastTrigger = a.deferredTrigger
	a.deferredTrigger = ""
	if trigger == "" {
		return "unknown"
	}
	return trigger
}

// logContextInjected reports the size of one note handed to the provider. Only
// the size reaches the log, never the note itself.
func (a *AIAgent) logContextInjected(source string, chars int, triggerResponse bool, imageBytes int) {
	if !a.costDiag {
		return
	}
	fields := logrus.Fields{
		"source":           sourceLabel(source),
		"chars":            chars,
		"trigger_response": triggerResponse,
	}
	if imageBytes > 0 {
		fields["image_bytes"] = imageBytes
	}
	a.logger.WithFields(fields).Debug("ai agent: context injected")
}

// logContextSkipped records a passive note the agent did not send, so the record shows the note was
// dropped deliberately instead of never arriving.
func (a *AIAgent) logContextSkipped(source, reason string) {
	if !a.costDiag {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"source": sourceLabel(source),
		"reason": reason,
	}).Debug("ai agent: context skipped")
}

// logToolResultCompacted reports the raw and provider-facing sizes of a capture
// result so live savings are measurable without logging the payload itself.
func (a *AIAgent) logToolResultCompacted(toolName string, rawChars, providerChars int, compacted bool) {
	if !a.costDiag {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"tool":           toolName,
		"raw_chars":      rawChars,
		"provider_chars": providerChars,
		"saved_chars":    rawChars - providerChars,
		"compacted":      compacted,
	}).Debug("ai agent: tool result compacted")
}

// cacheStaticEnvelope sizes the instruction and the provider-facing tool specs
// once, so every dial can report them.
func (a *AIAgent) cacheStaticEnvelope(opts *insights.RealtimeSessionOptions) {
	if opts == nil {
		return
	}
	a.envelopeInstructionChars = len(opts.SystemInstruction)
	a.envelopeToolsCount = len(opts.Tools)
	if decl, err := json.Marshal(opts.Tools); err == nil {
		a.envelopeToolsChars = len(decl)
	}
}

// logStaticEnvelope reports the envelope every generation resends, which the
// provider bills as prompt each time. Sizes only: the instruction and the tool
// schemas never reach the log.
//
// The char counts are exact, the token figures are rough chars/4 estimates and
// not provider measurements: the tokens a provider actually bills are the ones
// in the generation usage lines.
func (a *AIAgent) logStaticEnvelope() {
	if !a.costDiag {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"system_instruction_chars":          a.envelopeInstructionChars,
		"system_instruction_token_estimate": a.envelopeInstructionChars / 4,
		"tools_count":                       a.envelopeToolsCount,
		"tools_decl_chars":                  a.envelopeToolsChars,
		"tools_decl_token_estimate":         a.envelopeToolsChars / 4,
	}).Debug("ai agent: static envelope")
}

// logGenerationUsage reports one billed generation. Providers report usage once
// per generation (Gemini on the message that closes it), so one line stands for
// one prompt the provider charged for. It carries the counters the provider
// actually reported, so a generation can be audited against the invoice.
func (a *AIAgent) logGenerationUsage(ev insights.RealtimeEvent, cumulativePrompt uint32) {
	// A provider also reports audio duration without tokens; that bills no prompt.
	if ev.InputTokens == 0 && ev.OutputTokens == 0 && ev.DelegationInputTokens == 0 && ev.DelegationOutputTokens == 0 {
		return
	}
	// The attribution belongs to the billed generation, so it is consumed even
	// when the diagnostic line itself is switched off.
	trigger := a.takeGenerationTrigger()
	turn := a.generationTurn()
	a.markUsageTurnBilled(turn)
	if !a.costDiag {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"generation":                   a.usageSeq.Add(1),
		"turn":                         turn,
		"elapsed_sec":                  int(time.Since(a.startedAt).Seconds()),
		"trigger":                      trigger,
		"prompt_tokens":                ev.InputTokens,
		"text_prompt_tokens":           ev.TextInputTokens,
		"audio_prompt_tokens":          ev.AudioInputTokens,
		"image_prompt_tokens":          ev.ImageInputTokens,
		"tool_use_prompt_tokens":       ev.ToolUsePromptTokens,
		"cached_tokens":                ev.CachedInputTokens,
		"cached_text_prompt_tokens":    ev.CachedTextInputTokens,
		"cached_audio_prompt_tokens":   ev.CachedAudioInputTokens,
		"cached_image_prompt_tokens":   ev.CachedImageInputTokens,
		"cache_write_prompt_tokens":    ev.CacheWriteInputTokens,
		"completion_tokens":            ev.OutputTokens,
		"text_completion_tokens":       ev.TextOutputTokens,
		"audio_completion_tokens":      ev.AudioOutputTokens,
		"thinking_tokens":              ev.ThinkingOutputTokens,
		"delegation_prompt_tokens":     ev.DelegationInputTokens,
		"delegation_completion_tokens": ev.DelegationOutputTokens,
		"cumulative_prompt_tokens":     cumulativePrompt,
	}).Debug("ai agent: generation usage")
}

// generationTurn returns the 1-based turn the generation being logged belongs
// to. The counter is advanced on the provider activity that opens a turn and on
// TurnComplete, so a usage report that follows a same-message TurnComplete still
// names the turn it closed while a provider that reports usage first names the
// open turn.
func (a *AIAgent) generationTurn() uint64 {
	if turn := a.usageTurn.Load(); turn > 0 {
		return turn
	}
	return 1
}

// markUsageTurnBilled records that the turn already has its usage billed.
func (a *AIAgent) markUsageTurnBilled(turn uint64) {
	for {
		old := a.lastBilledTurn.Load()
		if old >= turn || a.lastBilledTurn.CompareAndSwap(old, turn) {
			return
		}
	}
}

// logRollingSummaryUsage reports the tokens one rolling summary call spent. It is
// a background text call, so it never appears as a generation and stays behind
// cost_diag with the other per-call diagnostics.
func (a *AIAgent) logRollingSummaryUsage(promptTokens, completionTokens uint32) {
	if !a.costDiag {
		return
	}
	if promptTokens == 0 && completionTokens == 0 {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
	}).Debug("ai agent: rolling summary usage")
}

// logSessionDelta reports what this session added on top of the usage the room
// already carried. A restart in the same room inherits the earlier session's
// counters, so the cumulative "session usage" line repeats them; this line is
// the one that says what the session actually spent. It reports zeroes only for
// a session that billed nothing at all: a live session normally bills at least
// its resume turn.
func (a *AIAgent) logSessionDelta() {
	snapshot := a.TelemetrySnapshot("")
	delta := sessionUsageDelta(&snapshot, &a.usageBaseline)

	var tokenCost, avatarCost float64
	if a.estimateCost != nil {
		// Priced through the same estimate the session uses, so the delta is
		// what the existing pricing makes of exactly these counters.
		tokenCost, avatarCost = a.estimateCost(&delta)
	}

	a.logger.WithFields(logrus.Fields{
		"resumed":                a.resuming,
		"durationMs":             time.Since(a.startedAt).Milliseconds(),
		"inputTokens":            delta.InputTokens,
		"outputTokens":           delta.OutputTokens,
		"cachedInputTokens":      delta.CachedInputTokens,
		"textInputTokens":        delta.TextInputTokens,
		"audioInputTokens":       delta.AudioInputTokens,
		"imageInputTokens":       delta.ImageInputTokens,
		"cachedTextInputTokens":  delta.CachedTextInputTokens,
		"cachedAudioInputTokens": delta.CachedAudioInputTokens,
		"cachedImageInputTokens": delta.CachedImageInputTokens,
		"textOutputTokens":       delta.TextOutputTokens,
		"audioOutputTokens":      delta.AudioOutputTokens,
		"thinkingOutputTokens":   delta.ThinkingOutputTokens,
		"cacheWriteInputTokens":  delta.CacheWriteInputTokens,
		"delegationInputTokens":  delta.DelegationInputTokens,
		"delegationOutputTokens": delta.DelegationOutputTokens,
		"summaryInputTokens":     delta.SummaryInputTokens,
		"summaryOutputTokens":    delta.SummaryOutputTokens,
		"speechEvalInputTokens":  delta.SpeechEvalInputTokens,
		"speechEvalOutputTokens": delta.SpeechEvalOutputTokens,
		"visionInputTokens":      delta.VisionInputTokens,
		"visionOutputTokens":     delta.VisionOutputTokens,
		"audioMillis":            delta.AudioMillis,
		"avatarMillis":           delta.AvatarMillis,
		"estimatedTokenCost":     roundUsageCost(tokenCost),
		"estimatedAvatarCost":    roundUsageCost(avatarCost),
		"estimatedTotalCost":     roundUsageCost(tokenCost + avatarCost),
	}).Info("ai agent: session delta")
}

// sessionUsageDelta returns the usage one session added on top of the counters
// it inherited. The provider names the pricing reads ride along, so the delta
// prices exactly like the session it came from.
func sessionUsageDelta(current, baseline *insightsstore.AIAgentSessionTelemetry) insightsstore.AIAgentSessionTelemetry {
	if current == nil {
		return insightsstore.AIAgentSessionTelemetry{}
	}
	var base insightsstore.AIAgentSessionTelemetry
	if baseline != nil {
		base = *baseline
	}

	return insightsstore.AIAgentSessionTelemetry{
		SessionID:                            current.SessionID,
		CustomProvider:                       current.CustomProvider,
		AvatarProvider:                       current.AvatarProvider,
		CustomAvatarProvider:                 current.CustomAvatarProvider,
		TurnsCount:                           max(current.TurnsCount-base.TurnsCount, 0),
		InputTokens:                          subUsage(current.InputTokens, base.InputTokens),
		OutputTokens:                         subUsage(current.OutputTokens, base.OutputTokens),
		CachedInputTokens:                    subUsage(current.CachedInputTokens, base.CachedInputTokens),
		TextInputTokens:                      subUsage(current.TextInputTokens, base.TextInputTokens),
		AudioInputTokens:                     subUsage(current.AudioInputTokens, base.AudioInputTokens),
		ImageInputTokens:                     subUsage(current.ImageInputTokens, base.ImageInputTokens),
		CachedTextInputTokens:                subUsage(current.CachedTextInputTokens, base.CachedTextInputTokens),
		CachedAudioInputTokens:               subUsage(current.CachedAudioInputTokens, base.CachedAudioInputTokens),
		CachedImageInputTokens:               subUsage(current.CachedImageInputTokens, base.CachedImageInputTokens),
		TextOutputTokens:                     subUsage(current.TextOutputTokens, base.TextOutputTokens),
		AudioOutputTokens:                    subUsage(current.AudioOutputTokens, base.AudioOutputTokens),
		ThinkingOutputTokens:                 subUsage(current.ThinkingOutputTokens, base.ThinkingOutputTokens),
		CacheWriteInputTokens:                subUsage(current.CacheWriteInputTokens, base.CacheWriteInputTokens),
		CacheWriteTextInputTokens:            subUsage(current.CacheWriteTextInputTokens, base.CacheWriteTextInputTokens),
		CacheWriteAudioInputTokens:           subUsage(current.CacheWriteAudioInputTokens, base.CacheWriteAudioInputTokens),
		CacheWriteImageInputTokens:           subUsage(current.CacheWriteImageInputTokens, base.CacheWriteImageInputTokens),
		DelegationInputTokens:                subUsage(current.DelegationInputTokens, base.DelegationInputTokens),
		DelegationOutputTokens:               subUsage(current.DelegationOutputTokens, base.DelegationOutputTokens),
		DelegationCachedInputTokens:          subUsage(current.DelegationCachedInputTokens, base.DelegationCachedInputTokens),
		DelegationCacheWriteInputTokens:      subUsage(current.DelegationCacheWriteInputTokens, base.DelegationCacheWriteInputTokens),
		DelegationTextInputTokens:            subUsage(current.DelegationTextInputTokens, base.DelegationTextInputTokens),
		DelegationAudioInputTokens:           subUsage(current.DelegationAudioInputTokens, base.DelegationAudioInputTokens),
		DelegationImageInputTokens:           subUsage(current.DelegationImageInputTokens, base.DelegationImageInputTokens),
		DelegationCachedTextInputTokens:      subUsage(current.DelegationCachedTextInputTokens, base.DelegationCachedTextInputTokens),
		DelegationCachedAudioInputTokens:     subUsage(current.DelegationCachedAudioInputTokens, base.DelegationCachedAudioInputTokens),
		DelegationCachedImageInputTokens:     subUsage(current.DelegationCachedImageInputTokens, base.DelegationCachedImageInputTokens),
		DelegationCacheWriteTextInputTokens:  subUsage(current.DelegationCacheWriteTextInputTokens, base.DelegationCacheWriteTextInputTokens),
		DelegationCacheWriteAudioInputTokens: subUsage(current.DelegationCacheWriteAudioInputTokens, base.DelegationCacheWriteAudioInputTokens),
		DelegationCacheWriteImageInputTokens: subUsage(current.DelegationCacheWriteImageInputTokens, base.DelegationCacheWriteImageInputTokens),
		DelegationTextOutputTokens:           subUsage(current.DelegationTextOutputTokens, base.DelegationTextOutputTokens),
		DelegationAudioOutputTokens:          subUsage(current.DelegationAudioOutputTokens, base.DelegationAudioOutputTokens),
		DelegationThinkingOutputTokens:       subUsage(current.DelegationThinkingOutputTokens, base.DelegationThinkingOutputTokens),
		AudioMillis:                          subUsage(current.AudioMillis, base.AudioMillis),
		SummaryInputTokens:                   subUsage(current.SummaryInputTokens, base.SummaryInputTokens),
		SummaryOutputTokens:                  subUsage(current.SummaryOutputTokens, base.SummaryOutputTokens),
		SpeechEvalInputTokens:                subUsage(current.SpeechEvalInputTokens, base.SpeechEvalInputTokens),
		SpeechEvalOutputTokens:               subUsage(current.SpeechEvalOutputTokens, base.SpeechEvalOutputTokens),
		SpeechEvalAudioInputTokens:           subUsage(current.SpeechEvalAudioInputTokens, base.SpeechEvalAudioInputTokens),
		SpeechEvalCachedInputTokens:          subUsage(current.SpeechEvalCachedInputTokens, base.SpeechEvalCachedInputTokens),
		SpeechEvalCachedAudioInputTokens:     subUsage(current.SpeechEvalCachedAudioInputTokens, base.SpeechEvalCachedAudioInputTokens),
		SpeechEvalCacheWriteInputTokens:      subUsage(current.SpeechEvalCacheWriteInputTokens, base.SpeechEvalCacheWriteInputTokens),
		SpeechEvalThinkingOutputTokens:       subUsage(current.SpeechEvalThinkingOutputTokens, base.SpeechEvalThinkingOutputTokens),
		SpeechEvalAudioMillis:                subUsage(current.SpeechEvalAudioMillis, base.SpeechEvalAudioMillis),
		VisionInputTokens:                    subUsage(current.VisionInputTokens, base.VisionInputTokens),
		VisionOutputTokens:                   subUsage(current.VisionOutputTokens, base.VisionOutputTokens),
		AvatarMillis:                         subUsage(current.AvatarMillis, base.AvatarMillis),
	}
}

// subUsage returns how much of a cumulative counter a session added. A stored
// baseline never exceeds the current value, but a provider that resets a
// counter must not turn into a negative delta.
func subUsage(current, base uint64) uint64 {
	if current < base {
		return 0
	}
	return current - base
}

// roundUsageCost keeps a logged cost readable instead of showing float noise.
func roundUsageCost(cost float64) float64 {
	return math.Round(cost*1e6) / 1e6
}

// sourceLabel keeps the source field of the cost logs non-empty.
func sourceLabel(source string) string {
	if source == "" {
		return "context"
	}
	return source
}
