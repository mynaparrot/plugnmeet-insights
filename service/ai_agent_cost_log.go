package insightsservice

import (
	"encoding/json"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/mynaparrot/plugnmeet-insights"
)

// Cost diagnostics. Everything here only logs: per generation how much prompt
// the provider billed and what triggered it, and how large the static envelope
// and the injected notes are, because a live model resends its whole context
// on every generation.

// noteGenerationTrigger records what is about to make the model generate, so
// the usage report that follows can name it.
func (a *AIAgent) noteGenerationTrigger(trigger string) {
	a.triggerMu.Lock()
	a.lastTrigger = trigger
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
// and clears it, so a stale trigger is reported as unknown.
func (a *AIAgent) takeGenerationTrigger() string {
	a.triggerMu.Lock()
	defer a.triggerMu.Unlock()
	trigger := a.lastTrigger
	a.lastTrigger = ""
	if trigger == "" {
		return "unknown"
	}
	return trigger
}

// logContextInjected reports the size of one note handed to the provider.
func (a *AIAgent) logContextInjected(source string, chars int, triggerResponse bool, imageBytes int) {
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
	a.logger.WithFields(logrus.Fields{
		"source": sourceLabel(source),
		"reason": reason,
	}).Debug("ai agent: context skipped")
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
// provider bills as prompt each time.
func (a *AIAgent) logStaticEnvelope() {
	a.logger.WithFields(logrus.Fields{
		"system_instruction_chars":  a.envelopeInstructionChars,
		"system_instruction_tokens": a.envelopeInstructionChars / 4,
		"tools_count":               a.envelopeToolsCount,
		"tools_decl_chars":          a.envelopeToolsChars,
		"tools_decl_tokens":         a.envelopeToolsChars / 4,
	}).Debug("ai agent: static envelope")
}

// logGenerationUsage reports one billed generation. Providers report usage once
// per generation (Gemini on the message that closes it), so one line stands for
// one prompt the provider charged for.
func (a *AIAgent) logGenerationUsage(ev insights.RealtimeEvent, cumulativePrompt uint32) {
	// A provider also reports audio duration without tokens; that bills no prompt.
	if ev.InputTokens == 0 && ev.OutputTokens == 0 && ev.DelegationInputTokens == 0 && ev.DelegationOutputTokens == 0 {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"generation":                   a.usageSeq.Add(1),
		"elapsed_sec":                  int(time.Since(a.startedAt).Seconds()),
		"trigger":                      a.takeGenerationTrigger(),
		"prompt_tokens":                ev.InputTokens,
		"text_prompt_tokens":           ev.TextInputTokens,
		"audio_prompt_tokens":          ev.AudioInputTokens,
		"image_prompt_tokens":          ev.ImageInputTokens,
		"tool_use_prompt_tokens":       ev.ToolUsePromptTokens,
		"cached_tokens":                ev.CachedInputTokens,
		"completion_tokens":            ev.OutputTokens,
		"thinking_tokens":              ev.ThinkingOutputTokens,
		"delegation_prompt_tokens":     ev.DelegationInputTokens,
		"delegation_completion_tokens": ev.DelegationOutputTokens,
		"cumulative_prompt_tokens":     cumulativePrompt,
	}).Debug("ai agent: generation usage")
}

// logRollingSummaryUsage reports the tokens one rolling summary call spent. It is
// a background text call, so it never appears as a generation.
func (a *AIAgent) logRollingSummaryUsage(promptTokens, completionTokens uint32) {
	if promptTokens == 0 && completionTokens == 0 {
		return
	}
	a.logger.WithFields(logrus.Fields{
		"prompt_tokens":     promptTokens,
		"completion_tokens": completionTokens,
	}).Debug("ai agent: rolling summary usage")
}

// sourceLabel keeps the source field of the cost logs non-empty.
func sourceLabel(source string) string {
	if source == "" {
		return "context"
	}
	return source
}
