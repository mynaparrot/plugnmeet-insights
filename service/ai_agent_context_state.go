package insightsservice

import (
	"strings"
	"time"

	"github.com/sirupsen/logrus"

	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
)

const (
	// sessionStateAnchorLeadTokens sends the anchor this many tokens before the
	// provider's compression trigger, so it lands among the newest turns.
	sessionStateAnchorLeadTokens = 6000
	// sessionStateCompressionDropTokens is the prompt drop that marks a compression.
	sessionStateCompressionDropTokens = 3000
	// sessionStateCompressionTriggerMargin bounds how far below the trigger the
	// previous prompt may have been and still count as a compression.
	sessionStateCompressionTriggerMargin = 10000
	// sessionStatePayloadCharsPerToken conservatively estimates how many tokens
	// a provider-facing payload adds to the next prompt (chars/4).
	sessionStatePayloadCharsPerToken = 4
	// sessionStateImageRiskTokens bounds the prompt cost a delivered image adds.
	sessionStateImageRiskTokens = 512
	// sessionStateMinRiskyPayloadChars and sessionStateMinRiskyPayloadImageBytes
	// keep small results and early context from earning a fresh anchor.
	sessionStateMinRiskyPayloadChars      = 1024
	sessionStateMinRiskyPayloadImageBytes = 4096
	// sessionStatePrePayloadMinTokenGrowth bounds repeated pre-payload anchors:
	// the prompt must grow this much between two risky payloads.
	sessionStatePrePayloadMinTokenGrowth = 1000
)

// maybeInjectSessionState sends the passive session state anchor shortly before
// Gemini Live compresses its sliding context window, and again right after a
// detected compression, so the agent keeps its place instead of greeting again.
// The pre-compression and post-compression dedup are separate: a repair anchor
// never suppresses the next pre-compression anchor. The anchor is passive: it
// never asks for a response and never calls a model.
func (a *AIAgent) maybeInjectSessionState(promptTokens uint32) {
	trigger := a.contextCompressionTrigger
	if trigger <= 0 || promptTokens == 0 {
		return
	}
	active := !a.paused.Load() && !a.stopping.Load() && a.currentSession() != nil

	a.contextStateMu.Lock()
	previous, hadPrevious := a.lastPromptTokens, a.lastPromptTokensSet
	a.lastPromptTokens = promptTokens
	a.lastPromptTokensSet = true
	a.promptReportSeq++
	reportSeq := a.promptReportSeq
	compressed := hadPrevious &&
		int64(previous) >= trigger-sessionStateCompressionTriggerMargin &&
		int64(previous)-int64(promptTokens) >= sessionStateCompressionDropTokens
	if compressed {
		// A compression rewrote the window, so the next pre-compression and
		// pre-payload anchor may send again.
		a.preAnchorSent = false
		a.prePayloadAnchorSet = false
		a.prePayloadAnchorSeq = 0
		a.prePayloadAnchorTokens = 0
	}
	nearTrigger := int64(promptTokens) >= trigger-sessionStateAnchorLeadTokens
	sendPre := nearTrigger && !a.preAnchorSent
	shouldSend := active && (compressed || sendPre)
	claimedPre := false
	if shouldSend && sendPre {
		a.preAnchorSent = true
		claimedPre = true
	}
	a.contextStateMu.Unlock()

	if compressed {
		a.logger.WithFields(logrus.Fields{
			"prompt_tokens_before": previous,
			"prompt_tokens_after":  promptTokens,
		}).Debug("ai agent: context compression detected")
	}
	if !shouldSend {
		return
	}

	anchor := a.buildSessionStateAnchor()
	if anchor == "" {
		// Nothing to carry yet: leave the slot open so a later generation with
		// real state can still send it.
		if claimedPre {
			a.releasePreAnchorClaim(reportSeq)
		}
		return
	}
	if err := a.SendContext(anchor, sessionStateAnchorSource); err != nil {
		a.logger.WithError(err).Debug("ai agent: failed to inject the session state anchor")
		if claimedPre {
			a.releasePreAnchorClaim(reportSeq)
		}
	}
}

// maybeInjectPrePayloadSessionState puts a fresh passive anchor immediately
// before a large capture/tool result (and its image) when its estimated prompt
// cost could move the latest known prompt into the compression band. It uses
// existing session state only and never triggers a model generation.
func (a *AIAgent) maybeInjectPrePayloadSessionState(payloadChars, imageBytes int) {
	trigger := a.contextCompressionTrigger
	if trigger <= 0 {
		return
	}
	if payloadChars < 0 {
		payloadChars = 0
	}
	if imageBytes < 0 {
		imageBytes = 0
	}
	if payloadChars < sessionStateMinRiskyPayloadChars && imageBytes < sessionStateMinRiskyPayloadImageBytes {
		return
	}
	payloadTokens := int64((payloadChars + sessionStatePayloadCharsPerToken - 1) / sessionStatePayloadCharsPerToken)
	if imageBytes > 0 {
		payloadTokens += sessionStateImageRiskTokens
	}
	if payloadTokens <= 0 || a.paused.Load() || a.stopping.Load() || a.currentSession() == nil {
		return
	}
	reportSeq, ok := a.claimPrePayloadAnchor(trigger, payloadTokens)
	if !ok {
		return
	}

	anchor := a.buildSessionStateAnchor()
	if anchor == "" {
		a.releasePrePayloadClaim(reportSeq)
		return
	}
	if err := a.SendContext(anchor, sessionStateAnchorSource); err != nil {
		a.logger.WithError(err).Debug("ai agent: failed to inject the pre-payload session state anchor")
		a.releasePrePayloadClaim(reportSeq)
	}
}

// claimPrePayloadAnchor reserves the pre-payload anchor slot when the projected
// prompt is in the trigger band and the payload is not a duplicate of the same
// usage/generation. It returns the usage report sequence of the claim so a
// failed send can release only its own reservation.
func (a *AIAgent) claimPrePayloadAnchor(trigger, payloadTokens int64) (uint64, bool) {
	a.contextStateMu.Lock()
	defer a.contextStateMu.Unlock()
	if !a.lastPromptTokensSet || a.lastPromptTokens == 0 {
		return 0, false
	}
	projected := int64(a.lastPromptTokens) + payloadTokens
	if projected < trigger-sessionStateAnchorLeadTokens {
		return 0, false
	}
	if a.prePayloadAnchorSet {
		if a.promptReportSeq <= a.prePayloadAnchorSeq {
			return 0, false
		}
		if int64(a.lastPromptTokens) < int64(a.prePayloadAnchorTokens)+sessionStatePrePayloadMinTokenGrowth {
			return 0, false
		}
	}
	a.prePayloadAnchorSet = true
	a.prePayloadAnchorSeq = a.promptReportSeq
	a.prePayloadAnchorTokens = a.lastPromptTokens
	return a.promptReportSeq, true
}

// releasePreAnchorClaim frees a pre-compression claim whose send failed, so a
// later generation can retry the anchor.
func (a *AIAgent) releasePreAnchorClaim(reportSeq uint64) {
	a.contextStateMu.Lock()
	if a.promptReportSeq == reportSeq {
		a.preAnchorSent = false
	}
	a.contextStateMu.Unlock()
}

// releasePrePayloadClaim frees a pre-payload claim whose send failed, so a
// later payload can retry the anchor.
func (a *AIAgent) releasePrePayloadClaim(reportSeq uint64) {
	a.contextStateMu.Lock()
	if a.prePayloadAnchorSet && a.prePayloadAnchorSeq == reportSeq {
		a.prePayloadAnchorSet = false
		a.prePayloadAnchorSeq = 0
		a.prePayloadAnchorTokens = 0
	}
	a.contextStateMu.Unlock()
}

// resetSessionStateAnchor clears the anchor bookkeeping when a new provider
// session replaces the old one, so the old prompt baseline cannot look like a
// compression drop and the new session can send its own anchors.
func (a *AIAgent) resetSessionStateAnchor() {
	a.contextStateMu.Lock()
	a.lastPromptTokens = 0
	a.lastPromptTokensSet = false
	a.promptReportSeq = 0
	a.preAnchorSent = false
	a.prePayloadAnchorSet = false
	a.prePayloadAnchorSeq = 0
	a.prePayloadAnchorTokens = 0
	a.contextStateMu.Unlock()
}

// buildSessionStateAnchor renders the anchor from the rolling summary, the
// recent unsummarized turns, the current topic/activity and the active workspace
// item. It only reads state that already exists in the session.
func (a *AIAgent) buildSessionStateAnchor() string {
	a.stateMu.Lock()
	rollingSummary := a.state.rollingSummary
	transcript := append([]insightsstore.AISessionTranscriptTurn(nil), a.state.transcript...)
	unsummarized := a.state.totalTranscriptTurns - a.state.summarizedTurns
	a.stateMu.Unlock()
	if unsummarized < 0 {
		unsummarized = 0
	}

	a.waitClock.mu.Lock()
	activeItem := a.waitClock.activeTaskText
	activityKind := a.currentActivityKindLocked()
	a.waitClock.mu.Unlock()

	return BuildSessionStateAnchor(
		int(time.Since(a.startedAt).Minutes()),
		rollingSummary,
		transcript,
		unsummarized,
		a.boundary.Topic,
		activityKind,
		activeItem,
	)
}

// currentActivityKindLocked names the current activity from the wait clock
// state. The caller must hold waitClock.mu.
func (a *AIAgent) currentActivityKindLocked() string {
	wc := &a.waitClock
	switch {
	case wc.participantEdited:
		return "participant workspace edit waiting for review"
	case wc.quizOpen:
		return "quiz or poll open"
	case wc.workspaceUnlocked:
		return "participant exercise on the shared workspace"
	case strings.TrimSpace(wc.reason) != "":
		return wc.reason
	default:
		return ""
	}
}
