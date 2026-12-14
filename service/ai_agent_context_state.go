package insightsservice

import (
	"time"

	"github.com/sirupsen/logrus"

	"github.com/mynaparrot/plugnmeet-insights"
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
)

// maybeInjectSessionState sends the passive session state anchor shortly before
// the sliding context window compresses, and again right after a detected
// compression, so the agent keeps its place instead of greeting again.
func (a *AIAgent) maybeInjectSessionState(promptTokens uint32) {
	trigger := a.contextCompressionTrigger
	if a.providerType != insights.ProviderGoogle || trigger <= 0 || promptTokens == 0 {
		return
	}
	active := !a.paused.Load() && !a.stopping.Load() && a.currentSession() != nil

	a.contextStateMu.Lock()
	previous, hadPrevious := a.lastPromptTokens, a.lastPromptTokensSet
	a.lastPromptTokens = promptTokens
	a.lastPromptTokensSet = true
	compressed := hadPrevious &&
		int64(previous) >= trigger-sessionStateCompressionTriggerMargin &&
		int64(previous)-int64(promptTokens) >= sessionStateCompressionDropTokens
	if compressed {
		a.sessionStateAnchorSent = false
	}
	nearTrigger := int64(promptTokens) >= trigger-sessionStateAnchorLeadTokens
	shouldSend := (compressed || nearTrigger) && !a.sessionStateAnchorSent
	if shouldSend && active {
		a.sessionStateAnchorSent = true
	}
	a.contextStateMu.Unlock()

	if compressed {
		a.logger.WithFields(logrus.Fields{
			"prompt_tokens_before": previous,
			"prompt_tokens_after":  promptTokens,
		}).Debug("ai agent: context compression detected")
	}
	if !shouldSend || !active {
		return
	}
	if err := a.SendContext(a.buildSessionStateAnchor(), sessionStateAnchorSource); err != nil {
		a.logger.WithError(err).Debug("ai agent: failed to inject the session state anchor")
	}
}

// buildSessionStateAnchor renders the anchor from the rolling summary, the
// recent turns and the item currently in front of the participant.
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
	a.waitClock.mu.Unlock()

	return BuildSessionStateAnchor(
		int(time.Since(a.startedAt).Minutes()),
		rollingSummary,
		transcript,
		unsummarized,
		a.boundary.Topic,
		activeItem,
	)
}
