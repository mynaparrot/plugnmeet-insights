package insightsservice

import (
	"strings"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/providers/fake"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
)

func sessionStateAnchors(env *agentTestEnv) []fake.ContextText {
	var out []fake.ContextText
	for _, injected := range env.session.Contexts() {
		if strings.Contains(injected.Text, "[SYSTEM CONTEXT — session_state]") {
			out = append(out, injected)
		}
	}
	return out
}

func seedSessionStateSummary(env *agentTestEnv) {
	env.agent.stateMu.Lock()
	env.agent.state.rollingSummary = "the learner practised adding fractions"
	env.agent.state.transcript = []insightsstore.AISessionTranscriptTurn{
		{Role: "agent", Text: "one of four equal parts"},
		{Role: "participant", Text: "what is a quarter"},
	}
	env.agent.state.summarizedTurns = 1
	env.agent.state.totalTranscriptTurns = 2
	env.agent.stateMu.Unlock()
}

func pushGenerationUsage(env *agentTestEnv, promptTokens uint32) {
	env.agent.recordUsage(insights.RealtimeEvent{
		Type:         insights.RealtimeEventUsage,
		InputTokens:  promptTokens,
		OutputTokens: 100,
	})
}

func newGoogleAgentTestEnv(t *testing.T, modify func(*aiAgentCoreArgs)) *agentTestEnv {
	t.Helper()
	return newAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.ProviderType = insights.ProviderGoogle
		if modify != nil {
			modify(args)
		}
	})
}

func TestAIAgentSessionStateAnchorSentOnceNearTrigger(t *testing.T) {
	env := newGoogleAgentTestEnv(t, nil)
	seedSessionStateSummary(env)

	pushGenerationUsage(env, 39000)

	anchors := sessionStateAnchors(env)
	if len(anchors) != 1 {
		t.Fatalf("session state anchors = %d, want 1", len(anchors))
	}
	text := anchors[0].Text
	if !strings.Contains(text, "Do not greet") {
		t.Errorf("anchor must carry the no-greeting line: %q", text)
	}
	if !strings.Contains(text, "the learner practised adding fractions") {
		t.Errorf("anchor must carry the rolling summary: %q", text)
	}
	if !strings.Contains(text, "participant: what is a quarter") {
		t.Errorf("anchor must carry the participant's last request: %q", text)
	}
	if anchors[0].TriggerResponse {
		t.Error("the session state anchor must be passive")
	}

	// A second near-trigger generation must not send another anchor.
	pushGenerationUsage(env, 39500)
	if got := len(sessionStateAnchors(env)); got != 1 {
		t.Fatalf("session state anchors = %d, want 1", got)
	}
}

func TestAIAgentSessionStateAnchorNotSentBelowThreshold(t *testing.T) {
	env := newGoogleAgentTestEnv(t, nil)

	pushGenerationUsage(env, 30000)
	pushGenerationUsage(env, 25000) // drop, but the previous usage was below the trigger margin
	pushGenerationUsage(env, 37999) // still below the trigger lead

	if got := len(sessionStateAnchors(env)); got != 0 {
		t.Fatalf("session state anchors = %d, want 0", got)
	}
}

func TestAIAgentSessionStateAnchorResentAfterCompression(t *testing.T) {
	env := newGoogleAgentTestEnv(t, nil)
	seedSessionStateSummary(env)

	pushGenerationUsage(env, 39000)
	pushGenerationUsage(env, 40000)
	if got := len(sessionStateAnchors(env)); got != 1 {
		t.Fatalf("session state anchors = %d, want 1 before compression", got)
	}

	// The sliding window compressed the prompt: the fallback sends it again.
	pushGenerationUsage(env, 30000)
	anchors := sessionStateAnchors(env)
	if len(anchors) != 2 {
		t.Fatalf("session state anchors = %d, want 2 after compression", len(anchors))
	}
	if !strings.Contains(anchors[1].Text, "Do not greet") {
		t.Errorf("fallback anchor must carry the no-greeting line: %q", anchors[1].Text)
	}

	// Only one fallback per detected compression.
	pushGenerationUsage(env, 31000)
	if got := len(sessionStateAnchors(env)); got != 2 {
		t.Fatalf("session state anchors = %d, want 2", got)
	}
}

func TestAIAgentSessionStateAnchorRespectsCustomTrigger(t *testing.T) {
	env := newGoogleAgentTestEnv(t, func(args *aiAgentCoreArgs) {
		args.SessionOptions = &insights.RealtimeSessionOptions{
			ContextTriggerTokens: 60000,
			ContextTargetTokens:  40000,
		}
	})

	pushGenerationUsage(env, 39000)
	if got := len(sessionStateAnchors(env)); got != 0 {
		t.Fatalf("session state anchors = %d, want 0 below the custom trigger lead", got)
	}

	pushGenerationUsage(env, 55000)
	if got := len(sessionStateAnchors(env)); got != 1 {
		t.Fatalf("session state anchors = %d, want 1 near the custom trigger", got)
	}
}

func TestAIAgentSessionStateAnchorSkippedWhenPaused(t *testing.T) {
	env := newGoogleAgentTestEnv(t, nil)

	if err := env.agent.Pause(); err != nil {
		t.Fatalf("Pause: %v", err)
	}
	pushGenerationUsage(env, 40000)
	if got := len(sessionStateAnchors(env)); got != 0 {
		t.Fatalf("session state anchors = %d, want 0 while paused", got)
	}

	if err := env.agent.Resume(); err != nil {
		t.Fatalf("Resume: %v", err)
	}
	pushGenerationUsage(env, 40000)
	if got := len(sessionStateAnchors(env)); got != 1 {
		t.Fatalf("session state anchors = %d, want 1 once resumed", got)
	}
}

func TestAIAgentSessionStateAnchorSkippedWithoutSession(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.ProviderType = insights.ProviderGoogle
	})
	env.agent.sessionMu.Lock()
	env.agent.session = nil
	env.agent.sessionMu.Unlock()

	pushGenerationUsage(env, 40000)
	if got := len(sessionStateAnchors(env)); got != 0 {
		t.Fatalf("session state anchors = %d, want 0 without a session", got)
	}
}
