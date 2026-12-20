package insightsservice

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/mcp"
	"github.com/mynaparrot/plugnmeet-insights/providers/fake"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
)

// generationUsageEntries returns the cost log lines the hook recorded.
func generationUsageEntries(hook *logtest.Hook) []*logrus.Entry {
	return entriesWithMessage(hook, "ai agent: generation usage")
}

// entriesWithMessage returns the recorded lines carrying one message.
func entriesWithMessage(hook *logtest.Hook, message string) []*logrus.Entry {
	var entries []*logrus.Entry
	for _, entry := range hook.AllEntries() {
		if entry.Message == message {
			entries = append(entries, entry)
		}
	}
	return entries
}

// TestAIAgentGenerationUsageLog locks in one cost line per billed generation,
// naming the prompt the provider charged for and the trigger of that generation.
func TestAIAgentGenerationUsageLog(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.noteGenerationTrigger("participant_chat")
	env.agent.recordUsage(insights.RealtimeEvent{
		Type:                   insights.RealtimeEventUsage,
		InputTokens:            1200,
		TextInputTokens:        200,
		AudioInputTokens:       900,
		ImageInputTokens:       100,
		ToolUsePromptTokens:    40,
		CachedInputTokens:      600,
		CachedTextInputTokens:  400,
		CachedAudioInputTokens: 200,
		CachedImageInputTokens: 0,
		OutputTokens:           90,
		TextOutputTokens:       30,
		AudioOutputTokens:      60,
		ThinkingOutputTokens:   12,
	})
	// A provider also reports audio duration alone, which bills no prompt.
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, AudioMillis: 1000})

	entries := generationUsageEntries(hook)
	if len(entries) != 1 {
		t.Fatalf("generation usage lines = %d, want 1", len(entries))
	}
	fields := entries[0].Data
	if fields["generation"] != uint64(1) {
		t.Errorf("generation = %v, want 1", fields["generation"])
	}
	if fields["turn"] != uint64(1) {
		t.Errorf("turn = %v, want 1", fields["turn"])
	}
	if fields["trigger"] != "participant_chat" {
		t.Errorf("trigger = %v, want participant_chat", fields["trigger"])
	}
	if fields["prompt_tokens"] != uint32(1200) || fields["text_prompt_tokens"] != uint32(200) ||
		fields["audio_prompt_tokens"] != uint32(900) || fields["image_prompt_tokens"] != uint32(100) ||
		fields["tool_use_prompt_tokens"] != uint32(40) {
		t.Errorf("prompt split = %v", fields)
	}
	if fields["cached_tokens"] != uint32(600) || fields["cached_text_prompt_tokens"] != uint32(400) ||
		fields["cached_audio_prompt_tokens"] != uint32(200) || fields["cached_image_prompt_tokens"] != uint32(0) {
		t.Errorf("cached split = %v", fields)
	}
	if fields["completion_tokens"] != uint32(90) || fields["thinking_tokens"] != uint32(12) ||
		fields["text_completion_tokens"] != uint32(30) || fields["audio_completion_tokens"] != uint32(60) {
		t.Errorf("completion = %v, thinking = %v", fields["completion_tokens"], fields["thinking_tokens"])
	}
	if fields["cumulative_prompt_tokens"] != uint32(1200) {
		t.Errorf("cumulative_prompt_tokens = %v, want 1200", fields["cumulative_prompt_tokens"])
	}

	// The trigger was consumed, so the next generation without a new one is unknown.
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 800, OutputTokens: 20})

	entries = generationUsageEntries(hook)
	if len(entries) != 2 {
		t.Fatalf("generation usage lines = %d, want 2", len(entries))
	}
	if entries[1].Data["trigger"] != "unknown" {
		t.Errorf("stale trigger = %v, want unknown", entries[1].Data["trigger"])
	}
	if entries[1].Data["generation"] != uint64(2) {
		t.Errorf("generation = %v, want 2", entries[1].Data["generation"])
	}
	if entries[1].Data["cumulative_prompt_tokens"] != uint32(2000) {
		t.Errorf("cumulative_prompt_tokens = %v, want 2000", entries[1].Data["cumulative_prompt_tokens"])
	}
}

// An explicit participant_chat trigger must not be overwritten by an
// interruption or a speech transcript that arrives before its usage report.
func TestAIAgentSpeechDoesNotOverwritePendingTrigger(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func() {
		env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})
	}

	// Interruption first.
	env.agent.noteGenerationTrigger("participant_chat")
	env.agent.handleEvent(env.session, insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	usage()

	// Transcript first.
	env.agent.noteGenerationTrigger("participant_chat")
	env.agent.handleEvent(env.session, insights.RealtimeEvent{Type: insights.RealtimeEventTranscriptUser, Text: "hello", Final: true})
	usage()

	// Nothing pending, so the transcript names the generation.
	env.agent.handleEvent(env.session, insights.RealtimeEvent{Type: insights.RealtimeEventTranscriptUser, Text: "hello", Final: true})
	usage()

	// An explicit background note keeps its label when a transcript arrives.
	env.agent.noteGenerationTrigger("background:wait_clock")
	env.agent.handleEvent(env.session, insights.RealtimeEvent{Type: insights.RealtimeEventTranscriptUser, Text: "hello", Final: true})
	usage()

	want := []string{
		"participant_chat",
		"participant_chat",
		"participant_speech",
		"background:wait_clock",
	}
	entries := generationUsageEntries(hook)
	if len(entries) != len(want) {
		t.Fatalf("generation usage lines = %d, want %d", len(entries), len(want))
	}
	for i, trigger := range want {
		if entries[i].Data["trigger"] != trigger {
			t.Errorf("generation %d trigger = %v, want %s", i+1, entries[i].Data["trigger"], trigger)
		}
	}
}

// resumingSession reports the scheduling of its last tool result, the way a
// provider that decides it itself does.
type resumingSession struct {
	*fake.Session
	resumed bool
}

func (s *resumingSession) TakeToolResultResumed(string) bool { return s.resumed }

// A silent tool result must not claim a generation trigger, while a result that
// really resumes generation names the generation it opened.
func TestAIAgentToolResultTriggerFollowsScheduling(t *testing.T) {
	session := &resumingSession{Session: fake.NewSession()}
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) { args.Session = session })
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func() {
		env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})
	}
	silent := mcp.ToolResult{OutputJSON: `{"ok":true}`}

	// Silent result with nothing pending claims no trigger.
	env.agent.sendToolResult(session, "call-1", "manage_user_wait_clock", silent)
	usage()

	// Silent result must not overwrite a pending explicit cause, nor leave a
	// deferred label behind for a later generation.
	env.agent.noteGenerationTrigger("participant_chat")
	env.agent.sendToolResult(session, "call-2", "manage_user_wait_clock", silent)
	usage()
	usage()

	// A resuming result with nothing pending is the cause of the generation it opened.
	session.resumed = true
	env.agent.sendToolResult(session, "call-3", "notepad_read", silent)
	usage()

	// An error suffix keeps the failure legible in the attribution.
	env.agent.sendToolResult(session, "call-4", "notepad_read", mcp.ToolResult{OutputJSON: `{"error":"x"}`, IsError: true})
	usage()

	want := []string{
		"unknown",
		"participant_chat",
		"unknown",
		"tool_result:notepad_read",
		"tool_result:notepad_read:error",
	}
	entries := generationUsageEntries(hook)
	if len(entries) != len(want) {
		t.Fatalf("generation usage lines = %d, want %d", len(entries), len(want))
	}
	for i, trigger := range want {
		if entries[i].Data["trigger"] != trigger {
			t.Errorf("generation %d trigger = %v, want %s", i+1, entries[i].Data["trigger"], trigger)
		}
	}
}

// A resuming tool result can be sent before the requesting generation reports
// its late usage. The pending cause must keep that generation, while the result
// names only the generation it opened next.
func TestAIAgentLateToolResultKeepsPendingTrigger(t *testing.T) {
	session := &resumingSession{Session: fake.NewSession()}
	env := newAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) { args.Session = session })
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func(in, out uint32) insights.RealtimeEvent {
		return insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: in, OutputTokens: out}
	}

	env.agent.noteGenerationTrigger("participant_chat")
	session.resumed = true
	env.agent.sendToolResult(session, "call-capture", "whiteboard_capture_snapshot", mcp.ToolResult{OutputJSON: `{"ok":true}`})

	// The requesting generation reports its TurnComplete and late usage after
	// the resuming result was already sent.
	session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
		usage(100, 10),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 1 }, "the requesting generation usage")

	// The resuming result names the generation it opened after it.
	session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventThinking},
		usage(200, 20),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 2 }, "the resumed generation usage")

	// A newer cause replaces an older deferred one: the pending cause still
	// bills first, the newer cause names the generation after it, and the
	// replaced tool result label never reaches a generation.
	env.agent.noteGenerationTrigger("participant_chat")
	env.agent.sendToolResult(session, "call-deferred", "whiteboard_capture_snapshot", mcp.ToolResult{OutputJSON: `{"ok":true}`})
	env.agent.noteGenerationTrigger("background:wait_clock")
	session.Push(usage(300, 30), usage(400, 40))
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 4 }, "the explicit cause and later usage")

	entries := generationUsageEntries(hook)
	want := []struct {
		trigger string
		turn    uint64
	}{
		{"participant_chat", 1},
		{"tool_result:whiteboard_capture_snapshot", 2},
		{"participant_chat", 2},
		{"background:wait_clock", 2},
	}
	if len(entries) != len(want) {
		t.Fatalf("generation usage lines = %d, want %d", len(entries), len(want))
	}
	for i, w := range want {
		if entries[i].Data["trigger"] != w.trigger {
			t.Errorf("generation %d trigger = %v, want %s", i+1, entries[i].Data["trigger"], w.trigger)
		}
		if entries[i].Data["turn"] != w.turn {
			t.Errorf("generation %d turn = %v, want %d", i+1, entries[i].Data["turn"], w.turn)
		}
	}
}

// A barge-in arrives before the generation it interrupted reported its usage.
// The chat that caused it must not relabel that generation: the cause that was
// pending keeps its own label, and the chat names the next billed generation.
func TestAIAgentBargeInKeepsPendingTrigger(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func(in, out uint32) insights.RealtimeEvent {
		return insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: in, OutputTokens: out}
	}

	// The wait clock opens a generation, and the participant barges in with a
	// chat message before that generation reported its usage.
	if sent, err := env.agent.sendBackgroundPrompt("check in on the participant", waitClockContextSource, false); !sent || err != nil {
		t.Fatalf("wait clock check-in = (%v, %v), want it sent", sent, err)
	}
	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "I have a question"); err != nil {
		t.Fatalf("participant chat: %v", err)
	}
	env.session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted},
		usage(100, 10),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 1 }, "the interrupted generation usage")
	// The participant's chat opens the next billed generation.
	env.session.Push(usage(200, 20))
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 2 }, "the barge-in generation usage")

	want := []string{"background:wait_clock", "participant_chat"}
	entries := generationUsageEntries(hook)
	if len(entries) != len(want) {
		t.Fatalf("generation usage lines = %d, want %d", len(entries), len(want))
	}
	for i, trigger := range want {
		if entries[i].Data["trigger"] != trigger {
			t.Errorf("generation %d trigger = %v, want %s", i+1, entries[i].Data["trigger"], trigger)
		}
	}
}

// A chat that barges into an unbilled participant chat keeps both labels: the
// interruption and the late usage of the pending generation must not turn the
// newer chat into an unknown generation.
func TestAIAgentBargeInKeepsPendingChatTrigger(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func(in, out uint32) insights.RealtimeEvent {
		return insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: in, OutputTokens: out}
	}

	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "which one is bigger?"); err != nil {
		t.Fatalf("first participant chat: %v", err)
	}
	// The chat interval paces the model, so a second message resets it here.
	env.agent.lastChatTurnAt.Store(0)
	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "wait, I meant the second one"); err != nil {
		t.Fatalf("second participant chat: %v", err)
	}
	// The provider reports the barge-in and the usage of the still pending
	// generation, then bills the generation the newer chat opened.
	env.session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted},
		usage(100, 10),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 1 }, "the interrupted generation usage")
	env.session.Push(usage(200, 20))
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 2 }, "the barge-in generation usage")

	want := []string{"participant_chat", "participant_chat"}
	entries := generationUsageEntries(hook)
	if len(entries) != len(want) {
		t.Fatalf("generation usage lines = %d, want %d", len(entries), len(want))
	}
	for i, trigger := range want {
		if entries[i].Data["trigger"] != trigger {
			t.Errorf("generation %d trigger = %v, want %s", i+1, entries[i].Data["trigger"], trigger)
		}
	}
}

// TestAIAgentRollingSummaryUsageLog checks the rolling summary reports the tokens
// of its background call when cost diagnostics are on.
func TestAIAgentRollingSummaryUsageLog(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.logRollingSummaryUsage(7, 2)
	env.agent.logRollingSummaryUsage(0, 0)

	entries := hook.AllEntries()
	if len(entries) != 1 {
		t.Fatalf("rolling summary usage lines = %d, want 1", len(entries))
	}
	if entries[0].Message != "ai agent: rolling summary usage" ||
		entries[0].Data["prompt_tokens"] != uint32(7) || entries[0].Data["completion_tokens"] != uint32(2) {
		t.Errorf("rolling summary usage line = %v", entries[0].Data)
	}
}

// TestAIAgentStaticEnvelopeLog checks the envelope line reports the exact char
// counts and names its token figures as estimates: only the provider measures
// the tokens it bills, and those are reported per generation.
func TestAIAgentStaticEnvelopeLog(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.cacheStaticEnvelope(&insights.RealtimeSessionOptions{
		SystemInstruction: strings.Repeat("i", 401),
		Tools:             []*insights.MCPToolSpec{{Name: "a"}, {Name: "b"}},
	})
	env.agent.logStaticEnvelope()

	entries := hook.AllEntries()
	if len(entries) != 1 || entries[0].Message != "ai agent: static envelope" {
		t.Fatalf("static envelope lines = %v, want 1", entries)
	}
	fields := entries[0].Data
	if fields["system_instruction_chars"] != 401 || fields["system_instruction_token_estimate"] != 100 {
		t.Errorf("instruction fields = %v, want 401 chars and a 100 token estimate", fields)
	}
	if fields["tools_count"] != 2 || fields["tools_decl_chars"] == 0 {
		t.Errorf("tool fields = %v, want 2 tools with a measured declaration size", fields)
	}
	if _, ok := fields["tools_decl_token_estimate"]; !ok {
		t.Errorf("tool token estimate missing from %v", fields)
	}
	// The estimate must never be named like a provider measurement.
	for _, name := range []string{"system_instruction_tokens", "tools_decl_tokens"} {
		if _, ok := fields[name]; ok {
			t.Errorf("%s reads like a provider measurement: %v", name, fields)
		}
	}
}

// TestAIAgentContextInjectedLog checks the note size line reports its source and
// the trigger flag of the send.
func TestAIAgentContextInjectedLog(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.logContextInjected("whiteboard_scene", 512, false, 2048)
	env.agent.logContextInjected("", 64, true, 0)

	entries := hook.AllEntries()
	if len(entries) != 2 {
		t.Fatalf("context injected lines = %d, want 2", len(entries))
	}
	if entries[0].Message != "ai agent: context injected" || entries[0].Data["source"] != "whiteboard_scene" ||
		entries[0].Data["chars"] != 512 || entries[0].Data["trigger_response"] != false ||
		entries[0].Data["image_bytes"] != 2048 {
		t.Errorf("first line = %v", entries[0].Data)
	}
	if entries[1].Data["source"] != "context" || entries[1].Data["trigger_response"] != true {
		t.Errorf("second line = %v", entries[1].Data)
	}
	if _, ok := entries[1].Data["image_bytes"]; ok {
		t.Errorf("a text note must not report image_bytes: %v", entries[1].Data)
	}
}

// TestAIAgentContextSkippedLog checks a note dropped on purpose names its source and reason.
func TestAIAgentContextSkippedLog(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.logContextSkipped("whiteboard_scene", "tool_result")

	entries := hook.AllEntries()
	if len(entries) != 1 {
		t.Fatalf("context skipped lines = %d, want 1", len(entries))
	}
	if entries[0].Message != "ai agent: context skipped" || entries[0].Data["source"] != "whiteboard_scene" ||
		entries[0].Data["reason"] != "tool_result" {
		t.Errorf("skipped line = %v", entries[0].Data)
	}
}

// TestAIAgentCostDiagnosticsAlwaysLogAtDebug locks in that the cost
// diagnostics have no configuration gate and are emitted at Debug level.
func TestAIAgentCostDiagnosticsAlwaysLogAtDebug(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.logStaticEnvelope()
	env.agent.logContextInjected("whiteboard_scene", 512, false, 2048)
	env.agent.logContextSkipped("whiteboard_scene", "tool_result")
	env.agent.logToolResultCompacted("whiteboard_capture_snapshot", 100, 40, true)
	env.agent.logRollingSummaryUsage(7, 2)
	env.agent.noteGenerationTrigger("participant_chat")
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})
	env.agent.logUsage()
	env.agent.logSessionDelta()

	for _, message := range []string{
		"ai agent: static envelope",
		"ai agent: context injected",
		"ai agent: context skipped",
		"ai agent: tool result compacted",
		"ai agent: rolling summary usage",
		"ai agent: generation usage",
		"ai agent: session usage",
		"ai agent: session delta",
	} {
		entries := entriesWithMessage(hook, message)
		if len(entries) != 1 {
			t.Fatalf("%q lines = %d, want 1", message, len(entries))
		}
		if entries[0].Level != logrus.DebugLevel {
			t.Errorf("%q level = %v, want debug", message, entries[0].Level)
		}
	}
}

// Gemini delivers TurnComplete before UsageMetadata from the same message, so
// the usage report must still name the turn it closed, across consecutive turns.
func TestAIAgentGenerationTurnFollowsGeminiSameMessageOrder(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func(in, out uint32) insights.RealtimeEvent {
		return insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: in, OutputTokens: out}
	}
	// Gemini delivers TurnComplete before the usage report of the same message,
	// across consecutive turns.
	env.session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
		usage(100, 10),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 1 }, "first generation usage")
	env.session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
		usage(200, 20),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 2 }, "second generation usage")
	// Model activity opens the next turn before the same-message ordering.
	env.session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventThinking},
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
		usage(300, 30),
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 3 }, "third generation usage")

	entries := generationUsageEntries(hook)
	for i := range entries {
		if want := uint64(i + 1); entries[i].Data["turn"] != want {
			t.Errorf("generation %d turn = %v, want %d", i+1, entries[i].Data["turn"], want)
		}
	}
}

// A provider that reports usage before TurnComplete (OpenAI) must also name the
// open turn, across consecutive turns.
func TestAIAgentGenerationTurnFollowsUsageBeforeTurnCompleteOrder(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func(in, out uint32) insights.RealtimeEvent {
		return insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: in, OutputTokens: out}
	}
	env.session.Push(
		usage(100, 10),
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 1 }, "first generation usage")
	env.session.Push(
		usage(200, 20),
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 2 }, "second generation usage")
	// Model activity opens the next turn before the usage-first ordering.
	env.session.Push(
		insights.RealtimeEvent{Type: insights.RealtimeEventThinking},
		usage(300, 30),
		insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete},
	)
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 3 }, "third generation usage")

	entries := generationUsageEntries(hook)
	for i := range entries {
		if want := uint64(i + 1); entries[i].Data["turn"] != want {
			t.Errorf("generation %d turn = %v, want %d", i+1, entries[i].Data["turn"], want)
		}
	}
}

// resumedUsage is the telemetry of the session an agent inherits when it starts
// again in a room that already ran one.
func resumedUsage() *insightsstore.AIAgentSessionTelemetry {
	return &insightsstore.AIAgentSessionTelemetry{
		SessionID:              "session-0",
		TurnsCount:             3,
		InputTokens:            1200,
		OutputTokens:           400,
		CachedInputTokens:      300,
		TextInputTokens:        700,
		AudioInputTokens:       500,
		ThinkingOutputTokens:   40,
		DelegationInputTokens:  50,
		DelegationOutputTokens: 10,
		AudioMillis:            45000,
		TextItems:              9,
		AvatarMillis:           20000,
		SummaryInputTokens:     60,
		SummaryOutputTokens:    15,
		VisionInputTokens:      30,
		VisionOutputTokens:     5,
	}
}

// TestAIAgentSessionDeltaReportsOnlyThisSession locks in that a restart in the
// same room reports what it added, while the cumulative usage and the persisted
// telemetry keep carrying the room's running totals.
func TestAIAgentSessionDeltaReportsOnlyThisSession(t *testing.T) {
	var priced insightsstore.AIAgentSessionTelemetry
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.PreviousTelemetry = resumedUsage()
		args.EstimateCost = func(telemetry *insightsstore.AIAgentSessionTelemetry) (float64, float64) {
			priced = *telemetry
			return 0.5, 0.25
		}
	})
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.recordUsage(insights.RealtimeEvent{
		Type:                 insights.RealtimeEventUsage,
		InputTokens:          200,
		OutputTokens:         50,
		TextInputTokens:      150,
		AudioInputTokens:     50,
		CachedInputTokens:    80,
		ThinkingOutputTokens: 7,
		AudioMillis:          5000,
		TextItems:            4,
	})

	env.agent.Stop("test_done")
	// The delta is the last telemetry the closing logs priced.
	pricedAtStop := priced

	// The cumulative line and the snapshot still repeat the earlier session's
	// usage, so the room totals and the summary artifact stay unchanged.
	cumulative := env.agent.TelemetrySnapshot("")
	if cumulative.InputTokens != 1400 || cumulative.OutputTokens != 450 || cumulative.AudioMillis != 50000 || cumulative.TextItems != 13 {
		t.Errorf("cumulative usage = %+v, want the inherited totals plus this session", cumulative)
	}

	usageLines := entriesWithMessage(hook, "ai agent: session usage")
	if len(usageLines) != 1 {
		t.Fatalf("session usage lines = %d, want 1", len(usageLines))
	}
	if usageLines[0].Data["inputTokens"] != uint32(1400) {
		t.Errorf("cumulative inputTokens = %v, want 1400", usageLines[0].Data["inputTokens"])
	}

	deltas := entriesWithMessage(hook, "ai agent: session delta")
	if len(deltas) != 1 {
		t.Fatalf("session delta lines = %d, want 1", len(deltas))
	}
	fields := deltas[0].Data
	if fields["resumed"] != true {
		t.Errorf("resumed = %v, want true", fields["resumed"])
	}
	if fields["inputTokens"] != uint64(200) || fields["outputTokens"] != uint64(50) ||
		fields["cachedInputTokens"] != uint64(80) || fields["thinkingOutputTokens"] != uint64(7) ||
		fields["textInputTokens"] != uint64(150) || fields["audioInputTokens"] != uint64(50) {
		t.Errorf("session delta tokens = %v", fields)
	}
	if fields["audioMillis"] != uint64(5000) || fields["textItems"] != uint64(4) {
		t.Errorf("session delta durations/items = %v, want this session's 5000 ms and 4 items", fields)
	}
	// Nothing else happened this session, so the inherited durations and
	// side-role tokens must not be reported again.
	if fields["summaryInputTokens"] != uint64(0) ||
		fields["visionInputTokens"] != uint64(0) || fields["delegationInputTokens"] != uint64(0) {
		t.Errorf("session delta repeated earlier usage = %v", fields)
	}
	if fields["estimatedTokenCost"] != 0.5 || fields["estimatedAvatarCost"] != 0.25 ||
		fields["estimatedTotalCost"] != 0.75 {
		t.Errorf("session delta cost = %v", fields)
	}
	// The cost came from the existing estimate, over the delta only.
	if pricedAtStop.InputTokens != 200 || pricedAtStop.OutputTokens != 50 ||
		pricedAtStop.AudioMillis != 5000 || pricedAtStop.TextItems != 4 {
		t.Errorf("priced telemetry = %+v, want the delta counters", pricedAtStop)
	}
}

// A resumed session that did nothing must report zeroes instead of the earlier
// session's totals again.
func TestAIAgentSessionDeltaOfZeroActivityResume(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.PreviousTelemetry = resumedUsage()
	})
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.Stop("participant_left")

	deltas := entriesWithMessage(hook, "ai agent: session delta")
	if len(deltas) != 1 {
		t.Fatalf("session delta lines = %d, want 1", len(deltas))
	}
	fields := deltas[0].Data
	for _, key := range []string{
		"inputTokens", "outputTokens", "cachedInputTokens", "textInputTokens", "audioInputTokens",
		"imageInputTokens", "textOutputTokens", "audioOutputTokens", "thinkingOutputTokens",
		"delegationInputTokens", "delegationOutputTokens", "summaryInputTokens", "speechEvalInputTokens",
		"visionInputTokens", "audioMillis", "textItems", "avatarMillis",
	} {
		if fields[key] != uint64(0) {
			t.Errorf("zero-activity resume delta %s = %v, want 0", key, fields[key])
		}
	}
	if fields["estimatedTotalCost"] != float64(0) {
		t.Errorf("zero-activity resume cost = %v, want 0", fields["estimatedTotalCost"])
	}
}

// A session that started fresh reports everything it spent as its delta, so the
// line keeps the same meaning for both a fresh and a resumed session.
func TestAIAgentSessionDeltaOfFreshSession(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.recordUsage(insights.RealtimeEvent{
		Type:                 insights.RealtimeEventUsage,
		InputTokens:          1200,
		OutputTokens:         400,
		ThinkingOutputTokens: 30,
		AudioMillis:          15000,
		TextItems:            6,
	})
	env.agent.Stop("test_done")

	deltas := entriesWithMessage(hook, "ai agent: session delta")
	if len(deltas) != 1 {
		t.Fatalf("session delta lines = %d, want 1", len(deltas))
	}
	fields := deltas[0].Data
	if fields["resumed"] != false {
		t.Errorf("resumed = %v, want false", fields["resumed"])
	}
	if fields["inputTokens"] != uint64(1200) || fields["outputTokens"] != uint64(400) ||
		fields["thinkingOutputTokens"] != uint64(30) || fields["audioMillis"] != uint64(15000) ||
		fields["textItems"] != uint64(6) {
		t.Errorf("fresh session delta = %v, want the whole session", fields)
	}
}

// A provider redial is the same agent session, so it must not reset the
// inherited baseline the delta subtracts.
func TestAIAgentSessionDeltaBaselineSurvivesRedial(t *testing.T) {
	next := fake.NewSession()
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.PreviousTelemetry = resumedUsage()
		args.Session = nil
		args.NewSession = func(context.Context) (insights.RealtimeSession, error) { return next, nil }
	})
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 200, OutputTokens: 20})
	env.agent.redial()
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 50, OutputTokens: 5})
	env.agent.Stop("test_done")

	deltas := entriesWithMessage(hook, "ai agent: session delta")
	if len(deltas) != 1 {
		t.Fatalf("session delta lines = %d, want 1", len(deltas))
	}
	if got := deltas[0].Data["inputTokens"]; got != uint64(250) {
		t.Errorf("delta inputTokens after redial = %v, want 250", got)
	}
}

// TestAIAgentSessionDeltaIsRaceSafe hammers the usage counters while the
// snapshots the delta reads are taken, so a concurrent provider report can
// never race the closing delta.
func TestAIAgentSessionDeltaIsRaceSafe(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.PreviousTelemetry = resumedUsage()
	})

	const workers, reports = 4, 25
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < reports; j++ {
				env.agent.recordUsage(insights.RealtimeEvent{
					Type:              insights.RealtimeEventUsage,
					InputTokens:       10,
					OutputTokens:      5,
					CachedInputTokens: 2,
				})
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for j := 0; j < reports; j++ {
			_ = env.agent.TelemetrySnapshot("")
			env.agent.logSessionDelta()
		}
	}()
	wg.Wait()

	snapshot := env.agent.TelemetrySnapshot("")
	if want := uint64(1200 + workers*reports*10); snapshot.InputTokens != want {
		t.Fatalf("input tokens = %d, want %d", snapshot.InputTokens, want)
	}
	delta := sessionUsageDelta(&snapshot, &env.agent.usageBaseline)
	if want := uint64(workers * reports * 10); delta.InputTokens != want {
		t.Fatalf("delta input tokens = %d, want %d", delta.InputTokens, want)
	}
}

// TestAIAgentBackgroundPromptTriggers checks the prompts the agent starts on
// its own are labelled, so an audited generation says whether the participant
// or the agent's own clock opened it.
func TestAIAgentBackgroundPromptTriggers(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	usage := func() {
		env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})
	}

	if sent, err := env.agent.sendBackgroundPrompt("greet the participant", waitClockContextSource, true); !sent || err != nil {
		t.Fatalf("opening greeting = (%v, %v), want it sent", sent, err)
	}
	usage()
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 1 }, "the greeting generation")

	// The greeting turn ends before the clock speaks again: a prompt the agent
	// speaks on its own only goes out while it is listening.
	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete})
	waitFor(t, func() bool {
		return env.agent.agentState().state == plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING
	}, "the agent listening again")
	// The proactive interval stands between two background prompts; it only
	// bounds how often a burst of notes may force a turn.
	env.agent.lastProactiveAt.Store(0)
	if sent, err := env.agent.sendBackgroundPrompt("check in on the participant", waitClockContextSource, false); !sent || err != nil {
		t.Fatalf("wait clock check-in = (%v, %v), want it sent", sent, err)
	}
	usage()
	waitFor(t, func() bool { return len(generationUsageEntries(hook)) == 2 }, "the wait clock generation")

	entries := generationUsageEntries(hook)
	if entries[0].Data["trigger"] != "background:greeting" {
		t.Errorf("greeting trigger = %v, want background:greeting", entries[0].Data["trigger"])
	}
	if entries[1].Data["trigger"] != "background:wait_clock" {
		t.Errorf("check-in trigger = %v, want background:wait_clock", entries[1].Data["trigger"])
	}
}
