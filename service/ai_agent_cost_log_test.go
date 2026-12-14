package insightsservice

import (
	"testing"

	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/mcp"
	"github.com/mynaparrot/plugnmeet-insights/providers/fake"
)

// generationUsageEntries returns the cost log lines the hook recorded.
func generationUsageEntries(hook *logtest.Hook) []*logrus.Entry {
	var entries []*logrus.Entry
	for _, entry := range hook.AllEntries() {
		if entry.Message == "ai agent: generation usage" {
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
		Type:                 insights.RealtimeEventUsage,
		InputTokens:          1200,
		TextInputTokens:      200,
		AudioInputTokens:     900,
		ImageInputTokens:     100,
		ToolUsePromptTokens:  40,
		OutputTokens:         90,
		ThinkingOutputTokens: 12,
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
	if fields["trigger"] != "participant_chat" {
		t.Errorf("trigger = %v, want participant_chat", fields["trigger"])
	}
	if fields["prompt_tokens"] != uint32(1200) || fields["text_prompt_tokens"] != uint32(200) ||
		fields["audio_prompt_tokens"] != uint32(900) || fields["image_prompt_tokens"] != uint32(100) ||
		fields["tool_use_prompt_tokens"] != uint32(40) {
		t.Errorf("prompt split = %v", fields)
	}
	if fields["completion_tokens"] != uint32(90) || fields["thinking_tokens"] != uint32(12) {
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

// TestAIAgentParticipantTranscriptKeepsAnExplicitTrigger locks in that arriving
// speech transcripts do not relabel a generation an explicit cause already
// started, while an empty slot still takes the label and a barge-in overwrites.
func TestAIAgentParticipantTranscriptKeepsAnExplicitTrigger(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	// A tool result is pending when a final participant transcript arrives.
	env.agent.noteGenerationTrigger("tool_result:manage_user_wait_clock")
	env.agent.noteGenerationTriggerIfEmpty("participant_speech")
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})

	// Nothing explicit is pending, so the transcript names the generation.
	env.agent.noteGenerationTriggerIfEmpty("participant_speech")
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})

	// A background note that asked for a reply keeps its own label.
	env.agent.noteGenerationTrigger("background:wait_clock")
	env.agent.noteGenerationTriggerIfEmpty("participant_speech")
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})

	// A barge-in starts a new user-driven turn, so it overwrites.
	env.agent.noteGenerationTrigger("background:wait_clock")
	env.agent.noteGenerationTrigger("participant_speech")
	env.agent.recordUsage(insights.RealtimeEvent{Type: insights.RealtimeEventUsage, InputTokens: 100, OutputTokens: 10})

	want := []string{
		"tool_result:manage_user_wait_clock",
		"participant_speech",
		"background:wait_clock",
		"participant_speech",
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

// TestAIAgentToolResultTriggerFollowsScheduling locks in that a silent tool
// result never relabels the generation another event opened, while a resuming
// result names the generation it opened.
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

	// Silent result: the participant's speech stays the cause of the generation.
	env.agent.noteGenerationTrigger("participant_speech")
	env.agent.sendToolResult(session, "call-1", "manage_user_wait_clock", silent)
	usage()

	// Silent result with nothing pending still names the tool result.
	env.agent.sendToolResult(session, "call-2", "manage_user_wait_clock", silent)
	usage()

	// A resuming result is the cause of the generation it opened.
	session.resumed = true
	env.agent.noteGenerationTrigger("participant_speech")
	env.agent.sendToolResult(session, "call-3", "notepad_read", silent)
	usage()

	want := []string{
		"participant_speech",
		"tool_result:manage_user_wait_clock",
		"tool_result:notepad_read",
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

// TestAIAgentRollingSummaryUsageLog checks the rolling summary reports the tokens
// of its background call.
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
