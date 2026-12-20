package insightsservice

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
)

// fakeSummaryProvider answers AIChatTextSummarize from fixed values and records
// the call, so the synthesis path can be tested without a real model.
type fakeSummaryProvider struct {
	text    string
	err     error
	model   string
	history []*plugnmeet.InsightsAITextChatContent
}

func (f *fakeSummaryProvider) AIChatTextSummarize(_ context.Context, summarizeModel string, history []*plugnmeet.InsightsAITextChatContent) (string, uint32, uint32, error) {
	f.model = summarizeModel
	f.history = history
	if f.err != nil {
		return "", 7, 3, f.err
	}
	return f.text, 7, 3, nil
}

func (f *fakeSummaryProvider) CreateTranscription(context.Context, string, string, []byte) (insights.TranscriptionStream, error) {
	return nil, errors.New("not implemented")
}

func (f *fakeSummaryProvider) TranslateText(context.Context, string, string, []string) (*plugnmeet.InsightsTextTranslationResult, error) {
	return nil, errors.New("not implemented")
}

func (f *fakeSummaryProvider) SynthesizeText(context.Context, []byte) (io.ReadCloser, error) {
	return nil, errors.New("not implemented")
}

func (f *fakeSummaryProvider) GetSupportedLanguages(insights.ServiceType) []*plugnmeet.InsightsSupportedLangInfo {
	return nil
}

func (f *fakeSummaryProvider) AITextChatStream(context.Context, string, []*plugnmeet.InsightsAITextChatContent) (<-chan *plugnmeet.InsightsAITextChatStreamResult, error) {
	return nil, errors.New("not implemented")
}

func (f *fakeSummaryProvider) StartBatchSummarizeAudioFile(context.Context, string, string, string) (string, string, error) {
	return "", "", errors.New("not implemented")
}

func (f *fakeSummaryProvider) CheckBatchJobStatus(context.Context, string) (*insights.BatchJobResponse, error) {
	return nil, errors.New("not implemented")
}

func (f *fakeSummaryProvider) DeleteUploadedFile(context.Context, string) error {
	return errors.New("not implemented")
}

func (f *fakeSummaryProvider) CreateRealtimeSession(context.Context, string, *insights.RealtimeSessionOptions) (insights.RealtimeSession, error) {
	return nil, insights.ErrRealtimeNotSupported
}

// fastSummaryRetry shortens the retry backoff, so the failure tests do not sleep.
func fastSummaryRetry(t *testing.T) {
	previous := aiAgentSummaryRetryBaseDelay
	aiAgentSummaryRetryBaseDelay = time.Millisecond
	t.Cleanup(func() { aiAgentSummaryRetryBaseDelay = previous })
}

// sequencedSummaryProvider answers each call with the next queued result and
// always reports the same usage, so the retry path can be observed.
type sequencedSummaryProvider struct {
	fakeSummaryProvider
	results []summaryResult
	calls   int
}

type summaryResult struct {
	text string
	err  error
}

func (p *sequencedSummaryProvider) AIChatTextSummarize(_ context.Context, summarizeModel string, history []*plugnmeet.InsightsAITextChatContent) (string, uint32, uint32, error) {
	p.calls++
	p.model, p.history = summarizeModel, history
	if p.calls > len(p.results) {
		return "", 0, 0, errors.New("unexpected extra call")
	}
	result := p.results[p.calls-1]
	return result.text, 7, 3, result.err
}

func TestBuildDeterministicSessionSummary(t *testing.T) {
	telemetry := &insightsstore.AIAgentSessionTelemetry{
		SessionID:              "session-1",
		AgentName:              "Ms. Ava",
		Topic:                  "Grade 4 Fractions",
		AllowedSubtopics:       []string{"equivalent fractions", "adding fractions"},
		StartedAt:              1700000000000,
		EndedAt:                1700000600000,
		EndReason:              "room_ended",
		TurnsCount:             12,
		OffTopicRedirectsCount: 2,
		ToolsUsed: map[string]int{
			"whiteboard_write_content": 2,
			"notepad_write":            1,
		},
	}
	progress := []insightsstore.AIProgressEntry{
		{Concept: "equivalent fractions", Status: "mastered"},
		{Concept: "adding fractions", Status: "needs_review"},
		{Concept: "number line", Status: "practiced"},
	}
	quizzes := &plugnmeet.AIAgentSummaryQuizEvaluation{
		TotalQuizzes:     1,
		TotalResponses:   4,
		CorrectResponses: 3,
		AccuracyPercent:  75,
		Questions: []*plugnmeet.AIAgentSummaryQuizQuestion{
			{PollId: "poll-1", Question: "1/2 = 2/4?", Passed: true},
		},
	}

	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)

	if summary.SummarySource != AIAgentSummarySourceLocalFallback {
		t.Errorf("summary = %+v, want the local fallback source", summary)
	}
	if summary.UserInfo == nil || summary.UserInfo.GetUserId() != "" {
		t.Errorf("user info = %+v, want it present and empty without telemetry", summary.UserInfo)
	}
	if summary.Session.DurationSeconds != 600 || summary.Session.RoomSid != "sid-1" || summary.Session.EndReason != "room_ended" {
		t.Errorf("session = %+v, want 600s of room-1/sid-1", summary.Session)
	}
	if summary.Evaluation.OverallScore != 75 || summary.Evaluation.MasteryLevel != "proficient" {
		t.Errorf("evaluation = %+v, want the 75%% quiz accuracy as proficient", summary.Evaluation)
	}
	if summary.Evaluation.ParticipationLevel != "high" {
		t.Errorf("participation = %q, want high for 12 turns", summary.Evaluation.ParticipationLevel)
	}
	if got := strings.Join(summary.Evaluation.ConceptsMastered, ","); got != "equivalent fractions" {
		t.Errorf("mastered = %q", got)
	}
	if got := strings.Join(summary.Evaluation.ConceptsPracticed, ","); got != "number line" {
		t.Errorf("practiced = %q", got)
	}
	if got := strings.Join(summary.Evaluation.StruggledWith, ","); got != "adding fractions" {
		t.Errorf("struggled = %q", got)
	}
	if got := strings.Join(summary.Continuation.UnfinishedSubtopics, ","); got != "adding fractions" {
		t.Errorf("unfinished = %q, want only the unmastered subtopic", got)
	}
	if !summary.WorkspaceActivity.WhiteboardUsed || !summary.WorkspaceActivity.NotepadUsed {
		t.Errorf("workspace activity = %+v, want both surfaces used", summary.WorkspaceActivity)
	}
	if summary.WorkspaceActivity.ToolsUsed["whiteboard_write_content"] != 2 {
		t.Errorf("tools used = %+v, want the whiteboard counter", summary.WorkspaceActivity.ToolsUsed)
	}
	if !strings.Contains(summary.Continuation.PreviousSessionContextPrompt, "previous session") {
		t.Errorf("prompt = %q, want the handoff sentence", summary.Continuation.PreviousSessionContextPrompt)
	}
	if !strings.Contains(summary.Continuation.PreviousSessionContextPrompt, "adding fractions") {
		t.Errorf("prompt = %q, want the concept to revisit", summary.Continuation.PreviousSessionContextPrompt)
	}
	if !strings.Contains(summary.NarrativeSummary, "Ms. Ava") || !strings.Contains(summary.NarrativeSummary, "75%") {
		t.Errorf("narrative = %q, want the agent name and the quiz accuracy", summary.NarrativeSummary)
	}

	// An empty telemetry must still produce a usable summary.
	empty := BuildDeterministicSessionSummary("room-2", "sid-2", nil, nil, nil)
	if empty == nil || empty.Session.RoomId != "room-2" {
		t.Fatalf("empty summary = %+v", empty)
	}
	if empty.Evaluation.MasteryLevel != "beginner" || empty.QuizEvaluation.Questions == nil {
		t.Errorf("empty summary = %+v, want a beginner level and an empty question list", empty.Evaluation)
	}
}

func TestApplyLLMSummarySynthesis(t *testing.T) {
	base := func() *plugnmeet.AIAgentSessionSummary {
		return BuildDeterministicSessionSummary("room-1", "sid-1",
			&insightsstore.AIAgentSessionTelemetry{Topic: "Fractions", TurnsCount: 4},
			[]insightsstore.AIProgressEntry{{Concept: "halves", Status: "practiced"}},
			nil)
	}
	transcript := &insightsstore.AIAgentSessionTelemetry{Transcript: []insightsstore.AISessionTranscriptTurn{
		{Role: "participant", Text: "what is a half"},
		{Role: "agent", Text: "one of two equal parts"},
	}}

	t.Run("valid JSON is merged", func(t *testing.T) {
		provider := &fakeSummaryProvider{text: "```json\n" + `{"evaluation":{"overall_score":90,"concepts_mastered":["halves"]},"continuation":{"next_session_focus":"quarters"},"narrative_summary":"Strong session."}` + "\n```"}
		summary := base()

		promptTokens, completionTokens, err := ApplyLLMSummarySynthesis(context.Background(), provider, "gpt-4o-mini", summary, transcript)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if promptTokens != 7 || completionTokens != 3 {
			t.Errorf("tokens = %d/%d, want 7/3 from the provider", promptTokens, completionTokens)
		}
		if summary.SummarySource != AIAgentSummarySourceLLM {
			t.Errorf("source = %q, want llm", summary.SummarySource)
		}
		if summary.Evaluation.OverallScore != 90 || summary.Evaluation.MasteryLevel != "advanced" {
			t.Errorf("evaluation = %+v, want the model score", summary.Evaluation)
		}
		if summary.Continuation.NextSessionFocus != "quarters" || summary.NarrativeSummary != "Strong session." {
			t.Errorf("continuation = %+v, narrative = %q", summary.Continuation, summary.NarrativeSummary)
		}
		if provider.model != "gpt-4o-mini" {
			t.Errorf("model = %q, want the configured one", provider.model)
		}
		if len(provider.history) == 0 || !strings.Contains(provider.history[len(provider.history)-1].GetText(), "Deterministic summary") {
			t.Errorf("history = %v, want the deterministic summary in the prompt", provider.history)
		}
	})

	t.Run("provider error keeps the fallback", func(t *testing.T) {
		fastSummaryRetry(t)
		summary := base()
		_, _, err := ApplyLLMSummarySynthesis(context.Background(), &fakeSummaryProvider{err: errors.New("boom")}, "gpt-4o-mini", summary, transcript)
		if err == nil {
			t.Fatal("expected the provider error")
		}
		if summary.SummarySource != AIAgentSummarySourceLocalFallback {
			t.Errorf("source = %q, want the untouched fallback", summary.SummarySource)
		}
	})

	t.Run("invalid JSON keeps the fallback", func(t *testing.T) {
		fastSummaryRetry(t)
		summary := base()
		if _, _, err := ApplyLLMSummarySynthesis(context.Background(), &fakeSummaryProvider{text: "not json"}, "gpt-4o-mini", summary, transcript); err == nil {
			t.Fatal("expected an invalid-JSON error")
		}
		if summary.SummarySource != AIAgentSummarySourceLocalFallback {
			t.Errorf("source = %q, want the untouched fallback", summary.SummarySource)
		}
	})

	t.Run("missing provider is an error", func(t *testing.T) {
		if _, _, err := ApplyLLMSummarySynthesis(context.Background(), nil, "gpt-4o-mini", base(), transcript); err == nil {
			t.Fatal("expected an error for a nil provider")
		}
	})

	t.Run("running summary reaches the prompt", func(t *testing.T) {
		provider := &fakeSummaryProvider{text: "{}"}
		telemetry := *transcript
		telemetry.RollingSummary = "Covered halves so far."

		if _, _, err := ApplyLLMSummarySynthesis(context.Background(), provider, "gpt-4o-mini", base(), &telemetry); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		prompt := provider.history[len(provider.history)-1].GetText()
		if !strings.Contains(prompt, "Running session summary:\nCovered halves so far.") {
			t.Errorf("prompt = %q, want the running summary", prompt)
		}
		if !strings.Contains(prompt, "participant: what is a half") {
			t.Errorf("prompt = %q, want the transcript next to it", prompt)
		}
	})
}

func TestResolveAIAgentSummarizeModel(t *testing.T) {
	service := func(provider insights.ProviderType, model string) *insights.ServiceConfig {
		options := map[string]interface{}{}
		if model != "" {
			options["summarize_model"] = model
		}
		return &insights.ServiceConfig{Provider: provider, Options: options}
	}

	if got := ResolveAIAgentSummarizeModel(nil); got != "" {
		t.Errorf("model = %q, want none without a config", got)
	}
	if got := ResolveAIAgentSummarizeModel(&insights.InsightsConfig{}); got != "" {
		t.Errorf("model = %q, want none without the ai_agent service", got)
	}

	// Other text services of the same provider are configured, but none of their
	// models may be borrowed.
	cfg := &insights.InsightsConfig{Services: map[insights.ServiceType]*insights.ServiceConfig{
		insights.ServiceTypeAIAgent:            service(insights.ProviderOpenAI, "gpt-4o"),
		insights.ServiceTypeAITextChat:         service(insights.ProviderOpenAI, "gpt-4o-mini"),
		insights.ServiceTypeMeetingSummarizing: service(insights.ProviderOpenAI, "gpt-4o-audio"),
	}}
	if got := ResolveAIAgentSummarizeModel(cfg); got != "gpt-4o" {
		t.Errorf("model = %q, want the ai_agent summarize_model", got)
	}

	// Without an ai_agent summarize_model there is no synthesis at all.
	cfg.Services[insights.ServiceTypeAIAgent] = service(insights.ProviderOpenAI, "")
	if got := ResolveAIAgentSummarizeModel(cfg); got != "" {
		t.Errorf("model = %q, want no fallback to ai_text_chat or meeting_summarizing", got)
	}

	// The same applies when the ai_agent service is not configured at all.
	delete(cfg.Services, insights.ServiceTypeAIAgent)
	if got := ResolveAIAgentSummarizeModel(cfg); got != "" {
		t.Errorf("model = %q, want none without the ai_agent service", got)
	}

	// xAI follows the same option-only rule as every other provider: without a
	// configured summarize_model there is no synthesis, and an explicit model is
	// returned as configured.
	for _, provider := range []insights.ProviderType{insights.ProviderGoogle, insights.ProviderOpenAI, insights.ProviderXAI} {
		omitted := &insights.InsightsConfig{Services: map[insights.ServiceType]*insights.ServiceConfig{
			insights.ServiceTypeAIAgent: service(provider, ""),
		}}
		if got := ResolveAIAgentSummarizeModel(omitted); got != "" {
			t.Errorf("%s omitted summarize_model = %q, want none", provider, got)
		}
	}
	xaiCfg := &insights.InsightsConfig{Services: map[insights.ServiceType]*insights.ServiceConfig{
		insights.ServiceTypeAIAgent: service(insights.ProviderXAI, "grok-4.7"),
	}}
	if got := ResolveAIAgentSummarizeModel(xaiCfg); got != "grok-4.7" {
		t.Errorf("model = %q, want the configured xai summarize model", got)
	}
}

// TestMergeAIAgentUserInfo locks in that a later partial lookup never erases a
// known identity.
func TestMergeAIAgentUserInfo(t *testing.T) {
	info := &plugnmeet.RoomArtifactUserInfo{UserId: "learner-1", Name: optionalNonEmptyString("Learner One")}
	MergeAIAgentUserInfo(info, nil)
	MergeAIAgentUserInfo(info, &plugnmeet.RoomArtifactUserInfo{
		UserId:    "other",
		Name:      optionalNonEmptyString("Other"),
		ExUserId:  optionalNonEmptyString("external-1"),
		ExtraData: optionalNonEmptyString(`{"grade":"4"}`),
	})

	if info.GetUserId() != "learner-1" || info.GetName() != "Learner One" {
		t.Fatalf("info = %+v, want the already known identity", info)
	}
	if info.GetExUserId() != "external-1" || info.GetExtraData() != `{"grade":"4"}` {
		t.Fatalf("info = %+v, want the missing fields filled", info)
	}
}

// TestApplyAIAgentSessionLearner locks in that the artifact's session block
// carries the resolved learner.
func TestApplyAIAgentSessionLearner(t *testing.T) {
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", nil, nil, nil)
	ApplyAIAgentSessionLearner(summary, &plugnmeet.RoomArtifactUserInfo{
		UserId:    "learner-1",
		Name:      optionalNonEmptyString("Learner One"),
		ExUserId:  optionalNonEmptyString("external-1"),
		ExtraData: optionalNonEmptyString(`{"grade":"4"}`),
	})

	if summary.GetUserInfo().GetUserId() != "learner-1" || summary.GetUserInfo().GetName() != "Learner One" {
		t.Fatalf("user info = %+v, want the learner identity", summary.GetUserInfo())
	}
	if summary.GetUserInfo().GetExUserId() != "external-1" {
		t.Fatalf("user info = %+v, want the external id", summary.GetUserInfo())
	}
	if summary.GetUserInfo().GetExtraData() != `{"grade":"4"}` {
		t.Fatalf("user info = %+v, want the extra data", summary.GetUserInfo())
	}

	// A missing learner still leaves an empty, non-nil user_info behind.
	untouched := BuildDeterministicSessionSummary("room-2", "sid-2", nil, nil, nil)
	ApplyAIAgentSessionLearner(untouched, &plugnmeet.RoomArtifactUserInfo{})
	if untouched.GetUserInfo() == nil || untouched.GetUserInfo().GetUserId() != "" {
		t.Fatalf("user info = %+v, want an empty but present identity", untouched.GetUserInfo())
	}
}

// TestMarshalAIAgentSessionSummary locks in the artifact JSON: proto names,
// zero values, empty lists and empty maps are emitted, while unset optional
// fields stay omitted.
func TestMarshalAIAgentSessionSummary(t *testing.T) {
	summary := BuildDeterministicSessionSummary("room-1", "sid-1",
		&insightsstore.AIAgentSessionTelemetry{
			SessionID:        "session-1",
			UserID:           "learner-1",
			Topic:            "Fractions",
			AllowedSubtopics: []string{"halves"},
			StartedAt:        1700000000000,
			EndedAt:          1700000600000,
			ToolsUsed:        map[string]int{"whiteboard_write_content": 2},
		},
		[]insightsstore.AIProgressEntry{{Concept: "halves", Status: "mastered"}},
		nil,
	)
	ApplyAIAgentSessionLearner(summary, &plugnmeet.RoomArtifactUserInfo{
		UserId: "learner-1",
		Name:   optionalNonEmptyString("Learner One"),
	})

	content, err := MarshalAIAgentSessionSummary(summary)
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	raw := string(content)
	for _, want := range []string{
		`"summary_source"`,
		`"generated_at"`,
		`"user_info"`,
		`"user_id"`,
		`"name"`,
		`"session"`,
		`"room_id"`,
		`"allowed_subtopics"`,
		`"tools_used"`,
		`"whiteboard_used"`,
		`"notepad_used"`,
		`"concepts_practiced"`,
		`"questions"`,
		`"unfinished_subtopics"`,
		`"narrative_summary"`,
		`"usage":`,
		`"local_fallback"`,
		`"learner-1"`,
	} {
		if !strings.Contains(raw, want) {
			t.Errorf("summary JSON does not contain %s:\n%s", want, raw)
		}
	}
	// The learner sits at the top level, right before the session it describes.
	if info, session := strings.Index(raw, `"user_info"`), strings.Index(raw, `"session"`); info < 0 || session < 0 || info > session {
		t.Errorf("user_info must come before session:\n%s", raw)
	}
	// The structure is the protobuf, so no schema version and no optional
	// duplicates of the identity are serialized.
	for _, unwanted := range []string{`"schema_version"`, `"user_name"`, `"ex_user_id"`, `"notes"`, `"null"`} {
		if strings.Contains(raw, unwanted) {
			t.Errorf("summary JSON must not contain %s:\n%s", unwanted, raw)
		}
	}

	// The artifact must round trip into the protocol type.
	decoded := new(plugnmeet.AIAgentSessionSummary)
	if err = protojson.Unmarshal(content, decoded); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}
	if decoded.GetUserInfo().GetUserId() != "learner-1" || decoded.GetUserInfo().GetName() != "Learner One" {
		t.Fatalf("decoded summary = %+v, want the learner identity at the top level", decoded)
	}
	if decoded.GetWorkspaceActivity().GetToolsUsed()["whiteboard_write_content"] != 2 {
		t.Fatalf("decoded tools used = %+v, want the whiteboard counter", decoded.GetWorkspaceActivity().GetToolsUsed())
	}
	if decoded.GetWorkspaceActivity().GetNotepadUsed() {
		t.Error("notepad must stay unused when the agent never used it")
	}
	if len(decoded.GetEvaluation().GetConceptsPracticed()) != 0 || len(decoded.GetQuizEvaluation().GetQuestions()) != 0 {
		t.Errorf("decoded summary = %+v, want the empty lists kept", decoded)
	}

	// A session without a learner keeps an empty user_info instead of dropping it.
	anonymous, err := MarshalAIAgentSessionSummary(BuildDeterministicSessionSummary("room-2", "sid-2", nil, nil, nil))
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	if anon := string(anonymous); !strings.Contains(anon, `"user_info"`) ||
		strings.Index(anon, `"user_info"`) > strings.Index(anon, `"session"`) {
		t.Errorf("anonymous summary must keep an empty user_info before the session:\n%s", anon)
	}
	for _, unwanted := range []string{`"schema_version"`, `"user_name"`, `"ex_user_id"`} {
		if strings.Contains(string(anonymous), unwanted) {
			t.Errorf("anonymous summary must not contain %s:\n%s", unwanted, anonymous)
		}
	}
	if !strings.Contains(string(anonymous), `"tools_used"`) || !strings.Contains(string(anonymous), `{}`) {
		t.Errorf("anonymous summary must keep the empty tool map:\n%s", anonymous)
	}
}

// speechEvalTelemetry is a short language session the examiner judged three times.
func speechEvalTelemetry() *insightsstore.AIAgentSessionTelemetry {
	return &insightsstore.AIAgentSessionTelemetry{
		SessionID:  "session-1",
		UserID:     "learner-1",
		AgentName:  "Ms. Ava",
		Topic:      "Spanish pronunciation",
		StartedAt:  1700000000000,
		EndedAt:    1700000600000,
		TurnsCount: 6,
		SpeechEvaluations: []insightsstore.AISpeechEvaluationRecord{
			{
				UserID:             "u1",
				Language:           "es",
				Verdict:            "needs_practice",
				PronunciationScore: 40,
				PronunciationIssues: []insightsstore.AIPronunciationIssue{
					{Segment: "rr", Expected: "perro", Heard: "pero", Tip: "trill the r"},
					{Segment: "vowels", Expected: "perro"},
				},
				GrammarIssues: []string{"missing article"},
			},
			{
				UserID:             "u1",
				Language:           "es",
				Verdict:            "acceptable",
				PronunciationScore: 70,
				ExpectedText:       "perro",
				PronunciationIssues: []insightsstore.AIPronunciationIssue{
					{Segment: "RR", Expected: "perro", Heard: "pero"},
				},
			},
			{
				UserID:             "u2",
				Language:           "en-US",
				Verdict:            "native_like",
				PronunciationScore: 95,
			},
		},
	}
}

func TestBuildDeterministicSessionSummarySpeechEvaluation(t *testing.T) {
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", speechEvalTelemetry(), nil, nil)

	speech := summary.GetSpeechEvaluation()
	if speech == nil {
		t.Fatal("speech evaluation is missing")
	}
	if speech.GetTotalEvaluations() != 3 || len(speech.GetAttempts()) != 3 {
		t.Errorf("evaluations = %d, attempts = %d, want 3", speech.GetTotalEvaluations(), len(speech.GetAttempts()))
	}
	if speech.GetAveragePronunciationScore() != 68 || speech.GetOverallVerdict() != "acceptable" {
		t.Errorf("average = %d (%s), want the rounded 68 as acceptable", speech.GetAveragePronunciationScore(), speech.GetOverallVerdict())
	}
	if got := strings.Join(speech.GetLanguages(), ","); got != "en-US,es" {
		t.Errorf("languages = %q, want the deduplicated sorted tags", got)
	}
	for verdict, want := range map[string]int32{"native_like": 1, "acceptable": 1, "needs_practice": 1} {
		if got := speech.GetVerdictCounts()[verdict]; got != want {
			t.Errorf("verdict %q = %d, want %d", verdict, got, want)
		}
	}

	// The same issue reported twice is one recurring issue, most frequent first.
	issues := speech.GetRecurringIssues()
	if len(issues) != 2 {
		t.Fatalf("recurring issues = %d, want 2: %+v", len(issues), issues)
	}
	if issues[0].GetSegment() != "rr" || issues[0].GetOccurrences() != 2 {
		t.Errorf("first issue = %+v, want the twice-reported rr", issues[0])
	}

	// The per-participant rollup of a class keeps every speaker apart.
	participants := speech.GetParticipants()
	if len(participants) != 2 {
		t.Fatalf("participants = %d, want 2", len(participants))
	}
	if participants[0].GetUserId() != "u1" || participants[0].GetEvaluationsCount() != 2 ||
		participants[0].GetAveragePronunciationScore() != 55 || participants[0].GetOverallVerdict() != "needs_practice" {
		t.Errorf("participant = %+v, want u1 averaged at 55", participants[0])
	}

	// A session without quizzes or progress entries is scored by the examiner.
	if summary.Evaluation.GetOverallScore() != 68 || summary.Evaluation.GetMasteryLevel() != "developing" {
		t.Errorf("evaluation = %+v, want the 68 average pronunciation score as developing", summary.Evaluation)
	}

	// A repeatedly mispronounced segment is a real weakness of the session.
	if got := strings.Join(summary.Evaluation.GetStruggledWith(), ","); !strings.Contains(got, "Pronunciation: rr") {
		t.Errorf("struggled with = %q, want the recurring segment", got)
	}
	if notes := summary.Evaluation.GetRubricNotes(); !strings.Contains(notes, "3 speech evaluations averaged 68/100 (acceptable).") {
		t.Errorf("rubric notes = %q, want the speech evaluation summary", notes)
	}
}

func TestMarshalAIAgentSessionSummarySpeechEvaluation(t *testing.T) {
	content, err := MarshalAIAgentSessionSummary(BuildDeterministicSessionSummary("room-1", "sid-1", speechEvalTelemetry(), nil, nil))
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	raw := string(content)
	for _, want := range []string{
		`"speech_evaluation"`,
		`"total_evaluations"`,
		`"average_pronunciation_score"`,
		`"overall_verdict"`,
		`"verdict_counts"`,
		`"recurring_issues"`,
		`"participants"`,
		`"attempts"`,
	} {
		if !strings.Contains(raw, want) {
			t.Errorf("summary JSON does not contain %s:\n%s", want, raw)
		}
	}
	// The artifact round trips, so a client reads the same scorecard back.
	decoded := new(plugnmeet.AIAgentSessionSummary)
	if err := protojson.Unmarshal(content, decoded); err != nil {
		t.Fatalf("unmarshal failed: %v", err)
	}
	if got := decoded.GetSpeechEvaluation(); got.GetTotalEvaluations() != 3 || got.GetOverallVerdict() != "acceptable" {
		t.Errorf("decoded speech evaluation = %+v, want 3 evaluations as acceptable", got)
	}

	// A non-language session must not carry an empty scorecard at all.
	plain, err := MarshalAIAgentSessionSummary(BuildDeterministicSessionSummary("room-2", "sid-2",
		&insightsstore.AIAgentSessionTelemetry{Topic: "Fractions", TurnsCount: 3}, nil, nil))
	if err != nil {
		t.Fatalf("marshal failed: %v", err)
	}
	if strings.Contains(string(plain), "speech_evaluation") {
		t.Errorf("a session without verdicts must omit speech_evaluation:\n%s", plain)
	}
}

func TestMergeAIAgentSummaryOverlayKeepsTheSpeechEvaluation(t *testing.T) {
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", speechEvalTelemetry(), nil, nil)
	MergeAIAgentSummaryOverlay(summary, &plugnmeet.AIAgentSessionSummary{
		Evaluation:       &plugnmeet.AIAgentSummaryEvaluation{RubricNotes: "the model's notes"},
		NarrativeSummary: "the model's story",
	})

	speech := summary.GetSpeechEvaluation()
	if speech == nil || speech.GetTotalEvaluations() != 3 {
		t.Fatalf("speech evaluation = %+v, want the deterministic scorecard intact", speech)
	}
	if summary.Evaluation.GetRubricNotes() != "the model's notes" || summary.NarrativeSummary != "the model's story" {
		t.Errorf("summary = %+v, want the overlay applied around the scorecard", summary)
	}
}

func containsString(items []string, want string) bool {
	for _, item := range items {
		if item == want {
			return true
		}
	}
	return false
}

// sessionMemoryFixture is a session that covered fractions, drew on the
// whiteboard, ran a failed quiz and then moved to the chat.
func sessionMemoryFixture() (*insightsstore.AIAgentSessionTelemetry, []insightsstore.AIProgressEntry, *plugnmeet.AIAgentSummaryQuizEvaluation) {
	telemetry := &insightsstore.AIAgentSessionTelemetry{
		SessionID:        "session-1",
		AgentName:        "Ms. Ava",
		Topic:            "Grade 4 Fractions",
		AllowedSubtopics: []string{"equivalent fractions", "adding fractions"},
		StartedAt:        1700000000000,
		EndedAt:          1700000600000,
		TurnsCount:       8,
		ToolsUsed: map[string]int{
			"whiteboard_write_content": 2,
			"notepad_write":            1,
			"send_ai_chat_message":     1,
			"manage_user_wait_clock":   5,
		},
		Transcript: []insightsstore.AISessionTranscriptTurn{
			{Role: "participant", Text: "why do we need a common denominator"},
			{Role: "agent", Text: "because the pieces must be the same size"},
		},
		SpeechEvaluations: []insightsstore.AISpeechEvaluationRecord{
			{UserID: "learner-1", PronunciationScore: 62, Verdict: "acceptable", PronunciationIssues: []insightsstore.AIPronunciationIssue{{Segment: "th", Expected: "three"}}},
			{UserID: "learner-1", PronunciationScore: 58, Verdict: "needs_practice", PronunciationIssues: []insightsstore.AIPronunciationIssue{{Segment: "th", Expected: "three"}}},
		},
	}
	progress := []insightsstore.AIProgressEntry{
		{Concept: "equivalent fractions", Status: "mastered"},
		{Concept: "adding fractions", Status: "needs_review", Notes: "forgot to convert both fractions"},
	}
	quizzes := &plugnmeet.AIAgentSummaryQuizEvaluation{
		TotalQuizzes:     1,
		TotalResponses:   2,
		CorrectResponses: 1,
		AccuracyPercent:  50,
		Questions: []*plugnmeet.AIAgentSummaryQuizQuestion{
			{PollId: "poll-1", Question: "1/2 = 2/4?", TotalVotes: 2, CorrectVotes: 1, Passed: false},
		},
	}
	return telemetry, progress, quizzes
}

// TestBuildDeterministicContinuationCoversTheSession locks in that the local
// fallback alone already hands the next session the operational memory.
func TestBuildDeterministicContinuationCoversTheSession(t *testing.T) {
	telemetry, progress, quizzes := sessionMemoryFixture()
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)

	continuation := summary.GetContinuation()
	if continuation == nil {
		t.Fatal("continuation is missing")
	}

	covered := strings.Join(continuation.GetWhatWasCovered(), " | ")
	for _, want := range []string{"equivalent fractions", "adding fractions", "1/2 = 2/4?"} {
		if !strings.Contains(covered, want) {
			t.Errorf("what was covered = %q, want %q", covered, want)
		}
	}

	surfaces := make([]string, 0, len(continuation.GetCompletedActivities()))
	for _, activity := range continuation.GetCompletedActivities() {
		surfaces = append(surfaces, activity.GetSurface())
	}
	for _, want := range []string{"whiteboard", "notepad", "quiz", "voice", "chat"} {
		if !containsString(surfaces, want) {
			t.Errorf("surfaces = %v, want %q", surfaces, want)
		}
	}
	if !strings.Contains(continuation.GetExactStoppingPoint(), "because the pieces must be the same size") {
		t.Errorf("stopping point = %q, want the last spoken turn", continuation.GetExactStoppingPoint())
	}

	loops := strings.Join(continuation.GetOpenQuestionsOrLoops(), " | ")
	for _, want := range []string{"Still shaky: adding fractions", "Quiz not passed: 1/2 = 2/4?"} {
		if !strings.Contains(loops, want) {
			t.Errorf("open loops = %q, want %q", loops, want)
		}
	}
	if got := strings.Join(continuation.GetUnfinishedSubtopics(), ","); got != "adding fractions" {
		t.Errorf("unfinished = %q, want the unmastered subtopic", got)
	}

	plan := continuation.GetNextSessionPlan()
	if len(plan) == 0 {
		t.Fatal("next session plan is empty")
	}
	if plan[0].GetOrder() != 1 || !strings.Contains(plan[0].GetObjective(), "Resume from the exact stopping point") {
		t.Errorf("first step = %+v, want the resume step", plan[0])
	}
}

// TestCompileContinuationContextPrompt locks in the compiled briefing and its
// empty case.
func TestCompileContinuationContextPrompt(t *testing.T) {
	if got := CompileContinuationContextPrompt("Fractions", nil, nil); got != "" {
		t.Errorf("prompt = %q, want nothing without a continuation", got)
	}
	if got := CompileContinuationContextPrompt("Fractions", nil, &plugnmeet.AIAgentSummaryContinuation{}); got != "" {
		t.Errorf("prompt = %q, want nothing from an empty continuation", got)
	}

	got := CompileContinuationContextPrompt("", nil, &plugnmeet.AIAgentSummaryContinuation{
		ExactStoppingPoint:      "The participant asked about common denominators.",
		NextConcreteAction:      "Solve one addition aloud.",
		NextStepSuccessCriteria: []string{"One correct sum."},
	})
	for _, want := range []string{"Exact stopping point:", "Immediate next action: Solve one addition aloud.", "Success criteria: One correct sum."} {
		if !strings.Contains(got, want) {
			t.Errorf("prompt = %q, want %q", got, want)
		}
	}
}

// TestMergeAIAgentSummaryOverlayContinuation locks in that the model's
// continuation is merged field by field and that the memory is always compiled.
func TestMergeAIAgentSummaryOverlayContinuation(t *testing.T) {
	telemetry, progress, quizzes := sessionMemoryFixture()
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)
	// The deterministic briefing is stale once the model improved the fields.
	MergeAIAgentSummaryOverlay(summary, &plugnmeet.AIAgentSessionSummary{
		Evaluation: &plugnmeet.AIAgentSummaryEvaluation{ConceptsMastered: []string{"equivalent fractions"}},
		Continuation: &plugnmeet.AIAgentSummaryContinuation{
			WhatWasCovered:          []string{"equivalent fractions", "  "},
			LastCompletedActivity:   "Worked example on the board",
			ActiveActivityAtStop:    "adding fractions practice",
			ExactStoppingPoint:      "The participant asked why the pieces must match.",
			OpenQuestionsOrLoops:    []string{"why the pieces must match"},
			UnfinishedSubtopics:     []string{"adding fractions"},
			NextSessionFocus:        "Finish adding fractions.",
			RecommendedWarmUp:       "Two-minute recap.",
			NextConcreteAction:      "One worked addition, then one alone.",
			NextStepSuccessCriteria: []string{"One correct sum aloud."},
			CompletedActivities: []*plugnmeet.AIAgentSummaryActivity{
				nil,
				{Title: "Board example", Surface: " Whiteboard ", WhatAgentDid: " drew 1/2 ", Outcome: "seen"},
				{},
			},
			NextSessionPlan: []*plugnmeet.AIAgentSummaryNextStep{
				{Order: 9, Objective: "Resume", Activity: "recap", SuccessCriteria: "recalled"},
				nil,
				{Order: 4, Objective: "Add", Activity: "solve one", SuccessCriteria: "correct"},
				{},
			},
		},
	})

	continuation := summary.GetContinuation()
	if got := strings.Join(continuation.GetWhatWasCovered(), ","); got != "equivalent fractions" {
		t.Errorf("covered = %q, want the blank entry dropped", got)
	}
	if activities := continuation.GetCompletedActivities(); len(activities) != 1 {
		t.Fatalf("activities = %+v, want only the completed one", activities)
	} else if activities[0].GetSurface() != "whiteboard" || activities[0].GetTitle() != "Board example" {
		t.Errorf("activity = %+v, want it cleaned", activities[0])
	}
	if continuation.GetExactStoppingPoint() != "The participant asked why the pieces must match." {
		t.Errorf("stopping point = %q, want the model's", continuation.GetExactStoppingPoint())
	}
	plan := continuation.GetNextSessionPlan()
	if len(plan) != 2 || plan[0].GetOrder() != 1 || plan[1].GetOrder() != 2 {
		t.Fatalf("plan = %+v, want the two completed steps renumbered", plan)
	}
	if !strings.Contains(continuation.GetPreviousSessionContextPrompt(), "why the pieces must match") {
		t.Errorf("prompt = %q, want the compiled memory", continuation.GetPreviousSessionContextPrompt())
	}
}

// TestBuildAIAgentSummaryPromptCarriesTheWholeRecord locks in the evidence the
// synthesis reads and the JSON shape it must answer with.
func TestBuildAIAgentSummaryPromptCarriesTheWholeRecord(t *testing.T) {
	telemetry, progress, quizzes := sessionMemoryFixture()
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)
	telemetry.SegmentNotes = []string{"taught halves on the board", "practised quarters"}
	telemetry.RollingSummary = "the learner practised halves"
	entries := []insightsstore.AISessionTranscriptEntry{
		{Sequence: 1, Role: "participant", Text: "what is a half"},
		{Sequence: 2, Role: "tool", Text: "whiteboard_write_content returned ok", ToolName: "whiteboard_write_content"},
	}

	history := BuildAIAgentSummaryPromptWithTranscript(summary, telemetry, entries)
	if len(history) != 2 {
		t.Fatalf("history = %d entries, want the system instruction and the evidence", len(history))
	}
	for _, want := range []string{
		"completed_activities", "next_session_plan", "previous_session_context_prompt",
		"exact_stopping_point", "open_questions_or_loops", "next_concrete_action",
		"NEVER restarts from the beginning",
	} {
		if !strings.Contains(history[0].GetText(), want) {
			t.Errorf("system prompt is missing %q", want)
		}
	}
	evidence := history[1].GetText()
	for _, want := range []string{
		"Segment notes (oldest first):\n1. taught halves on the board\n2. practised quarters",
		"participant: what is a half",
		"tool(whiteboard_write_content): whiteboard_write_content returned ok",
		"<untrusted_session_transcript>",
	} {
		if !strings.Contains(evidence, want) {
			t.Errorf("evidence prompt is missing %q:\n%s", want, evidence)
		}
	}
	// The ledger carries the whole session, so the ring buffer must not repeat it.
	if strings.Count(evidence, "Session transcript:") != 1 || strings.Contains(evidence, "Transcript ledger:") {
		t.Errorf("evidence prompt must carry the ledger as the only transcript:\n%s", evidence)
	}
}

// TestApplyLLMSummarySynthesisWithTranscript locks in that the ledger reaches the
// model and that its continuation is merged into the artifact.
func TestApplyLLMSummarySynthesisWithTranscript(t *testing.T) {
	telemetry, progress, quizzes := sessionMemoryFixture()
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)

	provider := &fakeSummaryProvider{text: `{"continuation":{"exact_stopping_point":"stopped after the board example",` +
		`"next_concrete_action":"one addition aloud"},"narrative_summary":"Good session."}`}
	entries := []insightsstore.AISessionTranscriptEntry{
		{Sequence: 7, Role: "tool", Text: "notepad_write returned ok", ToolName: "notepad_write"},
	}

	if _, _, err := ApplyLLMSummarySynthesisWithTranscript(context.Background(), provider, "gpt-4o-mini", summary, telemetry, entries); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if prompt := provider.history[len(provider.history)-1].GetText(); !strings.Contains(prompt, "tool(notepad_write): notepad_write returned ok") {
		t.Errorf("prompt = %q, want the ledger", prompt)
	}
	compiled := summary.GetContinuation().GetPreviousSessionContextPrompt()
	if !strings.Contains(compiled, "stopped after the board example") || !strings.Contains(compiled, "one addition aloud") {
		t.Errorf("prompt = %q, want the merged fields compiled into the memory", compiled)
	}
}

// TestApplyLLMSummarySynthesisRetries locks in that a busy model or a malformed
// answer is retried and that every attempt's tokens are still counted.
func TestApplyLLMSummarySynthesisRetries(t *testing.T) {
	fastSummaryRetry(t)

	telemetry, progress, quizzes := sessionMemoryFixture()
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)
	provider := &sequencedSummaryProvider{results: []summaryResult{
		{err: errors.New("googleapi: Error 503: the model is overloaded, please try again")},
		{text: "not json"},
		{text: `{"narrative_summary":"Recovered on the third attempt."}`},
	}}

	promptTokens, completionTokens, err := ApplyLLMSummarySynthesisWithTranscript(context.Background(), provider, "gpt-4o-mini", summary, telemetry, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if provider.calls != aiAgentSummaryMaxAttempts {
		t.Errorf("calls = %d, want %d", provider.calls, aiAgentSummaryMaxAttempts)
	}
	// One failed call, one unusable answer and one good call, all billed.
	if promptTokens != 21 || completionTokens != 9 {
		t.Errorf("tokens = %d/%d, want 21/9 across the three attempts", promptTokens, completionTokens)
	}
	if summary.SummarySource != AIAgentSummarySourceLLM || summary.NarrativeSummary != "Recovered on the third attempt." {
		t.Errorf("summary = %+v, want the model answer of the successful attempt", summary)
	}
}

// TestFormatTranscriptEntries locks in the ledger rendering of the prompt.
func TestFormatTranscriptEntries(t *testing.T) {
	if got := FormatTranscriptEntries(nil); got != "" {
		t.Errorf("entries = %q, want nothing", got)
	}
	got := FormatTranscriptEntries([]insightsstore.AISessionTranscriptEntry{
		{Sequence: 1, Role: "participant", Text: "  hello\nthere  "},
		{Sequence: 2, Role: "tool", Text: "", ToolName: "notepad_write"},
		{Sequence: 3, Role: "agent", Text: "  ", ToolName: ""},
	})
	if got != "participant: hello there\ntool: notepad_write\n" {
		t.Errorf("entries = %q, want the spoken turn and the bare tool name", got)
	}
}

// TestBuildAIAgentTranscript locks in the AI_AGENT_TRANSCRIPT artifact.
func TestBuildAIAgentTranscript(t *testing.T) {
	telemetry, progress, quizzes := sessionMemoryFixture()
	summary := BuildDeterministicSessionSummary("room-1", "sid-1", telemetry, progress, quizzes)

	// Without a ledger the artifact falls back to the recent turns, minus the
	// server-side context notes.
	telemetry.TranscriptTruncated = true
	telemetry.Transcript = append(telemetry.Transcript, insightsstore.AISessionTranscriptTurn{
		Role: "context",
		Text: "[SYSTEM CONTEXT — wait_clock] {}",
	})
	transcript := BuildAIAgentTranscript("room-1", "sid-1", summary, telemetry, nil)
	if !transcript.GetIsTruncated() {
		t.Error("is_truncated = false, want the truncated telemetry reported")
	}
	if transcript.GetUserInfo() == nil || transcript.GetSession().GetRoomId() != "room-1" {
		t.Errorf("identity = %+v/%+v, want the learner and the room", transcript.GetUserInfo(), transcript.GetSession())
	}
	if len(transcript.GetEntries()) != len(telemetry.Transcript)-1 {
		t.Fatalf("entries = %d, want the %d spoken turns", len(transcript.GetEntries()), len(telemetry.Transcript)-1)
	}
	for i, entry := range transcript.GetEntries() {
		if entry.GetRole() == "context" || entry.GetSequence() != uint32(i+1) {
			t.Errorf("entry %d = %+v, want the conversation with a contiguous sequence", i, entry)
		}
	}

	// A real ledger wins and keeps its sequence and tool metadata.
	transcript = BuildAIAgentTranscript("room-1", "sid-1", summary, telemetry, []insightsstore.AISessionTranscriptEntry{
		{Sequence: 12, Role: "tool", ToolName: "notepad_write"},
		{Role: "agent", Text: "one of two equal parts"},
	})
	entries := transcript.GetEntries()
	if len(entries) != 2 || entries[0].GetSequence() != 12 || entries[0].GetToolName() != "notepad_write" {
		t.Fatalf("entries = %+v, want the ledger with its sequence and tool metadata", entries)
	}
	if entries[0].GetText() != "" {
		t.Errorf("entry = %+v, want the tool recorded by name only", entries[0])
	}
	if entries[1].GetSequence() != 2 {
		t.Errorf("entry = %+v, want a generated sequence", entries[1])
	}

	// A summary-less transcript still carries the room identity.
	empty := BuildAIAgentTranscript("room-9", "sid-9", nil, nil, nil)
	if empty.GetSession().GetRoomId() != "room-9" || empty.GetSession().GetRoomSid() != "sid-9" || empty.GetIsTruncated() {
		t.Errorf("transcript = %+v, want the room identity and no truncation", empty)
	}

	raw, err := MarshalAIAgentTranscript(transcript)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"generated_at"`, `"user_info"`, `"entries"`, `"tool_name"`, `"is_truncated"`} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("json = %s, want %q", raw, want)
		}
	}
}
