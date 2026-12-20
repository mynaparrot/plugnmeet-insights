package store

import (
	"context"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestAIKnowledgeDocumentRoundTrip(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()
	url, other := "https://docs.example.com/plans", "https://docs.example.com/pricing"

	if _, found, err := s.GetAIKnowledgeDocument(ctx, "room-kb", url); err != nil || found {
		t.Fatalf("a cold cache must miss (found %v, err %v)", found, err)
	}

	key := AiAgentKnowledgeCacheKey("room-kb", url)
	if want := AiAgentRedisKey + ":room-kb:kb:"; !strings.HasPrefix(key, want) {
		t.Errorf("knowledge key %q must start with %q", key, want)
	}
	if key == AiAgentKnowledgeCacheKey("room-kb", other) || key != AiAgentKnowledgeCacheKey("room-kb", url) {
		t.Error("the key must be stable per url and distinct across urls")
	}

	ttl := 5 * time.Minute
	if err := s.SetAIKnowledgeDocument(ctx, "room-kb", url, `{"text":"hello"}`, ttl); err != nil {
		t.Fatal(err)
	}
	value, found, err := s.GetAIKnowledgeDocument(ctx, "room-kb", url)
	if err != nil || !found || value != `{"text":"hello"}` {
		t.Fatalf("value = %q, found %v, err %v", value, found, err)
	}
	if left, err := rc.TTL(ctx, key).Result(); err != nil || left > ttl || left <= 0 {
		t.Errorf("ttl = %s (err %v), want at most %s", left, err, ttl)
	}
	if _, found, _ := s.GetAIKnowledgeDocument(ctx, "room-kb", other); found {
		t.Error("another url must not hit the cache")
	}
}

func TestDeleteAIKnowledgeDocumentDropsThePair(t *testing.T) {
	s, _ := newMCPTestService(t)
	ctx := context.Background()
	url, other := "https://docs.example.com/plans", "https://docs.example.com/pricing"
	ttl := 5 * time.Minute

	for _, rawURL := range []string{url, other} {
		if err := s.SetAIKnowledgeDocument(ctx, "room-kb", rawURL, `{"text":"hello"}`, ttl); err != nil {
			t.Fatal(err)
		}
		if err := s.SetAIKnowledgeMetadata(ctx, "room-kb", rawURL, `{"summary":"Plans"}`, ttl); err != nil {
			t.Fatal(err)
		}
	}

	if err := s.DeleteAIKnowledgeDocument(ctx, "room-kb", url); err != nil {
		t.Fatal(err)
	}

	if _, found, _ := s.GetAIKnowledgeDocument(ctx, "room-kb", url); found {
		t.Error("the document must be deleted")
	}
	if _, found, _ := s.GetAIKnowledgeMetadata(ctx, "room-kb", url); found {
		t.Error("the guide of the deleted document must be deleted too")
	}
	if _, found, _ := s.GetAIKnowledgeDocument(ctx, "room-kb", other); !found {
		t.Error("another url's document must stay")
	}
	if _, found, _ := s.GetAIKnowledgeMetadata(ctx, "room-kb", other); !found {
		t.Error("another url's guide must stay")
	}
}

func TestAIKnowledgeMetadataRoundTrip(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()
	url, other := "https://docs.example.com/plans", "https://docs.example.com/pricing"

	if _, found, err := s.GetAIKnowledgeMetadata(ctx, "room-kb", url); err != nil || found {
		t.Fatalf("a cold cache must miss (found %v, err %v)", found, err)
	}

	key := AiAgentKnowledgeMetadataCacheKey("room-kb", url)
	if want := AiAgentRedisKey + ":room-kb:kbmeta:"; !strings.HasPrefix(key, want) {
		t.Errorf("metadata key %q must start with %q", key, want)
	}
	if key == AiAgentKnowledgeCacheKey("room-kb", url) || key != AiAgentKnowledgeMetadataCacheKey("room-kb", url) {
		t.Error("the metadata key must be stable per url and distinct from the document key")
	}

	ttl := 5 * time.Minute
	if err := s.SetAIKnowledgeMetadata(ctx, "room-kb", url, `{"summary":"Plans"}`, ttl); err != nil {
		t.Fatal(err)
	}
	value, found, err := s.GetAIKnowledgeMetadata(ctx, "room-kb", url)
	if err != nil || !found || value != `{"summary":"Plans"}` {
		t.Fatalf("value = %q, found %v, err %v", value, found, err)
	}
	if left, err := rc.TTL(ctx, key).Result(); err != nil || left > ttl || left <= 0 {
		t.Errorf("ttl = %s (err %v), want at most %s", left, err, ttl)
	}
	if _, found, _ := s.GetAIKnowledgeMetadata(ctx, "room-kb", other); found {
		t.Error("another url must not hit the metadata cache")
	}
}

func TestAIQuizMetadataRoundTrip(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	if _, _, found, err := s.GetAIQuizMetadata(ctx, "room-quiz", "poll-1"); err != nil || found {
		t.Fatalf("a missing quiz must report found=false (found %v, err %v)", found, err)
	}

	if err := s.SaveAIQuizMetadata(ctx, "room-quiz", "poll-1", 2, "went is irregular"); err != nil {
		t.Fatal(err)
	}
	index, explanation, found, err := s.GetAIQuizMetadata(ctx, "room-quiz", "poll-1")
	if err != nil || !found || index != 2 || explanation != "went is irregular" {
		t.Fatalf("metadata = (%d, %q, %v, %v)", index, explanation, found, err)
	}
	if left, err := rc.TTL(ctx, aiAgentQuizKey("room-quiz", "poll-1")).Result(); err != nil || left > s.defaultTTL || left <= 0 {
		t.Errorf("ttl = %s (err %v), want at most %s", left, err, s.defaultTTL)
	}
	if _, _, found, _ := s.GetAIQuizMetadata(ctx, "room-quiz", "poll-2"); found {
		t.Error("another poll must not resolve the answer key")
	}
}

func TestAILearningProgressRoundTrip(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	if entries, err := s.GetAILearningProgress(ctx, "room-progress"); err != nil || len(entries) != 0 {
		t.Fatalf("empty room = %+v (err %v)", entries, err)
	}

	first := AIProgressEntry{Concept: "past tense", Status: "practicing", Notes: "mixes went/goed"}
	second := AIProgressEntry{Concept: "articles", Status: "introduced"}
	for _, entry := range []AIProgressEntry{first, second} {
		if err := s.RecordAILearningProgress(ctx, "room-progress", entry); err != nil {
			t.Fatal(err)
		}
	}

	entries, err := s.GetAILearningProgress(ctx, "room-progress")
	if err != nil || len(entries) != 2 {
		t.Fatalf("entries = %+v (err %v)", entries, err)
	}
	if got := entries["past tense"]; got != first {
		t.Errorf("entry = %+v, want %+v", got, first)
	}

	// A later observation of the same concept replaces the earlier one.
	mastered := AIProgressEntry{Concept: "past tense", Status: "mastered"}
	if err := s.RecordAILearningProgress(ctx, "room-progress", mastered); err != nil {
		t.Fatal(err)
	}
	if entries, _ := s.GetAILearningProgress(ctx, "room-progress"); len(entries) != 2 || entries["past tense"].Status != "mastered" {
		t.Errorf("entries = %+v, want the concept updated in place", entries)
	}
	if left, err := rc.TTL(ctx, aiAgentProgressKey("room-progress")).Result(); err != nil || left <= 0 {
		t.Errorf("the progress hash must carry a ttl (left %s, err %v)", left, err)
	}
	if entries, _ := s.GetAILearningProgress(ctx, "room-other"); len(entries) != 0 {
		t.Error("another room must not see the progress")
	}
}

func TestAIAgentSessionTelemetryRoundTrip(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	if telemetry, err := s.GetAIAgentSessionTelemetry(ctx, "room-telemetry"); err != nil || telemetry != nil {
		t.Fatalf("a room without a session must report nil (telemetry %+v, err %v)", telemetry, err)
	}
	if want := AiAgentRedisKey + ":room-telemetry:telemetry"; aiAgentTelemetryKey("room-telemetry") != want {
		t.Errorf("telemetry key = %q, want %q", aiAgentTelemetryKey("room-telemetry"), want)
	}

	want := AIAgentSessionTelemetry{
		SessionID:              "session-1",
		AgentName:              "Ms. Ava",
		Topic:                  "Grade 4 Fractions",
		AllowedSubtopics:       []string{"equivalent fractions"},
		StartedAt:              1700000000000,
		EndedAt:                1700000060000,
		EndReason:              "budget",
		TurnsCount:             7,
		OffTopicRedirectsCount: 2,
		InputTokens:            1234,
		OutputTokens:           567,
		AudioMillis:            42000,
		TextItems:              12,
		ToolsUsed:              map[string]int{"whiteboard_write_content": 3},
		Transcript: []AISessionTranscriptTurn{
			{Role: "participant", Text: "what is a quarter"},
			{Role: "agent", Text: "one of four equal parts"},
		},
	}
	if err := s.SaveAIAgentSessionTelemetry(ctx, "room-telemetry", want); err != nil {
		t.Fatal(err)
	}

	got, err := s.GetAIAgentSessionTelemetry(ctx, "room-telemetry")
	if err != nil {
		t.Fatal(err)
	}
	if got == nil {
		t.Fatal("the saved telemetry was not found")
	}
	if !reflect.DeepEqual(*got, want) {
		t.Fatalf("telemetry = %+v, want %+v", *got, want)
	}
	if left, err := rc.TTL(ctx, aiAgentTelemetryKey("room-telemetry")).Result(); err != nil || left > s.defaultTTL || left <= 0 {
		t.Errorf("telemetry ttl = %s (err %v), want at most %s", left, err, s.defaultTTL)
	}

	// A later flush replaces the previous snapshot rather than piling up.
	updated := want
	updated.TurnsCount = 9
	updated.Transcript = append(updated.Transcript, AISessionTranscriptTurn{Role: "participant", Text: "and a half?"})
	if err := s.SaveAIAgentSessionTelemetry(ctx, "room-telemetry", updated); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.GetAIAgentSessionTelemetry(ctx, "room-telemetry"); got == nil || got.TurnsCount != 9 || len(got.Transcript) != 3 {
		t.Fatalf("telemetry was not replaced: %+v", got)
	}
	if got, _ := s.GetAIAgentSessionTelemetry(ctx, "room-other"); got != nil {
		t.Error("another room must not see the telemetry")
	}
}

// A telemetry record stored before text_items existed decodes with the count
// at zero instead of failing the read.
func TestAIAgentSessionTelemetryLegacyWithoutTextItems(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	legacy := `{"session_id":"session-legacy","audio_millis":42000,"turns_count":2}`
	if err := rc.Set(ctx, aiAgentTelemetryKey("room-legacy"), legacy, s.defaultTTL).Err(); err != nil {
		t.Fatal(err)
	}
	telemetry, err := s.GetAIAgentSessionTelemetry(ctx, "room-legacy")
	if err != nil || telemetry == nil {
		t.Fatalf("legacy telemetry = %+v (err %v), want a readable record", telemetry, err)
	}
	if telemetry.SessionID != "session-legacy" || telemetry.AudioMillis != 42000 || telemetry.TurnsCount != 2 {
		t.Errorf("legacy telemetry = %+v, want the stored counters", telemetry)
	}
	if telemetry.TextItems != 0 {
		t.Errorf("legacy TextItems = %d, want zero", telemetry.TextItems)
	}
}

func TestAIAgentTranscriptLedgerRoundTrip(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	if entries, err := s.GetAIAgentTranscriptEntries(ctx, "room-tr"); err != nil || len(entries) != 0 {
		t.Fatalf("a cold ledger must be empty (entries %v, err %v)", entries, err)
	}

	want := []AISessionTranscriptEntry{
		{Sequence: 1, Timestamp: 1700000000000, Role: "participant", Text: "what is a half"},
		{Sequence: 2, Timestamp: 1700000001000, Role: "agent", Text: "one of two equal parts"},
		{Sequence: 3, Timestamp: 1700000002000, Role: "tool", ToolName: "whiteboard_write_content"},
	}
	if err := s.AppendAIAgentTranscriptEntries(ctx, "room-tr", want...); err != nil {
		t.Fatal(err)
	}

	got, err := s.GetAIAgentTranscriptEntries(ctx, "room-tr")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("entries = %+v, want %+v", got, want)
	}
	if ttl, err := rc.TTL(ctx, aiAgentTranscriptKey("room-tr")).Result(); err != nil || ttl <= 0 {
		t.Errorf("ttl = %s (err %v), want the store default", ttl, err)
	}
}

func TestAIAgentPreviousSessionContext(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	if got, err := s.GetAIAgentPreviousSessionContext(ctx, "room-p", "user-1"); err != nil || got != "" {
		t.Fatalf("a cold room must load nothing (got %q, err %v)", got, err)
	}

	key := aiAgentPrevContextKey("room-p")
	if want := AiAgentRedisKey + ":room-p:prev_context"; key != want {
		t.Fatalf("key = %q, want %q", key, want)
	}

	// The value is trimmed on the way in and read back per participant.
	if err := s.SaveAIAgentPreviousSessionContext(ctx, "room-p", "user-1", "  user memory  "); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.GetAIAgentPreviousSessionContext(ctx, "room-p", "user-1"); got != "user memory" {
		t.Errorf("context = %q, want the participant memory", got)
	}
	// Another participant reads the room-wide context instead.
	if err := s.SaveAIAgentPreviousSessionContext(ctx, "room-p", "", "room memory"); err != nil {
		t.Fatal(err)
	}
	if got, _ := s.GetAIAgentPreviousSessionContext(ctx, "room-p", "user-2"); got != "room memory" {
		t.Errorf("context = %q, want the room-wide memory", got)
	}
	if got, _ := s.GetAIAgentPreviousSessionContext(ctx, "room-p", ""); got != "room memory" {
		t.Errorf("context = %q, want the room-wide memory without a user", got)
	}

	// An empty value writes nothing, and a room without an id is ignored.
	if err := s.SaveAIAgentPreviousSessionContext(ctx, "room-p", "user-3", "   "); err != nil {
		t.Fatal(err)
	}
	if _, err := rc.HGet(ctx, key, "user-3").Result(); err == nil {
		t.Error("an empty context must not be stored")
	}
	if err := s.SaveAIAgentPreviousSessionContext(ctx, "", "user-3", "nowhere"); err != nil {
		t.Fatal(err)
	}
}

func TestDeleteAIAgentSessionData(t *testing.T) {
	s, rc := newMCPTestService(t)
	ctx := context.Background()

	if err := s.SaveAIAgentSessionTelemetry(ctx, "room-flush", AIAgentSessionTelemetry{SessionID: "session-1", TurnsCount: 2}); err != nil {
		t.Fatal(err)
	}
	if err := s.RecordAILearningProgress(ctx, "room-flush", AIProgressEntry{Concept: "past tense", Status: "practicing"}); err != nil {
		t.Fatal(err)
	}
	if err := s.AppendAIAgentTranscriptEntries(ctx, "room-flush",
		AISessionTranscriptEntry{Sequence: 1, Role: "participant", Text: "hello"}); err != nil {
		t.Fatal(err)
	}
	if err := s.SaveAIAgentPreviousSessionContext(ctx, "room-flush", "user-1", "covered halves"); err != nil {
		t.Fatal(err)
	}
	keys := []string{
		aiAgentTelemetryKey("room-flush"),
		aiAgentProgressKey("room-flush"),
		aiAgentTranscriptKey("room-flush"),
		aiAgentPrevContextKey("room-flush"),
	}
	if exists, err := rc.Exists(ctx, keys...).Result(); err != nil || exists != 4 {
		t.Fatalf("expected every session key before the delete (exists %d, err %v)", exists, err)
	}

	s.DeleteAIAgentSessionData(ctx, "room-flush")

	if exists, err := rc.Exists(ctx, keys...).Result(); err != nil || exists != 0 {
		t.Fatalf("session keys survived the delete (exists %d, err %v)", exists, err)
	}
	if telemetry, err := s.GetAIAgentSessionTelemetry(ctx, "room-flush"); err != nil || telemetry != nil {
		t.Fatalf("telemetry survived the delete (%+v, err %v)", telemetry, err)
	}
	if entries, err := s.GetAILearningProgress(ctx, "room-flush"); err != nil || len(entries) != 0 {
		t.Fatalf("progress survived the delete (%+v, err %v)", entries, err)
	}
	if entries, err := s.GetAIAgentTranscriptEntries(ctx, "room-flush"); err != nil || len(entries) != 0 {
		t.Fatalf("transcript survived the delete (%+v, err %v)", entries, err)
	}
	if got, err := s.GetAIAgentPreviousSessionContext(ctx, "room-flush", "user-1"); err != nil || got != "" {
		t.Fatalf("previous session context survived the delete (%q, err %v)", got, err)
	}

	// Deleting a room that never had a session is a no-op.
	s.DeleteAIAgentSessionData(ctx, "room-absent")
}

func TestAIKnowledgeJobLock(t *testing.T) {
	s, _, mr := newMCPTestServiceWithClock(t)
	ctx := context.Background()
	roomID := "room-job"

	if key, want := AiAgentKnowledgeJobKey(roomID), "pnm:ai_agent:"+roomID+":kbjob"; key != want {
		t.Fatalf("job key = %q, want %q", key, want)
	}
	if running, err := s.IsAIKnowledgeJobRunning(ctx, roomID); err != nil || running {
		t.Fatalf("a cold room must not run a job (running %v, err %v)", running, err)
	}

	if ok, err := s.AcquireAIKnowledgeJobLock(ctx, roomID, "owner-a", time.Minute); err != nil || !ok {
		t.Fatalf("first acquire = %v (err %v)", ok, err)
	}
	if ok, err := s.AcquireAIKnowledgeJobLock(ctx, roomID, "owner-b", time.Minute); err != nil || ok {
		t.Fatalf("second acquire = %v (err %v), only one owner may win", ok, err)
	}
	if running, err := s.IsAIKnowledgeJobRunning(ctx, roomID); err != nil || !running {
		t.Fatalf("running = %v (err %v), want a held lock", running, err)
	}

	if err := s.ReleaseAIKnowledgeJobLock(ctx, roomID, "owner-b"); err != nil {
		t.Fatal(err)
	}
	if running, _ := s.IsAIKnowledgeJobRunning(ctx, roomID); !running {
		t.Fatal("a foreign owner must not release the lock")
	}

	if err := s.ReleaseAIKnowledgeJobLock(ctx, roomID, "owner-a"); err != nil {
		t.Fatal(err)
	}
	if running, _ := s.IsAIKnowledgeJobRunning(ctx, roomID); running {
		t.Fatal("the owner must release the lock")
	}

	if ok, err := s.AcquireAIKnowledgeJobLock(ctx, roomID, "owner-a", time.Minute); err != nil || !ok {
		t.Fatalf("reacquire after release = %v (err %v)", ok, err)
	}
	mr.FastForward(time.Minute + time.Second)
	if running, err := s.IsAIKnowledgeJobRunning(ctx, roomID); err != nil || running {
		t.Fatalf("an expired lock must not run (running %v, err %v)", running, err)
	}
}
