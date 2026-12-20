package insightsservice

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
)

// fastRollingSummaryRetry shortens the rolling summary backoff, so the retry
// tests do not sleep.
func fastRollingSummaryRetry(t *testing.T) {
	t.Helper()
	previous := aiAgentRollingSummaryRetryBaseDelay
	aiAgentRollingSummaryRetryBaseDelay = time.Millisecond
	t.Cleanup(func() { aiAgentRollingSummaryRetryBaseDelay = previous })
}

// scriptedRollingSummary answers each call with the next queued result, repeats
// the last one and records the prompt it saw, so the attempts of one rolling
// summary are observable without a provider.
type scriptedRollingSummary struct {
	results   []summaryResult
	calls     int
	histories []string
	// before, when set, runs before the answer of a call is returned.
	before func(call int)
}

func (s *scriptedRollingSummary) summarize(_ context.Context, history []*plugnmeet.InsightsAITextChatContent) (string, uint32, uint32, error) {
	s.calls++
	if s.before != nil {
		s.before(s.calls)
	}
	s.histories = append(s.histories, renderRollingSummaryHistory(history))

	result := s.results[min(s.calls, len(s.results))-1]
	if result.err != nil {
		// A failed call still burns tokens.
		return "", 5, 1, result.err
	}
	return result.text, 7, 2, nil
}

// renderRollingSummaryHistory renders the prompt of an attempt, so two attempts
// can be compared.
func renderRollingSummaryHistory(history []*plugnmeet.InsightsAITextChatContent) string {
	var b strings.Builder
	for _, content := range history {
		fmt.Fprintf(&b, "%d|%s\n", content.GetRole(), content.GetText())
	}
	return b.String()
}

// newRollingSummaryAgent builds an unstarted agent with a scripted summarize
// function and unsummarized turns, the state the rolling summary runs from.
func newRollingSummaryAgent(t *testing.T, turns int, script *scriptedRollingSummary, modify func(*aiAgentCoreArgs)) *agentTestEnv {
	t.Helper()

	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.Summarize = script.summarize
		args.SummarizeWindow = 4
		if modify != nil {
			modify(args)
		}
	})

	env.agent.stateMu.Lock()
	for i := 0; i < turns; i++ {
		role := transcriptRoleParticipant
		if i%2 == 1 {
			role = transcriptRoleAgent
		}
		env.agent.state.transcript = append(env.agent.state.transcript,
			insightsstore.AISessionTranscriptTurn{Role: role, Text: fmt.Sprintf("turn %d of the lesson", i)})
	}
	env.agent.state.totalTranscriptTurns = turns
	env.agent.stateMu.Unlock()

	return env
}

// rollingSummaryUsage reads the summary counters the rolling summary books.
func rollingSummaryUsage(a *AIAgent) (in, out uint64, notes []string, summarized int) {
	a.stateMu.Lock()
	defer a.stateMu.Unlock()
	return a.state.summaryInputTokens, a.state.summaryOutputTokens,
		append([]string(nil), a.state.segmentNotes...), a.state.summarizedTurns
}

// TestAIAgentRollingSummaryRetriesATransientFailure locks in that a busy model is
// retried with the same window and that every attempt's tokens are counted.
func TestAIAgentRollingSummaryRetriesATransientFailure(t *testing.T) {
	fastRollingSummaryRetry(t)

	script := &scriptedRollingSummary{results: []summaryResult{
		{err: errors.New("googleapi: Error 503: the model is overloaded, please try again")},
		{text: "the learner practised halves"},
	}}
	env := newRollingSummaryAgent(t, 6, script, nil)

	env.agent.summarizeConversation()

	if script.calls != 2 {
		t.Fatalf("calls = %d, want the failure and the recovery", script.calls)
	}
	if script.histories[1] != script.histories[0] {
		t.Errorf("retry sent a different history:\n%s\nwant:\n%s", script.histories[1], script.histories[0])
	}
	if !strings.Contains(script.histories[0], segmentNoteInstruction) || !strings.Contains(script.histories[0], "turn 2 of the lesson") {
		t.Errorf("history = %q, want the segment note instruction and the window", script.histories[0])
	}

	in, out, notes, summarized := rollingSummaryUsage(env.agent)
	// One failed call and one good call, both billed.
	if in != 12 || out != 3 {
		t.Errorf("summary tokens = %d/%d, want 12/3 across the two attempts", in, out)
	}
	if len(notes) != 1 || !strings.Contains(notes[0], "halves") {
		t.Errorf("notes = %v, want the recovered note", notes)
	}
	if summarized != 6 {
		t.Errorf("summarized turns = %d, want the whole window of 6", summarized)
	}
}

// TestAIAgentRollingSummaryAttemptsAreBounded locks in that a model that keeps
// failing is not asked more than the bounded number of times.
func TestAIAgentRollingSummaryAttemptsAreBounded(t *testing.T) {
	fastRollingSummaryRetry(t)

	script := &scriptedRollingSummary{results: []summaryResult{
		{err: errors.New("googleapi: Error 429: too many requests")},
	}}
	env := newRollingSummaryAgent(t, 6, script, nil)

	env.agent.summarizeConversation()

	if script.calls != aiAgentRollingSummaryMaxAttempts {
		t.Errorf("calls = %d, want %d", script.calls, aiAgentRollingSummaryMaxAttempts)
	}
	in, out, notes, summarized := rollingSummaryUsage(env.agent)
	if in != 15 || out != 3 {
		t.Errorf("summary tokens = %d/%d, want 15/3 for the three billed attempts", in, out)
	}
	if len(notes) != 0 || summarized != 0 {
		t.Errorf("notes = %v, summarized = %d, want a window still pending", notes, summarized)
	}
}

// TestAIAgentRollingSummaryStopsWithTheSession locks in that a cancelled session
// ends the retries instead of sleeping out the backoff.
func TestAIAgentRollingSummaryStopsWithTheSession(t *testing.T) {
	previous := aiAgentRollingSummaryRetryBaseDelay
	// Long enough that a fully slept backoff would be obvious.
	aiAgentRollingSummaryRetryBaseDelay = 2 * time.Second
	t.Cleanup(func() { aiAgentRollingSummaryRetryBaseDelay = previous })

	script := &scriptedRollingSummary{results: []summaryResult{
		{err: errors.New("googleapi: Error 503: the model is overloaded, please try again")},
	}}
	env := newRollingSummaryAgent(t, 4, script, nil)
	// The first attempt fails while the context is still alive, so only the
	// cancellation of the session can end the retries.
	script.before = func(call int) {
		if call == 1 {
			go func() {
				time.Sleep(10 * time.Millisecond)
				env.agent.cancel()
			}()
		}
	}

	started := time.Now()
	env.agent.summarizeConversation()
	elapsed := time.Since(started)

	if script.calls != 1 {
		t.Errorf("calls = %d, want the cancellation to end the retries", script.calls)
	}
	if elapsed >= time.Second {
		t.Errorf("elapsed = %v, want the cancelled backoff to return at once", elapsed)
	}
	if _, _, notes, summarized := rollingSummaryUsage(env.agent); len(notes) != 0 || summarized != 0 {
		t.Errorf("notes = %v, summarized = %d, want nothing folded into a stopped session", notes, summarized)
	}
}

// TestAIAgentRollingSummaryDoesNotPersistAfterStop locks in that a summary
// landing after Stop keeps the final telemetry record intact.
func TestAIAgentRollingSummaryDoesNotPersistAfterStop(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()

	script := &scriptedRollingSummary{results: []summaryResult{{text: "a late segment note"}}}
	env := newRollingSummaryAgent(t, 2, script, func(args *aiAgentCoreArgs) { args.Store = store })
	roomId := env.agent.RoomID()

	env.agent.Stop("room_ended")
	final, err := store.GetAIAgentSessionTelemetry(ctx, roomId)
	if err != nil || final == nil || final.EndReason != "room_ended" {
		t.Fatalf("the final telemetry was not stored (%+v, err %v)", final, err)
	}

	env.agent.summarizeConversation()

	after, err := store.GetAIAgentSessionTelemetry(ctx, roomId)
	if err != nil || after == nil {
		t.Fatalf("the telemetry was lost (%+v, err %v)", after, err)
	}
	if after.EndReason != final.EndReason || after.EndedAt != final.EndedAt {
		t.Errorf("stored session = %+v, want the final record of the stopped session", after)
	}
	if after.RollingSummary != "" || after.SummaryInputTokens != final.SummaryInputTokens {
		t.Errorf("stored summary = %q/%d, want the late summary kept out of the record",
			after.RollingSummary, after.SummaryInputTokens)
	}
	// The late work still reached the live state, only the write was refused.
	if _, _, notes, _ := rollingSummaryUsage(env.agent); len(notes) != 1 {
		t.Errorf("notes = %v, want the late note in the state", notes)
	}
}

// TestAIAgentFinalTelemetryWaitsForInFlightSave locks in that a running save
// cannot finish after Stop's final one and overwrite the finalized record.
func TestAIAgentFinalTelemetryWaitsForInFlightSave(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	env := newUnstartedAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) { args.Store = store })
	roomId := env.agent.RoomID()

	// A running flush holds the save lock across its store write, so the older
	// snapshot below stays in flight until the lock is released.
	older := env.agent.TelemetrySnapshot("")
	saveStarted := make(chan struct{})
	releaseSave := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseSave) }) }
	t.Cleanup(release)

	olderDone := make(chan struct{})
	var olderErr error
	go func() {
		defer close(olderDone)
		env.agent.persistMu.Lock()
		close(saveStarted)
		<-releaseSave
		olderErr = store.SaveAIAgentSessionTelemetry(ctx, roomId, older)
		env.agent.persistMu.Unlock()
	}()
	select {
	case <-saveStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("the in-flight save never took the telemetry save lock")
	}

	// The in-flight snapshot predates this state.
	env.agent.stateMu.Lock()
	env.agent.state.turnsCount = 2
	env.agent.stateMu.Unlock()

	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		env.agent.Stop("budget")
	}()
	waitFor(t, env.agent.isFinalized, "Stop to finalize the session")

	// Stop finalized but the in-flight save still holds the lock, so the final
	// flush cannot reach the store yet.
	select {
	case <-stopped:
		t.Fatal("Stop finished while the in-flight save still held the telemetry save lock")
	case <-time.After(100 * time.Millisecond):
	}
	if stored, err := store.GetAIAgentSessionTelemetry(ctx, roomId); err != nil {
		t.Fatal(err)
	} else if stored != nil {
		t.Fatalf("stored telemetry = %+v, want none while the in-flight save holds the lock", stored)
	}

	release()
	select {
	case <-olderDone:
	case <-time.After(3 * time.Second):
		t.Fatal("the in-flight save did not finish after release")
	}
	if olderErr != nil {
		t.Fatalf("the in-flight save failed: %v", olderErr)
	}
	select {
	case <-stopped:
	case <-time.After(3 * time.Second):
		t.Fatal("Stop did not finish")
	}

	saved, err := store.GetAIAgentSessionTelemetry(ctx, roomId)
	if err != nil || saved == nil {
		t.Fatalf("saved telemetry = %+v (err %v)", saved, err)
	}
	if saved.EndReason != "budget" || saved.EndedAt == 0 || saved.TurnsCount != 2 {
		t.Fatalf("stored record = end %q at %d with %d turns, want the finalized snapshot",
			saved.EndReason, saved.EndedAt, saved.TurnsCount)
	}
}
