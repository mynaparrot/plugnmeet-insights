package insightsservice

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/livekit/media-sdk"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/mcp"
	"github.com/mynaparrot/plugnmeet-insights/providers/fake"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
)

// testRoomAgent is a RoomAgent with nothing to connect, so the greeting gate can
// be exercised without a LiveKit room.
func testRoomAgent() *RoomAgent {
	return &RoomAgent{
		logger:  testLogger(),
		payload: &insights.InsightsTaskPayload{},
		cancel:  func() {},
	}
}

// Joining the room does not mean the participant is listening yet, so the
// greeting waits for the client's participant_ready.
func TestNotifyParticipantReadySchedulesTheOpeningGreeting(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	wc := &env.agent.waitClock
	wc.mu.Lock()
	scheduled, greeted := wc.greetingTimer != nil, wc.greeted
	wc.mu.Unlock()
	if scheduled || greeted {
		t.Fatal("greeting scheduled before the participant was ready")
	}

	env.agent.NotifyParticipantReady()

	wc.mu.Lock()
	scheduled, greeted = wc.greetingTimer != nil, wc.greeted
	wc.mu.Unlock()
	if !scheduled || !greeted {
		t.Fatalf("greeting timer = %t, greeted = %t after participant_ready", scheduled, greeted)
	}
}

// The client reports participant_ready while the knowledge warmup still runs, so
// the greeting waits for the agent to start and then fires once.
func TestParticipantReadyBeforeStartHoldsTheOpeningGreetingUntilStart(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.NotifyParticipantReady()

	wc := &env.agent.waitClock
	wc.mu.Lock()
	scheduled, greeted, ready := wc.greetingTimer != nil, wc.greeted, wc.participantReady
	wc.mu.Unlock()
	if scheduled || greeted {
		t.Fatal("greeting scheduled before the agent started")
	}
	if !ready {
		t.Fatal("participant_ready was not recorded")
	}

	env.agent.Start()

	wc.mu.Lock()
	scheduled = wc.greetingTimer != nil
	wc.mu.Unlock()
	if !scheduled {
		t.Fatal("greeting not scheduled after the agent started")
	}
	waitFor(t, func() bool {
		return len(env.session.Contexts()) == 1
	}, "the opening greeting")
}

// Microphone frames that arrive before the opening greeting prompt would make the
// model answer them and the greeting in one turn, so they are dropped until then.
func TestParticipantAudioIsGatedUntilTheOpeningGreetingFires(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	if env.agent.canAcceptParticipantAudio() {
		t.Fatal("participant audio accepted before the opening greeting")
	}
	env.agent.pushAudio("u1", media.PCM16Sample{1000, -1000})
	if chunks := env.session.AudioChunks(); len(chunks) != 0 {
		t.Fatalf("audio reached the provider before the greeting: %d chunks", len(chunks))
	}

	env.agent.fireOpeningGreeting()

	if !env.agent.canAcceptParticipantAudio() {
		t.Fatal("participant audio still gated after the opening greeting prompt")
	}
	if contexts := env.session.Contexts(); len(contexts) != 1 {
		t.Fatalf("opening greeting prompt contexts = %d, want 1", len(contexts))
	}
	env.agent.pushAudio("u1", media.PCM16Sample{1000, -1000})
	waitFor(t, func() bool {
		return len(env.session.AudioChunks()) == 1
	}, "participant audio forwarded after the greeting")
}

// Typed chat paces the lesson like speech: an armed greeting_reply check-in is postponed, the silence count resets,
// and the passive wait clock note is not injected behind the turn the message already started.
func TestAIAgentTypedChatPostponesArmedWaitClock(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	env.agent.waitClock.mu.Lock()
	armedAt := env.agent.waitClock.armedAt
	env.agent.waitClock.mu.Unlock()

	if err := env.agent.HandleParticipantChatMessage("user-7", "Sam", "Which fraction is bigger?"); err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}

	env.agent.waitClock.mu.Lock()
	pending, modelWait := env.agent.waitClock.timer != nil, env.agent.waitClock.modelWait
	env.agent.waitClock.mu.Unlock()
	if pending {
		t.Fatal("the armed greeting_reply check-in still fires behind the participant's own turn")
	}
	if modelWait != 4*time.Second {
		t.Fatalf("greeting_reply wait = %s, want it kept for after the answer", modelWait)
	}
	if idle := waitClockIdle(env.agent); idle != 0 {
		t.Fatalf("typed chat must reset the silence count, got %d", idle)
	}
	for _, context := range env.session.Contexts() {
		if strings.Contains(context.Text, "Active wait clock") {
			t.Fatalf("the passive wait clock note was injected behind the chat turn: %s", context.Text)
		}
	}

	// The answer is over, so the same wait paces the next window instead of a check-in that was already counting down.
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.armWaitClock()
	if got := armedWait(env.agent); got != 4*time.Second {
		t.Fatalf("re-armed wait = %s, want the greeting_reply wait", got)
	}
	env.agent.waitClock.mu.Lock()
	rearmedAt := env.agent.waitClock.armedAt
	env.agent.waitClock.mu.Unlock()
	if !rearmedAt.After(armedAt) {
		t.Fatal("the armed check-in was not postponed by the typed chat")
	}
}

// The provider reports the participant's speech start as a barge-in, so a due check-in must abandon from that moment
// instead of waiting for the final transcript: the runtime state still reads LISTENING while they speak.
func TestAIAgentParticipantSpeechStartBlocksADueBackgroundPrompt(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	env.agent.waitClock.mu.Lock()
	armedAt := env.agent.waitClock.armedAt
	env.agent.waitClock.mu.Unlock()

	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	waitFor(t, func() bool {
		return env.agent.participantAudioActive.Load()
	}, "the participant speech start")

	// No provider line has closed the segment yet, so nothing but the speech itself may hold the prompt back.
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening while the participant speaks")
	env.agent.waitClock.mu.Lock()
	rearmedAt, pending := env.agent.waitClock.armedAt, env.agent.waitClock.timer != nil
	idle := env.agent.waitClock.consecutiveIdle
	env.agent.waitClock.mu.Unlock()
	if !rearmedAt.After(armedAt) || !pending {
		t.Fatalf("the armed check-in was not postponed past the speech start: armed at %s, pending = %t", rearmedAt, pending)
	}
	if idle != 0 {
		t.Fatalf("speech start must reset the silence count, got %d", idle)
	}

	// The clock fires mid-sentence: the state alone would allow the check-in, the speech must not.
	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()
	if hasWaitClockContext(env, "expected wait time") {
		t.Fatalf("a check-in spoke over the participant's speech: %v", env.session.Contexts())
	}
	if idle := waitClockIdle(env.agent); idle != 0 {
		t.Fatalf("the abandoned check-in used up an idle slot, got %d", idle)
	}
}

// THINKING closes the speech segment the provider opened, and the normal turn completion re-arms the clock, so the
// next quiet window checks in again instead of staying muted.
func TestAIAgentParticipantSpeechEndReEnablesBackgroundPrompts(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	waitFor(t, func() bool {
		return env.agent.participantAudioActive.Load()
	}, "the participant speech start")

	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventThinking})
	waitFor(t, func() bool {
		return !env.agent.participantAudioActive.Load()
	}, "the speech segment closed by thinking")

	// A turn that completes without THINKING (a silent tool turn) must close the segment as well.
	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	waitFor(t, func() bool {
		return env.agent.participantAudioActive.Load()
	}, "a second participant speech start")
	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventTurnComplete})
	waitFor(t, func() bool {
		return !env.agent.participantAudioActive.Load()
	}, "the speech segment closed by the turn completion")

	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening after the turn completed")
	waitForClockArmed(t, env.agent)
	env.agent.disarmWaitClockTimer()

	env.agent.onWaitClockFired()
	if !hasWaitClockContext(env, "expected wait time") || !hasWaitClockContext(env, "manage_user_wait_clock") {
		t.Fatalf("the check-in stayed muted after the speech segment closed: %v", env.session.Contexts())
	}
}

// A late greeting must not introduce the agent after the participant already chatted. A typed message leaves the
// guard's own turn count at zero, so the conversation is tracked apart from it.
func TestAIAgentLateOpeningGreetingAfterParticipantChatIsSuppressed(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "hi, I am ready"); err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}
	if turns := env.agent.guard.TurnCount(); turns != 0 {
		t.Fatalf("a typed message must leave the guard's turn count at zero, got %d", turns)
	}

	// The answer is over and the greeting timer fires late.
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.fireOpeningGreeting()

	assertNoOpeningGreeting(t, env)
	// A skipped greeting still opens participant audio.
	if !env.agent.canAcceptParticipantAudio() {
		t.Fatal("participant audio must be accepted after the greeting was skipped")
	}
}

// Speech start is the earliest participant activity of a voice turn, and it also leaves the guard's turn count at
// zero, so it must already suppress the opening greeting that is still waiting.
func TestAIAgentParticipantSpeechStartSuppressesALateOpeningGreeting(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	waitFor(t, func() bool {
		return env.agent.participantAudioActive.Load()
	}, "the participant speech start")
	if turns := env.agent.guard.TurnCount(); turns != 0 {
		t.Fatalf("speech start must leave the guard's turn count at zero, got %d", turns)
	}

	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening while the participant speaks")
	env.agent.fireOpeningGreeting()

	assertNoOpeningGreeting(t, env)
}

// A tool-only turn also leaves the guard's turn count at zero, so it has to suppress a late greeting as well.
func TestAIAgentLateOpeningGreetingAfterToolActivityIsSuppressed(t *testing.T) {
	registry := mcp.NewRegistry()
	registry.Register(echoTool(mcp.ToolWhiteboardWriteContent))
	env := newAgentTestEnv(t, registry, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardWriteContent, `{"blocks":[]}`)
	if turns := env.agent.guard.TurnCount(); turns != 0 {
		t.Fatalf("a tool-only turn must leave the guard's turn count at zero, got %d", turns)
	}

	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.fireOpeningGreeting()

	assertNoOpeningGreeting(t, env)
}

// gatedSession holds a context send open until the test releases it, so one submission can be kept in flight while
// another tries to submit. The embedded fake still records everything that was sent.
type gatedSession struct {
	*fake.Session
	match   func(text string) bool
	entered chan struct{}
	release chan struct{}
	once    sync.Once
	// err makes the gated send fail, so the test can abandon a prompt the provider never took.
	err error
}

func (s *gatedSession) SendContextText(role, text string, triggerResponse bool) error {
	if s.match(text) {
		s.once.Do(func() { close(s.entered) })
		<-s.release
		if s.err != nil {
			return s.err
		}
	}
	return s.Session.SendContextText(role, text, triggerResponse)
}

// gateSession makes the agent send through a session that blocks on the texts the test matches.
func gateSession(env *agentTestEnv, match func(text string) bool) *gatedSession {
	gated := &gatedSession{Session: env.session, match: match, entered: make(chan struct{}), release: make(chan struct{})}
	env.agent.sessionMu.Lock()
	env.agent.session = gated
	env.agent.sessionMu.Unlock()
	return gated
}

// A participant message that submits first leaves the agent THINKING, so a check-in that was already due is abandoned
// instead of answering over it, and it uses up no idle slot.
func TestAIAgentCheckInGivesWayToAParticipantMessageThatSubmittedFirst(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	// The test fires the clock itself, so the real timer cannot make the ordering nondeterministic.
	env.agent.disarmWaitClockTimer()

	gated := gateSession(env, func(text string) bool { return strings.Contains(text, participantChatTag) })
	chatDone := make(chan error, 1)
	go func() {
		chatDone <- env.agent.HandleParticipantChatMessage("u1", "Sam", "I think the first one is bigger")
	}()
	<-gated.entered

	// The clock fires while the participant's message is in flight.
	checkInDone := make(chan struct{})
	go func() {
		env.agent.onWaitClockFired()
		close(checkInDone)
	}()

	close(gated.release)
	if err := <-chatDone; err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}
	<-checkInDone

	contexts := env.session.Contexts()
	if len(contexts) != 1 || !strings.Contains(contexts[0].Text, participantChatTag) {
		t.Fatalf("a check-in was sent over the participant's message: %+v", contexts)
	}
	if idle := waitClockIdle(env.agent); idle != 0 {
		t.Fatalf("the abandoned check-in used up an idle slot, got %d", idle)
	}
}

// A background prompt that submits first holds the submission only until it is sent: the participant's message is
// never dropped or queued, and it arrives after that prompt so their own turn still comes last.
// duePostEditCheckIn prepares the clock for a check-in that reviews workspace work the participant just finished.
func duePostEditCheckIn(env *agentTestEnv) {
	env.agent.waitClock.mu.Lock()
	defer env.agent.waitClock.mu.Unlock()
	env.agent.waitClock.participantEdited = true
	env.agent.waitClock.consecutiveIdle = 0
	env.agent.waitClock.modelWait = 0
	env.agent.waitClock.armedAt = time.Now()
	env.agent.waitClock.armedDuration = postEditSettleDuration
	env.agent.waitClock.reason = waitClockWhiteboardEditReason
}

// checkInState reads the escalation the next check-in would use.
func checkInState(env *agentTestEnv) (participantEdited bool, consecutiveIdle int) {
	env.agent.waitClock.mu.Lock()
	defer env.agent.waitClock.mu.Unlock()
	return env.agent.waitClock.participantEdited, env.agent.waitClock.consecutiveIdle
}

// A check-in whose send fails was never accepted by the provider, so it must not speak and must not use up an idle
// slot: the escalation is committed only after the prompt has really been sent.
func TestAIAgentFailedCheckInConsumesNoIdleSlot(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening")
	duePostEditCheckIn(env)

	gated := gateSession(env, func(text string) bool {
		return strings.Contains(text, "finished or paused after writing")
	})
	gated.err = errors.New("provider is not connected")

	done := make(chan struct{})
	go func() {
		env.agent.onWaitClockFired()
		close(done)
	}()
	<-gated.entered
	close(gated.release)
	<-done

	if contexts := env.session.Contexts(); len(contexts) != 0 {
		t.Fatalf("a check-in whose send failed spoke: %+v", contexts)
	}
	if edited, idle := checkInState(env); !edited || idle != 0 {
		t.Fatalf("the failed check-in used up an idle slot: participantEdited = %t, consecutiveIdle = %d", edited, idle)
	}
}

// Conversation activity in the draft/send window re-paces the clock, and the newer state must survive: a drafted
// check-in may not clear the participant's activity or advance the idle count over it.
func TestAIAgentSentCheckInDoesNotOverwriteNewerActivity(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening")
	duePostEditCheckIn(env)

	gated := gateSession(env, func(text string) bool {
		return strings.Contains(text, "finished or paused after writing")
	})
	done := make(chan struct{})
	go func() {
		env.agent.onWaitClockFired()
		close(done)
	}()
	<-gated.entered

	// A participant turn or tool call lands while the check-in prompt is still being delivered.
	env.agent.noteConversationStarted()
	close(gated.release)
	<-done

	if contexts := env.session.Contexts(); len(contexts) != 1 {
		t.Fatalf("contexts = %d, want the drafted check-in: %+v", len(contexts), contexts)
	}
	if edited, idle := checkInState(env); !edited || idle != 0 {
		t.Fatalf("the check-in advanced over newer activity: participantEdited = %t, consecutiveIdle = %d", edited, idle)
	}
}

// A check-in that really reached the provider still advances the escalation, up to the last slot.
func TestAIAgentSentCheckInAdvancesTheIdleEscalation(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening")
	duePostEditCheckIn(env)

	env.agent.onWaitClockFired()
	if edited, idle := checkInState(env); edited || idle != 1 {
		t.Fatalf("the sent review check-in must use the edit's idle slot: participantEdited = %t, consecutiveIdle = %d", edited, idle)
	}

	// The review turn is over and the participant stayed quiet: the second check-in follows.
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.onWaitClockFired()
	if _, idle := checkInState(env); idle != maxConsecutiveIdleCheckIns {
		t.Fatalf("the second check-in must use the last idle slot, got %d", idle)
	}
	if !hasWaitClockContext(env, "still quiet after your check-in") {
		t.Fatalf("the second check-in prompt was not sent: %v", env.session.Contexts())
	}

	// Out of slots: the clock stays quiet instead of checking in forever.
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	sent := len(env.session.Contexts())
	env.agent.onWaitClockFired()
	if contexts := env.session.Contexts(); len(contexts) != sent {
		t.Fatalf("a check-in spoke after the last idle slot: %+v", contexts)
	}
	if _, idle := checkInState(env); idle != maxConsecutiveIdleCheckIns {
		t.Fatalf("an abandoned check-in changed the idle count: %d", idle)
	}
}

func TestAIAgentParticipantMessageSendsAfterABackgroundPromptThatSubmittedFirst(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	const background = "The countdown timer has finished."
	gated := gateSession(env, func(text string) bool { return strings.Contains(text, background) })

	backgroundDone := make(chan error, 1)
	go func() {
		_, err := env.agent.sendBackgroundPrompt(background, "countdown_timer", false)
		backgroundDone <- err
	}()
	<-gated.entered

	chatDone := make(chan error, 1)
	go func() { chatDone <- env.agent.HandleParticipantChatMessage("u1", "Sam", "Wait, I have a question") }()

	// Neither submission recorded anything yet: the background prompt is still held inside its own submission, so the
	// participant's message cannot have overtaken or displaced it.
	if contexts := env.session.Contexts(); len(contexts) != 0 {
		t.Fatalf("a submission was recorded while the first one was still in flight: %+v", contexts)
	}

	close(gated.release)
	if err := <-backgroundDone; err != nil {
		t.Fatalf("send the background prompt: %v", err)
	}
	if err := <-chatDone; err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}

	contexts := env.session.Contexts()
	if len(contexts) != 2 {
		t.Fatalf("contexts = %d, want the background prompt and then the participant's message: %+v", len(contexts), contexts)
	}
	if !strings.Contains(contexts[0].Text, background) {
		t.Fatalf("first submission = %q, want the background prompt", contexts[0].Text)
	}
	if !strings.Contains(contexts[1].Text, participantChatTag) || !contexts[1].TriggerResponse {
		t.Fatalf("the participant's message was dropped or sent before the background prompt: %+v", contexts[1])
	}
}

// A background prompt that got there first must not block, queue or drop the participant's own message.
func TestAIAgentParticipantChatStillSendsAfterABackgroundPrompt(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)

	if err := env.agent.SendProactiveContext("The countdown timer has finished.", "countdown_timer"); err != nil {
		t.Fatalf("send the background prompt: %v", err)
	}
	if err := env.agent.HandleParticipantChatMessage("user-7", "Sam", "I am stuck on the second one"); err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}

	contexts := env.session.Contexts()
	last := contexts[len(contexts)-1]
	if !strings.Contains(last.Text, participantChatTag) || !last.TriggerResponse {
		t.Fatalf("the participant's message was dropped or queued behind the background prompt: %+v", last)
	}
}

// A fresh session still greets first, and a background note on its own is not participant activity.
func TestAIAgentOpeningGreetingStillFiresOnAFreshSession(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	if err := env.agent.SendProactiveContext("The poll has closed.", "poll_closed"); err != nil {
		t.Fatalf("send the background note: %v", err)
	}
	if env.agent.conversationInProgress() {
		t.Fatal("a background note must not count as a conversation")
	}

	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.fireOpeningGreeting()

	if !hasWaitClockContext(env, "The session just started") ||
		!hasWaitClockContext(env, "greet them warmly") ||
		!hasWaitClockContext(env, "introduce yourself as") {
		t.Fatalf("the fresh session did not greet: %v", env.session.Contexts())
	}
	if !env.agent.canAcceptParticipantAudio() {
		t.Fatal("the greeting did not open participant audio")
	}
}

// A resumed session continues the earlier work and never runs the fresh opening, so its restored telemetry holding
// turns and tool usage must not suppress it. One brief welcome back is allowed but optional; a self-introduction and
// the initial product-demo/practice choices are not.
func TestAIAgentResumedSessionMayWelcomeBackOnceThenContinues(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.seedStateFromTelemetry(&insightsstore.AIAgentSessionTelemetry{
		TurnsCount: 4,
		ToolsUsed:  map[string]int{mcp.ToolWhiteboardWriteContent: 2},
	})
	env.agent.resuming = true
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")

	env.agent.fireOpeningGreeting()

	if !hasWaitClockContext(env, "continues the earlier work") ||
		!hasWaitClockContext(env, "at most one brief \"Welcome back\" clause") ||
		!hasWaitClockContext(env, "it is optional") ||
		!hasWaitClockContext(env, "state where the work currently stands") ||
		!hasWaitClockContext(env, "continue the current task or the next unfinished step") {
		t.Fatalf("the resumed session did not continue the earlier work: %v", env.session.Contexts())
	}
	for _, forbidden := range []string{"The session just started", "greet them warmly", "introduce yourself as", "Do NOT say Hello or Welcome back"} {
		if hasWaitClockContext(env, forbidden) {
			t.Fatalf("the resumed prompt must not reopen the fresh greeting (%q): %v", forbidden, env.session.Contexts())
		}
	}
}

// The opening greeting opens the greeting-response window, so the first
// post-greeting wait may still use greeting_reply and its first-step check-in.
func TestAIAgentFirstGreetingResponseCheckInUsesFirstStep(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.fireOpeningGreeting()

	env.agent.waitClock.mu.Lock()
	window := env.agent.waitClock.greetingWindow
	env.agent.waitClock.mu.Unlock()
	if !window {
		t.Fatal("a fresh opening greeting must open the greeting-response window")
	}

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	env.agent.onWaitClockFired()

	if !hasWaitClockContext(env, "gently introduce the first step") {
		t.Fatalf("the first post-greeting check-in lost its first-step branch: %v", env.session.Contexts())
	}
}

// Once the participant has answered, a model-supplied greeting_reply is stale:
// the check-in stays on the active task instead of introducing the first step.
func TestAIAgentStaleGreetingReplyKeepsTheCurrentTask(t *testing.T) {
	registry := mcp.NewRegistry()
	registry.Register(anchoredTool(mcp.ToolWhiteboardWriteContent, `{"groupId":"group-7","anchorElementId":"el-42"}`))
	env := newAgentTestEnv(t, registry, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.fireOpeningGreeting()
	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardWriteContent,
		`{"blocks":[{"text":"My name is _____"}],"expected_user_wait_seconds":30}`)

	// The participant answers by voice, which ends the greeting-response window.
	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventTranscriptUser, Text: "my name is Jon", Final: true})
	waitFor(t, func() bool {
		env.agent.waitClock.mu.Lock()
		defer env.agent.waitClock.mu.Unlock()
		return !env.agent.waitClock.greetingWindow && env.agent.waitClock.participantSpokeSinceItem
	}, "the participant ending the greeting window")

	pushToolCall(t, env, "call-2", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":15,"reason":"greeting_reply"}`)
	env.agent.waitClock.mu.Lock()
	reason, active := env.agent.waitClock.reason, env.agent.waitClock.activeTaskText
	env.agent.waitClock.mu.Unlock()
	if strings.EqualFold(reason, "greeting_reply") {
		t.Fatalf("a stale greeting_reply survived: %q", reason)
	}
	if active != "My name is _____" {
		t.Fatalf("the active task was dropped: %q", active)
	}

	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	env.agent.onWaitClockFired()

	contexts := env.session.Contexts()
	checkIn := contexts[len(contexts)-1].Text
	if strings.Contains(checkIn, "gently introduce the first step") {
		t.Fatalf("a stale greeting_reply reopened onboarding: %s", checkIn)
	}
	if !strings.Contains(checkIn, "My name is _____") {
		t.Fatalf("the check-in did not stay on the active task: %s", checkIn)
	}
}

// A resumed session must not open a new greeting-response window: its first
// wait cannot select the first-step branch even if the model says greeting_reply.
func TestAIAgentResumedSessionRejectsGreetingReply(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.seedStateFromTelemetry(&insightsstore.AIAgentSessionTelemetry{
		TurnsCount: 4,
		ToolsUsed:  map[string]int{mcp.ToolWhiteboardWriteContent: 2},
	})
	env.agent.resuming = true
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.fireOpeningGreeting()

	env.agent.waitClock.mu.Lock()
	window := env.agent.waitClock.greetingWindow
	env.agent.waitClock.mu.Unlock()
	if window {
		t.Fatal("a resumed session must not open the greeting-response window")
	}

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	env.agent.waitClock.mu.Lock()
	reason := env.agent.waitClock.reason
	env.agent.waitClock.mu.Unlock()
	if strings.EqualFold(reason, "greeting_reply") {
		t.Fatalf("a resumed session kept a greeting_reply reason: %q", reason)
	}
	if reason != "current_task" {
		t.Fatalf("resumed stale reason = %q, want current_task", reason)
	}

	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	env.agent.onWaitClockFired()
	if hasWaitClockContext(env, "gently introduce the first step") {
		t.Fatalf("the resumed check-in reopened onboarding: %v", env.session.Contexts())
	}
}

// maybeScheduleOpeningGreeting must stay idempotent, so no extra server opening
// is sent after the first one is scheduled.
func TestAIAgentSchedulesTheOpeningGreetingOnlyOnce(t *testing.T) {
	env := newUnstartedAgentTestEnv(t, nil, nil)
	env.agent.roomAgent = testRoomAgent()
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.NotifyParticipantReady()
	env.agent.Start()
	waitFor(t, func() bool {
		env.agent.waitClock.mu.Lock()
		defer env.agent.waitClock.mu.Unlock()
		return env.agent.waitClock.greetingTimer != nil
	}, "the scheduled opening greeting")

	env.agent.waitClock.mu.Lock()
	scheduled := env.agent.waitClock.greetingTimer
	env.agent.waitClock.mu.Unlock()

	waitFor(t, func() bool {
		return len(env.session.Contexts()) == 1
	}, "the opening greeting prompt")

	env.agent.maybeScheduleOpeningGreeting()

	env.agent.waitClock.mu.Lock()
	same := env.agent.waitClock.greetingTimer == scheduled
	env.agent.waitClock.mu.Unlock()
	if !same {
		t.Fatal("the opening greeting was scheduled a second time")
	}
	if got := len(env.session.Contexts()); got != 1 {
		t.Fatalf("a second server opening was sent: %d prompts", got)
	}
}

// The provider reports participant speech only after its own VAD, so the microphone frames of a participant who
// just started talking are the only signal a due check-in has: it waits instead of starting a generation over them.
func TestAIAgentWaitClockCheckInDefersWhileTheParticipantSpeaks(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	env.agent.waitClock.mu.Lock()
	armedAt := env.agent.waitClock.armedAt
	env.agent.waitClock.mu.Unlock()

	// No provider event arrived yet, so only the speech frame itself can hold the check-in back.
	env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
	waitFor(t, func() bool {
		return env.agent.lastParticipantSpeechAt.Load() > 0
	}, "the participant speech frame")

	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()

	if hasWaitClockContext(env, "expected wait time") {
		t.Fatalf("a check-in started a generation while the participant was speaking: %v", env.session.Contexts())
	}
	if idle := waitClockIdle(env.agent); idle != 0 {
		t.Fatalf("the deferred check-in used up an idle slot, got %d", idle)
	}
	env.agent.waitClock.mu.Lock()
	pending, waited, rearmedAt := env.agent.waitClock.timer != nil, env.agent.waitClock.armedDuration, env.agent.waitClock.armedAt
	env.agent.waitClock.mu.Unlock()
	if !pending {
		t.Fatal("the deferred check-in was dropped instead of retried")
	}
	if waited != 4*time.Second {
		t.Fatalf("the deferral changed the wait the prompt reports: %s", waited)
	}
	if !rearmedAt.Equal(armedAt) {
		t.Fatalf("the deferral re-armed the wait instead of retrying it: armed at %s, was %s", rearmedAt, armedAt)
	}

	// The participant stopped, so the retry checks in as before.
	env.agent.lastParticipantSpeechAt.Store(time.Now().Add(-3 * time.Second).UnixMilli())
	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()
	if !hasWaitClockContext(env, "expected wait time") || !hasWaitClockContext(env, "manage_user_wait_clock") {
		t.Fatalf("the deferred check-in never spoke after the participant went quiet: %v", env.session.Contexts())
	}
	if idle := waitClockIdle(env.agent); idle != 1 {
		t.Fatalf("the check-in did not advance the idle count, got %d", idle)
	}
	env.agent.waitClock.mu.Lock()
	deferrals := env.agent.waitClock.speechDeferrals
	env.agent.waitClock.mu.Unlock()
	if deferrals != 0 {
		t.Fatalf("the next window must get a fresh deferral budget, got %d", deferrals)
	}
}

// Silence stays silent: room noise below the speech threshold must not defer the check-in at all.
func TestAIAgentWaitClockCheckInStillFiresWhenIdleAndSilent(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	env.agent.pushAudio("u1", media.PCM16Sample{50, -50})
	waitFor(t, func() bool {
		return len(env.session.AudioChunks()) > 0
	}, "the room noise frame")
	if env.agent.lastParticipantSpeechAt.Load() != 0 {
		t.Fatal("room noise was taken for participant speech")
	}

	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()
	if !hasWaitClockContext(env, "expected wait time") {
		t.Fatalf("a silent participant was not checked in on: %v", env.session.Contexts())
	}
}

// A microphone that never falls below the speech threshold must not start a check-in over the participant, and it
// must not loop on retries either: past the deferral budget the stale check-in is abandoned, and only a later
// participant turn re-arms the clock.
func TestAIAgentWaitClockCheckInAbandonsAfterContinuousSpeech(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	for i := 0; i <= maxWaitClockSpeechDeferrals; i++ {
		env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
		env.agent.disarmWaitClockTimer()
		env.agent.onWaitClockFired()
	}
	if hasWaitClockContext(env, "expected wait time") {
		t.Fatalf("the check-in spoke into continuous speech: %v", env.session.Contexts())
	}
	if idle := waitClockIdle(env.agent); idle != 0 {
		t.Fatalf("the abandoned check-in used up an idle slot, got %d", idle)
	}
	env.agent.waitClock.mu.Lock()
	pending := env.agent.waitClock.timer != nil
	env.agent.waitClock.mu.Unlock()
	if pending {
		t.Fatal("the abandoned check-in armed another retry")
	}
	if got := env.transport.lastState(); got != plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING {
		t.Fatalf("the abandoned check-in left the status at %s", got)
	}

	// The participant's next turn starts a fresh window, so the clock paces it as before.
	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "I am here, sorry"); err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}
	env.agent.waitClock.mu.Lock()
	deferrals := env.agent.waitClock.speechDeferrals
	env.agent.waitClock.mu.Unlock()
	if deferrals != 0 {
		t.Fatalf("the participant turn must start a fresh deferral budget, got %d", deferrals)
	}
	env.agent.setState(plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "")
	env.agent.armWaitClock()
	if got := armedWait(env.agent); got != 4*time.Second {
		t.Fatalf("re-armed wait = %s, want the greeting_reply wait", got)
	}
}

// The provider reports THINKING for a segment boundary the microphone frames contradict, so the status stays
// LISTENING until their speech is no longer recent; a later THINKING then publishes as before.
func TestAIAgentProviderThinkingIsSuppressedWhileParticipantSpeechIsRecent(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
	waitFor(t, func() bool {
		return env.agent.lastParticipantSpeechAt.Load() > 0
	}, "the participant speech frame")

	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	waitFor(t, func() bool {
		return env.agent.participantAudioActive.Load()
	}, "the participant speech start")
	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventThinking})
	waitFor(t, func() bool {
		return !env.agent.participantAudioActive.Load()
	}, "the provider thinking handled")

	time.Sleep(50 * time.Millisecond)
	if got := env.transport.lastState(); got != plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING {
		t.Fatalf("the provider THINKING flashed over current participant speech: %s", got)
	}

	env.agent.lastParticipantSpeechAt.Store(time.Now().Add(-3 * time.Second).UnixMilli())
	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventThinking})
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_THINKING, "thinking after the speech grace")
}

// A background note still reaches the model while the participant speaks, but it must not publish THINKING over them.
func TestAIAgentBackgroundPromptDoesNotThinkWhileParticipantSpeechIsRecent(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
	waitFor(t, func() bool {
		return env.agent.lastParticipantSpeechAt.Load() > 0
	}, "the participant speech frame")

	if err := env.agent.SendProactiveContext("The countdown timer has finished.", "countdown_timer"); err != nil {
		t.Fatalf("send proactive context: %v", err)
	}
	if contexts := env.session.Contexts(); len(contexts) != 1 {
		t.Fatalf("the background note was dropped instead of sent: %d contexts", len(contexts))
	}
	time.Sleep(50 * time.Millisecond)
	if got := env.transport.lastState(); got != plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING {
		t.Fatalf("the background note flashed THINKING over current participant speech: %s", got)
	}
}

// Typed chat is the participant taking the turn, so it thinks at once even while their microphone frames are recent.
func TestAIAgentTypedChatStillThinksWhileParticipantSpeechIsRecent(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
	waitFor(t, func() bool {
		return env.agent.lastParticipantSpeechAt.Load() > 0
	}, "the participant speech frame")

	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "Which fraction is bigger?"); err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_THINKING, "thinking for the typed chat")
}

// The deferred retry lives in the clock's own timer field, so Stop releases it: a session that ends while the
// participant is still speaking never gets the check-in afterwards.
func TestAIAgentWaitClockDeferredRetryIsReleasedByStop(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
	waitFor(t, func() bool {
		return env.agent.lastParticipantSpeechAt.Load() > 0
	}, "the participant speech frame")
	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()

	env.agent.waitClock.mu.Lock()
	deferred := env.agent.waitClock.timer
	env.agent.waitClock.mu.Unlock()
	if deferred == nil {
		t.Fatal("the deferral armed no retry to release")
	}

	env.agent.Stop("test_done")

	env.agent.waitClock.mu.Lock()
	retained := env.agent.waitClock.timer
	env.agent.waitClock.mu.Unlock()
	if retained != nil {
		t.Fatal("the deferred retry survived the stop")
	}
	if deferred.Stop() {
		t.Fatal("the deferred retry was still runnable after the stop")
	}
	if hasWaitClockContext(env, "expected wait time") {
		t.Fatalf("the stopped session still checked in: %v", env.session.Contexts())
	}
}

// A participant turn re-paces the clock, so the retry that was waiting out the grace window must give way to it
// and the next window starts with its own deferral budget.
func TestAIAgentWaitClockDeferredRetryGivesWayToParticipantChat(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	env.agent.pushAudio("u1", media.PCM16Sample{4000, -4000})
	waitFor(t, func() bool {
		return env.agent.lastParticipantSpeechAt.Load() > 0
	}, "the participant speech frame")
	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()

	env.agent.waitClock.mu.Lock()
	deferred := env.agent.waitClock.timer
	env.agent.waitClock.mu.Unlock()
	if deferred == nil {
		t.Fatal("the deferral armed no retry to release")
	}

	if err := env.agent.HandleParticipantChatMessage("u1", "Sam", "I am here, sorry"); err != nil {
		t.Fatalf("handle participant chat message: %v", err)
	}

	env.agent.waitClock.mu.Lock()
	retained := env.agent.waitClock.timer
	deferrals := env.agent.waitClock.speechDeferrals
	env.agent.waitClock.mu.Unlock()
	if retained == deferred {
		t.Fatal("the deferred retry stayed armed behind the participant's own turn")
	}
	if deferred.Stop() {
		t.Fatal("the stale deferred retry was still runnable after the participant took the turn")
	}
	if deferrals != 0 {
		t.Fatalf("the participant's turn must start a fresh deferral budget, got %d", deferrals)
	}
	if idle := waitClockIdle(env.agent); idle != 0 {
		t.Fatalf("the participant's turn must reset the silence count, got %d", idle)
	}
	if hasWaitClockContext(env, "expected wait time") {
		t.Fatalf("the deferred retry checked in over the participant's turn: %v", env.session.Contexts())
	}
}

func TestManageUserWaitClockToolInput(t *testing.T) {
	tests := []struct {
		name        string
		argsJSON    string
		wantErr     bool
		wantAction  string
		wantSeconds int
		wantReason  string
		seedCancel  bool
	}{
		{"set missing duration", `{"action":"set","reason":"reading_diagram"}`, true, "", 0, "", false},
		{"set zero duration", `{"action":"set","expected_user_wait_seconds":0}`, true, "", 0, "", false},
		{"set negative duration", `{"action":"set","expected_user_wait_seconds":-4}`, true, "", 0, "", false},
		{"extend missing duration", `{"action":"extend","reason":"writing_name"}`, true, "", 0, "", false},
		{"extend zero duration", `{"action":"extend","expected_user_wait_seconds":0}`, true, "", 0, "", false},
		{"extend negative duration", `{"action":"extend","expected_user_wait_seconds":-1}`, true, "", 0, "", false},
		{"set valid duration", `{"action":"set","expected_user_wait_seconds":12,"reason":" reading_diagram "}`, false, "set", 12, "reading_diagram", false},
		{"extend valid duration", `{"action":"extend","expected_user_wait_seconds":8,"reason":"writing_name"}`, false, "extend", 8, "writing_name", false},
		{"set clamps below minimum", `{"action":"set","expected_user_wait_seconds":1,"reason":"quick"}`, false, "set", 3, "quick", false},
		{"extend clamps above maximum", `{"action":"extend","expected_user_wait_seconds":999,"reason":"long"}`, false, "extend", 180, "long", false},
		{"cancel without duration", `{"action":"cancel"}`, false, "cancel", 0, "", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newUnstartedAgentTestEnv(t, nil, nil)
			wc := &env.agent.waitClock
			if tt.seedCancel {
				wc.mu.Lock()
				wc.modelWait = 10 * time.Second
				wc.reason = "reading_diagram"
				wc.activeTaskText = "What is 1/2 + 1/4?"
				wc.activeAnchorID = "el-42"
				wc.mu.Unlock()
			}

			tool := manageUserWaitClockTool(env.agent)
			res, err := tool.Handler(context.Background(), mcp.ToolCall{ArgsJSON: tt.argsJSON})
			if tt.wantErr {
				if err == nil || !strings.Contains(err.Error(), "expected_user_wait_seconds") {
					t.Fatalf("error = %v, want a clear expected_user_wait_seconds tool error", err)
				}
			} else if err != nil {
				t.Fatalf("unexpected tool error: %v", err)
			}

			wc.mu.Lock()
			modelWait, reason, activeText, anchorID := wc.modelWait, wc.reason, wc.activeTaskText, wc.activeAnchorID
			wc.mu.Unlock()
			if tt.wantErr {
				if modelWait != 0 || reason != "" {
					t.Fatalf("a rejected call changed the wait: modelWait=%s reason=%q", modelWait, reason)
				}
				return
			}

			var out struct {
				Ok           bool   `json:"ok"`
				Action       string `json:"action"`
				ExpectedWait int    `json:"expected_user_wait_seconds"`
				Reason       string `json:"reason"`
			}
			if err := json.Unmarshal([]byte(res.OutputJSON), &out); err != nil {
				t.Fatalf("unexpected tool output %q: %v", res.OutputJSON, err)
			}
			if !out.Ok || out.Action != tt.wantAction || out.ExpectedWait != tt.wantSeconds || out.Reason != tt.wantReason {
				t.Fatalf("unexpected tool output: %+v", out)
			}
			if modelWait != time.Duration(tt.wantSeconds)*time.Second || reason != tt.wantReason {
				t.Fatalf("wait clock = (%s, %q), want (%s, %q)",
					modelWait, reason, time.Duration(tt.wantSeconds)*time.Second, tt.wantReason)
			}
			if tt.seedCancel && (activeText != "" || anchorID != "") {
				t.Fatalf("cancel kept the active item: text=%q anchor=%q", activeText, anchorID)
			}
		})
	}
}

// xAI only delivers a passive note once the response in flight is over, so the wait clock note would land stale at
// the end of the participant's own turn: the speech start still re-paces the clock, it only injects nothing.
func TestAIAgentXAIWaitClockSpeechStartKeepsTheStateWithoutThePassiveNote(t *testing.T) {
	env := newAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.ProviderType = insights.ProviderXAI
	})
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)
	env.agent.waitClock.mu.Lock()
	armedAt := env.agent.waitClock.armedAt
	env.agent.waitClock.mu.Unlock()

	env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
	waitFor(t, func() bool {
		return env.agent.participantAudioActive.Load()
	}, "the participant speech start")
	waitForAgentState(t, env, plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_LISTENING, "listening while the participant speaks")

	if hasWaitClockContext(env, "Active wait clock") {
		t.Fatalf("the passive wait clock note reached xAI: %v", env.session.Contexts())
	}
	env.agent.waitClock.mu.Lock()
	rearmedAt, pending := env.agent.waitClock.armedAt, env.agent.waitClock.timer != nil
	idle, deferrals := env.agent.waitClock.consecutiveIdle, env.agent.waitClock.speechDeferrals
	modelWait, started := env.agent.waitClock.modelWait, env.agent.waitClock.conversationStarted
	env.agent.waitClock.mu.Unlock()
	if !rearmedAt.After(armedAt) || !pending {
		t.Fatalf("the speech start did not postpone the armed check-in: armed at %s, pending = %t", rearmedAt, pending)
	}
	if idle != 0 || deferrals != 0 {
		t.Fatalf("the speech start left idle=%d deferrals=%d, want both reset", idle, deferrals)
	}
	if modelWait != 4*time.Second {
		t.Fatalf("the speech start changed the arm wait to %s, want the greeting_reply wait", modelWait)
	}
	if !started {
		t.Fatal("the speech start did not record the conversation as started")
	}
}

// The triggered check-in is a prompt the model has to answer, so xAI keeps it: only the passive speech note is dropped.
func TestAIAgentXAIWaitClockCheckInStillFires(t *testing.T) {
	env := newAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
		args.ProviderType = insights.ProviderXAI
	})
	t.Cleanup(env.agent.stopWaitClockTimers)

	pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
		`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
	finishTurn(t, env)
	waitForClockArmed(t, env.agent)

	env.agent.disarmWaitClockTimer()
	env.agent.onWaitClockFired()
	if !hasWaitClockContext(env, "expected wait time") || !hasWaitClockContext(env, "manage_user_wait_clock") {
		t.Fatalf("xAI lost the triggered check-in: %v", env.session.Contexts())
	}
}

// Every other provider keeps the passive note on participant speech, so the pacing advice reaches the model with
// the participant's words.
func TestAIAgentWaitClockSpeechStartSendsThePassiveNote(t *testing.T) {
	tests := []struct {
		name     string
		provider insights.ProviderType
	}{
		{name: "default"},
		{name: "gemini", provider: insights.ProviderGoogle},
		{name: "openai", provider: insights.ProviderOpenAI},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := newAgentTestEnv(t, nil, func(args *aiAgentCoreArgs) {
				args.ProviderType = tt.provider
			})
			t.Cleanup(env.agent.stopWaitClockTimers)

			pushToolCall(t, env, "call-1", mcp.ToolManageUserWaitClock,
				`{"action":"set","expected_user_wait_seconds":4,"reason":"greeting_reply"}`)
			finishTurn(t, env)
			waitForClockArmed(t, env.agent)

			env.session.Push(insights.RealtimeEvent{Type: insights.RealtimeEventInterrupted})
			waitFor(t, func() bool {
				return hasWaitClockContext(env, "Active wait clock")
			}, "the passive wait clock note on participant speech")
		})
	}
}

// assertNoOpeningGreeting fails when either greeting prompt reached the provider.
func assertNoOpeningGreeting(t *testing.T, env *agentTestEnv) {
	t.Helper()
	for _, context := range env.session.Contexts() {
		if strings.Contains(context.Text, "The session just started") || strings.Contains(context.Text, "The session is connected again") {
			t.Fatalf("the late opening greeting spoke over the participant's own turn: %s", context.Text)
		}
	}
}
