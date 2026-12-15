package insightsservice

import (
	"bytes"
	"strings"
	"sync"
	"testing"

	mediasdk "github.com/livekit/media-sdk"
	"github.com/livekit/protocol/livekit"
	lksdk "github.com/livekit/server-sdk-go/v2"

	"github.com/mynaparrot/plugnmeet-insights"
)

// The AI agent registers its identity in NATS and then joins LiveKit with that
// same id, because browsers resolve the agent's audio track through the
// NATS-backed participant list.
func TestRoomAgentIdentityReusesProvidedAgentUserId(t *testing.T) {
	payload := &insights.InsightsTaskPayload{ServiceType: insights.ServiceTypeAIAgent}
	const agentUserId = "pnm_agent-ai_agent-fixed"

	if got := roomAgentIdentity(payload, agentUserId); got != agentUserId {
		t.Fatalf("expected the provided identity %q, got %q", agentUserId, got)
	}

	generated := roomAgentIdentity(payload, "")
	if !strings.HasPrefix(generated, insights.AgentUserUserIdPrefix+string(insights.ServiceTypeAIAgent)+"-") {
		t.Fatalf("unexpected generated identity %q", generated)
	}
	if again := roomAgentIdentity(payload, ""); again == generated {
		t.Fatalf("expected a fresh identity per call, got %q twice", generated)
	}
}

func newTestPipeline(trackID string) (*activePipeline, chan struct{}) {
	canceled := make(chan struct{})
	var once sync.Once

	return &activePipeline{
		trackID: trackID,
		cancel:  func() { once.Do(func() { close(canceled) }) },
	}, canceled
}

func newTestAgent(pipelines map[string]*activePipeline) *RoomAgent {
	return &RoomAgent{
		logger:          testLogger(),
		activePipelines: pipelines,
		activeUserTasks: map[string][]byte{},
		payload:         &insights.InsightsTaskPayload{ServiceType: insights.ServiceTypeTranscription},
	}
}

// newTestParticipant returns a distinct participant object. The LiveKit SDK
// offers no way to set identity or SID, so all test participants share the
// empty identity and only their pointer differs.
func newTestParticipant() *lksdk.RemoteParticipant {
	return &lksdk.RemoteParticipant{}
}

// sdkParticipant creates a participant through the SDK's public update path,
// the only way to get a participant with a real SID. Reusing the identity
// updates the existing object, which is how the SDK applies an in-place SID
// change.
func sdkParticipant(t *testing.T, room *lksdk.Room, identity, sid string) *lksdk.RemoteParticipant {
	t.Helper()

	room.OnParticipantUpdate([]*livekit.ParticipantInfo{{Identity: identity, Sid: sid}})
	rp := room.GetParticipantByIdentity(identity)
	if rp == nil || rp.SID() != sid {
		t.Fatalf("could not create participant %q with sid %q", identity, sid)
	}

	return rp
}

// pipelineKey mirrors the map key the agent derives for a participant.
func pipelineKey(rp *lksdk.RemoteParticipant) string {
	return insights.PrimaryIdentityFromNative(rp.Identity())
}

// newParticipantPipeline builds a pipeline owned by the given participant.
func newParticipantPipeline(rp *lksdk.RemoteParticipant, trackID string) (*activePipeline, chan struct{}) {
	pipeline, canceled := newTestPipeline(trackID)
	pipeline.participant = rp
	pipeline.participantSID = rp.SID()

	return pipeline, canceled
}

func isCanceled(ch chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

// A late failure report must not touch a replacement pipeline that reuses the
// same track SID.
func TestCleanupFailedPipelineMatchesPointer(t *testing.T) {
	failed, failedCanceled := newTestPipeline("TR_same")
	replacement, replacementCanceled := newTestPipeline("TR_same")
	agent := newTestAgent(map[string]*activePipeline{"user-1": replacement})
	agent.activeUserTasks["user-1"] = []byte("{}")

	agent.cleanupFailedPipeline("user-1", failed)

	if got := agent.activePipelines["user-1"]; got != replacement {
		t.Fatal("a stale failure must not remove the replacement pipeline")
	}
	if _, ok := agent.activeUserTasks["user-1"]; !ok {
		t.Fatal("a stale failure must not stop the user's active task")
	}
	if isCanceled(replacementCanceled) {
		t.Fatal("a stale failure must not cancel the replacement pipeline")
	}
	if isCanceled(failedCanceled) {
		t.Fatal("the stale pipeline does not own the participant and must not be canceled here")
	}
}

// The pipeline that reported the failure is released together with the user's
// activation state.
func TestCleanupFailedPipelineRemovesOwnedPipeline(t *testing.T) {
	failed, failedCanceled := newTestPipeline("TR_1")
	agent := newTestAgent(map[string]*activePipeline{"user-1": failed})
	agent.activeUserTasks["user-1"] = []byte("{}")

	agent.cleanupFailedPipeline("user-1", failed)

	if _, ok := agent.activePipelines["user-1"]; ok {
		t.Fatal("the failed pipeline must be removed")
	}
	if _, ok := agent.activeUserTasks["user-1"]; ok {
		t.Fatal("the failed pipeline must end the user's activation")
	}
	if !isCanceled(failedCanceled) {
		t.Fatal("the failed pipeline must be canceled")
	}
}

type fakeSubscription struct {
	mu       sync.Mutex
	unsubbed int
}

func (f *fakeSubscription) SetSubscribed(subscribed bool) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !subscribed {
		f.unsubbed++
	}
	return nil
}

func (f *fakeSubscription) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.unsubbed
}

// A reused track must not be unsubscribed while a replacement pipeline owns it.
func TestUnsubscribePipelineTrackSkipsReplacement(t *testing.T) {
	sub := &fakeSubscription{}
	old := &activePipeline{publication: sub}
	replacement, _ := newTestPipeline("TR_same")
	agent := newTestAgent(map[string]*activePipeline{"user-1": replacement})

	agent.unsubscribePipelineTrack("user-1", old)

	if got := sub.count(); got != 0 {
		t.Fatalf("replacement track was unsubscribed %d time(s)", got)
	}
}

// An activation that recorded its intent but has no pipeline yet owns the track.
func TestUnsubscribePipelineTrackWaitsForActivation(t *testing.T) {
	sub := &fakeSubscription{}
	old := &activePipeline{publication: sub}
	agent := newTestAgent(map[string]*activePipeline{})
	agent.activeUserTasks["user-1"] = []byte("{}")

	agent.unsubscribePipelineTrack("user-1", old)

	if got := sub.count(); got != 0 {
		t.Fatalf("in-flight activation's track was unsubscribed %d time(s)", got)
	}
}

// Once the participant has no pipeline or activation, the old track is released.
func TestUnsubscribePipelineTrackReleasesOldTrack(t *testing.T) {
	sub := &fakeSubscription{}
	old := &activePipeline{publication: sub}
	agent := newTestAgent(map[string]*activePipeline{})

	agent.unsubscribePipelineTrack("user-1", old)

	if got := sub.count(); got != 1 {
		t.Fatalf("expected exactly one unsubscribe, got %d", got)
	}
}

// A pipeline belongs to the participant object it was created for.
func TestMatchesParticipant(t *testing.T) {
	rp := newTestParticipant()

	cases := map[string]struct {
		pipeline *activePipeline
		rp       *lksdk.RemoteParticipant
		want     bool
	}{
		"same object":      {&activePipeline{participant: rp}, rp, true},
		"unbound pipeline": {&activePipeline{}, rp, true},
		"replaced object":  {&activePipeline{participant: newTestParticipant()}, rp, false},
		"missing pipeline": {nil, rp, false},
		"nil participant":  {&activePipeline{participant: rp}, nil, false},
	}

	for name, c := range cases {
		if got := c.pipeline.matchesParticipant(c.rp); got != c.want {
			t.Fatalf("%s: expected %t, got %t", name, c.want, got)
		}
	}
}

// An unknown SID is not a mismatch: the SDK leaves it empty until the session
// is established.
func TestMatchesSID(t *testing.T) {
	cases := map[string]struct {
		recorded string
		current  string
		want     bool
	}{
		"same session":     {"PA_1", "PA_1", true},
		"changed sid":      {"PA_1", "PA_2", false},
		"unknown recorded": {"", "PA_2", true},
		"unknown current":  {"PA_1", "", true},
		"both unknown":     {"", "", true},
	}

	for name, c := range cases {
		if got := matchesSID(c.recorded, c.current); got != c.want {
			t.Fatalf("%s: expected %t, got %t", name, c.want, got)
		}
	}
}

// A subscription that captured its session before the unlocked transcoder
// build must be dropped when a newer session installed its pipeline meanwhile.
// The SDK usually mutates the same participant object in place, so the SID
// captured at entry decides instead of rp.SID(), which already points at the
// newer session.
func TestPipelineStaleFor(t *testing.T) {
	room := lksdk.NewRoom(lksdk.NewRoomCallback())
	rp := sdkParticipant(t, room, "user-1", "PA_1")
	// A reconnect keeps the object and only swaps its SID.
	sdkParticipant(t, room, "user-1", "PA_2")
	replaced := newTestParticipant()

	cases := map[string]struct {
		pipeline *activePipeline
		captured string
		want     bool
	}{
		"newer session swapped the sid in place": {&activePipeline{participant: rp, participantSID: "PA_2"}, "PA_1", true},
		"same session renegotiated its track":    {&activePipeline{participant: rp, participantSID: "PA_2"}, "PA_2", false},
		"newer session replaced the object":      {&activePipeline{participant: replaced, participantSID: "PA_2"}, "PA_2", true},
		"unknown sid on both sides":              {&activePipeline{participant: rp}, "", false},
		"unbound pipeline":                       {&activePipeline{}, "PA_2", false},
		"missing pipeline":                       {nil, "PA_2", false},
	}

	for name, c := range cases {
		if got := c.pipeline.staleFor(rp, c.captured); got != c.want {
			t.Fatalf("%s: expected %t, got %t", name, c.want, got)
		}
	}
}

// The SDK can swap only the SID of an existing participant object.
func TestStopStalePipelineStopsInPlaceSIDChange(t *testing.T) {
	room := lksdk.NewRoom(lksdk.NewRoomCallback())
	rp := sdkParticipant(t, room, "user-1", "PA_1")
	pipeline, canceled := newParticipantPipeline(rp, "TR_1")
	agent := newTestAgent(map[string]*activePipeline{pipelineKey(rp): pipeline})

	sdkParticipant(t, room, "user-1", "PA_2")
	agent.stopStalePipeline(rp)

	if _, ok := agent.activePipelines[pipelineKey(rp)]; ok {
		t.Fatal("the pipeline of the previous SID must be removed")
	}
	if !isCanceled(canceled) {
		t.Fatal("the pipeline of the previous SID must be canceled")
	}
}

// A disconnect stops the pipeline even when only the SID changed, because the
// audio of the old session is gone either way.
func TestParticipantDisconnectStopsPipelineAfterSIDChange(t *testing.T) {
	room := lksdk.NewRoom(lksdk.NewRoomCallback())
	rp := sdkParticipant(t, room, "user-1", "PA_1")
	pipeline, canceled := newParticipantPipeline(rp, "TR_1")
	agent := newTestAgent(map[string]*activePipeline{pipelineKey(rp): pipeline})

	sdkParticipant(t, room, "user-1", "PA_2")
	agent.onParticipantDisconnected(rp)

	if _, ok := agent.activePipelines[pipelineKey(rp)]; ok {
		t.Fatal("the pipeline must be removed on disconnect")
	}
	if !isCanceled(canceled) {
		t.Fatal("the pipeline must be canceled on disconnect")
	}
}

// A reconnect hands out a new participant object, so the pipeline of the
// previous session can never receive audio again.
func TestStopStalePipelineStopsReplacedParticipant(t *testing.T) {
	rp := newTestParticipant()
	stale, canceled := newParticipantPipeline(newTestParticipant(), "TR_1")
	agent := newTestAgent(map[string]*activePipeline{pipelineKey(rp): stale})

	agent.stopStalePipeline(rp)

	if _, ok := agent.activePipelines[pipelineKey(rp)]; ok {
		t.Fatal("the pipeline of the replaced participant must be removed")
	}
	if !isCanceled(canceled) {
		t.Fatal("the pipeline of the replaced participant must be canceled")
	}
}

// The pipeline of the current participant must survive every participant event.
func TestStopStalePipelineKeepsCurrentPipeline(t *testing.T) {
	rp := newTestParticipant()
	current, canceled := newParticipantPipeline(rp, "TR_1")
	agent := newTestAgent(map[string]*activePipeline{pipelineKey(rp): current})

	agent.stopStalePipeline(rp)

	if agent.activePipelines[pipelineKey(rp)] != current {
		t.Fatal("the pipeline of the current participant must stay registered")
	}
	if isCanceled(canceled) {
		t.Fatal("the pipeline of the current participant must not be canceled")
	}
}

// A disconnect stops the participant's pipeline but keeps the task activation,
// so a reconnect resumes transcription without user interaction.
func TestParticipantDisconnectStopsOwnedPipeline(t *testing.T) {
	rp := newTestParticipant()
	key := pipelineKey(rp)
	pipeline, canceled := newParticipantPipeline(rp, "TR_1")
	agent := newTestAgent(map[string]*activePipeline{key: pipeline})
	agent.activeUserTasks[key] = []byte("{}")

	agent.onParticipantDisconnected(rp)

	if _, ok := agent.activePipelines[key]; ok {
		t.Fatal("the pipeline of the disconnected participant must be removed")
	}
	if !isCanceled(canceled) {
		t.Fatal("the pipeline of the disconnected participant must be canceled")
	}
	if _, ok := agent.activeUserTasks[key]; !ok {
		t.Fatal("the task activation must survive a disconnect")
	}
}

// The SDK delivers onParticipantDisconnected asynchronously, so it can arrive
// after the participant reconnected: the replacement must survive untouched.
func TestParticipantDisconnectKeepsReplacementPipeline(t *testing.T) {
	reconnected := newTestParticipant()
	key := pipelineKey(reconnected)
	replacement, canceled := newParticipantPipeline(reconnected, "TR_1")
	agent := newTestAgent(map[string]*activePipeline{key: replacement})

	agent.onParticipantDisconnected(newTestParticipant())

	if agent.activePipelines[key] != replacement {
		t.Fatal("the replacement pipeline must stay registered")
	}
	if isCanceled(canceled) {
		t.Fatal("the replacement pipeline must not be canceled")
	}
}

// An unsubscribe fired by a replaced participant or for another track must
// never cancel the pipeline that is currently running.
func TestStopPipelineForTrackIgnoresStaleEvents(t *testing.T) {
	rp := newTestParticipant()
	key := pipelineKey(rp)

	current, canceled := newParticipantPipeline(rp, "TR_1")
	agent := newTestAgent(map[string]*activePipeline{key: current})

	for name, tc := range map[string]struct {
		rp      *lksdk.RemoteParticipant
		trackID string
	}{
		"replaced participant": {newTestParticipant(), "TR_1"},
		"another track":        {rp, "TR_other"},
	} {
		agent.stopPipelineForTrack(tc.rp, tc.trackID)
		if agent.activePipelines[key] != current {
			t.Fatalf("the pipeline must survive an unsubscribe of a %s", name)
		}
		if isCanceled(canceled) {
			t.Fatalf("the pipeline must not be canceled by an unsubscribe of a %s", name)
		}
	}

	agent.stopPipelineForTrack(rp, "TR_1")
	if _, ok := agent.activePipelines[key]; ok {
		t.Fatal("the owning participant's pipeline must be removed")
	}
	if !isCanceled(canceled) {
		t.Fatal("the owning participant's pipeline must be canceled")
	}
}

// Replacement racing with the helper must never leave the agent with a live
// intent but a missing replacement pipeline.
func TestUnsubscribePipelineTrackReplacementRace(t *testing.T) {
	for i := 0; i < 50; i++ {
		sub := &fakeSubscription{}
		old := &activePipeline{publication: sub}
		replacement, _ := newTestPipeline("TR_same")
		agent := newTestAgent(map[string]*activePipeline{})

		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			agent.unsubscribePipelineTrack("user-1", old)
		}()

		agent.lock.Lock()
		agent.activeUserTasks["user-1"] = []byte("{}")
		agent.activePipelines["user-1"] = replacement
		agent.lock.Unlock()
		wg.Wait()

		if agent.activePipelines["user-1"] != replacement {
			t.Fatal("the replacement pipeline must remain registered")
		}
		if _, ok := agent.activeUserTasks["user-1"]; !ok {
			t.Fatal("the replacement activation must remain intact")
		}
	}
}

// fakePublication only fills the fields isMicrophoneOpusTrack inspects.
type fakePublication struct {
	lksdk.TrackPublication
	kind   lksdk.TrackKind
	source livekit.TrackSource
	mime   string
}

func (f fakePublication) Kind() lksdk.TrackKind       { return f.kind }
func (f fakePublication) Source() livekit.TrackSource { return f.source }
func (f fakePublication) MimeType() string            { return f.mime }

// Browsers publishing with red: true send Opus wrapped in RED, which makes the
// SFU report "audio/red" even though plain Opus RTP arrives. An empty mime type
// shows up before the initial signaling populates it.
func TestIsMicrophoneOpusTrack(t *testing.T) {
	agent := &RoomAgent{}
	microphone := livekit.TrackSource_MICROPHONE

	tests := []struct {
		name string
		pub  lksdk.TrackPublication
		want bool
	}{
		{name: "opus microphone", pub: fakePublication{kind: lksdk.TrackKindAudio, source: microphone, mime: "audio/opus"}, want: true},
		{name: "red wrapped opus", pub: fakePublication{kind: lksdk.TrackKindAudio, source: microphone, mime: "audio/red"}, want: true},
		{name: "case insensitive codec", pub: fakePublication{kind: lksdk.TrackKindAudio, source: microphone, mime: "AUDIO/OPUS"}, want: true},
		{name: "empty mime before signaling", pub: fakePublication{kind: lksdk.TrackKindAudio, source: microphone}, want: true},
		{name: "blank mime", pub: fakePublication{kind: lksdk.TrackKindAudio, source: microphone, mime: "  "}, want: true},
		{name: "screen share audio", pub: fakePublication{kind: lksdk.TrackKindAudio, source: livekit.TrackSource_SCREEN_SHARE_AUDIO, mime: "audio/opus"}, want: false},
		{name: "camera track", pub: fakePublication{kind: lksdk.TrackKindVideo, source: livekit.TrackSource_CAMERA, mime: "video/vp8"}, want: false},
		{name: "unsupported audio codec", pub: fakePublication{kind: lksdk.TrackKindAudio, source: microphone, mime: "audio/pcmu"}, want: false},
		{name: "nil publication", pub: nil, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := agent.isMicrophoneOpusTrack(tt.pub); got != tt.want {
				t.Fatalf("isMicrophoneOpusTrack() = %v, want %v", got, tt.want)
			}
		})
	}
}

// A room that is still being constructed must not be mistaken for the roomless
// agents the low-level tests build. The join is the first thing that can call
// back into the AI agent (a subscribed track runs its audio task), so the room
// agent has to be published before the join, and the participant audio that
// arrives while the room connects has to wait for the opening greeting prompt.
//
// A unit test has no LiveKit server, so the join itself fails; the step that
// publishes the room agent runs before the join is attempted, which is the
// ordering and the gate this test guards.
func TestAudioOfARoomUnderConstructionWaitsForTheOpeningGreeting(t *testing.T) {
	env := newAgentTestEnv(t, nil, nil)
	env.agent.SetLearner(LearnerIdentity{UserID: "u1", UserName: "Sam"})
	t.Cleanup(env.agent.stopWaitClockTimers)

	err := env.agent.attachRoomAgent(&RoomAgentArgs{
		Ctx: env.agent.ctx,
		AppConf: &AppConfig{LivekitInfo: LivekitConfig{
			Host:   "ws://127.0.0.1:1",
			ApiKey: "test-api-key",
			// go-jose refuses HMAC keys shorter than 32 bytes.
			Secret: "test-secret-that-is-long-enough-for-hmac-sha256",
		}},
		ServiceConfig:   &insights.ServiceConfig{},
		ProviderAccount: &insights.ProviderAccount{},
		Logger:          testLogger(),
		Payload: &insights.InsightsTaskPayload{
			RoomId:                       env.agent.roomId,
			ServiceType:                  insights.ServiceTypeAIAgent,
			CaptureAllParticipantsTracks: true,
		},
		AgentUserId: env.agent.agentUserId,
	})
	if err == nil {
		t.Fatal("expected the join to fail without a LiveKit server")
	}
	// The agent knows its room before the join, so anything the join calls back
	// finds a session with a room instead of a roomless one.
	if env.agent.roomAgent == nil {
		t.Fatal("the room under construction was not published on the agent before the join")
	}
	if env.agent.canAcceptParticipantAudio() {
		t.Fatal("a room under construction was treated as roomless: audio accepted before the opening greeting")
	}

	// The pipeline of a subscribed track hands its PCM to this task.
	task := &aiAgentAudioTask{sink: env.agent.pushAudio}
	deliver := func(sample mediasdk.PCM16Sample) {
		t.Helper()
		stream := make(chan mediasdk.PCM16Sample, 1)
		stream <- sample
		close(stream)
		if err := task.RunAudioStream(env.agent.ctx, stream, nil, 0, env.agent.roomId, "u1", nil); err != nil {
			t.Fatalf("deliver participant audio: %v", err)
		}
	}

	early := mediasdk.PCM16Sample{1000, -1000}
	deliver(early)
	if queued := len(env.agent.inAudio); queued != 0 {
		t.Fatalf("audio of a room under construction was queued before the opening greeting: %d chunks", queued)
	}

	env.agent.fireOpeningGreeting()
	if !env.agent.canAcceptParticipantAudio() {
		t.Fatal("participant audio still gated after the opening greeting prompt")
	}

	// Only the post-greeting chunk may reach the provider: the queue is FIFO, so
	// audio that slipped in during construction would be the first chunk here.
	afterGreeting := mediasdk.PCM16Sample{2000, -2000}
	deliver(afterGreeting)
	waitFor(t, func() bool {
		return len(env.session.AudioChunks()) == 1
	}, "participant audio forwarded after the greeting")
	if chunks := env.session.AudioChunks(); !bytes.Equal(chunks[0], pcm16SampleToBytes(afterGreeting)) {
		t.Fatalf("forwarded audio %v is not the post-greeting chunk", chunks[0])
	}
}
