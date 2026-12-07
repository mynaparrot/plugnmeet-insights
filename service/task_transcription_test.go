package insightsservice

import (
	"context"
	"errors"
	"io"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/livekit/media-sdk"
	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
)

func testLogger() *logrus.Entry {
	l := logrus.New()
	l.SetLevel(logrus.PanicLevel)
	return logrus.NewEntry(l)
}

// fakeTranscriptionStream mimics one provider stream. Events are pushed by the
// test; Close closes the results channel exactly once, like a real provider.
type fakeTranscriptionStream struct {
	mu       sync.Mutex
	closed   bool
	closedCh chan struct{}
	results  chan *insights.TranscriptionEvent
	writes   chan media.PCM16Sample
	writeErr error
}

func newFakeStream() *fakeTranscriptionStream {
	return &fakeTranscriptionStream{
		closedCh: make(chan struct{}),
		results:  make(chan *insights.TranscriptionEvent, 32),
		writes:   make(chan media.PCM16Sample, 32),
	}
}

func (f *fakeTranscriptionStream) WriteSample(sample media.PCM16Sample) error {
	if f.writeErr != nil {
		return f.writeErr
	}

	select {
	case f.writes <- append(media.PCM16Sample(nil), sample...):
	default:
	}
	return nil
}

func (f *fakeTranscriptionStream) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()

	if f.closed {
		return nil
	}
	f.closed = true
	close(f.closedCh)
	close(f.results)
	return nil
}

func (f *fakeTranscriptionStream) SetProperty(string, string) error { return nil }

func (f *fakeTranscriptionStream) Results() <-chan *insights.TranscriptionEvent { return f.results }

func (f *fakeTranscriptionStream) send(event *insights.TranscriptionEvent) {
	f.mu.Lock()
	defer f.mu.Unlock()

	if f.closed {
		return
	}
	f.results <- event
}

func (f *fakeTranscriptionStream) isClosed() bool {
	select {
	case <-f.closedCh:
		return true
	default:
		return false
	}
}

// signalLog records observable side effects of a run in order.
type signalLog struct {
	mu     sync.Mutex
	events []string
}

func (s *signalLog) add(event string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, event)
}

func (s *signalLog) count(event string) int {
	s.mu.Lock()
	defer s.mu.Unlock()

	n := 0
	for _, e := range s.events {
		if e == event {
			n++
		}
	}
	return n
}

func (s *signalLog) waitFor(t *testing.T, event string, minCount int) {
	t.Helper()

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if s.count(event) >= minCount {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("timed out waiting for %q (have %v)", event, s.events)
}

func newTestRun(t *testing.T, dial func(context.Context) (insights.TranscriptionStream, error)) (*transcriptionRun, chan media.PCM16Sample, chan bool, *signalLog) {
	t.Helper()

	audio := make(chan media.PCM16Sample, 16)
	muted := make(chan bool, 1)
	log := testLogger()

	run := newTranscriptionRun(log, audio, muted, dial)
	run.retryBaseDelay = 5 * time.Millisecond
	run.readyTimeout = 2 * time.Second
	run.healthyAfter = time.Second
	run.toastDelay = 5 * time.Millisecond

	signals := &signalLog{}
	run.setUsage = func(active bool) {
		if active {
			signals.add("usage:true")
			return
		}
		signals.add("usage:false")
	}
	run.notifyReady = func() { signals.add("ready") }
	run.notifyStopped = func(failed bool) {
		if failed {
			signals.add("failed")
			return
		}
		signals.add("stopped")
	}

	return run, audio, muted, signals
}

func speechSamples(n int) media.PCM16Sample {
	out := make(media.PCM16Sample, n)
	for i := range out {
		out[i] = 1200
	}
	return out
}

// A provider disconnect must stop usage immediately, keep the task alive and
// resume usage on the next unmute without a second "ready" notice.
func TestTranscriptionRunRecoversAfterDisconnect(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 4)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, audio, muted, signals := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	// First connection is started by the first audio sample.
	audio <- speechSamples(320)
	s1 := receiveStream(t, streams)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 1)
	signals.waitFor(t, "ready", 1)

	// The provider drops the stream.
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStopped})
	signals.waitFor(t, "usage:false", 1)

	// No automatic retry without audio or unmute, and no stop notice.
	select {
	case s := <-streams:
		t.Fatalf("unexpected reconnect without audio or unmute: %v", s)
	case <-time.After(50 * time.Millisecond):
	}
	if got := signals.count("stopped"); got != 0 {
		t.Fatalf("recoverable disconnect must not notify stopped, got %d", got)
	}

	// Unmute reconnects and usage resumes on the new ready stream.
	muted <- false
	s2 := receiveStream(t, streams)
	s2.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 2)

	time.Sleep(30 * time.Millisecond) // allow a (buggy) second ready notice to show up
	if got := signals.count("ready"); got != 1 {
		t.Fatalf("ready notice must be sent once per task, got %d", got)
	}

	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after cancellation")
	}
}

// A stream that disconnects before the toast delay must not emit the ready
// notice; the next ready stream arms it again and sends it once.
func TestTranscriptionRunDisconnectBeforeToastCancelsNotice(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 4)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, _, muted, signals := newTestRun(t, dial)
	run.toastDelay = 200 * time.Millisecond

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	s1 := receiveStream(t, streams)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStopped})
	signals.waitFor(t, "usage:false", 1)

	time.Sleep(300 * time.Millisecond)
	if got := signals.count("ready"); got != 0 {
		t.Fatalf("ready notice fired after the stream disconnected, got %d", got)
	}

	muted <- false
	s2 := receiveStream(t, streams)
	s2.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "ready", 1)

	time.Sleep(250 * time.Millisecond)
	if got := signals.count("ready"); got != 1 {
		t.Fatalf("ready notice must be sent once, got %d", got)
	}

	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after cancellation")
	}
}

// Without a mute channel, the next audio sample must still recover the stream
// and audio buffered during the dial must be flushed to the new stream.
func TestTranscriptionRunRecoversOnAudioAndFlushesBuffer(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 4)
	releaseDial := make(chan struct{})

	first := true
	var mu sync.Mutex
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		mu.Lock()
		initial := first
		first = false
		mu.Unlock()

		if !initial {
			<-releaseDial
		}
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	audio := make(chan media.PCM16Sample, 16)
	run := newTranscriptionRun(testLogger(), audio, nil, dial)
	run.retryBaseDelay = 5 * time.Millisecond
	run.readyTimeout = 2 * time.Second
	run.healthyAfter = time.Second
	run.toastDelay = time.Millisecond

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	audio <- speechSamples(320)
	s1 := receiveStream(t, streams)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStopped})
	waitClosed(t, s1)

	// Audio keeps flowing while the slow dial is in flight; it must be buffered.
	audio <- speechSamples(160)
	audio <- speechSamples(160)
	time.Sleep(20 * time.Millisecond)
	close(releaseDial)

	s2 := receiveStream(t, streams)
	s2.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})

	select {
	case wrote := <-s2.writes:
		if len(wrote) != 320 {
			t.Fatalf("expected buffered audio to be flushed, got %d samples", len(wrote))
		}
	case <-time.After(2 * time.Second):
		t.Fatal("buffered audio was not written to the new stream")
	}

	cancel()
	<-done
}

// Dial errors are retried with a bounded budget and then reported once.
func TestTranscriptionRunRetryExhaustion(t *testing.T) {
	var attempts int
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		attempts++
		return nil, errors.New("dial refused")
	}

	run, audio, _, signals := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	audio <- speechSamples(320)

	select {
	case err := <-done:
		if !errors.Is(err, insights.ErrTranscriptionUnrecoverable) {
			t.Fatalf("expected unrecoverable error, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after exhausting retries")
	}

	if attempts != transcriptionMaxConnectAttempts {
		t.Fatalf("expected %d dial attempts, got %d", transcriptionMaxConnectAttempts, attempts)
	}
	if got := signals.count("failed"); got != 1 {
		t.Fatalf("expected one failure notice, got %d", got)
	}
	if got := signals.count("stopped"); got != 0 {
		t.Fatalf("failure must not send the normal stop notice, got %d", got)
	}
	if got := signals.count("usage:true"); got != 0 {
		t.Fatalf("usage must never start without a ready provider, got %d", got)
	}
}

// A stream that never acknowledges the session must not leave the task enabled.
func TestTranscriptionRunReadinessTimeout(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 8)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, audio, _, signals := newTestRun(t, dial)
	run.readyTimeout = 20 * time.Millisecond

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	audio <- speechSamples(320)

	var seen []*fakeTranscriptionStream
	deadline := time.After(3 * time.Second)
	for len(seen) < transcriptionMaxConnectAttempts {
		select {
		case s := <-streams:
			seen = append(seen, s)
		case <-deadline:
			t.Fatalf("expected %d attempts, saw %d", transcriptionMaxConnectAttempts, len(seen))
		}
	}

	select {
	case err := <-done:
		if !errors.Is(err, insights.ErrTranscriptionUnrecoverable) {
			t.Fatalf("expected unrecoverable error, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("run did not give up after readiness timeouts")
	}

	for _, s := range seen {
		waitClosed(t, s)
	}
	if got := signals.count("usage:true"); got != 0 {
		t.Fatalf("unacknowledged sessions must not start usage, got %d", got)
	}
}

// A pre-ready provider error is terminal for the attempt and closes the socket.
func TestTranscriptionRunRetriesOnPreReadyError(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 4)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, audio, _, signals := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	audio <- speechSamples(320)
	s1 := receiveStream(t, streams)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeError, Error: "invalid api key"})
	waitClosed(t, s1)

	s2 := receiveStream(t, streams)
	s2.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 1)

	cancel()
	<-done
}

// Cancelling while a dial is in flight must return promptly and close the late
// stream instead of leaking it.
func TestTranscriptionRunCancellationDuringSlowDial(t *testing.T) {
	release := make(chan struct{})
	late := newFakeStream()
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		<-release
		return late, nil
	}

	run, audio, _, _ := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	audio <- speechSamples(320)
	time.Sleep(10 * time.Millisecond)

	cancel()
	close(release)

	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after cancellation")
	}

	waitClosed(t, late)
}

// An approved task must connect right away, even when the participant never
// sends audio (muted) and never unmutes.
func TestTranscriptionRunConnectsWhileIdle(t *testing.T) {
	dialed := make(chan struct{}, 1)
	stream := newFakeStream()
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		dialed <- struct{}{}
		return stream, nil
	}

	run, _, _, _ := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	select {
	case <-dialed:
	case <-time.After(2 * time.Second):
		t.Fatal("initial dial must start without audio or unmute")
	}

	// The idle connection is only torn down when the run stops.
	select {
	case <-stream.closedCh:
		t.Fatal("idle initial connection must stay open")
	case <-time.After(20 * time.Millisecond):
	}

	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after cancellation")
	}
}

// A muted participant keeps the stream for a grace period, then the stream is
// closed and usage stops; unmuting reconnects without a second "ready" notice.
func TestTranscriptionRunMuteClosesStreamAfterIdle(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 4)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, _, muted, signals := newTestRun(t, dial)
	run.idleTimeout = 20 * time.Millisecond

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	s1 := receiveStream(t, streams)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 1)
	signals.waitFor(t, "ready", 1)

	muted <- true
	waitClosed(t, s1)
	signals.waitFor(t, "usage:false", 1)

	select {
	case err := <-done:
		t.Fatalf("a mute teardown must not end the run: %v", err)
	case <-time.After(50 * time.Millisecond):
	}
	if got := signals.count("stopped"); got != 0 {
		t.Fatalf("a mute teardown must not notify stopped, got %d", got)
	}

	muted <- false
	s2 := receiveStream(t, streams)
	s2.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 2)

	time.Sleep(30 * time.Millisecond)
	if got := signals.count("ready"); got != 1 {
		t.Fatalf("ready notice must be sent once per task, got %d", got)
	}

	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after cancellation")
	}
}

// RTP after unmute can arrive before the unmute signal, so audio sent while
// muted with no ready stream must be buffered rather than dropped; muting alone
// must never trigger a dial, and the buffer is flushed to the new stream.
func TestTranscriptionRunMutedAudioIsBufferedUntilUnmute(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 4)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, audio, muted, signals := newTestRun(t, dial)
	run.idleTimeout = 20 * time.Millisecond

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	s1 := receiveStream(t, streams)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 1)

	// Mute until the idle teardown drops the stream.
	muted <- true
	waitClosed(t, s1)

	// Early samples arrive while muted and no stream exists: no dial, no drop.
	audio <- speechSamples(320)
	select {
	case s := <-streams:
		t.Fatalf("audio while muted must not dial: %v", s)
	case <-time.After(50 * time.Millisecond):
	}

	muted <- false
	s2 := receiveStream(t, streams)
	s2.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 2)

	select {
	case got := <-s2.writes:
		if len(got) != 320 {
			t.Fatalf("expected the 320 buffered samples to be flushed, got %d", len(got))
		}
	case <-time.After(3 * time.Second):
		t.Fatal("audio buffered while muted was never flushed to the new stream")
	}

	cancel()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after cancellation")
	}
}

// Closing the audio channel while a dial is in flight must end the run and the
// late stream must be released by whoever still owns it.
func TestTranscriptionRunAudioCloseDuringDialReleasesStream(t *testing.T) {
	release := make(chan struct{})
	late := newFakeStream()
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		<-release
		return late, nil
	}

	run, audio, _, signals := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	time.Sleep(10 * time.Millisecond)
	close(audio)

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("expected a clean stop, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("run did not stop after the audio channel closed")
	}

	close(release)
	waitClosed(t, late)
	if got := signals.count("stopped"); got != 1 {
		t.Fatalf("expected one stop notice, got %d", got)
	}
}

// A cancellation that races with a completed dial must never leak the stream,
// regardless of which side wins the handoff.
func TestTranscriptionRunCancellationRaceReleasesStream(t *testing.T) {
	for i := 0; i < 25; i++ {
		stream := newFakeStream()
		dialReturned := make(chan struct{})
		dial := func(context.Context) (insights.TranscriptionStream, error) {
			close(dialReturned)
			return stream, nil
		}

		run, _, _, _ := newTestRun(t, dial)

		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan error, 1)
		go func() { done <- run.run(ctx) }()

		<-dialReturned
		cancel()

		select {
		case <-done:
		case <-time.After(3 * time.Second):
			t.Fatal("run did not stop after cancellation")
		}
		waitClosed(t, stream)
	}
}

// No task PCM may reach a provider stream before it acknowledged the session;
// buffered audio is flushed in order once it does.
func TestTranscriptionRunWritesOnlyAfterReady(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 2)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, audio, _, signals := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	s1 := receiveStream(t, streams)
	audio <- speechSamples(160)
	audio <- speechSamples(80)

	select {
	case wrote := <-s1.writes:
		t.Fatalf("audio was written before the session was ready: %d samples", len(wrote))
	case <-time.After(50 * time.Millisecond):
	}

	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeSessionStarted})
	signals.waitFor(t, "usage:true", 1)

	select {
	case wrote := <-s1.writes:
		if len(wrote) != 240 {
			t.Fatalf("expected the buffered audio in order (240 samples), got %d", len(wrote))
		}
	case <-time.After(2 * time.Second):
		t.Fatal("buffered audio was not flushed after the session was ready")
	}

	cancel()
	<-done
}

// A rejected session must never receive the audio buffered while unready.
func TestTranscriptionRunRejectedSessionGetsNoAudio(t *testing.T) {
	streams := make(chan *fakeTranscriptionStream, 2)
	dial := func(context.Context) (insights.TranscriptionStream, error) {
		s := newFakeStream()
		streams <- s
		return s, nil
	}

	run, audio, _, _ := newTestRun(t, dial)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() { done <- run.run(ctx) }()

	s1 := receiveStream(t, streams)
	audio <- speechSamples(160)
	s1.send(&insights.TranscriptionEvent{Type: insights.EventTypeError, Error: "invalid model"})
	waitClosed(t, s1)

	select {
	case wrote := <-s1.writes:
		t.Fatalf("rejected session received %d samples", len(wrote))
	default:
	}

	cancel()
	<-done
}

func receiveStream(t *testing.T, streams <-chan *fakeTranscriptionStream) *fakeTranscriptionStream {
	t.Helper()

	select {
	case s := <-streams:
		return s
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for a new provider stream")
		return nil
	}
}

func waitClosed(t *testing.T, s *fakeTranscriptionStream) {
	t.Helper()

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if s.isClosed() {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("stream was not closed")
}

// The synthesis worker owns one Realtime session per language and voice, falls
// back to one request per text, and books token-priced usage.

// fakeSynthesisSession records what a worker keeps in one session.
type fakeSynthesisSession struct {
	mu       sync.Mutex
	texts    []string
	closures int
}

func (s *fakeSynthesisSession) Synthesize(text string) (io.ReadCloser, error) {
	s.mu.Lock()
	s.texts = append(s.texts, text)
	s.mu.Unlock()

	return io.NopCloser(strings.NewReader("session audio")), nil
}

func (s *fakeSynthesisSession) Close() error {
	s.mu.Lock()
	s.closures++
	s.mu.Unlock()

	return nil
}

func (s *fakeSynthesisSession) synthesized() []string {
	s.mu.Lock()
	defer s.mu.Unlock()

	return append([]string(nil), s.texts...)
}

func (s *fakeSynthesisSession) closeCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()

	return s.closures
}

// fakeSynthesisProvider offers a persistent session; the embedded interface keeps
// the test on the methods a worker uses.
type fakeSynthesisProvider struct {
	insights.Provider

	session   *fakeSynthesisSession
	openError error

	mu      sync.Mutex
	opened  []string
	oneShot []string
}

func (p *fakeSynthesisProvider) OpenSynthesisSession(ctx context.Context, language, voice string) (insights.SynthesisSession, error) {
	p.mu.Lock()
	p.opened = append(p.opened, language+"/"+voice)
	p.mu.Unlock()

	if p.openError != nil {
		return nil, p.openError
	}

	return p.session, nil
}

func (p *fakeSynthesisProvider) SynthesizeText(ctx context.Context, options []byte) (io.ReadCloser, error) {
	p.mu.Lock()
	p.oneShot = append(p.oneShot, string(options))
	p.mu.Unlock()

	return io.NopCloser(strings.NewReader("one request audio")), nil
}

func (p *fakeSynthesisProvider) openedSessions() []string {
	p.mu.Lock()
	defer p.mu.Unlock()

	return append([]string(nil), p.opened...)
}

func (p *fakeSynthesisProvider) oneShotRequests() []string {
	p.mu.Lock()
	defer p.mu.Unlock()

	return append([]string(nil), p.oneShot...)
}

// legacySynthesisProvider has no session factory at all.
type legacySynthesisProvider struct {
	insights.Provider

	mu      sync.Mutex
	oneShot []string
}

func (p *legacySynthesisProvider) SynthesizeText(ctx context.Context, options []byte) (io.ReadCloser, error) {
	p.mu.Lock()
	p.oneShot = append(p.oneShot, string(options))
	p.mu.Unlock()

	return io.NopCloser(strings.NewReader("one request audio")), nil
}

func (p *legacySynthesisProvider) oneShotRequests() []string {
	p.mu.Lock()
	defer p.mu.Unlock()

	return append([]string(nil), p.oneShot...)
}

// newTestTTSWorker builds the provider-facing part of a worker, without LiveKit.
func newTestTTSWorker(provider insights.Provider) *ttsWorker {
	return &ttsWorker{
		ctx:      context.Background(),
		provider: provider,
		language: "German",
		voice:    "cedar",
		logger:   testLogger(),
	}
}

// The worker keeps one session per language and voice, uses it for every queued
// text, and owns its Close.
func TestWorkerKeepsOneSynthesisSession(t *testing.T) {
	session := &fakeSynthesisSession{}
	provider := &fakeSynthesisProvider{session: session}
	worker := newTestTTSWorker(provider)

	opened, closeSession := worker.openSynthesisSession(worker.logger)
	if opened == nil {
		t.Fatal("the provider must open a session")
	}
	if got := provider.openedSessions(); len(got) != 1 || got[0] != "German/cedar" {
		t.Errorf("opened sessions = %v, want one for German/cedar", got)
	}
	if got := session.closeCount(); got != 0 {
		t.Errorf("the session was closed %d times while the worker runs", got)
	}

	for _, text := range []string{"first", "second"} {
		stream, err := worker.synthesize(opened, text, nil)
		if err != nil {
			t.Fatalf("synthesize(%q) error = %v", text, err)
		}
		_ = stream.Close()
	}
	if got := session.synthesized(); len(got) != 2 || got[0] != "first" || got[1] != "second" {
		t.Errorf("synthesized texts = %v, want both queued texts", got)
	}
	if got := provider.oneShotRequests(); len(got) != 0 {
		t.Errorf("the provider synthesized %d requests of its own, want none", len(got))
	}

	closeSession()
	if got := session.closeCount(); got != 1 {
		t.Errorf("the session was closed %d times by the worker, want 1", got)
	}
}

// A provider without a session factory keeps one request per text.
func TestWorkerFallsBackToOneRequestPerText(t *testing.T) {
	provider := &legacySynthesisProvider{}
	worker := newTestTTSWorker(provider)

	session, closeSession := worker.openSynthesisSession(worker.logger)
	if session != nil {
		t.Fatal("a provider without a session factory must not open a session")
	}
	closeSession()

	options := []byte(`{"text":"hello","language":"German","voice":"cedar"}`)
	stream, err := worker.synthesize(session, "hello", options)
	if err != nil {
		t.Fatalf("synthesize() error = %v", err)
	}
	defer func() { _ = stream.Close() }()

	if got := provider.oneShotRequests(); len(got) != 1 || got[0] != string(options) {
		t.Errorf("one-shot requests = %v, want the single request", got)
	}
}

// An unsupported or failing factory keeps the worker on the existing path.
func TestWorkerFallsBackWhenTheSessionIsUnavailable(t *testing.T) {
	tests := []struct {
		name string
		err  error
	}{
		{name: "the model has no session", err: insights.ErrSynthesisSessionUnsupported},
		{name: "opening the session failed", err: errors.New("boom")},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			provider := &fakeSynthesisProvider{openError: tt.err}
			worker := newTestTTSWorker(provider)

			session, closeSession := worker.openSynthesisSession(worker.logger)
			if session != nil {
				t.Fatal("a failed session must be nil")
			}
			closeSession()

			options := []byte(`{"text":"hello"}`)
			stream, err := worker.synthesize(session, "hello", options)
			if err != nil {
				t.Fatalf("synthesize() error = %v", err)
			}
			defer func() { _ = stream.Close() }()

			if got := provider.oneShotRequests(); len(got) != 1 || got[0] != string(options) {
				t.Errorf("one-shot requests = %v, want the fallback request", got)
			}
		})
	}
}

// The characters of a token-priced request are counted, never charged, and its
// price is booked once from its usage.
func TestRecordSynthesisUsageChargesATokenPricedRoomOnce(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	cfg := newSynthesisPricingConfig(nil, realtimeSynthesisPricing())
	task := &TranscriptionSynthesisTask{
		ctx:         ctx,
		appCnf:      &AppConfig{Insights: cfg},
		store:       store,
		roomId:      "room-1",
		tokenPriced: true,
		logger:      testLogger(),
	}

	text := "a part of a whole"
	task.recordSynthesisUsage("user-1", "en", text)

	usageMap, err := store.GetTTSServiceRoomUsage(ctx, "room-1", false)
	if err != nil {
		t.Fatal(err)
	}
	if got := usageMap[insightsstore.TotalUsageField]; got != int64(utf8.RuneCountInString(text)) {
		t.Errorf("character total = %d, want the queued characters", got)
	}
	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	if cost, ok := liveCosts[insightsstore.LiveCostFieldTTS]; ok {
		t.Errorf("live tts cost = %v, want none before the request completed", cost)
	}

	bookRealtimeSynthesisUsage(ctx, store, cfg, "room-1", testRealtimeSynthesisUsage(), testLogger())

	liveCosts, err = store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	if got := liveCosts[insightsstore.LiveCostFieldTTS]; got != 30.3 {
		t.Errorf("live tts cost = %v, want the token price only", got)
	}
}

// A character-priced room keeps booking its characters at dispatch.
func TestRecordSynthesisUsageChargesCharactersOfALegacyRoom(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {PricePerMillionCharacters: 16},
	})
	task := &TranscriptionSynthesisTask{
		ctx:    ctx,
		appCnf: &AppConfig{Insights: cfg},
		store:  store,
		roomId: "room-1",
		logger: testLogger(),
	}

	text := "a part of a whole"
	task.recordSynthesisUsage("user-1", "en", text)

	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	want := float64(utf8.RuneCountInString(text)) / 1000000 * 16
	if got := liveCosts[insightsstore.LiveCostFieldTTS]; got != want {
		t.Errorf("live tts cost = %v, want the character price %v", got, want)
	}
}

// The accrued seconds are priced at the model that transcribes, so a config that
// prices only that model still bills the room.
func TestAddLiveTranscriptionCostPricesTheEffectiveModel(t *testing.T) {
	tests := []struct {
		name     string
		provider insights.ProviderType
		options  map[string]interface{}
		pricing  map[string]insights.ModelPricing
		want     float64
	}{
		{
			name:     "the default keyword prices the built-in model",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "default"},
			pricing:  map[string]insights.ModelPricing{"gemini-3.5-transcribe-live": {PricePerHour: 3.6}},
			want:     3.6,
		},
		{
			name:     "the role key wins over the model and the default",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "gemini-3.5-transcribe-live"},
			pricing: map[string]insights.ModelPricing{
				"model":                      {PricePerHour: 7.2},
				"gemini-3.5-transcribe-live": {PricePerHour: 3.6},
				"default":                    {PricePerHour: 1.8},
			},
			want: 7.2,
		},
		{
			name:     "an unpriced model keeps the default rate",
			provider: insights.ProviderGoogle,
			options:  map[string]interface{}{"model": "gemini-custom-transcribe"},
			pricing:  map[string]insights.ModelPricing{"default": {PricePerHour: 1.8}},
			want:     1.8,
		},
		{
			name:     "the openai built-in transcription model is priced by name",
			provider: insights.ProviderOpenAI,
			pricing:  map[string]insights.ModelPricing{"gpt-realtime-whisper": {PricePerHour: 5.4}},
			want:     5.4,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			store := newLiveCostStore(t)
			ctx := context.Background()
			cfg := newProviderServicePricingConfig(tt.provider, insights.ServiceTypeTranscription, tt.options, tt.pricing)
			task := &TranscriptionTask{
				appConf: &AppConfig{Insights: cfg},
				store:   store,
				logger:  testLogger(),
			}

			task.addLiveTranscriptionCost("room-1", 3600, testLogger())

			liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
			if err != nil {
				t.Fatal(err)
			}
			if got := liveCosts[insightsstore.LiveCostFieldTranscription]; !floatEquals(got, tt.want) {
				t.Errorf("live transcription cost = %v, want %v", got, tt.want)
			}
		})
	}
}

// The characters of a character-priced room are booked at the model that
// synthesizes them.
func TestRecordSynthesisUsagePricesTheEffectiveModel(t *testing.T) {
	tests := []struct {
		name    string
		options map[string]interface{}
		pricing map[string]insights.ModelPricing
	}{
		{
			name:    "the default keyword prices the built-in tts model",
			options: map[string]interface{}{"model": "default"},
			pricing: map[string]insights.ModelPricing{"gemini-3.8-flash-tts": {PricePerMillionCharacters: 15}},
		},
		{
			name:    "an unset option prices the built-in tts model",
			pricing: map[string]insights.ModelPricing{"gemini-3.8-flash-tts": {PricePerMillionCharacters: 15}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			store := newLiveCostStore(t)
			ctx := context.Background()
			cfg := newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeSpeechSynthesis, tt.options, tt.pricing)
			task := &TranscriptionSynthesisTask{
				ctx:    ctx,
				appCnf: &AppConfig{Insights: cfg},
				store:  store,
				roomId: "room-1",
				logger: testLogger(),
			}

			text := "a part of a whole"
			task.recordSynthesisUsage("user-1", "en", text)

			liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
			if err != nil {
				t.Fatal(err)
			}
			want := float64(utf8.RuneCountInString(text)) / 1000000 * 15
			if got := liveCosts[insightsstore.LiveCostFieldTTS]; !floatEquals(got, want) {
				t.Errorf("live tts cost = %v, want the built-in model price %v", got, want)
			}
		})
	}
}

// inlineTranslationTask builds a transcription task of a room whose inline
// translation is priced by token.
func inlineTranslationTask(store *insightsstore.Store, pricing map[string]insights.ModelPricing) *TranscriptionTask {
	return &TranscriptionTask{
		appConf: &AppConfig{Insights: newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeTranscription, nil, pricing)},
		store:   store,
		logger:  testLogger(),
	}
}

// inlineTranslationPricing prices the translation role of a transcript per
// token, and the transcribed hour as before.
func inlineTranslationPricing() map[string]insights.ModelPricing {
	return map[string]insights.ModelPricing{
		"default": {PricePerHour: 0.6},
		translateModelKey: {
			InputPricePerMillionTokens:       0.10,
			CachedInputPricePerMillionTokens: 0.025,
			OutputPricePerMillionTokens:      0.40,
		},
	}
}

// The inline translation of a final transcript is booked once, by its tokens,
// next to the seconds the transcription already booked.
func TestInlineTranslationUsageBooksTokensOnce(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	task := inlineTranslationTask(store, inlineTranslationPricing())

	task.addLiveTranscriptionCost("room-1", 3600, testLogger())
	task.bookInlineTranslationUsage("room-1", &insights.TextTranslationUsage{
		Model:             "gemini-3.1-flash-lite",
		InputTokens:       1000000,
		CachedInputTokens: 250000,
		OutputTokens:      100000,
	}, testLogger())

	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	// The transcribed hour stays priced, and the translation adds its own tokens.
	if got, want := liveCosts[insightsstore.LiveCostFieldTranscription], 0.6+0.12125; !floatEquals(got, want) {
		t.Errorf("live transcription cost = %v, want %v", got, want)
	}

	usageMap, err := store.GetTranscriptionRoomUsage(ctx, "room-1", false)
	if err != nil {
		t.Fatal(err)
	}
	// The seconds are booked by the session lifecycle, so the stored record is
	// completed here with the hour the live cost was priced for.
	usageMap[insightsstore.TotalUsageField] = 3600
	usageMap["user-1"] = 3600
	if usageMap[insightsstore.TranscriptionUsageTranslationRequests] != 1 {
		t.Errorf("translation requests = %d, want 1", usageMap[insightsstore.TranscriptionUsageTranslationRequests])
	}
	if usageMap[insightsstore.TranscriptionUsageTranslationInputTokens] != 1000000 ||
		usageMap[insightsstore.TranscriptionUsageTranslationCachedInputTokens] != 250000 ||
		usageMap[insightsstore.TranscriptionUsageTranslationOutputTokens] != 100000 {
		t.Errorf("translation tokens = %v, want the reported tokens", usageMap)
	}

	// The artifact keeps the duration shape and sums the duration and the stored
	// translation price, so it matches the live cost without a second charge.
	metadata, totalSec := BuildSpeechTranscriptionUsageMetadata(task.appConf.Insights, usageMap, nil, testLogger())
	if totalSec != 3600 {
		t.Errorf("totalSec = %d, want 3600", totalSec)
	}
	durationUsage := metadata.GetDurationUsage()
	if durationUsage == nil {
		t.Fatalf("metadata carries no duration usage: %v", metadata)
	}
	if durationUsage.GetDurationSec() != 3600 {
		t.Errorf("duration seconds = %d, want 3600", durationUsage.GetDurationSec())
	}
	if got := durationUsage.GetDurationSecEstimatedCost(); !floatEquals(got, liveCosts[insightsstore.LiveCostFieldTranscription]) {
		t.Errorf("artifact cost = %v, want the live cost %v", got, liveCosts[insightsstore.LiveCostFieldTranscription])
	}
	if got := durationUsage.GetBreakdown()[insightsstore.TranscriptionUsageTranslationPromptCostMicros]; got != 81250 {
		t.Errorf("breakdown prompt cost micros = %d, want 81250", got)
	}
}

// A room that translated no transcript keeps its duration-only artifact: the
// stored character fields of an old record never add a translation charge.
func TestInlineTranslationUsageKeepsOldTranscriptionRecords(t *testing.T) {
	cfg := newProviderServicePricingConfig(insights.ProviderGoogle, insights.ServiceTypeTranscription, nil, inlineTranslationPricing())
	usageMap := map[string]int64{insightsstore.TotalUsageField: 3600, "user-1": 3600}

	metadata, totalSec := BuildSpeechTranscriptionUsageMetadata(cfg, usageMap, nil, testLogger())
	if totalSec != 3600 {
		t.Errorf("totalSec = %d, want 3600", totalSec)
	}
	durationUsage := metadata.GetDurationUsage()
	if durationUsage == nil {
		t.Fatalf("metadata carries no duration usage: %v", metadata)
	}
	if got := durationUsage.GetDurationSecEstimatedCost(); !floatEquals(got, 0.6) {
		t.Errorf("duration cost = %v, want the transcribed hour only 0.6", got)
	}
	if got := durationUsage.GetBreakdown()["user-1"]; got != 3600 {
		t.Errorf("breakdown keeps the per-user seconds, got %d", got)
	}
}

// The provider choice decides whether the synthesis bills per token.
func TestPricesSynthesisByToken(t *testing.T) {
	tests := []struct {
		name    string
		service *insights.ServiceConfig
		want    bool
	}{
		{name: "no service", want: false},
		{name: "an unset model defaults to the realtime model", service: &insights.ServiceConfig{Provider: insights.ProviderOpenAI}, want: true},
		{name: "the default keyword asks for the realtime model", service: &insights.ServiceConfig{Provider: insights.ProviderOpenAI, Options: map[string]interface{}{"model": "default"}}, want: true},
		{name: "a realtime model bills per token", service: &insights.ServiceConfig{Provider: insights.ProviderOpenAI, Options: map[string]interface{}{"model": " GPT-Realtime-2.1 "}}, want: true},
		{name: "a legacy model bills per character", service: &insights.ServiceConfig{Provider: insights.ProviderOpenAI, Options: map[string]interface{}{"model": "gpt-4o-mini-tts"}}, want: false},
		{name: "another provider bills per character", service: &insights.ServiceConfig{Provider: insights.ProviderAzure}, want: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := pricesSynthesisByToken(tt.service); got != tt.want {
				t.Errorf("pricesSynthesisByToken() = %v, want %v", got, tt.want)
			}
		})
	}
}

// A token-priced room whose requests never reported a usage keeps its token
// artifact: its queued characters are counted, never charged.
func TestBuildSynthesizedSpeechUsageMetadataKeepsARealtimeRoomWithoutUsage(t *testing.T) {
	store := newLiveCostStore(t)
	ctx := context.Background()
	cfg := newSynthesisPricingConfig(nil, map[string]insights.ModelPricing{
		"default": {PricePerMillionCharacters: 16},
	})
	task := &TranscriptionSynthesisTask{
		ctx:         ctx,
		appCnf:      &AppConfig{Insights: cfg},
		store:       store,
		roomId:      "room-1",
		tokenPriced: true,
		logger:      testLogger(),
	}

	text := "a part of a whole"
	for i := 0; i < 3; i++ {
		task.recordSynthesisUsage("user-1", "en", text)
	}

	usageMap, err := store.GetTTSServiceRoomUsage(ctx, "room-1", false)
	if err != nil {
		t.Fatal(err)
	}
	if got := usageMap[insightsstore.TTSUsageRealtimeTokenPriced]; got != 1 {
		t.Errorf("token-priced marker = %d, want 1 written once", got)
	}

	metadata, totalChars := BuildSynthesizedSpeechUsageMetadata(cfg, usageMap, testLogger())
	if got := 3 * int64(utf8.RuneCountInString(text)); totalChars != got {
		t.Errorf("total chars = %d, want %d", totalChars, got)
	}
	if metadata.GetCharacterCountUsage() != nil {
		t.Fatalf("a token-priced room must not report a character usage artifact: %v", metadata)
	}
	tokenUsage := metadata.GetTokenUsage()
	if tokenUsage == nil {
		t.Fatalf("metadata carries no token usage: %v", metadata)
	}
	if tokenUsage.GetTotalTokens() != 0 {
		t.Errorf("tokens = %d, want none", tokenUsage.GetTotalTokens())
	}
	if got := tokenUsage.GetTotalTokensEstimatedCost(); got != 0 {
		t.Errorf("cost = %v, want 0", got)
	}

	liveCosts, err := store.GetInsightsLiveCost(ctx, "room-1")
	if err != nil {
		t.Fatal(err)
	}
	if cost, ok := liveCosts[insightsstore.LiveCostFieldTTS]; ok {
		t.Errorf("live tts cost = %v, want none", cost)
	}
}

// legacyTranslationProvider reports no usage, like the character-priced providers.
type legacyTranslationProvider struct {
	insights.Provider
	err error
}

func (p legacyTranslationProvider) TranslateText(_ context.Context, text, sourceLang string, targetLangs []string) (*plugnmeet.InsightsTextTranslationResult, error) {
	if p.err != nil {
		return nil, p.err
	}
	return &plugnmeet.InsightsTextTranslationResult{
		SourceText:   text,
		SourceLang:   sourceLang,
		Translations: map[string]string{targetLangs[0]: "hola"},
	}, nil
}

// usageReportingProvider reports the usage beside the translations.
type usageReportingProvider struct {
	legacyTranslationProvider
	usage *insights.TextTranslationUsage
}

func (p usageReportingProvider) TranslateTextWithUsage(ctx context.Context, text, sourceLang string, targetLangs []string) (*plugnmeet.InsightsTextTranslationResult, *insights.TextTranslationUsage, error) {
	result, err := p.TranslateText(ctx, text, sourceLang, targetLangs)
	return result, p.usage, err
}

// testTranslationTask is one chat translation request.
var testTranslationTask = insights.TranslationTaskOptions{Text: "good morning", SourceLang: "en", TargetLangs: []string{"es"}}

// The task always returns the wrapper: the proto result plus the usage its
// provider reported, nil for a provider without a usage report.
func TestTranslateTextTaskResultWrapsTheUsage(t *testing.T) {
	t.Run("a provider without a usage report", func(t *testing.T) {
		wrapped, err := translateTextTaskResult(context.Background(), legacyTranslationProvider{}, testTranslationTask)
		if err != nil {
			t.Fatalf("translateTextTaskResult() error = %v", err)
		}
		if wrapped == nil || wrapped.Result == nil {
			t.Fatalf("result = %+v, want the translated proto result", wrapped)
		}
		if wrapped.Usage != nil {
			t.Errorf("usage = %+v, want none", wrapped.Usage)
		}
		if got := wrapped.Result.GetTranslations()["es"]; got != "hola" {
			t.Errorf("translation = %q, want hola", got)
		}
	})

	t.Run("a provider with a usage report", func(t *testing.T) {
		usage := testTranslationUsage()
		wrapped, err := translateTextTaskResult(context.Background(), usageReportingProvider{usage: usage}, testTranslationTask)
		if err != nil {
			t.Fatalf("translateTextTaskResult() error = %v", err)
		}
		if wrapped.Usage != usage {
			t.Errorf("usage = %+v, want the reported usage", wrapped.Usage)
		}
	})

	t.Run("a provider error", func(t *testing.T) {
		_, err := translateTextTaskResult(context.Background(), legacyTranslationProvider{err: errors.New("translation is down")}, testTranslationTask)
		if err == nil {
			t.Fatal("translateTextTaskResult() returned no error")
		}
	})
}

// The host unwraps the task result: the wrapper, or a bare proto result of a
// task that kept the old contract.
func TestChatTranslationTaskResultUnwraps(t *testing.T) {
	proto := &plugnmeet.InsightsTextTranslationResult{SourceText: "good morning"}
	usage := testTranslationUsage()

	result, got := ChatTranslationTaskResult(&insights.TextTranslationResult{Result: proto, Usage: usage})
	if result != proto || got != usage {
		t.Errorf("wrapper unwrapped to (%p, %p), want (%p, %p)", result, got, proto, usage)
	}

	result, got = ChatTranslationTaskResult(proto)
	if result != proto || got != nil {
		t.Errorf("bare result unwrapped to (%p, %p), want (%p, nil)", result, got, proto)
	}

	result, got = ChatTranslationTaskResult((*insights.TextTranslationResult)(nil))
	if result != nil || got != nil {
		t.Errorf("nil wrapper unwrapped to (%p, %p), want (nil, nil)", result, got)
	}
}
