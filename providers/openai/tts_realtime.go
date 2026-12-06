package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/realtime"
	"github.com/openai/openai-go/v3/shared/constant"
	"github.com/sirupsen/logrus"
)

const (
	ttsRealtimeEventOutputAudioDelta = "response.output_audio.delta"
	ttsRealtimeEventResponseDone     = "response.done"
	ttsRealtimeEventError            = "error"

	ttsRealtimeDialTimeout = 10 * time.Second
	ttsRealtimeSendTimeout = 10 * time.Second

	// defaultTTSRealtimeResponseTimeout bounds the silence of an accepted request,
	// not its length: every frame its response delivers pushes the deadline back,
	// so a long response is not cut short. A request that stays silent retires its
	// socket and fails; the next text dials a fresh one.
	defaultTTSRealtimeResponseTimeout = 30 * time.Second
)

var (
	_ insights.SynthesisSessionFactory = (*OpenAIProvider)(nil)
	_ insights.SynthesisSession        = (*ttsRealtimeSession)(nil)
	_ io.ReadCloser                    = (*ttsRealtimeRequest)(nil)
	_ insights.SynthesisUsageReporter  = (*ttsRealtimeRequest)(nil)

	errTTSRealtimeSessionClosed    = errors.New("openai: realtime synthesis session is closed")
	errTTSRealtimeSessionBusy      = errors.New("openai: realtime synthesis session already has a request in flight")
	errTTSRealtimeConnectionClosed = errors.New("openai: realtime synthesis connection is closed")
	errTTSRealtimeResponseTimeout  = errors.New("openai: realtime synthesis response inactivity timed out")
)

// ttsRealtimeConn is the subset of *websocket.Conn the synthesis needs.
type ttsRealtimeConn interface {
	ReadMessage() (int, []byte, error)
	WriteMessage(messageType int, data []byte) error
	SetReadDeadline(t time.Time) error
	SetWriteDeadline(t time.Time) error
	SetPongHandler(h func(appData string) error)
	Close() error
}

// OpenSynthesisSession keeps one Realtime socket for the consecutive texts of a
// language. Only a Realtime model has such a session; every other model reports
// it as unsupported, so the caller keeps the Speech endpoint per text.
func (p *OpenAIProvider) OpenSynthesisSession(ctx context.Context, language, voice string) (insights.SynthesisSession, error) {
	model := ResolveSynthesisModel(p.service)
	if !IsRealtimeSynthesisModel(model) {
		return nil, insights.ErrSynthesisSessionUnsupported
	}

	return p.newRealtimeSynthesisSession(ctx, model, language, voice)
}

// synthesizeRealtime streams one request as the only request of its session, which
// closes with it.
func (p *OpenAIProvider) synthesizeRealtime(ctx context.Context, model string, opts *insights.SynthesisTaskOptions) (io.ReadCloser, error) {
	text := strings.TrimSpace(opts.Text)
	if text == "" {
		return nil, fmt.Errorf("text is required")
	}

	session, err := p.newRealtimeSynthesisSession(ctx, model, opts.Language, opts.Voice)
	if err != nil {
		return nil, err
	}

	stream, err := session.Synthesize(text)
	if err != nil {
		_ = session.Close()
		return nil, err
	}

	return &ttsRealtimeOneShotStream{stream: stream, session: session}, nil
}

// ttsRealtimeOneShotStream is the request of a session that has no next request:
// closing the stream releases the socket too.
type ttsRealtimeOneShotStream struct {
	stream  io.ReadCloser
	session *ttsRealtimeSession
}

func (s *ttsRealtimeOneShotStream) Read(p []byte) (int, error) { return s.stream.Read(p) }

// Close releases the request and its socket. It is idempotent.
func (s *ttsRealtimeOneShotStream) Close() error {
	_ = s.stream.Close()
	return s.session.Close()
}

// SynthesisUsage reports the usage of the request.
func (s *ttsRealtimeOneShotStream) SynthesisUsage() (*insights.SynthesizedSpeechUsage, bool) {
	reporter, ok := s.stream.(insights.SynthesisUsageReporter)
	if !ok {
		return nil, false
	}
	return reporter.SynthesisUsage()
}

func (p *OpenAIProvider) newRealtimeSynthesisSession(ctx context.Context, model, language, voice string) (*ttsRealtimeSession, error) {
	if voice = strings.TrimSpace(voice); voice == "" {
		voice = p.serviceOption("default_voice", defaultSynthesisVoice)
	}

	// The session configuration only depends on the model and the voice, so it is
	// sent once per connection.
	update, err := json.Marshal(map[string]any{
		"type": constant.ValueOf[constant.SessionUpdate](),
		"session": realtime.RealtimeSessionCreateRequestParam{
			Model:            realtime.RealtimeSessionCreateRequestModel(model),
			OutputModalities: []string{"audio"},
			Audio: realtime.RealtimeAudioConfigParam{
				Output: realtime.RealtimeAudioConfigOutputParam{
					Format: realtimePCMFormat(),
					Voice:  realtime.RealtimeAudioConfigOutputVoiceUnionParam{OfString: param.NewOpt(voice)},
				},
			},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("failed to marshal the realtime synthesis session: %w", err)
	}

	header := http.Header{}
	setOpenAIRealtimeHeaders(header, p.account.Credentials.APIKey, resolveAuthHeader(p.account, p.service))
	baseURL := p.account.GetOptionsString("endpoint", defaultBaseURL)

	log := p.logger
	if log == nil {
		log = logrus.NewEntry(logrus.StandardLogger())
	}

	ctx, cancel := context.WithCancel(ctx)
	session := &ttsRealtimeSession{
		ctx:      ctx,
		cancel:   cancel,
		endpoint: fmt.Sprintf("%s/realtime?model=%s", strings.TrimSuffix(toWebSocketURL(baseURL), "/"), url.QueryEscape(model)),
		header:   header,
		update:   update,
		model:    model,
		language: language,
		voice:    voice,
		log:      log.WithField("service", "openai-realtime-tts"),
		done:     make(chan struct{}),

		responseTimeout: defaultTTSRealtimeResponseTimeout,
	}

	go session.supervise()

	return session, nil
}

// ttsRealtimeSession streams the audio of consecutive texts over one Realtime
// socket. The socket is dialed lazily and redialed after a broken connection; one
// request is in flight at a time.
type ttsRealtimeSession struct {
	ctx    context.Context
	cancel context.CancelFunc

	endpoint string
	header   http.Header
	update   []byte
	model    string
	language string
	voice    string
	log      *logrus.Entry

	done chan struct{}

	// responseTimeout bounds how long an accepted request waits for traffic of its
	// response; each frame of it restarts the window.
	responseTimeout time.Duration

	// The identity of the current connection decides which request and which read
	// loop still belong to the session.
	mu     sync.Mutex
	closed bool
	conn   *ttsRealtimeConnection
	active *ttsRealtimeRequest
}

// ttsRealtimeConnection is one dialed socket of the session.
type ttsRealtimeConnection struct {
	conn ttsRealtimeConn

	// done is closed with the connection, so its keepalive stops.
	done chan struct{}

	// One writer per socket: session updates, requests and pings share it.
	writeMu sync.Mutex
	closed  atomic.Bool
	once    sync.Once
}

// write sends one message, never after the connection closed.
func (c *ttsRealtimeConnection) write(messageType int, payload []byte) error {
	c.writeMu.Lock()
	defer c.writeMu.Unlock()

	if c.closed.Load() {
		return errTTSRealtimeConnectionClosed
	}
	_ = c.conn.SetWriteDeadline(time.Now().Add(ttsRealtimeSendTimeout))

	return c.conn.WriteMessage(messageType, payload)
}

// close aborts the socket, which also unblocks its read loop, and stops its
// keepalive. It is idempotent.
func (c *ttsRealtimeConnection) close() {
	c.once.Do(func() {
		c.closed.Store(true)
		close(c.done)
		_ = c.conn.Close()
	})
}

// Synthesize streams the audio of one text over the session socket.
func (s *ttsRealtimeSession) Synthesize(text string) (io.ReadCloser, error) {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil, fmt.Errorf("text is required")
	}

	req, err := s.begin()
	if err != nil {
		return nil, err
	}

	if err := s.dispatch(req, text); err != nil {
		s.endRequest(req, err, true)
		return nil, err
	}

	return req, nil
}

// begin takes the one-request ownership of the session.
func (s *ttsRealtimeSession) begin() (*ttsRealtimeRequest, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil, errTTSRealtimeSessionClosed
	}
	if s.active != nil {
		return nil, errTTSRealtimeSessionBusy
	}

	pr, pw := io.Pipe()
	req := &ttsRealtimeRequest{session: s, pr: pr, pw: pw, model: s.model}
	s.active = req

	return req, nil
}

// dispatch asks for the audio of the text, over the live socket or a fresh one.
func (s *ttsRealtimeSession) dispatch(req *ttsRealtimeRequest, text string) error {
	conn, err := s.connection()
	if err != nil {
		return err
	}

	response, err := json.Marshal(realtime.ResponseCreateEventParam{
		Response: realtime.RealtimeResponseCreateParams{
			Conversation:     realtime.RealtimeResponseCreateParamsConversationNone,
			Instructions:     param.NewOpt(ttsRealtimeInstructions(s.language)),
			OutputModalities: []string{"audio"},
			Audio: realtime.RealtimeResponseCreateAudioOutputParam{
				Output: realtime.RealtimeResponseCreateAudioOutputOutputParam{
					Format: realtimePCMFormat(),
					Voice:  realtime.RealtimeResponseCreateAudioOutputOutputVoiceUnionParam{OfString: param.NewOpt(s.voice)},
				},
			},
			Input: []realtime.ConversationItemUnionParam{
				realtime.ConversationItemParamOfRealtimeUserMessageItem([]realtime.RealtimeConversationItemUserMessageContentParam{
					{Type: "input_text", Text: param.NewOpt(text)},
				}),
			},
		},
	})
	if err != nil {
		return fmt.Errorf("failed to marshal the realtime synthesis request: %w", err)
	}

	// The read loop must know which connection the request belongs to before the
	// response starts to arrive, and the timeout must bound exactly that request.
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return errTTSRealtimeSessionClosed
	}
	req.conn = conn
	timeout := s.responseTimeout
	if timeout <= 0 {
		timeout = defaultTTSRealtimeResponseTimeout
	}
	req.startResponseTimeout(timeout, func() { s.timeoutRequest(req, conn, timeout) })
	s.mu.Unlock()

	if err := conn.write(websocket.TextMessage, response); err != nil {
		return fmt.Errorf("failed to send the realtime synthesis request: %w", err)
	}

	return nil
}

// connection returns the live socket of the session, dialing a fresh one with its
// session update when there is none.
func (s *ttsRealtimeSession) connection() (*ttsRealtimeConnection, error) {
	s.mu.Lock()
	conn, closed := s.conn, s.closed
	s.mu.Unlock()

	if conn != nil {
		return conn, nil
	}
	if closed {
		return nil, errTTSRealtimeSessionClosed
	}

	return s.dial()
}

// dial opens the socket, configures its session and starts its read loop.
func (s *ttsRealtimeSession) dial() (*ttsRealtimeConnection, error) {
	dialer := websocket.Dialer{HandshakeTimeout: ttsRealtimeDialTimeout}
	raw, _, err := dialer.DialContext(s.ctx, s.endpoint, s.header)
	if err != nil {
		return nil, fmt.Errorf("failed to dial openai realtime synthesis: %w", err)
	}

	conn := &ttsRealtimeConnection{conn: raw, done: make(chan struct{})}
	// Every pong (reply to our ping) and every event extends the read window, so
	// an idle but healthy socket is not mistaken for a dead one.
	_ = raw.SetReadDeadline(time.Now().Add(realtimeReadWindow))
	raw.SetPongHandler(func(string) error {
		return raw.SetReadDeadline(time.Now().Add(realtimeReadWindow))
	})

	if err := conn.write(websocket.TextMessage, s.update); err != nil {
		conn.close()
		return nil, fmt.Errorf("failed to configure the openai realtime synthesis: %w", err)
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		conn.close()
		return nil, errTTSRealtimeSessionClosed
	}
	s.conn = conn
	s.mu.Unlock()

	// Only the one-request ownership reaches here, so connections never race.
	go s.readLoop(conn)
	go s.keepAlive(conn)

	return conn, nil
}

// keepAlive pings the socket between the sentences of a session, so a proxy does
// not drop an idle connection. It stops with the connection or the session.
func (s *ttsRealtimeSession) keepAlive(conn *ttsRealtimeConnection) {
	ticker := time.NewTicker(realtimePingInterval)
	defer ticker.Stop()

	for {
		select {
		case <-conn.done:
			return
		case <-s.ctx.Done():
			return
		case <-ticker.C:
			if err := conn.write(websocket.PingMessage, nil); err != nil {
				s.failConnection(conn, fmt.Errorf("openai realtime synthesis keepalive failed: %w", err))
				return
			}
		}
	}
}

// supervise closes the session when the caller context ends.
func (s *ttsRealtimeSession) supervise() {
	select {
	case <-s.ctx.Done():
		_ = s.Close()
	case <-s.done:
	}
}

// readLoop streams the events of one connection until it ends.
func (s *ttsRealtimeSession) readLoop(conn *ttsRealtimeConnection) {
	for {
		_ = conn.conn.SetReadDeadline(time.Now().Add(realtimeReadWindow))

		_, data, err := conn.conn.ReadMessage()
		if err != nil {
			s.failConnection(conn, fmt.Errorf("openai realtime synthesis receive failed: %w", err))
			return
		}

		// Any traffic of the peer proves the connection alive.
		_ = conn.conn.SetReadDeadline(time.Now().Add(realtimeReadWindow))

		var event ttsRealtimeServerEvent
		if err := json.Unmarshal(data, &event); err != nil {
			s.failConnection(conn, fmt.Errorf("openai realtime synthesis decode failed: %w", err))
			return
		}

		// A frame the server delivered is traffic of the response this connection
		// carries, so it pushes that request's inactivity deadline back.
		s.touchResponseTimeout(conn)

		switch event.Type {
		case ttsRealtimeEventOutputAudioDelta:
			if err := s.writeAudio(conn, event.Delta); err != nil {
				s.failConnection(conn, err)
				return
			}

		case ttsRealtimeEventResponseDone:
			if !s.completeResponse(conn, event.Response) {
				return
			}

		case ttsRealtimeEventError:
			s.failConnection(conn, errors.New(ttsRealtimeErrorMessage(event.Error)))
			return
		}
	}
}

// writeAudio decodes one audio delta into the request of the connection, blocking
// while the consumer is behind.
func (s *ttsRealtimeSession) writeAudio(conn *ttsRealtimeConnection, delta string) error {
	req := s.requestOf(conn)
	if req == nil {
		// A response this session no longer waits for, e.g. after an early Close.
		return nil
	}

	pcm, err := base64.StdEncoding.DecodeString(delta)
	if err != nil {
		return fmt.Errorf("openai realtime synthesis audio decode failed: %w", err)
	}
	if len(pcm) == 0 {
		return nil
	}

	// The pipe blocks here rather than under the session lock.
	if _, err := req.pw.Write(pcm); err != nil {
		// The request ended while it streamed; whoever ended it aborted the socket.
		return fmt.Errorf("openai realtime synthesis write failed: %w", err)
	}

	return nil
}

// requestOf returns the active request of the connection, nil for a stale one.
func (s *ttsRealtimeSession) requestOf(conn *ttsRealtimeConnection) *ttsRealtimeRequest {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.conn != conn || s.active == nil || s.active.conn != conn {
		return nil
	}

	return s.active
}

// touchResponseTimeout restarts the inactivity timeout of the request the
// connection carries, so only a silent response times out. The session lock is
// released before the request lock, so the two never nest.
func (s *ttsRealtimeSession) touchResponseTimeout(conn *ttsRealtimeConnection) {
	if req := s.requestOf(conn); req != nil {
		req.touchResponseTimeout()
	}
}

// completeResponse ends the request a finished response belongs to and reports
// whether the connection can serve the next one.
func (s *ttsRealtimeSession) completeResponse(conn *ttsRealtimeConnection, response *ttsRealtimeResponse) bool {
	responseErr := ttsRealtimeResponseError(response)

	s.mu.Lock()
	req := s.active
	if s.conn != conn || req == nil || req.conn != conn {
		s.mu.Unlock()
		return true
	}
	s.active = nil
	req.conn = nil
	if responseErr != nil {
		s.conn = nil
	}
	s.mu.Unlock()

	// The usage must be readable before the stream ends.
	req.setUsage(response)
	if responseErr != nil {
		conn.close()
	}
	req.end(responseErr)

	s.log.WithField("response", response).Debug("openai realtime: synthesis response done")

	return responseErr == nil
}

// failConnection retires the connection and fails the request it carried.
func (s *ttsRealtimeSession) failConnection(conn *ttsRealtimeConnection, err error) {
	s.mu.Lock()
	if s.conn != conn {
		s.mu.Unlock()
		return
	}
	s.conn = nil
	req := s.active
	if req != nil && req.conn == conn {
		s.active = nil
		req.conn = nil
	} else {
		req = nil
	}
	s.mu.Unlock()

	conn.close()
	if req != nil {
		req.end(err)
	}
}

// timeoutRequest fails a request whose response stopped arriving, and retires
// only the connection it carried: the next text lazily redials. The text is not
// replayed, as the response may have been spent already.
func (s *ttsRealtimeSession) timeoutRequest(req *ttsRealtimeRequest, conn *ttsRealtimeConnection, timeout time.Duration) {
	s.mu.Lock()
	if s.active != req || req.conn != conn || s.conn != conn {
		// The response won the race, or the connection is retired already.
		s.mu.Unlock()
		return
	}
	s.active = nil
	s.conn = nil
	req.conn = nil
	s.mu.Unlock()

	conn.close()
	req.end(fmt.Errorf("%w after %s of silence", errTTSRealtimeResponseTimeout, timeout))
}

// endRequest detaches the request and ends its stream. broken also retires the
// connection it carried, so the next request redials. Both are safe twice.
func (s *ttsRealtimeSession) endRequest(req *ttsRealtimeRequest, err error, broken bool) {
	s.mu.Lock()
	if s.active == req {
		s.active = nil
	}
	conn := req.conn
	if broken && conn != nil && s.conn == conn {
		s.conn = nil
	} else {
		conn = nil
	}
	req.conn = nil
	s.mu.Unlock()

	if conn != nil {
		conn.close()
	}
	req.end(err)
}

// Close releases the session: it stops dialing, aborts the socket and the request
// in flight, and unblocks its readers. It is idempotent.
func (s *ttsRealtimeSession) Close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil
	}
	s.closed = true
	conn := s.conn
	s.conn = nil
	req := s.active
	s.active = nil
	if req != nil {
		req.conn = nil
	}
	s.mu.Unlock()

	if conn != nil {
		conn.close()
	}
	if req != nil {
		req.end(io.ErrClosedPipe)
	}
	s.cancel()
	close(s.done)

	return nil
}

// ttsRealtimeInstructions keeps the model reading the text as speech instead of
// treating it as a request to answer.
func ttsRealtimeInstructions(language string) string {
	instructions := "Read the user text aloud verbatim and naturally, exactly as written, as one continuous utterance. " +
		"Do not answer it, summarize it, comment on it or leave anything out."
	if language = strings.Join(strings.Fields(language), " "); language != "" {
		instructions += fmt.Sprintf(" Speak %s like a native speaker, with clear pronunciation and a normal conversational pace.", language)
	}
	return instructions
}

// ttsRealtimeRequest is the io.ReadCloser of one synthesis request: the PCM of its
// response and the usage it reported.
type ttsRealtimeRequest struct {
	session *ttsRealtimeSession
	conn    *ttsRealtimeConnection

	pr *io.PipeReader
	pw *io.PipeWriter

	model string

	once  sync.Once
	mu    sync.Mutex
	usage *insights.SynthesizedSpeechUsage
	// timer bounds the silence of an accepted request and timeout is its window.
	timer   *time.Timer
	timeout time.Duration
	ended   bool
}

// startResponseTimeout arms the inactivity timeout of an accepted request. A
// request that ended already never arms one.
func (r *ttsRealtimeRequest) startResponseTimeout(timeout time.Duration, expire func()) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.ended {
		return
	}
	r.timeout = timeout
	r.timer = time.AfterFunc(timeout, expire)
}

// touchResponseTimeout restarts the inactivity timeout of the request, so a
// response that keeps streaming never times out. A request that ended never gets
// its timer back.
func (r *ttsRealtimeRequest) touchResponseTimeout() {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.ended || r.timer == nil {
		return
	}
	r.timer.Reset(r.timeout)
}

// end closes the audio stream of the request, nil meaning a complete response,
// and stops its timeout.
func (r *ttsRealtimeRequest) end(err error) {
	r.once.Do(func() {
		r.mu.Lock()
		r.ended = true
		timer := r.timer
		r.timer = nil
		r.mu.Unlock()

		if timer != nil {
			timer.Stop()
		}
		if err != nil {
			_ = r.pw.CloseWithError(err)
			return
		}
		_ = r.pw.Close()
	})
}

// Read reads the PCM audio of the response.
func (r *ttsRealtimeRequest) Read(p []byte) (int, error) {
	return r.pr.Read(p)
}

// Close abandons the request; the session reconnects for the next one. It is
// idempotent.
func (r *ttsRealtimeRequest) Close() error {
	r.session.endRequest(r, io.ErrClosedPipe, true)
	return nil
}

// setUsage keeps the usage of the response the request carried.
func (r *ttsRealtimeRequest) setUsage(response *ttsRealtimeResponse) {
	if response == nil || response.Usage == nil {
		return
	}
	usage := response.Usage
	if usage.InputTokens <= 0 && usage.OutputTokens <= 0 {
		return
	}

	textTokens, audioTokens := realtimeOutputTokens(usage)

	r.mu.Lock()
	r.usage = &insights.SynthesizedSpeechUsage{
		Model:             r.model,
		InputTokens:       realtimeTokenCount(usage.InputTokens),
		CachedInputTokens: realtimeTokenCount(usage.InputTokenDetails.CachedTokens),
		TextOutputTokens:  realtimeTokenCount(textTokens),
		AudioOutputTokens: realtimeTokenCount(audioTokens),
	}
	r.mu.Unlock()
}

// SynthesisUsage reports the usage of the response this request carried.
func (r *ttsRealtimeRequest) SynthesisUsage() (*insights.SynthesizedSpeechUsage, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.usage == nil {
		return nil, false
	}
	usage := *r.usage
	return &usage, true
}

// realtimeOutputTokens splits the output tokens of a response into text and
// audio. This stream asks for audio only, so an output token its details do not
// attribute is audio; the details that were reported are kept as they are.
func realtimeOutputTokens(usage *ttsRealtimeUsage) (textTokens, audioTokens int64) {
	textTokens = max(usage.OutputTokenDetails.TextTokens, 0)
	audioTokens = max(usage.OutputTokenDetails.AudioTokens, 0)

	total := usage.OutputTokens
	if total <= 0 || textTokens >= total {
		return textTokens, audioTokens
	}
	if audioTokens < total-textTokens {
		audioTokens = total - textTokens
	}
	return textTokens, audioTokens
}

// ttsRealtimeServerEvent is the subset of a Realtime server event the synthesis reads.
type ttsRealtimeServerEvent struct {
	Type     string                  `json:"type"`
	Delta    string                  `json:"delta"`
	Error    *ttsRealtimeServerError `json:"error"`
	Response *ttsRealtimeResponse    `json:"response"`
}

type ttsRealtimeServerError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type ttsRealtimeResponse struct {
	Status        string            `json:"status"`
	StatusDetails json.RawMessage   `json:"status_details"`
	Usage         *ttsRealtimeUsage `json:"usage"`
}

type ttsRealtimeUsage struct {
	InputTokens       int64 `json:"input_tokens"`
	OutputTokens      int64 `json:"output_tokens"`
	InputTokenDetails struct {
		CachedTokens int64 `json:"cached_tokens"`
	} `json:"input_token_details"`
	OutputTokenDetails struct {
		TextTokens  int64 `json:"text_tokens"`
		AudioTokens int64 `json:"audio_tokens"`
	} `json:"output_token_details"`
}

// ttsRealtimeResponseError reports why a finished response is not the requested
// audio, nil when it completed.
func ttsRealtimeResponseError(response *ttsRealtimeResponse) error {
	if response == nil {
		return errors.New("openai realtime synthesis ended without a response")
	}

	status := strings.TrimSpace(response.Status)
	if status == "" || status == string(realtime.RealtimeResponseStatusCompleted) {
		return nil
	}

	if details := ttsRealtimeStatusDetails(response.StatusDetails); details != "" {
		return fmt.Errorf("openai realtime synthesis ended with status %q: %s", status, details)
	}
	return fmt.Errorf("openai realtime synthesis ended with status %q", status)
}

// ttsRealtimeStatusDetails reads the reason of an incomplete or failed response.
func ttsRealtimeStatusDetails(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}

	var details struct {
		Type   string `json:"type"`
		Reason string `json:"reason"`
		Error  struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(raw, &details); err != nil {
		return ""
	}

	for _, message := range []string{details.Error.Message, details.Reason, details.Type} {
		if strings.TrimSpace(message) != "" {
			return message
		}
	}
	return ""
}

// ttsRealtimeErrorMessage reports a server error event as a read error.
func ttsRealtimeErrorMessage(event *ttsRealtimeServerError) string {
	if event == nil {
		return "openai realtime synthesis failed"
	}
	switch {
	case event.Message != "" && event.Code != "":
		return fmt.Sprintf("openai realtime synthesis failed: %s (%s)", event.Message, event.Code)
	case event.Message != "":
		return fmt.Sprintf("openai realtime synthesis failed: %s", event.Message)
	case event.Code != "":
		return fmt.Sprintf("openai realtime synthesis failed: %s", event.Code)
	default:
		return "openai realtime synthesis failed"
	}
}
