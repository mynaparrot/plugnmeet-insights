package xai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/gorilla/websocket"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/sirupsen/logrus"
)

const (
	realtimeEventBuffer = 256

	// The session speaks 16 kHz in (the agent's microphone rate) and 24 kHz out
	// (the rate the agent's audio pipeline plays), so neither side resamples.
	inputSampleRate  = 16000
	outputSampleRate = 24000

	audioFormatPCM          = "audio/pcm"
	turnDetectionServerVAD  = "server_vad"
	inputTranscriptionModel = "grok-transcribe"

	// The documented range of audio.output.speed.
	minOutputSpeed = 0.7
	maxOutputSpeed = 1.5

	// Documented server events.
	eventSessionCreated          = "session.created"
	eventSessionUpdated          = "session.updated"
	eventSpeechStarted           = "input_audio_buffer.speech_started"
	eventSpeechStopped           = "input_audio_buffer.speech_stopped"
	eventUserTranscriptCompleted = "conversation.item.input_audio_transcription.completed"
	eventUserTranscriptUpdated   = "conversation.item.input_audio_transcription.updated"
	eventAgentAudioDelta         = "response.output_audio.delta"
	eventAgentTranscriptDelta    = "response.output_audio_transcript.delta"
	eventAgentTranscriptDone     = "response.output_audio_transcript.done"
	eventAgentTextDelta          = "response.output_text.delta"
	// eventAgentTextDeltaLegacy is the earlier name of the same text delta.
	eventAgentTextDeltaLegacy  = "response.text.delta"
	eventToolCallArgumentsDone = "response.function_call_arguments.done"
	eventResponseCreated       = "response.created"
	eventResponseDone          = "response.done"
	eventError                 = "error"

	responseStatusCompleted  = "completed"
	responseStatusFailed     = "failed"
	responseStatusCancelled  = "cancelled"
	responseStatusIncomplete = "incomplete"
)

// realtimeConn is the subset of *websocket.Conn the session uses, so tests can
// drive it without a socket.
type realtimeConn interface {
	WriteJSON(v any) error
	ReadJSON(v any) error
	SetReadDeadline(t time.Time) error
	SetWriteDeadline(t time.Time) error
	SetPongHandler(h func(appData string) error)
	WriteControl(messageType int, data []byte, deadline time.Time) error
	Close() error
}

type wsConn struct {
	conn *websocket.Conn
}

func (c *wsConn) WriteJSON(v any) error { return c.conn.WriteJSON(v) }
func (c *wsConn) ReadJSON(v any) error  { return c.conn.ReadJSON(v) }
func (c *wsConn) SetReadDeadline(t time.Time) error {
	return c.conn.SetReadDeadline(t)
}
func (c *wsConn) SetWriteDeadline(t time.Time) error {
	return c.conn.SetWriteDeadline(t)
}
func (c *wsConn) SetPongHandler(h func(appData string) error) {
	c.conn.SetPongHandler(h)
}
func (c *wsConn) WriteControl(messageType int, data []byte, deadline time.Time) error {
	return c.conn.WriteControl(messageType, data, deadline)
}
func (c *wsConn) Close() error { return c.conn.Close() }

// CreateRealtimeSession dials a Grok Speech to Speech session. An explicit
// model argument wins, else the service resolves its configured model.
func (p *XAIProvider) CreateRealtimeSession(ctx context.Context, model string, opts *insights.RealtimeSessionOptions) (insights.RealtimeSession, error) {
	if opts == nil {
		opts = &insights.RealtimeSessionOptions{}
	}
	model = p.resolveRealtimeModel(model)

	endpoint, err := realtimeEndpoint(p.account.GetOptionsString("endpoint", defaultBaseURL), model)
	if err != nil {
		return nil, err
	}

	apiKey := p.account.Credentials.APIKey
	header := http.Header{}
	if authHeader := resolveAuthHeader(p.account, p.service); strings.EqualFold(authHeader, "Authorization") {
		header.Set("Authorization", "Bearer "+apiKey)
	} else {
		header.Set(authHeader, apiKey)
	}
	dialer := websocket.Dialer{
		HandshakeTimeout: 10 * time.Second,
	}
	conn, _, err := dialer.DialContext(ctx, endpoint, header)
	if err != nil {
		return nil, fmt.Errorf("failed to connect to xai realtime session: %w", err)
	}

	voice := strings.TrimSpace(opts.Voice)
	if voice == "" {
		voice = p.serviceOption("default_voice", DefaultRealtimeVoice)
	}

	s := newRealtimeSession(&wsConn{conn: conn}, p.logger)
	if err := s.send(outbound{event: buildSessionUpdate(model, voice, opts)}); err != nil {
		_ = s.shutdown()
		return nil, fmt.Errorf("failed to configure xai realtime session: %w", err)
	}

	s.logger.WithFields(logrus.Fields{
		"model":            model,
		"voice":            voice,
		"instructionChars": len(opts.SystemInstruction),
		"tools":            len(opts.Tools),
	}).Info("xai realtime: session configured")

	s.wg.Add(3)
	go s.readLoop()
	go s.reportUsageLoop()
	go s.keepAlive()
	go s.supervise(ctx, opts.MaxSessionDuration)

	return s, nil
}

// resolveRealtimeModel prefers an explicit session argument over the service
// configuration.
func (p *XAIProvider) resolveRealtimeModel(model string) string {
	if model = insights.ResolveOptionDefault(model, ""); model != "" {
		return model
	}

	return ResolveRealtimeModel(p.service)
}

// realtimeEndpoint builds the documented endpoint URL for a model.
func realtimeEndpoint(baseURL, model string) (string, error) {
	raw := strings.TrimSpace(baseURL)
	if raw == "" {
		raw = defaultBaseURL
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return "", fmt.Errorf("xai: invalid realtime endpoint %q", baseURL)
	}
	switch strings.ToLower(u.Scheme) {
	case "http":
		u.Scheme = "ws"
	case "https":
		u.Scheme = "wss"
	case "ws", "wss":
	default:
		return "", fmt.Errorf("xai: invalid realtime endpoint %q", baseURL)
	}
	path := strings.TrimSuffix(u.Path, "/")
	if !strings.HasSuffix(path, "/realtime") {
		path += "/realtime"
	}
	u.Path = path

	q := u.Query()
	q.Set("model", model)
	u.RawQuery = q.Encode()

	return u.String(), nil
}

// buildSessionUpdate maps the provider-agnostic options onto the documented
// Grok session.update payload.
func buildSessionUpdate(model, voice string, opts *insights.RealtimeSessionOptions) map[string]any {
	if opts == nil {
		opts = &insights.RealtimeSessionOptions{}
	}

	output := map[string]any{
		"format": pcmFormat(outputSampleRate),
	}
	if speed := outputSpeed(opts.SpeakingRate); speed > 0 {
		output["speed"] = speed
	}

	session := map[string]any{
		"model": model,
		"turn_detection": map[string]any{
			"type": turnDetectionServerVAD,
		},
		"audio": map[string]any{
			"input": map[string]any{
				"format": pcmFormat(inputSampleRate),
				"transcription": map[string]any{
					"model": inputTranscriptionModel,
				},
			},
			"output": output,
		},
	}
	if voice != "" {
		session["voice"] = voice
	}
	if opts.SystemInstruction != "" {
		session["instructions"] = opts.SystemInstruction
	}
	if tools := buildTools(opts.Tools); len(tools) > 0 {
		session["tools"] = tools
	}

	return map[string]any{
		"type":    "session.update",
		"session": session,
	}
}

func pcmFormat(rate int) map[string]any {
	return map[string]any{"type": audioFormatPCM, "rate": rate}
}

// buildTools declares the tool registry as Grok's flat function tools. Hosted
// tools are never added: every tool is executed by the caller.
func buildTools(tools []*insights.MCPToolSpec) []map[string]any {
	declarations := make([]map[string]any, 0, len(tools))
	for _, tool := range tools {
		if tool == nil || tool.Name == "" {
			continue
		}
		declaration := map[string]any{
			"type": "function",
			"name": tool.Name,
		}
		if tool.Description != "" {
			declaration["description"] = tool.Description
		}
		if len(tool.InputSchema) > 0 {
			declaration["parameters"] = tool.InputSchema
		}
		declarations = append(declarations, declaration)
	}

	return declarations
}

func outputSpeed(rate float32) float64 {
	if rate <= 0 {
		return 0
	}
	speed := float64(rate)
	speed = min(max(speed, minOutputSpeed), maxOutputSpeed)
	return math.Round(speed*100) / 100
}

// outbound is one client event plus whether it bills the ordinary text-item fee.
type outbound struct {
	event     map[string]any
	countItem bool
}

func textItemEvent(role, text string) outbound {
	return outbound{
		event: map[string]any{
			"type": "conversation.item.create",
			"item": map[string]any{
				"type": "message",
				"role": role,
				"content": []any{
					map[string]any{"type": "input_text", "text": text},
				},
			},
		},
		countItem: true,
	}
}

func toolOutputEvent(callID, output string) outbound {
	return outbound{
		event: map[string]any{
			"type": "conversation.item.create",
			"item": map[string]any{
				"type":    "function_call_output",
				"call_id": callID,
				"output":  output,
			},
		},
	}
}

func responseCreateEvent() outbound {
	return outbound{event: map[string]any{"type": "response.create"}}
}

func audioAppendEvent(pcm []byte) outbound {
	return outbound{
		event: map[string]any{
			"type":  "input_audio_buffer.append",
			"audio": base64.StdEncoding.EncodeToString(pcm),
		},
	}
}

// serverResponse is the part of a server response the session reads.
type serverResponse struct {
	ID     string `json:"id"`
	Status string `json:"status"`
	Output []struct {
		Type string `json:"type"`
	} `json:"output"`
}

// serverEvent carries the fields of the documented server events.
type serverEvent struct {
	Type       string         `json:"type"`
	Transcript string         `json:"transcript"`
	Delta      string         `json:"delta"`
	CallID     string         `json:"call_id"`
	Name       string         `json:"name"`
	Arguments  string         `json:"arguments"`
	Response   serverResponse `json:"response"`
	Session    struct {
		ID    string `json:"id"`
		Model string `json:"model"`
		Voice string `json:"voice"`
	} `json:"session"`
	Error struct {
		Type    string `json:"type"`
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// translateServerEvent maps one server event onto zero or more events.
func translateServerEvent(msg *serverEvent) []insights.RealtimeEvent {
	switch msg.Type {
	case eventSpeechStarted:
		// The participant spoke over the agent: a barge-in.
		return []insights.RealtimeEvent{{Type: insights.RealtimeEventInterrupted}}

	case eventSpeechStopped:
		// Server VAD closed the participant's turn, so the agent composes its
		// answer now, before response.created arrives.
		return []insights.RealtimeEvent{{Type: insights.RealtimeEventThinking}}

	case eventUserTranscriptCompleted:
		if msg.Transcript != "" {
			return []insights.RealtimeEvent{{Type: insights.RealtimeEventTranscriptUser, Text: msg.Transcript, Final: true}}
		}

	case eventUserTranscriptUpdated:
		if msg.Transcript != "" {
			return []insights.RealtimeEvent{{Type: insights.RealtimeEventTranscriptUser, Text: msg.Transcript}}
		}

	case eventAgentAudioDelta:
		pcm, err := base64.StdEncoding.DecodeString(msg.Delta)
		if err == nil && len(pcm) > 0 {
			return []insights.RealtimeEvent{{Type: insights.RealtimeEventAudioDelta, AudioPCM24k: pcm}}
		}

	case eventAgentTranscriptDelta, eventAgentTextDelta, eventAgentTextDeltaLegacy:
		if msg.Delta != "" {
			return []insights.RealtimeEvent{{Type: insights.RealtimeEventTranscriptAgent, Text: msg.Delta}}
		}

	case eventAgentTranscriptDone:
		if msg.Transcript != "" {
			return []insights.RealtimeEvent{{Type: insights.RealtimeEventTranscriptAgent, Text: msg.Transcript, Final: true}}
		}

	case eventToolCallArgumentsDone:
		return []insights.RealtimeEvent{{
			Type:     insights.RealtimeEventToolCall,
			CallID:   msg.CallID,
			ToolName: msg.Name,
			ArgsJSON: defaultArgsJSON(msg.Arguments),
		}}

	case eventResponseCreated:
		return []insights.RealtimeEvent{{Type: insights.RealtimeEventThinking}}

	case eventError:
		if isRecoverableError(msg.Error.Code, msg.Error.Message) {
			// A benign race: the session stayed open, so it is no session error.
			return nil
		}
		return []insights.RealtimeEvent{{
			Type: insights.RealtimeEventError,
			Err:  fmt.Errorf("xai realtime: %s (%s)", msg.Error.Message, errorCode(msg.Error.Type, msg.Error.Code)),
		}}
	}

	return nil
}

// translateResponseDone maps a finished response onto the events the caller has
// to see. A response that only asked for tools is answered through their
// results, so it must not report the turn as complete. A cancelled or
// incomplete response abandons its calls instead: it closes the turn.
func translateResponseDone(status string, hasToolCalls bool) []insights.RealtimeEvent {
	normalized := strings.ToLower(strings.TrimSpace(status))
	if normalized == responseStatusFailed {
		return []insights.RealtimeEvent{{Type: insights.RealtimeEventError, Err: errors.New("xai realtime: response failed")}}
	}
	if hasToolCalls && !responseAbandoned(normalized) {
		return nil
	}
	return []insights.RealtimeEvent{{Type: insights.RealtimeEventTurnComplete}}
}

// responseAbandoned reports whether a finished response gave up instead of
// answering: the tool calls it queued must never be executed.
func responseAbandoned(status string) bool {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case responseStatusCancelled, responseStatusIncomplete:
		return true
	}
	return false
}

// isRecoverableError reports whether a server error only says that a response
// request raced with the response lifecycle, which the deferred queue settles.
func isRecoverableError(code, message string) bool {
	switch strings.ToLower(strings.TrimSpace(code)) {
	case "response_cancel_not_active", "conversation_already_has_active_response":
		return true
	}
	lower := strings.ToLower(message)
	return strings.Contains(lower, "no active response") ||
		strings.Contains(lower, "already has an active response") ||
		strings.Contains(lower, "already has active response")
}

func errorCode(errorType, code string) string {
	if code = strings.TrimSpace(code); code != "" {
		return code
	}
	if errorType = strings.TrimSpace(errorType); errorType != "" {
		return errorType
	}
	return "unknown"
}

func defaultArgsJSON(args string) string {
	if strings.TrimSpace(args) == "" {
		return "{}"
	}
	return args
}

// formatToolOutputJSON normalizes a tool result into the JSON string the model
// expects on a function_call_output item.
func formatToolOutputJSON(resultJSON string, isError bool) string {
	const fallback = `{"error":"tool call failed"}`

	if !isError {
		if strings.TrimSpace(resultJSON) == "" {
			return "{}"
		}
		return resultJSON
	}

	if strings.TrimSpace(resultJSON) == "" {
		return fallback
	}

	payload, err := json.Marshal(map[string]string{"error": resultJSON})
	if err != nil {
		return fallback
	}
	return string(payload)
}

// formatRealtimeToolOutputJSON adds the write hint to a write tool result: the
// model must know the action already reached the participant's screen. Read
// results, failures, the off-topic sentinel and a result that already carries a
// status stay untouched.
func formatRealtimeToolOutputJSON(toolName, resultJSON string, isError bool) string {
	output := formatToolOutputJSON(resultJSON, isError)
	if isError || insights.IsReadOnlyTool(toolName) || toolName == reportOffTopicTool {
		return output
	}

	var payload map[string]any
	if err := json.Unmarshal([]byte(output), &payload); err != nil || payload == nil {
		return output
	}
	if _, ok := payload["status"]; ok {
		return output
	}
	payload["status"] = insights.WriteToolHint

	enriched, err := json.Marshal(payload)
	if err != nil {
		return output
	}
	return string(enriched)
}

// responseHasFunctionCall reports whether the finished response declared a tool
// call among its output items.
func responseHasFunctionCall(resp serverResponse) bool {
	for _, item := range resp.Output {
		if item.Type == "function_call" {
			return true
		}
	}
	return false
}
