package insights

import (
	"errors"
	"strings"
	"time"
)

// RealtimeEventType classifies the events a RealtimeSession emits.
type RealtimeEventType string

const (
	// RealtimeEventAudioDelta carries agent speech as 24 kHz PCM16 mono (AudioPCM24k).
	RealtimeEventAudioDelta RealtimeEventType = "audio_delta"
	// RealtimeEventThinking signals that the model started composing a turn.
	RealtimeEventThinking RealtimeEventType = "thinking"
	// RealtimeEventTranscriptUser is the transcription of participant speech.
	RealtimeEventTranscriptUser RealtimeEventType = "transcript_user"
	// RealtimeEventTranscriptAgent is the transcription of agent speech.
	RealtimeEventTranscriptAgent RealtimeEventType = "transcript_agent"
	// RealtimeEventToolCall asks the caller to execute a tool and answer via SendToolResult.
	RealtimeEventToolCall RealtimeEventType = "tool_call"
	// RealtimeEventTurnComplete marks the end of an agent turn.
	RealtimeEventTurnComplete RealtimeEventType = "turn_complete"
	// RealtimeEventInterrupted signals that the agent must stop speaking (barge-in).
	RealtimeEventInterrupted RealtimeEventType = "interrupted"
	// RealtimeEventError carries a terminal session error.
	RealtimeEventError RealtimeEventType = "error"
	// RealtimeEventGoAway signals that the provider will close the socket soon.
	RealtimeEventGoAway RealtimeEventType = "go_away"
	// RealtimeEventUsage reports token usage for cost accounting.
	RealtimeEventUsage RealtimeEventType = "usage"
)

// ErrRealtimeNotSupported is returned by providers without realtime support.
var ErrRealtimeNotSupported = errors.New("insights: realtime session not supported by provider")

// WriteToolHint tells the model that a write tool already reached the
// participant's screen. Without it a bare {"ok":true} acknowledgement reads like
// "nothing happened yet", and the model calls the tool a second time.
const WriteToolHint = "done: this action is already visible to the participant. Do not call this tool again with the same arguments; tell the participant what you did."

// ErrorToolHint tells the model how to recover from a failed tool call without
// reopening the conversation: retry the same tool with corrected arguments, or
// explain the failure and keep going with the current task.
const ErrorToolHint = "failed: retry this same tool once with corrected arguments, or briefly explain the failure and continue the current task. Do not greet, introduce yourself, restart the session, or change topic."

// captureSnapshotTool reads the whiteboard scene and its optional image.
const captureSnapshotTool = "whiteboard_capture_snapshot"

// readOnlyTools hold the tools that return a payload the model needs in order to answer.
var readOnlyTools = map[string]struct{}{
	"notepad_read":             {},
	captureSnapshotTool:        {},
	"get_poll_results":         {},
	"get_room_info":            {},
	"fetch_external_knowledge": {},
	"evaluate_speech":          {},
}

// IsCaptureSnapshotTool reports whether a tool returns a whiteboard capture
// snapshot. Its result resumes the generation that has to see the snapshot's
// prelude (session state anchor and image caption), which arrives while the
// call is pending.
func IsCaptureSnapshotTool(toolName string) bool {
	return toolName == captureSnapshotTool
}

// IsReadOnlyTool reports whether a tool only reads state, so the model must wait
// for its payload instead of speaking over it.
func IsReadOnlyTool(toolName string) bool {
	_, ok := readOnlyTools[toolName]
	return ok || strings.HasPrefix(toolName, "ext_")
}

// IsInvisibleTool reports whether a tool leaves nothing in the room for the model
// to explain, so it must not claim the narration of its turn.
func IsInvisibleTool(toolName string) bool {
	return toolName == "report_off_topic_attempt" || toolName == "manage_user_wait_clock"
}

// IsBookkeepingTool reports whether a tool only stores internal state: saving
// progress leaves nothing on the board, the notepad or the quiz to explain.
func IsBookkeepingTool(toolName string) bool {
	return toolName == "record_learning_progress"
}

// IsVisibleActionTool reports whether a tool changes what the participant sees,
// which is what the model explains once the call has settled.
func IsVisibleActionTool(toolName string) bool {
	return !IsReadOnlyTool(toolName) && !IsInvisibleTool(toolName) && !IsBookkeepingTool(toolName)
}

// RealtimeEvent is a single item on a session's Events() channel.
// Only the fields relevant to Type are populated.
type RealtimeEvent struct {
	Type RealtimeEventType
	// AudioPCM24k is 24 kHz, 16-bit, mono little-endian PCM for RealtimeEventAudioDelta.
	AudioPCM24k []byte
	// Text is the transcript (transcript events) or a human readable notice.
	Text string
	// Final is true when a transcript is not a partial result.
	Final bool
	// CallID, ToolName and ArgsJSON describe a RealtimeEventToolCall.
	CallID   string
	ToolName string
	ArgsJSON string
	// Err is set for RealtimeEventError.
	Err error
	// InputTokens and OutputTokens are set for RealtimeEventUsage.
	InputTokens  uint32
	OutputTokens uint32
	// CachedInputTokens is the cached prefix of InputTokens, billed at a
	// discounted rate when one is configured for the modality.
	CachedInputTokens uint32
	// CacheWriteInputTokens is the input that was written to the prompt cache,
	// billed at the cache write rate when one is configured.
	CacheWriteInputTokens      uint32
	CacheWriteTextInputTokens  uint32
	CacheWriteAudioInputTokens uint32
	CacheWriteImageInputTokens uint32
	// Per-modality detail of the counts above, so each rate applies to the
	// tokens it belongs to. ImageInputTokens covers image and video input, and
	// TextOutputTokens includes the thinking tokens, which are billed as output.
	TextInputTokens  uint32
	AudioInputTokens uint32
	ImageInputTokens uint32
	// ToolUsePromptTokens is the subset of InputTokens the provider billed for
	// tool results. It sits beside the prompt the provider reports and is
	// already part of InputTokens, so it is a diagnostic only and must never be
	// added to the input a second time.
	ToolUsePromptTokens    uint32
	CachedTextInputTokens  uint32
	CachedAudioInputTokens uint32
	CachedImageInputTokens uint32
	TextOutputTokens       uint32
	AudioOutputTokens      uint32
	ThinkingOutputTokens   uint32
	// DelegationInputTokens and DelegationOutputTokens report the tokens spent by
	// a delegated text model (e.g. an OpenAI Live Responses delegation), which is
	// priced apart from the session model. The details below split them the same
	// way the session tokens are split above.
	DelegationInputTokens  uint32
	DelegationOutputTokens uint32

	DelegationCachedInputTokens          uint32
	DelegationCacheWriteInputTokens      uint32
	DelegationTextInputTokens            uint32
	DelegationAudioInputTokens           uint32
	DelegationImageInputTokens           uint32
	DelegationCachedTextInputTokens      uint32
	DelegationCachedAudioInputTokens     uint32
	DelegationCachedImageInputTokens     uint32
	DelegationCacheWriteTextInputTokens  uint32
	DelegationCacheWriteAudioInputTokens uint32
	DelegationCacheWriteImageInputTokens uint32
	DelegationTextOutputTokens           uint32
	DelegationAudioOutputTokens          uint32
	DelegationThinkingOutputTokens       uint32
	// AudioMillis is the agent audio duration covered by a usage event, when known.
	AudioMillis uint64
	// TraceID correlates the event with server-side logs.
	TraceID string
}

// MCPToolSpec is the provider-agnostic declaration of a tool (MCP shaped).
type MCPToolSpec struct {
	Name        string
	Description string
	InputSchema map[string]any
}

// CachedExternalMCPTool is one pre-warmed external MCP tool description. It is
// stored in Redis and is the only representation that reaches the registry, so
// a slow remote server never delays a session.
type CachedExternalMCPTool struct {
	ServerKey      string       `json:"server_key"`
	ServerSlug     string       `json:"server_slug"`
	RemoteToolName string       `json:"remote_tool_name"`
	IsResourceRead bool         `json:"is_resource_read,omitempty"`
	Spec           *MCPToolSpec `json:"spec"`
}

// AIQuizDraftQuestion is one question of a drafted quiz.
type AIQuizDraftQuestion struct {
	Question           string   `json:"question"`
	Options            []string `json:"options"`
	CorrectOptionIndex int      `json:"correct_option_index"`
	Explanation        string   `json:"explanation,omitempty"`
}

// AIQuizDraft is a quiz preview waiting for the room host's approval. It is
// stored between the draft_quiz and publish_quiz tool calls, so nothing reaches
// the participants' screens before the preview has been approved in chat.
// Questions holds every drafted question; the top-level Question/Options fields
// remain for single-question compatibility with already stored drafts.
type AIQuizDraft struct {
	DraftID            string                `json:"draft_id"`
	Question           string                `json:"question"`
	Options            []string              `json:"options"`
	CorrectOptionIndex int                   `json:"correct_option_index"`
	Explanation        string                `json:"explanation,omitempty"`
	Questions          []AIQuizDraftQuestion `json:"questions,omitempty"`
	CreatedAt          int64                 `json:"created_at"`
}

// AllQuestions returns the drafted questions, falling back to the legacy
// single-question fields when the draft predates the Questions field.
func (d *AIQuizDraft) AllQuestions() []AIQuizDraftQuestion {
	if d == nil {
		return nil
	}
	if len(d.Questions) > 0 {
		return d.Questions
	}
	if strings.TrimSpace(d.Question) == "" {
		return nil
	}
	return []AIQuizDraftQuestion{{
		Question:           d.Question,
		Options:            d.Options,
		CorrectOptionIndex: d.CorrectOptionIndex,
		Explanation:        d.Explanation,
	}}
}

// RealtimeSessionOptions is the provider-agnostic session configuration.
// SystemInstruction must be built by the caller (it is never filled in here) so
// this package stays free of any dependency on the services layer.
type RealtimeSessionOptions struct {
	SystemInstruction string
	// ReconnectHandoff is the bounded, untrusted historical context of a
	// replacement or resumed session. A provider that can seed it in the initial
	// session settings (Deepgram) appends it at creation; others ignore it and
	// keep the passive SendContextText handoff.
	ReconnectHandoff string
	Voice            string
	// AgentLang is the default language of the agent's speech and text. It is
	// carried for providers that need it; it never pins pronunciation or
	// transcription, because those follow each word's own language.
	AgentLang          string
	SpeakingRate       float32
	Tools              []*MCPToolSpec
	MaxSessionDuration time.Duration
	// Extra carries provider specific options.
	Extra map[string]any
}

// RealtimeSession is the bidirectional contract for a live audio session.
// One goroutine reads Events() and one writes audio; implementations must be
// safe for concurrent use.
type RealtimeSession interface {
	// SendAudio sends 16 kHz PCM16 mono little-endian audio.
	SendAudio(pcm16kMono []byte) error

	// SendImage sends an image (e.g. image/webp) plus an optional caption.
	SendImage(mimeType string, data []byte, caption string) error

	// SendContextText injects text that must not look like participant speech.
	// triggerResponse asks the provider to answer immediately. Providers may bound
	// how much of a very long text reaches the speech model, but must keep the whole
	// text available to the model that runs the tools.
	SendContextText(role string, text string, triggerResponse bool) error

	// SendToolResult answers a RealtimeEventToolCall. A result that resumes the
	// model must be reported as RealtimeEventThinking: the caller clears the
	// finished tool from its status and relies on that report for the answer,
	// because a provider can also hand the result back without a new turn.
	SendToolResult(callID, toolName, resultJSON string, isError bool) error

	// Interrupt asks the provider to stop generating the current turn.
	Interrupt() error

	// Events returns the event stream; it is closed when the session ends.
	Events() <-chan RealtimeEvent

	// Close terminates the session and releases all resources.
	Close() error
}

// ParticipantTextSender is optionally implemented by a RealtimeSession whose
// generic triggered context would speak a participant's typed message in the
// model's own wording or bound it to the speech context budget. Providers
// without separate speech and tool channels keep that generic triggered context
// path.
type ParticipantTextSender interface {
	// SendParticipantText submits typed participant text and lets the model
	// answer it, without going through the speech model's context.
	SendParticipantText(text string) error
}

// SendParticipantText routes typed participant chat through the session's
// explicit participant-text channel when it has one, and otherwise keeps the
// generic triggered context path.
func SendParticipantText(session RealtimeSession, text string) error {
	if sender, ok := session.(ParticipantTextSender); ok {
		return sender.SendParticipantText(text)
	}
	return session.SendContextText("user", text, true)
}

// ToolResultResumption is optionally implemented by a RealtimeSession that
// schedules a tool result itself, so the caller can label the cost log with the
// result that really opened a generation. A session that does not implement it
// is assumed to resume generation after every tool result.
type ToolResultResumption interface {
	// TakeToolResultResumed reports whether the last SendToolResult for callID
	// opened a generation, and forgets the call.
	TakeToolResultResumed(callID string) bool
}
