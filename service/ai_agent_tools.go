package insightsservice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"time"

	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-insights/mcp"
)

// aiAgentLogPayloadRunes bounds the tool arguments and output written to the debug log.
const aiAgentLogPayloadRunes = 300

const (
	// aiAgentAutoVisionInterval is the minimum gap between two automatic vision pushes,
	// so a participant drawing quickly cannot flood the session.
	aiAgentAutoVisionInterval = 2 * time.Second
	// aiAgentMinVisionInterval floors every other image push, so a forged reason cannot flood the image channel either.
	aiAgentMinVisionInterval = 500 * time.Millisecond
	// aiAgentProactiveInterval and aiAgentChatTurnInterval bound the model turns a burst of server notes or
	// typed messages may force.
	aiAgentProactiveInterval = 1 * time.Second
	aiAgentChatTurnInterval  = 1 * time.Second
)

// allowAutoVision reports whether a whiteboard snapshot may be delivered. The automatic push of
// the participant's own edits is throttled hardest, an image of any other reason is still floored,
// and scene-graph text is never dropped.
func (a *AIAgent) allowAutoVision(reason string, hasImage bool) bool {
	switch {
	case reason == "participant_edit":
		return claimInterval(&a.lastAutoVisionAt, aiAgentAutoVisionInterval)
	case hasImage:
		return claimInterval(&a.lastAutoVisionAt, aiAgentMinVisionInterval)
	default:
		return true
	}
}

// claimInterval reports whether the caller may act now, and records the claim.
func claimInterval(last *atomic.Int64, interval time.Duration) bool {
	now := time.Now().UnixMilli()
	prev := last.Load()
	if prev != 0 && now-prev < interval.Milliseconds() {
		return false
	}
	return last.CompareAndSwap(prev, now)
}

// SendContext injects a server-side event that must not look like participant speech.
func (a *AIAgent) SendContext(text, source string) error {
	frame := systemContextFrame(text, source)
	if frame == "" {
		return nil
	}
	return a.sendContextText(source, frame)
}

// SendProactiveContext injects a server-side event and asks the provider to respond immediately.
func (a *AIAgent) SendProactiveContext(text, source string) error {
	return a.sendProactiveContext(text, source, "")
}

// sendProactiveContext carries the cost-log trigger of the caller: an empty
// trigger falls back to the proactive source.
func (a *AIAgent) sendProactiveContext(text, source, trigger string) error {
	frame := systemContextFrame(text, source)
	if frame == "" {
		return nil
	}
	if trigger == "" {
		trigger = "proactive:" + sourceLabel(source)
	}
	// A burst of server notes must not force a model turn each: the rest still reaches the record,
	// just without asking for a reply.
	if !claimInterval(&a.lastProactiveAt, aiAgentProactiveInterval) {
		return a.SendContext(text, source)
	}
	session := a.currentSession()
	if session == nil {
		return errors.New("ai agent: no active session")
	}
	// Anything from outside the clock itself (a poll answer, a countdown timer) is participant activity,
	// so the pending check-in resets.
	if source != waitClockContextSource {
		a.onWaitClockExternalActivity()
	}
	a.noteGenerationTrigger(trigger)
	a.logContextInjected(source, len(frame), true, 0)
	if err := session.SendContextText("user", frame, true); err != nil {
		return err
	}
	a.markThinking()
	// The note is part of the record, but a poll answer or a timer is not a
	// participant turn, so it must not count as one.
	a.recordTranscriptTurn(transcriptRoleContext, frame)
	return nil
}

// systemContextFrame renders a sanitized [SYSTEM CONTEXT] block, or "" when
// there is nothing to send.
func systemContextFrame(text, source string) string {
	source, text = SanitizeSystemContextFrame(source, text)
	if text == "" {
		return ""
	}
	header := "[SYSTEM CONTEXT]"
	if source != "" {
		header = fmt.Sprintf("[SYSTEM CONTEXT — %s]", source)
	}
	return header + "\n" + text
}

// HandleWhiteboardScene hands a canvas snapshot to the provider, framed as
// untrusted data that also separates the agent's own elements from the
// participant's. A scene-graph-only snapshot is still delivered as text: the
// authorship and the text matter more than the pixels.
func (a *AIAgent) HandleWhiteboardScene(msg *plugnmeet.AIAgentWhiteboardSceneMsg) error {
	if msg == nil {
		return nil
	}
	hasImage := len(msg.GetWebpImage()) > 0
	hasSceneGraph := strings.TrimSpace(msg.GetSceneGraphJson()) != ""
	if !hasImage && !hasSceneGraph {
		return nil
	}
	// Their own edit is the participant's turn: the review waits until they stop.
	a.onWaitClockParticipantEdit(msg.GetReason())
	if !a.allowAutoVision(msg.GetReason(), hasImage) {
		return nil
	}
	session := a.currentSession()
	if session == nil {
		return errors.New("ai agent: no active session")
	}
	caption := WrapUntrustedCanvasContext(msg.GetReason(), msg.GetSceneGraphJson(), nil)
	if !hasImage {
		a.logContextInjected("whiteboard_scene", len(caption), false, 0)
		return session.SendContextText("user", caption, false)
	}
	if !hasSceneGraph {
		// An image is never delivered alone: without element metadata the agent
		// would have to guess ids and coordinates from pixels.
		caption += "\n\nNote: this snapshot arrived without element metadata, so element ids, text, and exact coordinates are unknown. Do not guess coordinates; call whiteboard_capture_snapshot with include_image=false first."
	}
	a.logContextInjected("whiteboard_scene", len(caption), false, len(msg.GetWebpImage()))
	return session.SendImage("image/webp", msg.GetWebpImage(), caption)
}

// HandleParticipantChatMessage forwards one message a participant typed in the
// AI Chat box to the live session, framed as untrusted data, and lets the agent
// answer it straight away.
func (a *AIAgent) HandleParticipantChatMessage(userID, userName, text string) error {
	if strings.TrimSpace(text) == "" {
		return errors.New("ai agent: the chat message is empty")
	}
	if a.stopping.Load() {
		return errAIAgentStopped
	}
	if !claimInterval(&a.lastChatTurnAt, aiAgentChatTurnInterval) {
		return errors.New("ai agent: the previous message is still being answered")
	}

	session := a.currentSession()
	if session == nil {
		return errors.New("ai agent: no active session")
	}

	// The message is submitted under the submission mutex, and its turn starts before the mutex is released, so a
	// background prompt either got there first or sees the agent busy and never answers over the participant.
	a.submitMu.Lock()
	frame := WrapUntrustedParticipantChatMessage(userID, userName, text)
	a.noteGenerationTrigger("participant_chat")
	a.logContextInjected("participant_chat", len(frame), true, 0)
	if err := session.SendContextText("user", frame, true); err != nil {
		// The message never reached the model, so the turn stays with nobody: no state change, no transcript
		// entry, and the participant may try again once the interval passed.
		a.submitMu.Unlock()
		return err
	}
	a.markThinking()
	a.submitMu.Unlock()
	// A typed message is a participant turn too: keep it in the transcript and
	// count it, otherwise chat-only sessions would report zero turns.
	a.recordTranscriptTurn(transcriptRoleParticipant, text)
	// Chat paces the lesson like speech: it resets the idle count, marks the participant's turn on the active
	// item, and postpones an armed clock. The turn already started, so no passive note is injected.
	a.onWaitClockUserSpeech()
	return nil
}

func (a *AIAgent) handleToolCall(session insights.RealtimeSession, ev insights.RealtimeEvent) {
	call := mcp.ToolCall{
		CallID:      ev.CallID,
		RoomID:      a.roomId,
		SessionID:   a.sessionId,
		AgentUserID: a.agentUserId,
		ToolName:    ev.ToolName,
		ArgsJSON:    ev.ArgsJSON,
		TraceID:     ev.TraceID,
	}
	a.logger.WithFields(logrus.Fields{
		"callId":  ev.CallID,
		"tool":    ev.ToolName,
		"argsLen": len(ev.ArgsJSON),
		"args":    truncateRunes(ev.ArgsJSON, aiAgentLogPayloadRunes),
	}).Debug("ai agent: tool call received")
	a.recordToolUse(ev.ToolName)
	// A tool call is already a turn of this session, so a greeting that is still waiting must not speak first.
	a.noteConversationStarted()
	// What the call changes about the lesson decides the next silence window.
	a.onToolCallWaitClock(ev.ToolName, ev.ArgsJSON)

	// The sentinel is inert and instant: run it inline so the refusal that
	// follows already carries the redirect hint.
	if ev.ToolName == toolNameReportOffTopic {
		res := a.executor.Execute(a.ctx, call)
		a.recordToolTranscript(ev.ToolName)
		a.sendToolResult(session, ev.CallID, ev.ToolName, res)
		return
	}

	state := plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_THINKING
	if strings.HasPrefix(ev.ToolName, aiAgentWhiteboardToolPrefix) {
		state = plugnmeet.AIAgentRuntimeState_AI_AGENT_RUNTIME_STATE_DRAWING
	}
	a.setToolState(state, ev.ToolName)

	// Never block the event loop: audio and barge-in keep flowing while a tool runs.
	go func() {
		res := a.executor.Execute(a.ctx, call)
		// What the tool did to the lesson is part of the record, not only speech.
		a.recordToolTranscript(ev.ToolName)
		fields := logrus.Fields{
			"callId":     ev.CallID,
			"tool":       ev.ToolName,
			"durationMs": res.Duration.Milliseconds(),
			"output":     truncateRunes(res.OutputJSON, aiAgentLogPayloadRunes),
		}
		if res.IsError {
			a.logger.WithFields(fields).Warn("ai agent: tool call failed")
		} else {
			a.logger.WithFields(fields).Debug("ai agent: tool call completed")
			// Remember which element the call put in front of the participant.
			a.onToolResultWaitClock(ev.ToolName, res.OutputJSON, res.IsError)
			// Only a completed call counts towards the mandatory activity quotas.
			if a.guard != nil {
				a.guard.RecordCompletedTool(ev.ToolName, ev.ArgsJSON)
			}
		}

		target := session
		if target == nil {
			target = a.currentSession()
		}
		// The label goes first: the THINKING a provider reports for the turn the result resumes would otherwise
		// be dropped by a tool that already finished. A provider that schedules no follow-up leaves the status on
		// the speech still playing out, or on LISTENING.
		a.finishToolCall(ev.ToolName)
		a.sendToolResult(target, ev.CallID, ev.ToolName, res)
	}()
}

func (a *AIAgent) sendToolResult(session insights.RealtimeSession, callID, toolName string, res mcp.ToolResult) {
	if session == nil {
		a.logger.WithFields(logrus.Fields{"callId": callID, "tool": toolName}).Warn("ai agent: cannot send tool result, no active session")
		return
	}
	err := session.SendToolResult(callID, toolName, res.OutputJSON, res.IsError)
	if err != nil {
		a.logger.WithError(err).WithFields(logrus.Fields{"callId": callID, "tool": toolName}).Warn("ai agent: failed to send the tool result")
	}
	resumed := err == nil
	if r, ok := session.(insights.ToolResultResumption); ok {
		resumed = r.TakeToolResultResumed(callID) && resumed
	}
	if resumed {
		// Only a result that actually opens a generation names it: a silent
		// result claims no cause, and a resuming one waits behind a pending cause
		// instead of relabelling the generation that requested the tool.
		a.noteGenerationTrigger(toolResultTrigger(toolName, res.IsError))
	}
}

// toolResultTrigger names the generation a tool result opens.
func toolResultTrigger(toolName string, isError bool) string {
	trigger := "tool_result:" + toolName
	if isError {
		trigger += ":error"
	}
	return trigger
}

// reportOffTopicTool declares the silent sentinel tool. The event loop already
// routes report_off_topic_attempt calls here; the handler keeps the behaviour
// identical if a call ever reaches the executor directly.
func reportOffTopicTool(guard *BoundaryGuard) *mcp.Tool {
	return &mcp.Tool{
		Kind:      mcp.ToolKindServer,
		Essential: true,
		Spec:      ReportOffTopicToolSpec(),
		Handler: func(_ context.Context, call mcp.ToolCall) (mcp.ToolResult, error) {
			var in struct {
				Category string `json:"category"`
				Summary  string `json:"user_request_summary"`
			}
			_ = json.Unmarshal([]byte(call.ArgsJSON), &in)

			strikes, hint, _ := guard.RecordOffTopicAttempt(in.Category, in.Summary)
			out, err := json.Marshal(map[string]any{
				"recorded":      true,
				"strikes":       strikes,
				"redirect_hint": hint,
			})
			if err != nil {
				return mcp.ToolResult{}, err
			}
			return mcp.ToolResult{OutputJSON: string(out)}, nil
		},
	}
}
