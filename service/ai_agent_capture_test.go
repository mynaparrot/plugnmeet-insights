package insightsservice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/mynaparrot/plugnmeet-insights/mcp"
	"github.com/mynaparrot/plugnmeet-insights/providers/fake"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
	logtest "github.com/sirupsen/logrus/hooks/test"
)

const captureTestSceneJSON = `{"elements":[{"id":"el_1","type":"text","author":"participant","text":"I goed to school","x":0,"y":0,"width":10,"height":10}]}`

const captureTestResultJSON = `{"ok":true,"element_count":1,"participant_count":1,"agent_count":0,"scope":"full_canvas","include_image":true,"groups":[],"participant_elements":[{"id":"el_1","type":"text","text":"I goed to school","x":0,"y":0,"width":10,"height":10}],"agent_elements":[],"image_bytes":12,"page":1,"file_id":"board"}`

// captureResultFixture builds a client capture result for the representative
// 77-element scene graph, the verbose shape a-client sends on a large capture.
func captureResultFixture(t *testing.T) (resultJSON, sceneGraphJSON string, facts sceneFixtureFacts) {
	t.Helper()
	sceneGraphJSON, facts = sceneGraphFixture()
	return captureResultForSceneGraph(t, sceneGraphJSON), sceneGraphJSON, facts
}

// captureResultForSceneGraph builds the a-client capture result for one fully
// supported scene graph, with the verbose element and group arrays.
func captureResultForSceneGraph(t *testing.T, sceneGraphJSON string) string {
	t.Helper()
	var graph sceneGraphAuthors
	if err := json.Unmarshal([]byte(sceneGraphJSON), &graph); err != nil {
		t.Fatalf("unmarshal scene graph fixture: %v", err)
	}
	participant := make([]map[string]any, 0)
	agent := make([]map[string]any, 0)
	for _, element := range graph.Elements {
		summary := map[string]any{
			"id":     element.ID,
			"type":   element.Type,
			"text":   element.Text,
			"x":      element.X,
			"y":      element.Y,
			"width":  element.Width,
			"height": element.Height,
		}
		if element.GroupID != "" {
			summary["group_id"] = element.GroupID
		}
		if element.FontSize > 0 {
			summary["font_size"] = element.FontSize
		}
		if element.StrokeColor != "" {
			summary["stroke_color"] = element.StrokeColor
		}
		if len(element.Words) > 0 {
			summary["words"] = element.Words
		}
		if element.Bound != nil {
			summary["bound"] = element.Bound
		}
		if element.Arc != nil {
			summary["arc"] = element.Arc
		}
		if element.Author == "agent" {
			agent = append(agent, summary)
		} else {
			participant = append(participant, summary)
		}
	}
	groups := make([]map[string]any, 0, len(graph.Groups))
	for _, group := range graph.Groups {
		groups = append(groups, map[string]any{
			"group_id":          group.GroupID,
			"anchor_element_id": group.AnchorElementID,
			"x":                 group.X,
			"y":                 group.Y,
			"width":             group.Width,
			"height":            group.Height,
			"element_ids":       group.ElementIDs,
		})
	}
	raw, err := json.Marshal(map[string]any{
		"ok":                   true,
		"element_count":        len(graph.Elements),
		"participant_count":    len(participant),
		"agent_count":          len(agent),
		"scope":                graph.Scope,
		"page_bounds":          graph.PageBounds,
		"viewport":             graph.Viewport,
		"include_image":        true,
		"groups":               groups,
		"participant_elements": participant,
		"agent_elements":       agent,
		"image_bytes":          2048,
		"page":                 graph.Board.Page,
		"file_id":              graph.Board.FileID,
	})
	if err != nil {
		t.Fatalf("marshal capture result fixture: %v", err)
	}
	return string(raw)
}

// captureToolSender mimics a-client: it sends the whiteboard_scene snapshot and
// then answers the capture tool call with the full scene text.
type captureToolSender struct {
	agent    *AIAgent
	scene    *plugnmeet.AIAgentWhiteboardSceneMsg
	send     bool
	result   mcp.ToolResult
	failWith error
}

func (s *captureToolSender) CallClientTool(_ context.Context, _ mcp.ToolCall, _ time.Duration) (mcp.ToolResult, error) {
	if s.send && s.scene != nil {
		if err := s.agent.HandleWhiteboardScene(s.scene); err != nil {
			return mcp.ToolResult{}, err
		}
	}
	if s.failWith != nil {
		return mcp.ToolResult{}, s.failWith
	}
	return s.result, nil
}

func captureTestRegistry() *mcp.Registry {
	return mcp.BuildRoomToolRegistry(&plugnmeet.InsightsAIAgentFeatures{
		AllowWhiteboardWrite: true,
		AllowVisionCapture:   true,
	}, mcp.ToolDependencies{})
}

func newCaptureToolTestEnv(t *testing.T, sender *captureToolSender) *agentTestEnv {
	t.Helper()
	env := newAgentTestEnv(t, captureTestRegistry(), func(args *aiAgentCoreArgs) {
		args.ClientRPC = sender
	})
	sender.agent = env.agent
	return env
}

// orderedSendSession records every provider-facing send in one global order, so
// tests can prove where the fresh anchor sits relative to the image and result.
type orderedSendSession struct {
	*fake.Session
	mu     sync.Mutex
	events []string
	texts  []string
}

func (s *orderedSendSession) record(event, text string) {
	s.mu.Lock()
	s.events = append(s.events, event)
	s.texts = append(s.texts, text)
	s.mu.Unlock()
}

func (s *orderedSendSession) SendContextText(role, text string, triggerResponse bool) error {
	s.record("context", text)
	return s.Session.SendContextText(role, text, triggerResponse)
}

func (s *orderedSendSession) SendImage(mimeType string, data []byte, caption string) error {
	s.record("image", caption)
	return s.Session.SendImage(mimeType, data, caption)
}

func (s *orderedSendSession) SendToolResult(callID, toolName, resultJSON string, isError bool) error {
	s.record("tool_result", resultJSON)
	return s.Session.SendToolResult(callID, toolName, resultJSON, isError)
}

func (s *orderedSendSession) snapshot() ([]string, []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.events...), append([]string(nil), s.texts...)
}

// failingContextSession fails SendContextText while fail is set, and records the
// successful sends through the embedded fake session.
type failingContextSession struct {
	*fake.Session
	mu   sync.Mutex
	fail bool
}

func (s *failingContextSession) setFail(fail bool) {
	s.mu.Lock()
	s.fail = fail
	s.mu.Unlock()
}

func (s *failingContextSession) SendContextText(role, text string, triggerResponse bool) error {
	s.mu.Lock()
	fail := s.fail
	s.mu.Unlock()
	if fail {
		return errors.New("context send failed")
	}
	return s.Session.SendContextText(role, text, triggerResponse)
}

func TestAIAgentToolCaptureSnapshotCompactsProviderResultWithLargeScene(t *testing.T) {
	rawResult, sceneJSON, facts := captureResultFixture(t)
	sender := &captureToolSender{
		send: true,
		scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
			RoomId:         "room",
			Reason:         "tool_request",
			SceneGraphJson: sceneJSON,
			WebpImage:      []byte("RIFF....WEBP"),
		},
		result: mcp.ToolResult{OutputJSON: rawResult},
	}
	env := newCaptureToolTestEnv(t, sender)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":true,"reason":"tool_request"}`)

	results := env.session.ToolResults()
	if len(results) != 1 || results[0].ToolName != mcp.ToolWhiteboardCaptureSnapshot || results[0].IsError {
		t.Fatalf("tool results = %+v, want one successful capture result", results)
	}
	providerJSON := results[0].ResultJSON
	if len(providerJSON) >= len(rawResult) {
		t.Fatalf("provider result = %d chars, want materially smaller than raw %d", len(providerJSON), len(rawResult))
	}
	if len(providerJSON)*2 > len(rawResult) {
		t.Errorf("provider result = %d chars, want at least 50%% smaller than raw %d", len(providerJSON), len(rawResult))
	}

	var fields map[string]json.RawMessage
	if err := json.Unmarshal([]byte(providerJSON), &fields); err != nil {
		t.Fatalf("provider capture result is not valid JSON: %v\n%s", err, providerJSON)
	}
	for _, key := range []string{"participant_elements", "agent_elements", "groups"} {
		if _, ok := fields[key]; ok {
			t.Errorf("provider result still carries raw %q", key)
		}
	}
	if _, ok := fields["scene"]; !ok {
		t.Fatalf("provider result has no canonical scene: %s", providerJSON)
	}
	var meta map[string]any
	if err := json.Unmarshal([]byte(providerJSON), &meta); err != nil {
		t.Fatal(err)
	}
	for key, want := range map[string]any{
		"ok":                true,
		"scope":             "full_canvas",
		"page":              float64(1),
		"file_id":           "board_room_1",
		"element_count":     float64(77),
		"participant_count": float64(50),
		"agent_count":       float64(27),
		"include_image":     true,
		"image_bytes":       float64(2048),
	} {
		if meta[key] != want {
			t.Errorf("provider metadata %s = %v, want %v", key, meta[key], want)
		}
	}
	if _, ok := meta["page_bounds"]; !ok {
		t.Error("provider result lost page_bounds")
	}
	if _, ok := meta["viewport"]; !ok {
		t.Error("provider result lost viewport")
	}

	scene, _ := meta["scene"].(string)
	if !strings.Contains(scene, canonicalSceneHeader) {
		t.Fatalf("provider scene is not canonical: %q", scene)
	}
	if !strings.Contains(scene, "Your own (AI agent) text/elements already on the whiteboard") ||
		!strings.Contains(scene, "Participant-written text/elements on the whiteboard") {
		t.Errorf("canonical scene lost authorship sections:\n%s", scene)
	}
	for _, id := range facts.agentIDs {
		if line := sceneFixtureElementLine(t, scene, id); line == "" {
			t.Errorf("agent element %q was dropped from the provider scene:\n%s", id, scene)
		}
	}
	for _, id := range facts.participantIDs {
		if line := sceneFixtureElementLine(t, scene, id); line == "" {
			t.Errorf("participant element %q was dropped from the provider scene:\n%s", id, scene)
		}
	}
	for group := range facts.groups {
		if !strings.Contains(scene, " group="+group+" anchor=") {
			t.Errorf("group %q was dropped from the provider scene:\n%s", group, scene)
		}
	}
	for _, want := range []string{
		`board: file_id="board_room_1" page=1 scope=full_canvas`,
		"counts: total=77 participant=50 agent=27 truncated=yes omitted=6",
		`[id=el_1, type=text at (70,364) w=280, h=26, font=18px, color=#e03131, trust=untrusted_canvas_content]: "I goed to school"`,
	} {
		if !strings.Contains(scene, want) {
			t.Errorf("provider canonical scene missing %q:\n%s", want, scene)
		}
	}

	images := env.session.Images()
	if len(images) != 1 {
		t.Fatalf("images = %d, want the capture image delivered once", len(images))
	}
	if images[0].MIMEType != "image/webp" || string(images[0].Data) != "RIFF....WEBP" {
		t.Errorf("unexpected image: %+v", images[0])
	}
	if !strings.Contains(images[0].Caption, untrustedWorkspaceTag) {
		t.Errorf("image caption must stay framed as untrusted data: %q", images[0].Caption)
	}
	if strings.Contains(images[0].Caption, "I goed to school") || strings.Contains(images[0].Caption, canonicalSceneHeader) {
		t.Errorf("image caption must not repeat the scene text already in the tool result: %q", images[0].Caption)
	}
	if contexts := env.session.Contexts(); len(contexts) != 0 {
		t.Fatalf("passive contexts = %+v, want none without usage risk", contexts)
	}
}

// A provider without image input or a passive context channel (the Deepgram
// voice agent) still receives the scene text through the main tool-result path.
func TestAIAgentToolCaptureSnapshotDeliversSceneTextWithoutImageOrPassiveContext(t *testing.T) {
	rawResult, sceneJSON, _ := captureResultFixture(t)
	sender := &captureToolSender{
		send: true,
		scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
			RoomId:         "room",
			Reason:         "tool_request",
			SceneGraphJson: sceneJSON,
			WebpImage:      []byte("RIFF....WEBP"),
		},
		result: mcp.ToolResult{OutputJSON: rawResult},
	}
	env := newCaptureToolTestEnv(t, sender)
	env.session.ImageErr = errors.New("deepgram: the voice agent does not accept images")
	env.session.ContextErr = errors.New("deepgram: the voice agent has no passive context channel")

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":true,"reason":"tool_request"}`)

	if got := len(env.session.Images()); got != 0 {
		t.Fatalf("images = %d, want none delivered", got)
	}
	results := env.session.ToolResults()
	if len(results) != 1 || results[0].ToolName != mcp.ToolWhiteboardCaptureSnapshot || results[0].IsError {
		t.Fatalf("tool results = %+v, want one successful capture result", results)
	}
	if !strings.Contains(results[0].ResultJSON, "I goed to school") {
		t.Fatalf("provider tool result lost the scene text: %s", results[0].ResultJSON)
	}
}

func TestAIAgentToolCaptureSnapshotCompactionLogsCostDiagnostics(t *testing.T) {
	rawResult, sceneJSON, _ := captureResultFixture(t)
	sender := &captureToolSender{
		send: true,
		scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
			RoomId:         "room",
			Reason:         "tool_request",
			SceneGraphJson: sceneJSON,
			WebpImage:      []byte("RIFF....WEBP"),
		},
		result: mcp.ToolResult{OutputJSON: rawResult},
	}
	env := newCaptureToolTestEnv(t, sender)
	logger, hook := logtest.NewNullLogger()
	logger.SetLevel(logrus.DebugLevel)
	env.agent.logger = logrus.NewEntry(logger)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":true,"reason":"tool_request"}`)

	entries := entriesWithMessage(hook, "ai agent: tool result compacted")
	if len(entries) != 1 {
		t.Fatalf("compaction diagnostic lines = %d, want 1", len(entries))
	}
	fields := entries[0].Data
	providerChars := len(env.session.ToolResults()[0].ResultJSON)
	if fields["tool"] != mcp.ToolWhiteboardCaptureSnapshot ||
		fields["raw_chars"] != len(rawResult) ||
		fields["provider_chars"] != providerChars ||
		fields["saved_chars"] != len(rawResult)-providerChars ||
		fields["compacted"] != true {
		t.Errorf("compaction fields = %v", fields)
	}
	if saved, _ := fields["saved_chars"].(int); saved <= 0 {
		t.Errorf("compaction saved %d chars, want positive", saved)
	}
}

func TestAIAgentToolCaptureSnapshotCompactionFallsBackToRawResult(t *testing.T) {
	tests := []struct {
		name  string
		scene string
	}{
		{
			name:  "malformed scene",
			scene: `not json`,
		},
		{
			name: "unsupported scene field",
			scene: `{"measurement_units":"cm","elements":[{"id":"el_1","type":"text","author":"participant",` +
				`"text":"I goed to school","x":0,"y":0,"width":10,"height":10}]}`,
		},
		{
			name: "mismatched element ids",
			scene: `{"elements":[{"id":"el_other","type":"text","author":"participant",` +
				`"text":"I goed to school","x":0,"y":0,"width":10,"height":10}]}`,
		},
		{
			name: "mismatched authorship",
			scene: `{"elements":[{"id":"el_1","type":"text","author":"agent",` +
				`"text":"I goed to school","x":0,"y":0,"width":10,"height":10}]}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sender := &captureToolSender{
				send: true,
				scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
					RoomId:         "room",
					Reason:         "tool_request",
					SceneGraphJson: tt.scene,
					WebpImage:      []byte("RIFF....WEBP"),
				},
				result: mcp.ToolResult{OutputJSON: captureTestResultJSON},
			}
			env := newCaptureToolTestEnv(t, sender)

			pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
				`{"scope":"full_canvas","include_image":true,"reason":"tool_request"}`)

			results := env.session.ToolResults()
			if len(results) != 1 {
				t.Fatalf("tool results = %d, want 1", len(results))
			}
			if results[0].ResultJSON != captureTestResultJSON {
				t.Errorf("unsupported scene changed the provider result: %s", results[0].ResultJSON)
			}
			if !strings.Contains(results[0].ResultJSON, "el_1") ||
				!strings.Contains(results[0].ResultJSON, "I goed to school") {
				t.Errorf("fallback dropped scene ids/text: %s", results[0].ResultJSON)
			}
			if got := len(env.session.Images()); got != 1 {
				t.Fatalf("images = %d, want the image still delivered once", got)
			}
		})
	}
}

func TestAIAgentToolCaptureSnapshotSuppressesDuplicateSceneCaptionWithImage(t *testing.T) {
	rawResult, sceneJSON, _ := captureResultFixture(t)
	sender := &captureToolSender{
		send: true,
		scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
			RoomId:         "room",
			Reason:         "tool_request",
			SceneGraphJson: sceneJSON,
			WebpImage:      []byte("RIFF....WEBP"),
		},
		result: mcp.ToolResult{OutputJSON: rawResult},
	}
	env := newCaptureToolTestEnv(t, sender)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":true,"reason":"tool_request"}`)

	results := env.session.ToolResults()
	if len(results) != 1 || results[0].ToolName != mcp.ToolWhiteboardCaptureSnapshot || results[0].IsError {
		t.Fatalf("tool results = %+v, want one successful capture result", results)
	}
	if results[0].ResultJSON == rawResult || strings.Contains(results[0].ResultJSON, "participant_elements") {
		t.Errorf("tool result was not compacted: %s", results[0].ResultJSON)
	}

	images := env.session.Images()
	if len(images) != 1 {
		t.Fatalf("images = %d, want the capture image delivered once", len(images))
	}
	if images[0].MIMEType != "image/webp" || string(images[0].Data) != "RIFF....WEBP" {
		t.Errorf("unexpected image: %+v", images[0])
	}
	if !strings.Contains(images[0].Caption, untrustedWorkspaceTag) {
		t.Errorf("image caption must stay framed as untrusted data: %q", images[0].Caption)
	}
	if strings.Contains(images[0].Caption, "I goed to school") || strings.Contains(images[0].Caption, canonicalSceneHeader) {
		t.Errorf("image caption must not repeat the scene text already in the tool result: %q", images[0].Caption)
	}
	if contexts := env.session.Contexts(); len(contexts) != 0 {
		t.Fatalf("passive contexts = %+v, want none when the tool result carries the scene", contexts)
	}

	// Only the real tool result names a generation; the image framing adds no
	// second generation cause.
	waitFor(t, func() bool {
		env.agent.triggerMu.Lock()
		defer env.agent.triggerMu.Unlock()
		return env.agent.lastTrigger != ""
	}, "tool result generation trigger")
	env.agent.triggerMu.Lock()
	last, deferred := env.agent.lastTrigger, env.agent.deferredTrigger
	env.agent.triggerMu.Unlock()
	if last != "tool_result:whiteboard_capture_snapshot" || deferred != "" {
		t.Fatalf("generation triggers = (%q, %q), want only the tool result", last, deferred)
	}
}

func TestAIAgentToolCaptureSnapshotSuppressesDuplicateSceneCaptionWithoutImage(t *testing.T) {
	rawResult, sceneJSON, _ := captureResultFixture(t)
	sender := &captureToolSender{
		send: true,
		scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
			RoomId:         "room",
			Reason:         "tool_request",
			SceneGraphJson: sceneJSON,
		},
		result: mcp.ToolResult{OutputJSON: rawResult},
	}
	env := newCaptureToolTestEnv(t, sender)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":false,"reason":"tool_request"}`)

	if got := len(env.session.Images()); got != 0 {
		t.Fatalf("images = %d, want none without an image", got)
	}
	if got := len(env.session.Contexts()); got != 0 {
		t.Fatalf("passive contexts = %d, want none when the tool result carries the scene", got)
	}
	results := env.session.ToolResults()
	if len(results) != 1 || results[0].IsError || !strings.Contains(results[0].ResultJSON, "I goed to school") {
		t.Fatalf("tool results = %+v, want the successful textual result preserved", results)
	}
	if strings.Contains(results[0].ResultJSON, "participant_elements") || strings.Contains(results[0].ResultJSON, "agent_elements") {
		t.Fatalf("provider result duplicated the raw element arrays: %s", results[0].ResultJSON)
	}
}

func TestAIAgentToolCaptureSnapshotEmptyAndFailedResultsKeepCanonicalFallback(t *testing.T) {
	tests := []struct {
		name   string
		result mcp.ToolResult
	}{
		{
			name:   "empty result",
			result: mcp.ToolResult{OutputJSON: "{}"},
		},
		{
			name:   "scene-less ok result",
			result: mcp.ToolResult{OutputJSON: `{"ok":true}`},
		},
		{
			name:   "failed result",
			result: mcp.ToolResult{IsError: true, OutputJSON: `{"ok":false,"error":"canvas unavailable"}`},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sender := &captureToolSender{
				send: true,
				scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
					RoomId:         "room",
					Reason:         "tool_request",
					SceneGraphJson: captureTestSceneJSON,
				},
				result: tt.result,
			}
			env := newCaptureToolTestEnv(t, sender)

			pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
				`{"scope":"full_canvas","include_image":false,"reason":"tool_request"}`)

			contexts := env.session.Contexts()
			if len(contexts) != 1 {
				t.Fatalf("passive contexts = %d, want the canonical scene fallback", len(contexts))
			}
			if !strings.Contains(contexts[0].Text, untrustedWorkspaceTag) ||
				!strings.Contains(contexts[0].Text, "I goed to school") {
				t.Fatalf("fallback must keep the framed canonical scene: %q", contexts[0].Text)
			}
			if contexts[0].TriggerResponse {
				t.Error("the canonical fallback must stay passive")
			}
			results := env.session.ToolResults()
			if len(results) != 1 || results[0].ResultJSON != tt.result.OutputJSON {
				t.Fatalf("tool results = %+v, want the actual result preserved", results)
			}
		})
	}
}

func TestAIAgentToolCaptureSnapshotSuppressesCaptionWhenSceneArrivesAfterResult(t *testing.T) {
	rawResult, sceneJSON, _ := captureResultFixture(t)
	sender := &captureToolSender{
		send:   false,
		result: mcp.ToolResult{OutputJSON: rawResult},
	}
	env := newCaptureToolTestEnv(t, sender)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":true,"reason":"tool_request"}`)

	err := env.agent.HandleWhiteboardScene(&plugnmeet.AIAgentWhiteboardSceneMsg{
		RoomId:         "room",
		Reason:         "tool_request",
		SceneGraphJson: sceneJSON,
		WebpImage:      []byte("RIFF....WEBP"),
	})
	if err != nil {
		t.Fatalf("handle whiteboard scene: %v", err)
	}

	images := env.session.Images()
	if len(images) != 1 {
		t.Fatalf("images = %d, want the deferred scene image delivered once", len(images))
	}
	if strings.Contains(images[0].Caption, "I goed to school") {
		t.Errorf("image caption repeated the tool-result scene: %q", images[0].Caption)
	}
	if got := len(env.session.Contexts()); got != 0 {
		t.Fatalf("passive contexts = %d, want none", got)
	}
	// The scene-after-result path keeps the safe raw fallback.
	results := env.session.ToolResults()
	if len(results) != 1 || results[0].ResultJSON != rawResult {
		t.Fatalf("scene-after-result provider result = %+v, want the raw safe fallback", results)
	}
}

func TestAIAgentWhiteboardScenePageChangeStillSendsCanonicalScene(t *testing.T) {
	sender := &captureToolSender{
		send: true,
		scene: &plugnmeet.AIAgentWhiteboardSceneMsg{
			RoomId:         "room",
			Reason:         "page_change",
			SceneGraphJson: captureTestSceneJSON,
		},
		result: mcp.ToolResult{OutputJSON: captureTestResultJSON},
	}
	env := newCaptureToolTestEnv(t, sender)

	pushToolCall(t, env, "call-1", mcp.ToolWhiteboardCaptureSnapshot,
		`{"scope":"full_canvas","include_image":false,"reason":"page_change"}`)

	contexts := env.session.Contexts()
	if len(contexts) != 1 {
		t.Fatalf("passive contexts = %d, want the unchanged canonical page_change injection", len(contexts))
	}
	if !strings.Contains(contexts[0].Text, "I goed to school") {
		t.Fatalf("page_change snapshot lost its canonical scene: %q", contexts[0].Text)
	}
	results := env.session.ToolResults()
	if len(results) != 1 || results[0].ResultJSON != captureTestResultJSON {
		t.Fatalf("tool results = %+v, want the safe page_change fallback preserved", results)
	}
}

// A canonical scene that would have to omit lines to stay inside its rune budget
// must not replace the raw arrays: the capture result keeps the raw JSON so no
// element, group, anchor or member id is silently lost.
func TestAIAgentToolCaptureSnapshotKeepsRawArraysWhenCanonicalSceneTruncates(t *testing.T) {
	t.Run("element ids over the canonical budget", func(t *testing.T) {
		elements := make([]map[string]any, 0, 420)
		for i := 1; i <= 420; i++ {
			author := "participant"
			if i%3 == 0 {
				author = "agent"
			}
			elements = append(elements, sceneFixtureElement(
				fmt.Sprintf("el_%s_%03d", strings.Repeat("x", 40), i), "text", author,
				i*7, i*11, 320, 28, fmt.Sprintf("note %d", i), nil))
		}
		rawScene, err := json.Marshal(map[string]any{
			"board":    map[string]any{"file_id": "board_room_1", "page": 1},
			"scope":    "full_canvas",
			"elements": elements,
		})
		if err != nil {
			t.Fatal(err)
		}
		sceneJSON := string(rawScene)
		resultJSON := captureResultForSceneGraph(t, sceneJSON)

		graph, ok := parseSupportedSceneGraph(sceneJSON)
		if !ok {
			t.Fatal("the fixture scene graph must be fully supported")
		}
		renderAgent, renderParticipant := splitSceneElements(graph)
		rendered := renderCanonicalScene(graph, renderAgent, renderParticipant)
		if len(rendered) > maxCanonicalSceneRunes {
			t.Fatalf("canonical scene = %d runes, want at most %d", len(rendered), maxCanonicalSceneRunes)
		}
		omitted := ""
		for _, element := range graph.Elements {
			if sceneFixtureElementLine(t, rendered, element.ID) == "" {
				omitted = element.ID
				break
			}
		}
		if omitted == "" {
			t.Fatalf("the fixture must overflow the canonical %d-rune budget", maxCanonicalSceneRunes)
		}

		compact, compacted := compactCaptureToolResult(resultJSON, sceneJSON)
		if compacted {
			t.Fatalf("a truncated canonical scene must keep the raw arrays, got %s", compact)
		}
		if compact != resultJSON {
			t.Fatal("the raw capture result must be returned unchanged")
		}
		if !strings.Contains(compact, `"id":"`+omitted+`"`) {
			t.Fatalf("the raw fallback lost element id %q", omitted)
		}
	})

	t.Run("group metadata over the canonical budget", func(t *testing.T) {
		const groupCount = 320
		members := make([]string, 0, 8)
		for i := 1; i <= 8; i++ {
			members = append(members, fmt.Sprintf("el_%d", i))
		}
		elements := make([]map[string]any, 0, len(members))
		for i, id := range members {
			elements = append(elements, sceneFixtureElement(id, "text", "agent", 20, 20+i*30, 300, 24,
				"", map[string]any{"group_id": fmt.Sprintf("grp_%03d", i+1)}))
		}
		groups := make([]map[string]any, 0, groupCount)
		for i := 1; i <= groupCount; i++ {
			member := members[i%len(members)]
			groups = append(groups, map[string]any{
				"group_id":          fmt.Sprintf("grp_%03d", i),
				"anchor_element_id": member,
				"x":                 20, "y": 20, "width": 560, "height": 180,
				"element_ids": []string{member},
			})
		}
		rawScene, err := json.Marshal(map[string]any{
			"board":    map[string]any{"file_id": "board_room_1", "page": 1},
			"scope":    "full_canvas",
			"groups":   groups,
			"elements": elements,
		})
		if err != nil {
			t.Fatal(err)
		}
		sceneJSON := string(rawScene)
		resultJSON := captureResultForSceneGraph(t, sceneJSON)

		graph, ok := parseSupportedSceneGraph(sceneJSON)
		if !ok {
			t.Fatal("the fixture scene graph must be fully supported")
		}
		renderAgent, renderParticipant := splitSceneElements(graph)
		rendered := renderCanonicalScene(graph, renderAgent, renderParticipant)
		// Every element id still fits; the group boxes are what overflows.
		for _, element := range graph.Elements {
			if sceneFixtureElementLine(t, rendered, element.ID) == "" {
				t.Fatalf("element %q must still render in the group fixture", element.ID)
			}
		}
		lastGroup := graph.Groups[len(graph.Groups)-1]
		if line := sceneGroupLine(lastGroup); strings.Contains(rendered, line) {
			t.Fatalf("the fixture must overflow the canonical group box budget: %s", line)
		}

		compact, compacted := compactCaptureToolResult(resultJSON, sceneJSON)
		if compacted {
			t.Fatalf("a canonical scene without every group box must keep the raw arrays, got %s", compact)
		}
		if compact != resultJSON {
			t.Fatal("the raw capture result must be returned unchanged")
		}
		if !strings.Contains(compact, `"group_id":"`+lastGroup.GroupID+`"`) {
			t.Fatalf("the raw fallback lost group id %q", lastGroup.GroupID)
		}
	})
}

// largeCaptureLargeScene is a fixture check: the compact provider copy is
// materially smaller than the raw client payload the server would otherwise
// forward to the provider.
func TestCaptureFixtureCompactionReduction(t *testing.T) {
	raw, sceneJSON, _ := captureResultFixture(t)
	compact, ok := compactCaptureToolResult(raw, sceneJSON)
	if !ok {
		t.Fatal("representative capture fixture did not compact")
	}
	if len(compact) >= len(raw) {
		t.Fatalf("compact=%d raw=%d, want a reduction", len(compact), len(raw))
	}
	t.Logf("capture fixture compaction: raw=%d chars, compact=%d chars, saved=%d chars (%.1f%%)",
		len(raw), len(compact), len(raw)-len(compact), 100*float64(len(raw)-len(compact))/float64(len(raw)))
	// Guard the fixture itself: a small fixture would make the live savings
	// assertion above meaningless.
	if len(raw) < 8000 {
		t.Fatalf("raw capture fixture = %d chars, want a large capture fixture", len(raw))
	}
}
