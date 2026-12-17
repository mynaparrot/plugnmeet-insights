package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

// lockOrder records the room-side steps a delegated whiteboard call performs,
// so a test can prove the lock reaches the room before anything is dispatched.
type lockOrder struct {
	events []string
}

func (o *lockOrder) add(event string) {
	o.events = append(o.events, event)
}

type orderedRoom struct {
	*fakeRoom
	order *lockOrder
}

func (r orderedRoom) SetWorkspaceLock(ctx context.Context, roomID, surface string, locked bool, userID string) error {
	r.order.add("lock")
	return r.fakeRoom.SetWorkspaceLock(ctx, roomID, surface, locked, userID)
}

type orderedWhiteboard struct {
	*fakeWhiteboardBackend
	order *lockOrder
}

func (w orderedWhiteboard) EnsureWhiteboardVisible(ctx context.Context, roomID string) error {
	w.order.add("reveal")
	return w.fakeWhiteboardBackend.EnsureWhiteboardVisible(ctx, roomID)
}

type orderedNotepad struct {
	*fakeNotepadBackend
	order *lockOrder
}

func (n orderedNotepad) EnsureNotepadActive(ctx context.Context, roomID string) error {
	n.order.add("activate")
	return n.fakeNotepadBackend.EnsureNotepadActive(ctx, roomID)
}

type orderedClient struct {
	order *lockOrder
	calls int
}

func (c *orderedClient) CallClientTool(_ context.Context, _ ToolCall, _ time.Duration) (ToolResult, error) {
	c.calls++
	c.order.add("dispatch")
	return ToolResult{OutputJSON: `{"ok":true}`}, nil
}

// writeCalls lists every mutating whiteboard tool with arguments its schema
// accepts.
func writeCalls() []struct {
	name string
	args string
} {
	return []struct {
		name string
		args string
	}{
		{ToolWhiteboardWriteContent, `{"blocks":[{"text":"hello"}]}`},
		{ToolWhiteboardDrawShapes, `{"shapes":[{"type":"rectangle","width":120,"height":60}]}`},
		{ToolWhiteboardDrawGraph, `{"x_min":0,"x_max":10,"y_min":-5,"y_max":5}`},
		{ToolWhiteboardDrawChart, `{"chart_type":"bar","data":[{"label":"a","value":1},{"label":"b","value":2}]}`},
		{ToolWhiteboardDrawFreehandSVG, `{"svg":"<svg><rect width=\"10\" height=\"10\"/></svg>"}`},
		{ToolWhiteboardDrawDiagram, `{"mermaid":"flowchart TD\nA-->B"}`},
		{ToolWhiteboardMoveElements, `{"target_element_id":"el-1","dx":40}`},
		{ToolWhiteboardMoveElements, `{"target_element_id":"el-1","direction":"up"}`},
		{ToolWhiteboardMoveElements, `{"target_element_id":"el-1","layout":"page_end"}`},
		{ToolWhiteboardMoveElements, `{"target_element_id":"el-1","layout":"beside_element","anchor_element_id":"el-2"}`},
		// The gap-centred destination takes the same lock before the client reads
		// the live scene, for both tools that accept it.
		{ToolWhiteboardDrawShapes, `{"shapes":[{"type":"circle","layout":"between_elements","anchor_element_id":"el-1","second_anchor_element_id":"el-2"}]}`},
		{ToolWhiteboardMoveElements, `{"target_element_id":"el-1","layout":"between_elements","anchor_element_id":"el-2","second_anchor_element_id":"el-3"}`},
	}
}

// The move tool carries every destination mode in one schema and one prompt:
// the model names the intent, the client resolves the geometry.
func TestMoveElementsSchemaCoversEveryDestination(t *testing.T) {
	reg := BuildRoomToolRegistry(fullFeatures(), testDeps())
	tool, ok := reg.Get(ToolWhiteboardMoveElements)
	if !ok {
		t.Fatal("whiteboard_move_elements must be registered")
	}
	if got, want := len(reg.Specs()), 22; got != want {
		t.Fatalf("specs = %d, want %d: semantic moves must not add a tool", got, want)
	}

	properties, _ := tool.Spec.InputSchema["properties"].(map[string]any)
	for _, key := range []string{"target_element_id", "dx", "dy", "direction", "layout", "anchor_element_id"} {
		if _, ok := properties[key]; !ok {
			t.Errorf("the schema must describe %s", key)
		}
	}
	if got, want := fmt.Sprint(requiredKeys(tool.Spec.InputSchema)), "[target_element_id]"; got != want {
		t.Errorf("required = %s, want %s: every mode is optional on its own", got, want)
	}

	for _, layout := range []string{
		"above_element", "below_element", "left_of_element", "right_of_element", "beside_element",
		"inside_element", "page_top", "page_bottom", "page_center", "page_left", "page_right",
		"page_end", "free_space",
	} {
		args := fmt.Sprintf(`{"target_element_id":"el-1","layout":%q}`, layout)
		if err := validateArgs(tool.Spec, args); err != nil {
			t.Errorf("layout %q must be accepted: %v", layout, err)
		}
	}
	for _, direction := range []string{"up", "down", "left", "right"} {
		args := fmt.Sprintf(`{"target_element_id":"el-1","direction":%q}`, direction)
		if err := validateArgs(tool.Spec, args); err != nil {
			t.Errorf("direction %q must be accepted: %v", direction, err)
		}
	}
	if err := validateArgs(tool.Spec, `{"target_element_id":"el-1","layout":"sideways"}`); err == nil {
		t.Error("an unknown layout must be rejected")
	}
	if err := validateArgs(tool.Spec, `{"target_element_id":"el-1","direction":"north"}`); err == nil {
		t.Error("an unknown direction must be rejected")
	}

	// The two anchor arguments are one contract: a second anchor names the other side of a measured gap, and the
	// page layouts take no anchor at all, so the schema says what the client enforces.
	secondAnchor, _ := properties["second_anchor_element_id"].(map[string]any)
	secondProse, _ := secondAnchor["description"].(string)
	if !strings.Contains(secondProse, "Valid only with between_elements") || !strings.Contains(secondProse, "rejects it") {
		t.Errorf("second_anchor_element_id must be valid only with between_elements and rejected elsewhere: %s", secondProse)
	}
	if strings.Contains(secondProse, "ignored") {
		t.Errorf("the client rejects a second anchor outside between_elements, so it is never ignored: %s", secondProse)
	}
	anchor, _ := properties["anchor_element_id"].(map[string]any)
	anchorProse, _ := anchor["description"].(string)
	if !strings.Contains(anchorProse, "page layouts reject it") || strings.Contains(anchorProse, "never used") {
		t.Errorf("anchor_element_id must name the strict page-layout rejection: %s", anchorProse)
	}

	// Exact moves keep their pixel limits and stay a single required id away.
	dx, _ := properties["dx"].(map[string]any)
	if dx["minimum"] != -2000 || dx["maximum"] != 2000 {
		t.Errorf("dx limits = %v..%v, want -2000..2000", dx["minimum"], dx["maximum"])
	}
	// The model reads the prose, so every distinct destination has to be named.
	layout, _ := properties["layout"].(map[string]any)
	prose := fmt.Sprint(tool.Spec.Description, layout["description"])
	for _, want := range []string{
		"ONE destination", "below this element", "beside_element", "inside_element",
		"A4 page section the figure is on", "never the whole three-section board",
		"page_bottom", "NOT that section's bottom", "free_space",
		"no move overflows into the next section",
		// A move reports the figure it translated, never a freshly drawn group.
		"existing groupId", "moved=false",
	} {
		if !strings.Contains(prose, want) {
			t.Errorf("the move description must explain %q: %s", want, prose)
		}
	}
	if strings.Contains(tool.Spec.Description, "creates one visual group") {
		t.Errorf("a move creates no group, so the description must not claim one: %s", tool.Spec.Description)
	}
}

// gapProse is the wording every tool that accepts the between layout has to
// explain: the measured gap, equal clearance and the refusal.
var gapProse = []string{
	"between_elements",
	"empty gap",
	"equal clearance on both sides",
	"measured gap and the requested size",
}

// The gap-centred layout is one intent with two anchors. Both schemas must
// accept it, both must explain the measured gap and the refusal, and no other
// drawing tool may quietly offer it.
func TestBetweenElementsSchemaIsOnlyOnDrawShapesAndMove(t *testing.T) {
	reg := BuildRoomToolRegistry(fullFeatures(), testDeps())

	shapes, ok := reg.Get(ToolWhiteboardDrawShapes)
	if !ok {
		t.Fatal("whiteboard_draw_shapes must be registered")
	}
	shapesProps, _ := shapes.Spec.InputSchema["properties"].(map[string]any)
	shapesItems, _ := shapesProps["shapes"].(map[string]any)
	items, _ := shapesItems["items"].(map[string]any)
	itemProps, _ := items["properties"].(map[string]any)
	if _, ok := itemProps["second_anchor_element_id"].(map[string]any); !ok {
		t.Error("each shape must accept second_anchor_element_id")
	}
	if err := validateArgs(shapes.Spec, `{"shapes":[{"type":"circle","layout":"between_elements","anchor_element_id":"el-1","second_anchor_element_id":"el-2"}]}`); err != nil {
		t.Errorf("between_elements must be accepted by whiteboard_draw_shapes: %v", err)
	}

	move, ok := reg.Get(ToolWhiteboardMoveElements)
	if !ok {
		t.Fatal("whiteboard_move_elements must be registered")
	}
	moveProps, _ := move.Spec.InputSchema["properties"].(map[string]any)
	if _, ok := moveProps["second_anchor_element_id"].(map[string]any); !ok {
		t.Error("a move must accept second_anchor_element_id")
	}
	if err := validateArgs(move.Spec, `{"target_element_id":"el-1","layout":"between_elements","anchor_element_id":"el-2","second_anchor_element_id":"el-3"}`); err != nil {
		t.Errorf("between_elements must be accepted by whiteboard_move_elements: %v", err)
	}

	// Every other drawing tool keeps the shared layout enum.
	for _, name := range []string{
		ToolWhiteboardWriteContent, ToolWhiteboardDrawGraph, ToolWhiteboardDrawChart,
		ToolWhiteboardDrawFreehandSVG, ToolWhiteboardDrawDiagram,
	} {
		regTool, ok := reg.Get(name)
		if !ok {
			t.Fatalf("%s must be registered", name)
		}
		props, _ := regTool.Spec.InputSchema["properties"].(map[string]any)
		layout, _ := props["layout"].(map[string]any)
		if strings.Contains(fmt.Sprint(layout["enum"]), "between_elements") {
			t.Errorf("%s must not offer between_elements: %v", name, layout["enum"])
		}
		if err := validateArgs(regTool.Spec, `{"layout":"between_elements","anchor_element_id":"el-1","second_anchor_element_id":"el-2"}`); err == nil {
			t.Errorf("%s must reject between_elements", name)
		}
	}

	// The model reads the prose, so the gap rule has to be explained where the
	// layout is offered, not only in the prompt.
	shapesLayout, _ := itemProps["layout"].(map[string]any)
	moveLayout, _ := moveProps["layout"].(map[string]any)
	shapesProse := fmt.Sprint(shapes.Spec.Description, shapesLayout["description"])
	moveProse := fmt.Sprint(move.Spec.Description, moveLayout["description"])

	for _, want := range append(append([]string{}, gapProse...),
		// Draw: the gap is measured between two groups inside one A4 section.
		"anchor_element_id AND second_anchor_element_id",
		"same A4 page section",
		"instead of resizing the shape",
	) {
		if !strings.Contains(shapesProse, want) {
			t.Errorf("draw_shapes between guidance is missing %q: %s", want, shapesProse)
		}
	}
	for _, want := range append(append([]string{}, gapProse...),
		// Move: the same gap rule, still inside the figure's own section.
		"anchor_element_id and second_anchor_element_id",
		"the A4 section both anchors wholly occupy",
		"keeps its size",
	) {
		if !strings.Contains(moveProse, want) {
			t.Errorf("move between guidance is missing %q: %s", want, moveProse)
		}
	}
	// A move keeps the single-section wording for its other layouts.
	if !strings.Contains(moveProse, "never the whole three-section board") {
		t.Error("the move description must keep the single-A4-section wording")
	}
}

// A viewport snapshot only describes what is on screen, so a request about a
// figure that is not in the current context has to widen the scope first.
func TestCaptureSnapshotDescriptionWidensScopeForMissingFigures(t *testing.T) {
	snapshot, ok := BuildRoomToolRegistry(fullFeatures(), testDeps()).Get(ToolWhiteboardCaptureSnapshot)
	if !ok {
		t.Fatal("whiteboard_capture_snapshot must be registered")
	}

	for _, want := range []string{
		`scope="viewport" returns only the content`,
		`scope="full_canvas"`,
		"before choosing where to draw or move",
	} {
		if !strings.Contains(snapshot.Spec.Description, want) {
			t.Errorf("snapshot description is missing %q: %s", want, snapshot.Spec.Description)
		}
	}
}

func TestWhiteboardWriteToolsLockBeforeDispatch(t *testing.T) {
	for _, call := range writeCalls() {
		t.Run(call.name, func(t *testing.T) {
			order := &lockOrder{}
			room := &fakeRoom{}
			whiteboard := &fakeWhiteboardBackend{}
			deps := testDeps()
			deps.Room = orderedRoom{fakeRoom: room, order: order}
			deps.Whiteboard = orderedWhiteboard{fakeWhiteboardBackend: whiteboard, order: order}
			client := &orderedClient{order: order}
			exec := NewExecutor(ExecutorOptions{Registry: BuildRoomToolRegistry(fullFeatures(), deps), Client: client})

			res := exec.Execute(context.Background(), ToolCall{
				CallID:    "call-1",
				RoomID:    "room-1",
				SessionID: "s-1",
				ToolName:  call.name,
				ArgsJSON:  call.args,
			})
			if res.IsError {
				t.Fatalf("%s failed: %s", call.name, res.OutputJSON)
			}
			if got, want := fmt.Sprint(order.events), "[lock reveal dispatch]"; got != want {
				t.Fatalf("%s steps = %s, want %s", call.name, got, want)
			}
			if room.lockCalls != 1 || room.lockSurface != "whiteboard" || !room.lockLocked || room.lockUserID != "all" {
				t.Fatalf("%s must lock the whiteboard for everyone: %+v", call.name, room)
			}
		})
	}
}

func TestWhiteboardReadToolsNeverLock(t *testing.T) {
	calls := []struct {
		name string
		args string
	}{
		{ToolWhiteboardLaserPoint, `{"motion":{"kind":"point","x":10,"y":20}}`},
		{ToolWhiteboardCaptureSnapshot, `{}`},
	}
	for _, call := range calls {
		t.Run(call.name, func(t *testing.T) {
			order := &lockOrder{}
			room := &fakeRoom{}
			deps := testDeps()
			deps.Room = orderedRoom{fakeRoom: room, order: order}
			deps.Whiteboard = orderedWhiteboard{fakeWhiteboardBackend: &fakeWhiteboardBackend{}, order: order}
			client := &orderedClient{order: order}
			exec := NewExecutor(ExecutorOptions{Registry: BuildRoomToolRegistry(fullFeatures(), deps), Client: client})

			res := exec.Execute(context.Background(), ToolCall{
				CallID:    "call-1",
				RoomID:    "room-1",
				SessionID: "s-1",
				ToolName:  call.name,
				ArgsJSON:  call.args,
			})
			if res.IsError {
				t.Fatalf("%s failed: %s", call.name, res.OutputJSON)
			}
			if got, want := fmt.Sprint(order.events), "[reveal dispatch]"; got != want {
				t.Fatalf("%s steps = %s, want %s", call.name, got, want)
			}
			if room.lockCalls != 0 {
				t.Fatalf("%s must not touch the lock settings: %+v", call.name, room)
			}
		})
	}
}

func TestManageBoardWriteActionsLockFirst(t *testing.T) {
	for _, action := range []string{"clear_board", "undo_last_agent_action"} {
		t.Run(action, func(t *testing.T) {
			order := &lockOrder{}
			room := &fakeRoom{}
			deps := testDeps()
			deps.Room = orderedRoom{fakeRoom: room, order: order}
			deps.Whiteboard = orderedWhiteboard{fakeWhiteboardBackend: &fakeWhiteboardBackend{}, order: order}
			board, _ := BuildRoomToolRegistry(fullFeatures(), deps).Get(ToolWhiteboardManageBoard)

			if err := board.Prepare(context.Background(), ToolCall{
				RoomID:   "room-1",
				ArgsJSON: fmt.Sprintf(`{"action":%q,"confirm":true}`, action),
			}); err != nil {
				t.Fatalf("%s prepare: %v", action, err)
			}
			if got, want := fmt.Sprint(order.events), "[lock reveal]"; got != want {
				t.Fatalf("%s steps = %s, want %s", action, got, want)
			}
			if !room.lockLocked || room.lockUserID != "all" {
				t.Fatalf("%s must lock the whiteboard for everyone: %+v", action, room)
			}
		})
	}
}

func TestManageBoardNavigationKeepsTheLock(t *testing.T) {
	order := &lockOrder{}
	room := &fakeRoom{}
	deps := testDeps()
	deps.Room = orderedRoom{fakeRoom: room, order: order}
	deps.Whiteboard = orderedWhiteboard{fakeWhiteboardBackend: &fakeWhiteboardBackend{}, order: order}
	board, _ := BuildRoomToolRegistry(fullFeatures(), deps).Get(ToolWhiteboardManageBoard)

	for _, args := range []string{
		`{"action":"switch_page","page":2}`,
		`{"action":"switch_office_file","file_id":"file-1"}`,
		`{"action":"zoom_to_elements","element_ids":["el-1"]}`,
	} {
		order.events = nil
		if err := board.Prepare(context.Background(), ToolCall{RoomID: "room-1", ArgsJSON: args}); err != nil {
			t.Fatalf("%s prepare: %v", args, err)
		}
		if got, want := fmt.Sprint(order.events), "[reveal]"; got != want {
			t.Fatalf("%s steps = %s, want %s", args, got, want)
		}
	}
	if room.lockCalls != 0 {
		t.Fatalf("navigation must leave the lock settings alone: %+v", room)
	}

	// The explicit lock actions keep their own meaning.
	order.events = nil
	if err := board.Prepare(context.Background(), ToolCall{RoomID: "room-1", ArgsJSON: `{"action":"unlock_board"}`}); err != nil {
		t.Fatalf("unlock_board prepare: %v", err)
	}
	if room.lockLocked {
		t.Fatalf("unlock_board must unlock the whiteboard: %+v", room)
	}
	if got, want := fmt.Sprint(order.events), "[reveal lock]"; got != want {
		t.Fatalf("unlock_board steps = %s, want %s", got, want)
	}

	locks := room.lockCalls
	order.events = nil
	if err := board.Prepare(context.Background(), ToolCall{RoomID: "room-1", ArgsJSON: `{"action":"close_board"}`}); err != nil {
		t.Fatalf("close_board prepare: %v", err)
	}
	if got, want := fmt.Sprint(order.events), "[lock]"; got != want {
		t.Fatalf("close_board steps = %s, want %s", got, want)
	}
	if !room.lockLocked || room.visibilityCalls != 1 || room.visibilityVisible {
		t.Fatalf("close_board must lock and hide the whiteboard: %+v", room)
	}
	if room.lockCalls != locks+1 {
		t.Fatalf("close_board must not reveal the whiteboard: %+v", room)
	}
}

// declarations marshals every spec of a registry, so a test can read exactly
// what the model is handed.
func declarations(t *testing.T, reg *Registry) string {
	t.Helper()
	encoded, err := json.Marshal(reg.Specs())
	if err != nil {
		t.Fatalf("marshal specs: %v", err)
	}
	return string(encoded)
}

// The shared whiteboard rules are stated once in the system instruction, so the
// declarations point at them instead of repeating them.
func TestWhiteboardDeclarationsPointAtTheSharedRules(t *testing.T) {
	got := declarations(t, BuildRoomToolRegistry(fullFeatures(), testDeps()))

	for _, pointer := range []string{
		whiteboardLayoutPointer, whiteboardAnchorPointer, whiteboardCoordinatePointer,
		whiteboardShapeSizePointer, expectedUserWaitPointer,
	} {
		if !strings.Contains(got, pointer) {
			t.Errorf("the declarations must point at the shared rule %q", pointer)
		}
	}

	blocks := WhiteboardPromptBlocks()
	for _, block := range blocks {
		if strings.Contains(got, strings.TrimSpace(block)) {
			t.Errorf("no declaration may repeat the shared rule %q", block)
		}
	}

	// The guidance the pointers replace has to survive in the shared rules.
	rules := strings.Join(blocks, " ")
	for _, want := range []string{
		"best-effort scene coordinate", "collisions or bounds",
		"signed", "negative value", "printable page",
		"creates one visual group and returns groupId", "pageBounds",
	} {
		if !strings.Contains(rules, want) {
			t.Errorf("the shared whiteboard rules must keep %q: %s", want, rules)
		}
	}
}

// The wait rule travels once through the shared rule, so every
// expected_user_wait_seconds property keeps its bounds and only points at it.
func TestExpectedUserWaitPropertiesPointAtTheSharedRule(t *testing.T) {
	count := 0
	for _, spec := range BuildRoomToolRegistry(fullFeatures(), testDeps()).Specs() {
		props, _ := spec.InputSchema["properties"].(map[string]any)
		prop, ok := props["expected_user_wait_seconds"].(map[string]any)
		if !ok {
			continue
		}
		count++
		if got, _ := prop["description"].(string); got != expectedUserWaitPointer {
			t.Errorf("%s must point at the shared wait rule: %v", spec.Name, prop)
		}
		if prop["type"] != "integer" || prop["minimum"] != MinExpectedUserWaitSeconds || prop["maximum"] != MaxExpectedUserWaitSeconds {
			t.Errorf("%s must keep the wait bounds: %v", spec.Name, prop)
		}
	}
	if count != 12 {
		t.Errorf("expected_user_wait_seconds properties = %d, want 12", count)
	}

	// The shared rule keeps every delay the properties used to spell out.
	for _, want := range []string{
		"read, think, reply, or complete the task in silence before you gently check in",
		"3-6s after a greeting or quick reply", "continue automatically if they stay quiet",
		"10-18s after explaining a diagram or asking a question",
		"15-25s for a quiz/poll", "25-60s while they draw or write",
		"unlock the whiteboard or notepad",
		"extend, adjust, or cancel it as needed",
	} {
		if !strings.Contains(ExpectedUserWaitRule, want) {
			t.Errorf("the shared wait rule must keep %q: %s", want, ExpectedUserWaitRule)
		}
	}
}

// A prompt assembled from a registry (the admin text chat) gets exactly the
// rules the registered declarations point at, so no pointer dangles.
func TestRegistryPromptRulesFollowTheDeclarations(t *testing.T) {
	rules := BuildRoomToolRegistry(fullFeatures(), testDeps()).PromptRules()
	if len(rules) != len(WhiteboardPromptBlocks())+1 {
		t.Fatalf("rules = %d, want the whiteboard blocks plus the wait rule: %v", len(rules), rules)
	}
	if rules[len(rules)-1] != ExpectedUserWaitRule {
		t.Errorf("the wait rule must travel with the pointer-bearing tools: %v", rules)
	}

	// A registry without whiteboard tools still points at the wait rule.
	notepad := NewRegistry()
	registerNotepadTools(notepad, testDeps())
	if got := notepad.PromptRules(); len(got) != 1 || got[0] != ExpectedUserWaitRule {
		t.Errorf("notepad rules = %v, want only the wait rule", got)
	}

	// A registry without pointer-bearing tools needs no rule at all.
	if got := NewRegistry().PromptRules(); len(got) != 0 {
		t.Errorf("empty registry rules = %v, want none", got)
	}
	var missing *Registry
	if got := missing.PromptRules(); len(got) != 0 {
		t.Errorf("nil registry rules = %v, want none", got)
	}
}

func TestWhiteboardWritePrepareFailureStopsDispatch(t *testing.T) {
	cases := []struct {
		name string
		args string
	}{
		{ToolWhiteboardDrawShapes, `{"shapes":[{"type":"rectangle","width":120,"height":60}]}`},
		{ToolWhiteboardManageBoard, `{"action":"clear_board","confirm":true}`},
		{ToolWhiteboardManageBoard, `{"action":"undo_last_agent_action"}`},
	}
	for _, tc := range cases {
		t.Run(tc.name+" "+tc.args, func(t *testing.T) {
			room := &fakeRoom{lockErr: errors.New("room not found")}
			whiteboard := &fakeWhiteboardBackend{}
			deps := testDeps()
			deps.Room = room
			deps.Whiteboard = whiteboard
			client := &fakeClientRPC{result: ToolResult{OutputJSON: `{"ok":true}`}}
			exec := NewExecutor(ExecutorOptions{Registry: BuildRoomToolRegistry(fullFeatures(), deps), Client: client})

			res := exec.Execute(context.Background(), ToolCall{
				CallID:    "call-1",
				RoomID:    "room-1",
				SessionID: "s-1",
				ToolName:  tc.name,
				ArgsJSON:  tc.args,
			})
			if !res.IsError {
				t.Fatalf("%s must fail when the lock cannot be set", tc.name)
			}
			if !strings.Contains(res.OutputJSON, "room not found") {
				t.Fatalf("the model must be told why: %s", res.OutputJSON)
			}
			if client.calls != 0 {
				t.Fatalf("the browser must not be called: %+v", client)
			}
			if whiteboard.calls != 0 {
				t.Fatalf("the board must not be revealed before the lock: %+v", whiteboard)
			}
		})
	}
}

// The notepad write takes the same lock as the whiteboard write, so the client
// can wait for it before it applies the write.
func TestNotepadWriteLocksBeforeDispatch(t *testing.T) {
	order := &lockOrder{}
	room := &fakeRoom{}
	notepad := &fakeNotepadBackend{}
	deps := testDeps()
	deps.Room = orderedRoom{fakeRoom: room, order: order}
	deps.Notepad = orderedNotepad{fakeNotepadBackend: notepad, order: order}
	client := &orderedClient{order: order}
	exec := NewExecutor(ExecutorOptions{Registry: BuildRoomToolRegistry(fullFeatures(), deps), Client: client})

	res := exec.Execute(context.Background(), ToolCall{
		CallID:    "call-1",
		RoomID:    "room-1",
		SessionID: "s-1",
		ToolName:  ToolNotepadWrite,
		ArgsJSON:  `{"markdown":"- item"}`,
	})
	if res.IsError {
		t.Fatalf("notepad_write failed: %s", res.OutputJSON)
	}
	if got, want := fmt.Sprint(order.events), "[lock activate dispatch]"; got != want {
		t.Fatalf("notepad_write steps = %s, want %s", got, want)
	}
	if room.lockCalls != 1 || room.lockSurface != "shared_notepad" || !room.lockLocked || room.lockUserID != "all" {
		t.Fatalf("notepad_write must lock the shared notepad for everyone: %+v", room)
	}
}

func TestNotepadWritePrepareFailureStopsDispatch(t *testing.T) {
	room := &fakeRoom{lockErr: errors.New("room not found")}
	notepad := &fakeNotepadBackend{}
	deps := testDeps()
	deps.Room = room
	deps.Notepad = notepad
	client := &fakeClientRPC{result: ToolResult{OutputJSON: `{"ok":true}`}}
	exec := NewExecutor(ExecutorOptions{Registry: BuildRoomToolRegistry(fullFeatures(), deps), Client: client})

	res := exec.Execute(context.Background(), ToolCall{
		CallID:    "call-1",
		RoomID:    "room-1",
		SessionID: "s-1",
		ToolName:  ToolNotepadWrite,
		ArgsJSON:  `{"markdown":"- item"}`,
	})
	if !res.IsError {
		t.Fatal("notepad_write must fail when the lock cannot be set")
	}
	if !strings.Contains(res.OutputJSON, "room not found") {
		t.Fatalf("the model must be told why: %s", res.OutputJSON)
	}
	if client.calls != 0 {
		t.Fatalf("the browser must not be called: %+v", client)
	}
	if notepad.calls != 0 {
		t.Fatalf("the pad must not be opened before the lock: %+v", notepad)
	}
}

// Reading the pad never locks it: the participant keeps writing while the agent
// reviews the note.
func TestNotepadReadNeverLocks(t *testing.T) {
	order := &lockOrder{}
	room := &fakeRoom{}
	notepad := &fakeNotepadBackend{}
	deps := testDeps()
	deps.Room = orderedRoom{fakeRoom: room, order: order}
	deps.Notepad = orderedNotepad{fakeNotepadBackend: notepad, order: order}
	client := &orderedClient{order: order}
	exec := NewExecutor(ExecutorOptions{Registry: BuildRoomToolRegistry(fullFeatures(), deps), Client: client})

	res := exec.Execute(context.Background(), ToolCall{
		CallID:    "call-1",
		RoomID:    "room-1",
		SessionID: "s-1",
		ToolName:  ToolNotepadRead,
		ArgsJSON:  `{}`,
	})
	if res.IsError {
		t.Fatalf("notepad_read failed: %s", res.OutputJSON)
	}
	if got, want := fmt.Sprint(order.events), "[dispatch]"; got != want {
		t.Fatalf("notepad_read steps = %s, want %s", got, want)
	}
	if room.lockCalls != 0 {
		t.Fatalf("notepad_read must not touch the lock settings: %+v", room)
	}
}
