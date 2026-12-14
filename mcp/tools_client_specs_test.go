package mcp

import (
	"context"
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

	// The model reads the prose, so the gap rule is explained where the layout is
	// offered. Unlike the shared layout/anchor/size prose, which is stated once in
	// the system instruction and only pointed at here, the between rule has one
	// wording per tool and stays next to the enum that offers it.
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
