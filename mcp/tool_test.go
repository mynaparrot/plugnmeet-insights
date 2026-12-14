package mcp

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"

	"github.com/mynaparrot/plugnmeet-insights"
)

// The shared whiteboard and wait-time prose is stated once in the system
// instruction: the tool declarations only point at it. The instruction side is
// pinned by TestSharedProseIsStatedOnceInTheInstruction in the service package,
// which is the package that renders the instruction.

// declarationProse collects every model-facing description a tool declares.
func declarationProse(specs []*insights.MCPToolSpec) string {
	var b strings.Builder
	var walk func(props map[string]any)
	walk = func(props map[string]any) {
		keys := make([]string, 0, len(props))
		for k := range props {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			prop, _ := props[k].(map[string]any)
			if prop == nil {
				continue
			}
			if desc, ok := prop["description"].(string); ok {
				b.WriteString(desc + "\n")
			}
			if sub, ok := prop["properties"].(map[string]any); ok {
				walk(sub)
			}
			if items, ok := prop["items"].(map[string]any); ok {
				if desc, ok := items["description"].(string); ok {
					b.WriteString(desc + "\n")
				}
				if sub, ok := items["properties"].(map[string]any); ok {
					walk(sub)
				}
			}
		}
	}
	for _, spec := range specs {
		b.WriteString(spec.Description + "\n")
		props, _ := spec.InputSchema["properties"].(map[string]any)
		walk(props)
	}
	return b.String()
}

// sharedPromptProse is every block the instruction has to carry once.
func sharedPromptProse() []string {
	return append(WhiteboardPromptBlocks(), ExpectedUserWaitRule)
}

// TestToolProseReachesTheModelEnvelope pins every sentence the tool declarations
// carried before the shared blocks moved out of them (testdata keeps the
// pre-change capture). Moving wording is allowed; dropping a rule is not, so
// each sentence still has to be somewhere the model receives: a declaration or
// one of the shared instruction blocks.
func TestToolProseReachesTheModelEnvelope(t *testing.T) {
	raw, err := os.ReadFile("testdata/tool_prose_sentences.txt")
	if err != nil {
		t.Fatalf("the pre-change sentence capture must stay in the repo: %v", err)
	}
	specs := BuildRoomToolRegistry(fullFeatures(), testDeps()).Specs()
	envelope := declarationProse(specs) + strings.Join(sharedPromptProse(), "\n")

	checked := 0
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		checked++
		if !strings.Contains(envelope, line) {
			t.Errorf("the model no longer receives %q", line)
		}
	}
	if checked < 150 {
		t.Fatalf("only %d sentences in the capture, want the full inventory", checked)
	}
}

// The shared blocks are stated once, in the instruction: a declaration that
// carries a copy again is the duplicate this deduplication removed.
func TestDeclarationsDoNotRepeatTheSharedProse(t *testing.T) {
	prose := declarationProse(BuildRoomToolRegistry(fullFeatures(), testDeps()).Specs())
	for _, block := range sharedPromptProse() {
		if strings.Contains(prose, block) {
			t.Errorf("the declarations repeat shared prose instead of pointing at it: %.80q", block)
		}
	}
}

// Every argument whose rule moved has to keep pointing at it, otherwise the
// model reads a declaration with no rule at all.
func TestSharedProseIsPointedAtFromTheArguments(t *testing.T) {
	reg := BuildRoomToolRegistry(fullFeatures(), testDeps())
	pointers := map[string]string{
		"layout":                     whiteboardLayoutPointer,
		"anchor_element_id":          whiteboardAnchorPointer,
		"expected_user_wait_seconds": expectedUserWaitPointer,
	}
	for _, name := range []string{
		ToolWhiteboardWriteContent, ToolWhiteboardDrawGraph, ToolWhiteboardDrawChart,
		ToolWhiteboardDrawDiagram, ToolWhiteboardDrawFreehandSVG,
	} {
		tool, _ := reg.Get(name)
		props, _ := tool.Spec.InputSchema["properties"].(map[string]any)
		for key, want := range pointers {
			prop, _ := props[key].(map[string]any)
			if got, _ := prop["description"].(string); got != want {
				t.Errorf("%s.%s description = %q, want the pointer %q", name, key, got, want)
			}
		}
	}
	// Only the tools that documented x/y carry the pointer.
	for _, name := range []string{ToolWhiteboardWriteContent, ToolWhiteboardDrawGraph, ToolWhiteboardDrawChart} {
		tool, _ := reg.Get(name)
		props, _ := tool.Spec.InputSchema["properties"].(map[string]any)
		for _, key := range []string{"x", "y"} {
			prop, _ := props[key].(map[string]any)
			if got, _ := prop["description"].(string); got != whiteboardWriteXYPointer {
				t.Errorf("%s.%s description = %q, want the pointer %q", name, key, got, whiteboardWriteXYPointer)
			}
		}
	}

	shapes, _ := reg.Get(ToolWhiteboardDrawShapes)
	shapeProps, _ := shapes.Spec.InputSchema["properties"].(map[string]any)
	shapesProp, _ := shapeProps["shapes"].(map[string]any)
	items, _ := shapesProp["items"].(map[string]any)
	itemProps, _ := items["properties"].(map[string]any)
	for key, want := range map[string]string{
		"anchor_element_id": whiteboardAnchorPointer,
		"width":             whiteboardShapeSizePointer,
		"height":            whiteboardShapeSizePointer,
	} {
		prop, _ := itemProps[key].(map[string]any)
		if got, _ := prop["description"].(string); got != want {
			t.Errorf("whiteboard_draw_shapes.%s description = %q, want the pointer %q", key, got, want)
		}
	}
	layoutProp, _ := itemProps["layout"].(map[string]any)
	if got, _ := layoutProp["description"].(string); !strings.HasPrefix(got, whiteboardLayoutPointer) {
		t.Errorf("whiteboard_draw_shapes.layout must open with the shared pointer: %q", got)
	}
}

// Only prose may move: stripping the descriptions leaves every InputSchema
// byte-identical to the schemas the tools declared before the deduplication.
func TestInputSchemaStructureIsUnchanged(t *testing.T) {
	// sha256 (first 8 bytes) of each tool's canonical JSON with every
	// description removed, captured before the shared prose moved out.
	want := map[string]string{
		"close_poll":                   "a394882e19f9f473",
		"create_poll":                  "b6bd09822be218f2",
		"create_quiz":                  "f649303ca2dd2095",
		"fetch_external_knowledge":     "752c4c0b9e04fcf4",
		"get_poll_results":             "6ceab6b560e88c1f",
		"get_room_info":                "efddc7bd8bbcef73",
		"notepad_read":                 "efddc7bd8bbcef73",
		"notepad_write":                "0e807bc506845e8a",
		"publish_chat_message":         "7ad8446977e8e5b8",
		"record_learning_progress":     "f4153dacfce5aabf",
		"send_ai_chat_message":         "2cf001178563613a",
		"set_workspace_lock":           "76b8a04f5f623be6",
		"whiteboard_capture_snapshot":  "13a051bd4c0d6ce2",
		"whiteboard_draw_chart":        "860f40856d948cde",
		"whiteboard_draw_diagram":      "b74d1a7409f98915",
		"whiteboard_draw_freehand_svg": "8f8347f5888fc207",
		"whiteboard_draw_graph":        "ef25db2fa4ca2217",
		"whiteboard_draw_shapes":       "18cc9944bd6dd537",
		"whiteboard_laser_point":       "c8d5cd1085a8ecaf",
		"whiteboard_manage_board":      "1d8acdc83a5f9b03",
		"whiteboard_move_elements":     "6d10f4b566933e4f",
		"whiteboard_write_content":     "4eb2b58b8688beb6",
	}

	reg := BuildRoomToolRegistry(fullFeatures(), testDeps())
	if got := len(reg.Specs()); got != len(want) {
		t.Fatalf("tools = %d, want %d: the deduplication must not add or drop a tool", got, len(want))
	}
	for name, hash := range want {
		tool, ok := reg.Get(name)
		if !ok {
			t.Errorf("%s must stay registered", name)
			continue
		}
		blob, err := json.Marshal(stripDescriptions(tool.Spec.InputSchema))
		if err != nil {
			t.Fatalf("%s schema: %v", name, err)
		}
		sum := sha256.Sum256(blob)
		if got := hex.EncodeToString(sum[:8]); got != hash {
			t.Errorf("%s InputSchema structure changed: %s, want %s", name, got, hash)
		}
	}
}

func stripDescriptions(value any) any {
	switch v := value.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for key, sub := range v {
			if key == "description" {
				continue
			}
			out[key] = stripDescriptions(sub)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, sub := range v {
			out[i] = stripDescriptions(sub)
		}
		return out
	default:
		return value
	}
}

// The declarations travel with every Live generation, so their JSON size is
// budgeted: it was 47800 chars before the shared prose moved to the instruction.
func TestToolDeclarationCharBudget(t *testing.T) {
	blob, err := json.Marshal(BuildRoomToolRegistry(fullFeatures(), testDeps()).Specs())
	if err != nil {
		t.Fatal(err)
	}
	const budget = 39500
	if len(blob) > budget {
		t.Errorf("tool declarations = %d chars, budget %d: keep shared prose in the instruction", len(blob), budget)
	}
	if len(blob) < budget-3000 {
		t.Errorf("tool declarations = %d chars, far under the %d budget: update the budget instead of leaving it loose", len(blob), budget)
	}
	fmt.Printf("tool declarations: %d chars\n", len(blob))
}
