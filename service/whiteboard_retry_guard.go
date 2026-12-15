package insightsservice

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/mynaparrot/plugnmeet-insights/mcp"
)

// whiteboardFailureCap is how many real client failures one kind of whiteboard
// mutation may produce within a participant turn. Further equivalent attempts
// are refused locally instead of being sent to the browser again.
const whiteboardFailureCap = 2

// whiteboardMutationTools are the client-delegated whiteboard tools that change
// the board. whiteboard_capture_snapshot only reads the board and
// whiteboard_laser_point only points at it, so neither is ever guarded.
var whiteboardMutationTools = map[string]bool{
	mcp.ToolWhiteboardWriteContent:    true,
	mcp.ToolWhiteboardDrawShapes:      true,
	mcp.ToolWhiteboardDrawGraph:       true,
	mcp.ToolWhiteboardDrawChart:       true,
	mcp.ToolWhiteboardDrawFreehandSVG: true,
	mcp.ToolWhiteboardDrawDiagram:     true,
	mcp.ToolWhiteboardMoveElements:    true,
	mcp.ToolWhiteboardManageBoard:     true,
}

// whiteboardIntentArgs are the arguments that decide what a mutation does to the
// board: the operation (action), where it places it (layout) and which way it
// moves (direction). Element and group ids, text and the rest of the content
// never make two calls different requests, so alternating ids under one layout
// stay one kind.
var whiteboardIntentArgs = map[string]bool{
	"action":    true,
	"direction": true,
	"layout":    true,
}

// whiteboardRetryGuard bounds a whiteboard mutation that keeps failing in the
// browser: the same intent is sent at most whiteboardFailureCap times before it
// is refused locally with a terminal, model-readable error. It is scoped to one
// participant turn, so a new participant utterance or a successful whiteboard
// mutation starts the budget over. The zero value is ready to use and it is safe
// for concurrent use.
type whiteboardRetryGuard struct {
	mu       sync.Mutex
	failures map[string]int
}

// whiteboardMutationKey returns the intent of a whiteboard mutation call: the
// tool plus the arguments that decide what it changes. ok is false for every tool
// that does not mutate the board.
func whiteboardMutationKey(toolName, argsJSON string) (key string, ok bool) {
	if !whiteboardMutationTools[toolName] {
		return "", false
	}
	parts := whiteboardIntentValues(argsJSON)
	sort.Strings(parts)
	return toolName + "|" + strings.Join(parts, ","), true
}

// whiteboardIntentValues collects the intent arguments of a call, at any depth,
// so a per-shape layout counts the same way as the call's own. An unparsable
// payload is its own kind, so a stuck repeat is still bounded.
func whiteboardIntentValues(argsJSON string) []string {
	trimmed := strings.TrimSpace(argsJSON)
	if trimmed == "" {
		return nil
	}
	var parsed any
	if err := json.Unmarshal([]byte(trimmed), &parsed); err != nil {
		return []string{"raw:" + trimmed}
	}
	var values []string
	collectWhiteboardIntentValues(parsed, &values)
	return values
}

func collectWhiteboardIntentValues(value any, values *[]string) {
	switch typed := value.(type) {
	case []any:
		for _, item := range typed {
			collectWhiteboardIntentValues(item, values)
		}
	case map[string]any:
		for key, item := range typed {
			if text, isText := item.(string); isText && whiteboardIntentArgs[key] {
				if text = strings.Join(strings.Fields(text), " "); text != "" {
					*values = append(*values, key+"="+text)
				}
				continue
			}
			collectWhiteboardIntentValues(item, values)
		}
	}
}

// blocked reports whether this kind already used its failure budget in the
// current participant turn, together with the terminal result the model receives
// instead of the call.
func (g *whiteboardRetryGuard) blocked(call mcp.ToolCall, key string) (mcp.ToolResult, bool) {
	g.mu.Lock()
	failures := g.failures[key]
	g.mu.Unlock()
	if failures < whiteboardFailureCap {
		return mcp.ToolResult{}, false
	}
	return blockedWhiteboardResult(call, failures), true
}

// recordResult counts a real client failure for key. A whiteboard mutation that
// succeeded clears every count, because the surface is answering again.
func (g *whiteboardRetryGuard) recordResult(key string, res mcp.ToolResult) {
	if key == "" {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if !res.IsError {
		g.failures = nil
		return
	}
	if !res.ClientFailure {
		// The call never reached the browser, so it is no evidence that the
		// drawing itself fails and must not spend the retry budget.
		return
	}
	if g.failures == nil {
		g.failures = make(map[string]int)
	}
	g.failures[key]++
}

// reset forgets every failure count, so a new participant turn starts over.
func (g *whiteboardRetryGuard) reset() {
	g.mu.Lock()
	g.failures = nil
	g.mu.Unlock()
}

// blockedWhiteboardResult is the terminal, model-readable error of a call that
// already failed whiteboardFailureCap times in this turn.
func blockedWhiteboardResult(call mcp.ToolCall, failures int) mcp.ToolResult {
	message := fmt.Sprintf("%s was already sent to the whiteboard %d times in this turn and failed every time, "+
		"so this same call was not sent again. Do not repeat it: change the call (a different layout, "+
		"direction or action), use another whiteboard tool, or tell the participant what could not be drawn "+
		"and continue with them.", call.ToolName, failures)
	encoded, err := json.Marshal(map[string]any{
		"ok":    false,
		"error": message,
	})
	if err != nil {
		encoded = []byte(`{"ok":false,"error":"the whiteboard rejected this call repeatedly; do not repeat it"}`)
	}
	return mcp.ToolResult{
		CallID:     call.CallID,
		ToolName:   call.ToolName,
		OutputJSON: string(encoded),
		IsError:    true,
	}
}
