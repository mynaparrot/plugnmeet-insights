package openai

import (
	"encoding/json"
	"strings"
	"testing"

	sdk "github.com/openai/openai-go/v3"

	"github.com/mynaparrot/plugnmeet-insights"
)

// TestResolveTextModel covers the chat and summarize calls: the requested model
// wins, then the service option, then the built-in default.
func TestResolveTextModel(t *testing.T) {
	tests := []struct {
		name    string
		model   string
		service *insights.ServiceConfig
		want    string
	}{
		{name: "unset uses the built-in default", want: string(sdk.ChatModelGPT5_4Mini)},
		{name: "blank uses the built-in default", model: "   ", want: string(sdk.ChatModelGPT5_4Mini)},
		{name: "the default keyword uses the built-in default", model: "default", want: string(sdk.ChatModelGPT5_4Mini)},
		{name: "a mixed case default keyword uses the built-in default", model: " DeFaUlT ", want: string(sdk.ChatModelGPT5_4Mini)},
		{name: "keeps an explicit model and trims it", model: " gpt-5.4 ", want: "gpt-5.4"},
		{
			name:    "falls back to the service option",
			service: &insights.ServiceConfig{Options: map[string]interface{}{"summarize_model": " gpt-5.4-mini "}},
			want:    "gpt-5.4-mini",
		},
		{
			name:    "a default keyword in the service option uses the built-in default",
			service: &insights.ServiceConfig{Options: map[string]interface{}{"summarize_model": " DEFAULT "}},
			want:    string(sdk.ChatModelGPT5_4Mini),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := resolveTextModel(tt.service, tt.model, "summarize_model", string(sdk.ChatModelGPT5_4Mini)); got != tt.want {
				t.Errorf("resolveTextModel() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestBuildChatTools(t *testing.T) {
	params := buildChatTools([]*insights.MCPToolSpec{
		{
			Name:        "draft_quiz",
			Description: "Preview a quiz in the chat.",
			InputSchema: map[string]any{"type": "object", "properties": map[string]any{}},
		},
		nil,
		{Name: ""},
	})

	if len(params) != 1 {
		t.Fatalf("tools = %d, want the single named tool", len(params))
	}
	function := params[0].GetFunction()
	if function == nil || function.Name != "draft_quiz" {
		t.Fatalf("function = %+v, want draft_quiz", function)
	}
	if got := function.Description.Value; got != "Preview a quiz in the chat." {
		t.Errorf("description = %q", got)
	}

	raw, err := json.Marshal(params[0])
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	for _, want := range []string{`"type":"function"`, `"function"`, `"parameters"`, `"draft_quiz"`} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("serialized tool %s misses %s", raw, want)
		}
	}
}

func TestBuildChatToolsWithoutSpecs(t *testing.T) {
	if got := buildChatTools(nil); len(got) != 0 {
		t.Errorf("tools = %d, want none", len(got))
	}
}

func TestAssistantToolCallMessage(t *testing.T) {
	message := assistantToolCallMessage("let me check", []*streamedToolCall{
		{id: "call-1", name: "notepad_read", arguments: `{"mode":"full"}`},
	})

	raw, err := json.Marshal(message)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	for _, want := range []string{
		`"role":"assistant"`,
		`"content":"let me check"`,
		`"tool_calls":[{"id":"call-1"`,
		`"name":"notepad_read"`,
		`"arguments":"{\"mode\":\"full\"}"`,
	} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("assistant message %s misses %s", raw, want)
		}
	}
}

func TestAssistantToolCallMessageWithoutContent(t *testing.T) {
	message := assistantToolCallMessage("", []*streamedToolCall{{id: "call-1", name: "poll_close"}})

	raw, err := json.Marshal(message)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if strings.Contains(string(raw), `"content"`) {
		t.Errorf("an empty content must be omitted, got %s", raw)
	}
}
