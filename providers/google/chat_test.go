package google

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
)

// newChatTestProvider points a provider at a stub answering with text, and
// fails the test when the request names another model than wantModel.
func newChatTestProvider(t *testing.T, wantModel, answer string) *GoogleProvider {
	t.Helper()

	encoded, _ := json.Marshal(answer)
	generated := `{"candidates":[{"content":{"role":"model","parts":[{"text":` + string(encoded) +
		`}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.Path, "/models/"+wantModel+":") {
			t.Errorf("request path = %q, want the model %q", r.URL.Path, wantModel)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if strings.HasSuffix(r.URL.Path, ":streamGenerateContent") {
			_, _ = w.Write([]byte("data: " + generated + "\r\n\r\n"))
			return
		}
		_, _ = w.Write([]byte(generated))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(),
		&insights.ProviderAccount{
			Credentials: insights.CredentialsConfig{APIKey: "test-key"},
			Options:     map[string]interface{}{"endpoint": server.URL},
		},
		&insights.ServiceConfig{},
		logrus.New().WithField("test", "google-chat"))
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	return provider.(*GoogleProvider)
}

// TestAIChatModelSelection covers the chat, chat with tools and summarize entry
// points, which all resolve the model before the request.
func TestAIChatModelSelection(t *testing.T) {
	tests := []struct {
		name      string
		model     string
		wantModel string
	}{
		{name: "unset uses the built-in chat model", wantModel: DefaultChatModel},
		{name: "blank uses the built-in chat model", model: "   ", wantModel: DefaultChatModel},
		{name: "the default keyword uses the built-in chat model", model: "default", wantModel: DefaultChatModel},
		{name: "a mixed case default keyword uses the built-in chat model", model: " DeFaUlT ", wantModel: DefaultChatModel},
		{name: "keeps an explicit model and trims it", model: " gemini-custom-chat ", wantModel: "gemini-custom-chat"},
	}

	history := []*plugnmeet.InsightsAITextChatContent{{
		Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
		Text: "what is a fraction?",
	}}

	for _, tt := range tests {
		t.Run("chat "+tt.name, func(t *testing.T) {
			provider := newChatTestProvider(t, tt.wantModel, "a part of a whole")

			stream, err := provider.AITextChatStream(context.Background(), tt.model, history)
			if err != nil {
				t.Fatalf("AITextChatStream() error = %v", err)
			}
			if got := readChatText(t, stream); got != "a part of a whole" {
				t.Errorf("stream text = %q, want the model answer", got)
			}
		})

		t.Run("chat with tools "+tt.name, func(t *testing.T) {
			provider := newChatTestProvider(t, tt.wantModel, "a part of a whole")

			stream, err := provider.AITextChatStreamWithTools(context.Background(), tt.model, history, nil)
			if err != nil {
				t.Fatalf("AITextChatStreamWithTools() error = %v", err)
			}
			if got := readChatText(t, stream); got != "a part of a whole" {
				t.Errorf("stream text = %q, want the model answer", got)
			}
		})

		t.Run("summarize "+tt.name, func(t *testing.T) {
			provider := newChatTestProvider(t, tt.wantModel, "the lesson covered fractions")

			text, promptTokens, completionTokens, err := provider.AIChatTextSummarize(context.Background(), tt.model, history)
			if err != nil {
				t.Fatalf("AIChatTextSummarize() error = %v", err)
			}
			if text != "the lesson covered fractions" {
				t.Errorf("summary = %q, want the model answer", text)
			}
			if promptTokens != 1 || completionTokens != 2 {
				t.Errorf("tokens = (%d, %d), want (1, 2)", promptTokens, completionTokens)
			}
		})
	}

	if DefaultChatModel != "gemini-3.8-flash" {
		t.Fatalf("default chat model = %q, want gemini-3.8-flash", DefaultChatModel)
	}
}

// readChatText collects the streamed text of one chat turn.
func readChatText(t *testing.T, stream <-chan *plugnmeet.InsightsAITextChatStreamResult) string {
	t.Helper()

	var text strings.Builder
	deadline := time.After(5 * time.Second)
	for {
		select {
		case result, ok := <-stream:
			if !ok {
				return text.String()
			}
			if result == nil {
				continue
			}
			text.WriteString(result.Text)
			if result.IsLastChunk {
				return text.String()
			}
		case <-deadline:
			t.Fatal("timed out waiting for the chat stream")
		}
	}
}

// Every chunk of a round repeats the cumulative usage of that round, so a tool
// turn must book the last report of each round exactly once. The stub answers the
// first round with a function call and the second one with the final text.
func TestChatWithToolsCountsEachRoundUsageOnce(t *testing.T) {
	var requests int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")

		if requests == 1 {
			_, _ = w.Write([]byte("data: " + `{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"lookup","args":{"topic":"fractions"}}}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2,"totalTokenCount":12}}` + "\r\n\r\n"))
			_, _ = w.Write([]byte("data: " + `{"candidates":[],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15}}` + "\r\n\r\n"))
			return
		}
		if !strings.Contains(string(body), "functionResponse") {
			t.Errorf("the second round carries no function response: %s", body)
		}
		_, _ = w.Write([]byte("data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"a part of a whole"}]}}],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":3,"totalTokenCount":23}}` + "\r\n\r\n"))
		_, _ = w.Write([]byte("data: " + `{"candidates":[],"usageMetadata":{"promptTokenCount":20,"candidatesTokenCount":3,"totalTokenCount":23}}` + "\r\n\r\n"))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(),
		&insights.ProviderAccount{
			Credentials: insights.CredentialsConfig{APIKey: "test-key"},
			Options:     map[string]interface{}{"endpoint": server.URL},
		},
		&insights.ServiceConfig{},
		logrus.New().WithField("test", "google-chat"))
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	tools := &insights.AITextChatToolRunner{
		Tools: []*insights.MCPToolSpec{{
			Name:        "lookup",
			Description: "look something up",
			InputSchema: map[string]any{"type": "object"},
		}},
		Execute: func(_ context.Context, _, _ string, _ string) (string, bool) {
			return `{"result":"3/4"}`, false
		},
	}
	history := []*plugnmeet.InsightsAITextChatContent{{
		Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
		Text: "what is a fraction?",
	}}

	stream, err := provider.(*GoogleProvider).AITextChatStreamWithTools(context.Background(), "", history, tools)
	if err != nil {
		t.Fatalf("AITextChatStreamWithTools() error = %v", err)
	}

	var text strings.Builder
	var last *plugnmeet.InsightsAITextChatStreamResult
	for result := range stream {
		text.WriteString(result.GetText())
		if result.GetIsLastChunk() {
			last = result
		}
	}
	if got := text.String(); got != "a part of a whole" {
		t.Errorf("stream text = %q, want the model answer", got)
	}
	if last == nil {
		t.Fatal("the stream carries no last chunk")
	}

	// The last report of both rounds, added once each: 10+20 prompt, 5+3 completion.
	if last.GetPromptTokens() != 30 || last.GetCompletionTokens() != 8 || last.GetTotalTokens() != 38 {
		t.Errorf("tokens = (%d, %d, %d), want (30, 8, 38)", last.GetPromptTokens(), last.GetCompletionTokens(), last.GetTotalTokens())
	}
	if requests != 2 {
		t.Errorf("rounds = %d, want 2", requests)
	}
}

// Gemini bills the thinking tokens as output, so a chat turn must report them as
// completion tokens beside the candidates, in both chat streams.
func TestChatStreamsCountThinkingTokensAsOutput(t *testing.T) {
	const usage = `"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":4,"thoughtsTokenCount":6,"totalTokenCount":20}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: " + `{"candidates":[{"content":{"role":"model","parts":[{"text":"a part of a whole"}]}}],` + usage + `}` + "\r\n\r\n"))
	}))
	t.Cleanup(server.Close)

	history := []*plugnmeet.InsightsAITextChatContent{{
		Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
		Text: "what is a fraction?",
	}}

	streams := map[string]func(*GoogleProvider) (<-chan *plugnmeet.InsightsAITextChatStreamResult, error){
		"chat": func(p *GoogleProvider) (<-chan *plugnmeet.InsightsAITextChatStreamResult, error) {
			return p.AITextChatStream(context.Background(), "", history)
		},
		"chat with tools": func(p *GoogleProvider) (<-chan *plugnmeet.InsightsAITextChatStreamResult, error) {
			return p.AITextChatStreamWithTools(context.Background(), "", history, nil)
		},
	}

	for name, open := range streams {
		t.Run(name, func(t *testing.T) {
			provider, err := NewProvider(context.Background(), testProviderAccount("test-key", map[string]interface{}{"endpoint": server.URL}),
				&insights.ServiceConfig{}, logrus.New().WithField("test", "google-chat"))
			if err != nil {
				t.Fatalf("NewProvider() error = %v", err)
			}

			stream, err := open(provider.(*GoogleProvider))
			if err != nil {
				t.Fatalf("stream error = %v", err)
			}

			var last *plugnmeet.InsightsAITextChatStreamResult
			for result := range stream {
				if result.GetIsLastChunk() {
					last = result
				}
			}
			if last == nil {
				t.Fatal("the stream carries no last chunk")
			}
			if last.GetPromptTokens() != 10 || last.GetCompletionTokens() != 10 || last.GetTotalTokens() != 20 {
				t.Errorf("tokens = (%d, %d, %d), want (10, 10, 20)", last.GetPromptTokens(), last.GetCompletionTokens(), last.GetTotalTokens())
			}
		})
	}
}

// The conversation summarize is not streamed, so it adds the thinking tokens to
// the candidates on its own.
func TestSummarizeCountsThinkingTokensAsOutput(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"the lesson covered fractions"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":30,"candidatesTokenCount":8,"thoughtsTokenCount":12,"totalTokenCount":50}}`))
	}))
	t.Cleanup(server.Close)

	provider, err := NewProvider(context.Background(), testProviderAccount("test-key", map[string]interface{}{"endpoint": server.URL}),
		&insights.ServiceConfig{}, logrus.New().WithField("test", "google-chat"))
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	history := []*plugnmeet.InsightsAITextChatContent{{
		Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
		Text: "what is a fraction?",
	}}
	text, promptTokens, completionTokens, err := provider.AIChatTextSummarize(context.Background(), "", history)
	if err != nil {
		t.Fatalf("AIChatTextSummarize() error = %v", err)
	}
	if text != "the lesson covered fractions" {
		t.Errorf("summary = %q, want the model answer", text)
	}
	if promptTokens != 30 || completionTokens != 20 {
		t.Errorf("tokens = (%d, %d), want the reported (30, 20)", promptTokens, completionTokens)
	}
}

func TestFunctionArgsJSON(t *testing.T) {
	if got := functionArgsJSON(nil); got != "{}" {
		t.Errorf("functionArgsJSON(nil) = %q, want {}", got)
	}

	got := functionArgsJSON(map[string]any{"topic": "fractions", "count": 3})
	var decoded map[string]any
	if err := json.Unmarshal([]byte(got), &decoded); err != nil {
		t.Fatalf("functionArgsJSON returned invalid JSON %q: %v", got, err)
	}
	if decoded["topic"] != "fractions" || decoded["count"] != float64(3) {
		t.Errorf("functionArgsJSON = %q, want the model's arguments", got)
	}
}

// TestSummarizeKeepsTheCallerInstruction locks in that the default summarize
// demand only reaches a bare conversation: a caller that writes its own SYSTEM
// instruction must not get a contradicting prompt.
func TestSummarizeKeepsTheCallerInstruction(t *testing.T) {
	tests := []struct {
		name    string
		history []*plugnmeet.InsightsAITextChatContent
		want    bool
	}{
		{
			name: "a bare conversation gets the default demand",
			history: []*plugnmeet.InsightsAITextChatContent{{
				Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
				Text: "what is a fraction?",
			}},
			want: true,
		},
		{
			name: "a running summary is context, not an instruction",
			history: []*plugnmeet.InsightsAITextChatContent{
				{
					Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_SYSTEM,
					Text: "This is the running summary of the session so far: halves.",
				},
				{
					Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
					Text: "what is a fraction?",
				},
			},
			want: true,
		},
		{
			name: "an explicit instruction wins",
			history: []*plugnmeet.InsightsAITextChatContent{
				{
					Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_SYSTEM,
					Text: "Reply with one JSON object only: evaluation, continuation, narrative_summary.",
				},
				{
					Role: plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER,
					Text: "what is a fraction?",
				},
			},
			want: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body string
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, err := io.ReadAll(r.Body)
				if err != nil {
					t.Errorf("read request: %v", err)
				}
				body = string(raw)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"candidates":[{"content":{"role":"model","parts":[{"text":"the lesson covered fractions"}]},` +
					`"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2,"totalTokenCount":3}}`))
			}))
			t.Cleanup(server.Close)

			provider, err := NewProvider(context.Background(),
				testProviderAccount("test-key", map[string]interface{}{"endpoint": server.URL}),
				&insights.ServiceConfig{}, logrus.New().WithField("test", "google-summarize"))
			if err != nil {
				t.Fatalf("NewProvider() error = %v", err)
			}

			text, _, _, err := provider.AIChatTextSummarize(context.Background(), "", tt.history)
			if err != nil {
				t.Fatalf("AIChatTextSummarize() error = %v", err)
			}
			if text != "the lesson covered fractions" {
				t.Errorf("summary = %q, want the model answer", text)
			}

			got := strings.Contains(body, "Summarize the following conversation in a concise paragraph.")
			if got != tt.want {
				t.Errorf("default prompt present = %v, want %v (body %s)", got, tt.want, body)
			}
		})
	}
}
