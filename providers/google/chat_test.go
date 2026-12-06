package google

import (
	"context"
	"encoding/json"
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
		{name: "unset uses the built-in chat model", wantModel: defaultChatModel},
		{name: "blank uses the built-in chat model", model: "   ", wantModel: defaultChatModel},
		{name: "the default keyword uses the built-in chat model", model: "default", wantModel: defaultChatModel},
		{name: "a mixed case default keyword uses the built-in chat model", model: " DeFaUlT ", wantModel: defaultChatModel},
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

	if defaultChatModel != "gemini-3.8-flash" {
		t.Fatalf("default chat model = %q, want gemini-3.8-flash", defaultChatModel)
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
