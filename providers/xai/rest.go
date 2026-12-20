package xai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	sdk "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

// normalizeRESTErrorResponse rewrites xAI's string-valued error payloads
// into the object shape the SDK decodes, so non-2xx responses keep their
// status and provider message instead of failing with an unmarshal error.
func normalizeRESTErrorResponse(req *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	resp, err := next(req)
	if err != nil || resp == nil || resp.StatusCode < http.StatusBadRequest || resp.Body == nil {
		return resp, err
	}

	contents, readErr := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	resp.Body = io.NopCloser(bytes.NewReader(contents))
	if readErr != nil {
		return resp, nil
	}

	var payload struct {
		Code  string          `json:"code"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(contents, &payload); err != nil || len(payload.Error) == 0 || payload.Error[0] != '"' {
		return resp, nil
	}
	var message string
	if err := json.Unmarshal(payload.Error, &message); err != nil {
		return resp, nil
	}

	errorObject := map[string]any{"message": message, "type": "error"}
	if code := strings.TrimSpace(payload.Code); code != "" {
		errorObject["code"] = code
		errorObject["type"] = code
	}
	normalized, err := json.Marshal(map[string]any{"error": errorObject})
	if err != nil {
		return resp, nil
	}

	resp.Body = io.NopCloser(bytes.NewReader(normalized))
	resp.ContentLength = int64(len(normalized))
	if resp.Header != nil {
		resp.Header.Set("Content-Length", strconv.Itoa(len(normalized)))
	}
	return resp, nil
}

const (
	speechEvalAudioFormat = "wav"
)

var (
	_ insights.SpeechEvaluatorProvider = (*XAIProvider)(nil)
	_ insights.ImageTextProvider       = (*XAIProvider)(nil)
)

// restBaseURL resolves the REST base URL from the account's endpoint option.
// A realtime WebSocket endpoint maps to its HTTP(S) base and a /realtime suffix
// is stripped, so one endpoint serves both APIs. Without a usable endpoint the
// documented REST base URL is used.
func restBaseURL(account *insights.ProviderAccount) string {
	if account == nil {
		return DefaultRESTBaseURL
	}
	u, err := url.Parse(strings.TrimSpace(account.GetOptionsString("endpoint", "")))
	if err != nil || u.Host == "" {
		return DefaultRESTBaseURL
	}
	switch strings.ToLower(u.Scheme) {
	case "http", "ws":
		u.Scheme = "http"
	case "https", "wss":
		u.Scheme = "https"
	default:
		return DefaultRESTBaseURL
	}
	if path := strings.TrimSuffix(u.Path, "/"); strings.HasSuffix(path, "/realtime") {
		u.Path = strings.TrimSuffix(path, "/realtime")
	}
	return strings.TrimSuffix(u.String(), "/")
}

// ResolveSummarizeModel resolves the summarization model of a service: the
// summarize_model option, else the default auxiliary model.
func ResolveSummarizeModel(service *insights.ServiceConfig) string {
	if service != nil {
		if model := insights.ResolveOptionDefault(service.GetOptionsString("summarize_model", ""), ""); model != "" {
			return model
		}
	}
	return DefaultAuxModel
}

// resolveSummarizeModel resolves the summarization model: the explicit
// request, then the service option, else the default auxiliary model.
func resolveSummarizeModel(service *insights.ServiceConfig, requested string) string {
	if model := insights.ResolveOptionDefault(requested, ""); model != "" {
		return model
	}
	return ResolveSummarizeModel(service)
}

// ResolveSpeechEvalModel resolves the examiner model of a service: the
// speech_eval_model option, else the default auxiliary model.
func ResolveSpeechEvalModel(service *insights.ServiceConfig) string {
	if service != nil {
		if model := insights.ResolveOptionDefault(service.GetOptionsString("speech_eval_model", ""), ""); model != "" {
			return model
		}
	}
	return DefaultAuxModel
}

func resolveSpeechEvalModel(service *insights.ServiceConfig) (string, error) {
	if insights.SpeechEvalDisabled(service) {
		return "", fmt.Errorf("speech evaluation is disabled by the speech_eval_model option")
	}
	return ResolveSpeechEvalModel(service), nil
}

// ResolveVisionModel resolves the image model of a service: the vision_model
// option, then the summarize model it falls back to, else the default auxiliary
// model.
func ResolveVisionModel(service *insights.ServiceConfig) string {
	if service != nil {
		if model := insights.ResolveOptionDefault(service.GetOptionsString("vision_model", ""), ""); model != "" && !strings.EqualFold(model, "none") {
			return model
		}
		if model := insights.ResolveOptionDefault(service.GetOptionsString("summarize_model", ""), ""); model != "" {
			return model
		}
	}
	return DefaultAuxModel
}

func resolveVisionModel(service *insights.ServiceConfig) (string, error) {
	if insights.VisionDisabled(service) {
		return "", fmt.Errorf("image reading is disabled by the vision_model option")
	}
	return ResolveVisionModel(service), nil
}

// AIChatTextSummarize summarizes a conversation history through the xAI REST API.
func (p *XAIProvider) AIChatTextSummarize(ctx context.Context, summarizeModel string, history []*plugnmeet.InsightsAITextChatContent) (string, uint32, uint32, error) {
	model := resolveSummarizeModel(p.service, summarizeModel)

	messages := toChatMessageParams(history)
	// A history with its own SYSTEM instruction already says how to summarize;
	// the default one would only contradict it.
	if insights.NeedsDefaultSummarizePrompt(history) {
		messages = append(messages, sdk.UserMessage(
			"Summarize the preceding conversation in a concise paragraph.",
		))
	}

	resp, err := p.restClient.Chat.Completions.New(ctx, sdk.ChatCompletionNewParams{
		Model:    model,
		Messages: messages,
	})
	if err != nil {
		return "", 0, 0, fmt.Errorf("failed to execute summarize request: %w", err)
	}

	if len(resp.Choices) == 0 {
		return "", 0, 0, fmt.Errorf("no summary content found in response")
	}

	return resp.Choices[0].Message.Content, clampTokens(resp.Usage.PromptTokens), clampTokens(resp.Usage.CompletionTokens), nil
}

// EvaluateSpeech judges one participant utterance with the audio model.
func (p *XAIProvider) EvaluateSpeech(ctx context.Context, req insights.SpeechEvalRequest) (string, insights.SpeechEvalUsage, error) {
	model, err := resolveSpeechEvalModel(p.service)
	if err != nil {
		return "", insights.SpeechEvalUsage{}, err
	}
	if len(req.WAVAudio) == 0 {
		return "", insights.SpeechEvalUsage{}, fmt.Errorf("the audio is empty")
	}

	systemPrompt, userPrompt := insights.BuildSpeechEvalPrompt(req.Language, req.ExpectedText)
	resp, err := p.restClient.Chat.Completions.New(ctx, sdk.ChatCompletionNewParams{
		Model: sdk.ChatModel(model),
		// The verdict is JSON text, so asking for audio back would only add
		// latency, and a low temperature keeps the judgement stable.
		Modalities:  []string{"text"},
		Temperature: sdk.Float(0.1),
		Messages: []sdk.ChatCompletionMessageParamUnion{
			sdk.SystemMessage(systemPrompt),
			sdk.UserMessage([]sdk.ChatCompletionContentPartUnionParam{
				sdk.TextContentPart(userPrompt),
				sdk.InputAudioContentPart(sdk.ChatCompletionContentPartInputAudioInputAudioParam{
					Data:   base64.StdEncoding.EncodeToString(req.WAVAudio),
					Format: speechEvalAudioFormat,
				}),
			}),
		},
	})
	if err != nil {
		return "", insights.SpeechEvalUsage{}, fmt.Errorf("failed to execute speech evaluation request: %w", err)
	}
	// The provider bills the request even when the answer is unusable, so the
	// usage is reported on the error paths too.
	usage := speechEvalUsage(resp)
	if len(resp.Choices) == 0 {
		return "", usage, fmt.Errorf("no speech evaluation content found in response")
	}

	content := strings.TrimSpace(resp.Choices[0].Message.Content)
	if content == "" {
		return "", usage, fmt.Errorf("the speech evaluation returned no verdict")
	}

	return content, usage, nil
}

// TranscribeImage reads one image with the vision model.
func (p *XAIProvider) TranscribeImage(ctx context.Context, image []byte, mimeType string) (string, uint32, uint32, error) {
	model, err := resolveVisionModel(p.service)
	if err != nil {
		return "", 0, 0, err
	}
	if len(image) == 0 {
		return "", 0, 0, fmt.Errorf("the image is empty")
	}

	resp, err := p.restClient.Chat.Completions.New(ctx, sdk.ChatCompletionNewParams{
		Model: sdk.ChatModel(model),
		Messages: []sdk.ChatCompletionMessageParamUnion{
			sdk.UserMessage([]sdk.ChatCompletionContentPartUnionParam{
				sdk.TextContentPart(insights.VisionTranscriptionInstruction),
				sdk.ImageContentPart(sdk.ChatCompletionContentPartImageImageURLParam{
					URL: knowledgeImageDataURI(mimeType, image),
				}),
			}),
		},
	})
	if err != nil {
		return "", 0, 0, fmt.Errorf("failed to execute image transcription request: %w", err)
	}
	// The provider bills the request even when the answer is unusable, so the
	// tokens are reported on the error paths too.
	promptTokens, completionTokens := clampTokens(resp.Usage.PromptTokens), clampTokens(resp.Usage.CompletionTokens)
	if len(resp.Choices) == 0 {
		return "", promptTokens, completionTokens, fmt.Errorf("no image transcription content found in response")
	}

	return strings.TrimSpace(resp.Choices[0].Message.Content), promptTokens, completionTokens, nil
}

func toChatMessageParams(history []*plugnmeet.InsightsAITextChatContent) []sdk.ChatCompletionMessageParamUnion {
	messages := make([]sdk.ChatCompletionMessageParamUnion, 0, len(history))

	for _, item := range history {
		if item == nil || item.Text == "" {
			continue
		}

		switch item.Role {
		case plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_SYSTEM:
			messages = append(messages, sdk.SystemMessage(item.Text))

		case plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_USER:
			messages = append(messages, sdk.UserMessage(item.Text))

		case plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_MODEL:
			messages = append(messages, sdk.AssistantMessage(item.Text))

		case plugnmeet.InsightsAITextChatRole_INSIGHTS_AI_TEXT_CHAT_ROLE_UNSPECIFIED:
			// Ignore unspecified messages.
			continue

		default:
			// Safe fallback.
			messages = append(messages, sdk.UserMessage(item.Text))
		}
	}

	return messages
}

// speechEvalUsage reads the reported usage, keeping the audio and cache split so
// the call is priced at its own rates.
func speechEvalUsage(resp *sdk.ChatCompletion) insights.SpeechEvalUsage {
	if resp == nil {
		return insights.SpeechEvalUsage{}
	}

	prompt := clampTokens(resp.Usage.PromptTokens)
	audio := clampTokens(resp.Usage.PromptTokensDetails.AudioTokens)
	cached := clampTokens(resp.Usage.PromptTokensDetails.CachedTokens)

	// The system and text prompts precede the audio part, so only the cached
	// tokens past that text prefix are cached audio.
	var textPrompt uint32
	if prompt > audio {
		textPrompt = prompt - audio
	}
	var cachedAudio uint32
	if cached > textPrompt {
		cachedAudio = min(audio, cached-textPrompt)
	}

	return insights.SpeechEvalUsage{
		PromptTokens:             prompt,
		AudioPromptTokens:        audio,
		CachedPromptTokens:       cached,
		CachedAudioPromptTokens:  cachedAudio,
		CacheWritePromptTokens:   clampTokens(resp.Usage.PromptTokensDetails.CacheWriteTokens),
		CompletionTokens:         clampTokens(resp.Usage.CompletionTokens),
		ThinkingCompletionTokens: clampTokens(resp.Usage.CompletionTokensDetails.ReasoningTokens),
	}
}

func clampTokens(v int64) uint32 {
	if v <= 0 {
		return 0
	}
	return uint32(v)
}

// knowledgeImageDataURI inlines the image so no upload is needed.
func knowledgeImageDataURI(mimeType string, image []byte) string {
	if mimeType = strings.TrimSpace(mimeType); mimeType == "" {
		mimeType = "image/png"
	}

	return "data:" + mimeType + ";base64," + base64.StdEncoding.EncodeToString(image)
}
