package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	sdk "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/shared"
	"github.com/openai/openai-go/v3/shared/constant"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
)

// DefaultTranslateModel is the text model translation runs when the service names none.
const DefaultTranslateModel = string(sdk.ChatModelGPT5_4Mini)

// ResolveTranslateModel resolves the text model of translation: the translate
// option, then the model of the service, else the built-in default.
func ResolveTranslateModel(service *insights.ServiceConfig) string {
	if service == nil {
		return DefaultTranslateModel
	}
	if model := insights.ResolveOptionDefault(service.GetOptionsString("translate_model", ""), ""); model != "" {
		return model
	}

	return insights.ResolveOptionDefault(service.GetOptionsString("model", ""), DefaultTranslateModel)
}

// translateText performs stateless translation using the OpenAI SDK and drops the usage.
func translateText(ctx context.Context, client sdk.Client, service *insights.ServiceConfig, text, sourceLang string, targetLangs []string) (*plugnmeet.InsightsTextTranslationResult, error) {
	result, _, err := translateTextWithUsage(ctx, client, service, text, sourceLang, targetLangs)
	return result, err
}

// translateTextWithUsage performs stateless translation using the OpenAI SDK and reports the tokens it spent.
func translateTextWithUsage(ctx context.Context, client sdk.Client, service *insights.ServiceConfig, text, sourceLang string, targetLangs []string) (*plugnmeet.InsightsTextTranslationResult, *insights.TextTranslationUsage, error) {
	text = strings.TrimSpace(text)
	sourceLang = strings.TrimSpace(sourceLang)

	if text == "" || len(targetLangs) == 0 {
		return nil, nil, fmt.Errorf("text and at least one target language are required")
	}

	model := ResolveTranslateModel(service)

	targets := make([]string, 0, len(targetLangs))
	seen := make(map[string]bool)

	for _, lang := range targetLangs {
		lang = strings.TrimSpace(lang)
		if lang == "" || seen[lang] {
			continue
		}

		seen[lang] = true
		targets = append(targets, lang)
	}

	if len(targets) == 0 {
		return nil, nil, fmt.Errorf("at least one valid target language is required")
	}

	prompt := fmt.Sprintf(
		"Translate from %s to: %s.\n"+
			"Return only a JSON object where each key is one requested language code and each value is the translated text.\n"+
			"Example: {\"es\":\"translated text\"}\n"+
			"Do not use keys like language_code or translated_text.\n"+
			"Text:\n%s",
		sourceLang,
		strings.Join(targets, ","),
		text,
	)

	params := sdk.ChatCompletionNewParams{
		Model: model,
		Messages: []sdk.ChatCompletionMessageParamUnion{
			sdk.SystemMessage("You are a helpful translation assistant that only responds with valid JSON."),
			sdk.UserMessage(prompt),
		},
		ResponseFormat: sdk.ChatCompletionNewParamsResponseFormatUnion{
			OfJSONObject: &shared.ResponseFormatJSONObjectParam{
				Type: constant.JSONObject("json_object"),
			},
		},
	}

	completion, err := client.Chat.Completions.New(ctx, params)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to execute translation request: %w", err)
	}

	if len(completion.Choices) == 0 {
		return nil, nil, fmt.Errorf("no translation content found in response")
	}

	content := cleanJSONResponse(completion.Choices[0].Message.Content)
	if content == "" {
		return nil, nil, fmt.Errorf("empty translation content in response")
	}

	var translations map[string]string
	if err := json.Unmarshal([]byte(content), &translations); err != nil {
		return nil, nil, fmt.Errorf(
			"failed to unmarshal translated JSON content: %w. Raw content: %s",
			err,
			content,
		)
	}

	filtered := make(map[string]string, len(targets))
	for _, lang := range targets {
		if value, ok := translations[lang]; ok && strings.TrimSpace(value) != "" {
			filtered[lang] = strings.TrimSpace(value)
		}
	}

	// Simple fallback for responses like:
	// {"language_code":"es","translated_text":"hola"}
	if len(filtered) == 0 && len(targets) == 1 {
		target := targets[0]

		if value, ok := translations["translated_text"]; ok && strings.TrimSpace(value) != "" {
			filtered[target] = strings.TrimSpace(value)
		}

		// Simple fallback for malformed response like:
		// {"language_code":"No sé por qué está pasando esto."}
		if len(filtered) == 0 {
			if value, ok := translations["language_code"]; ok && strings.TrimSpace(value) != "" {
				value = strings.TrimSpace(value)

				// Avoid storing "es" as the translation if language_code actually contains the code.
				if strings.ToLower(value) != strings.ToLower(target) {
					filtered[target] = value
				}
			}
		}
	}

	if len(filtered) == 0 {
		return nil, nil, fmt.Errorf("no requested translations found in response. Raw content: %s", content)
	}

	return &plugnmeet.InsightsTextTranslationResult{
		SourceText:   text,
		SourceLang:   sourceLang,
		Translations: filtered,
	}, translationUsage(model, completion), nil
}

// translationUsage reads the usage of one translation request. OpenAI counts the
// reasoning tokens in the completion tokens already, so they are not added back.
func translationUsage(model string, completion *sdk.ChatCompletion) *insights.TextTranslationUsage {
	// An OpenAI-compatible endpoint may answer without a usage: the caller then
	// keeps the character-based accounting.
	if completion == nil || completion.Usage.TotalTokens <= 0 {
		return nil
	}

	return &insights.TextTranslationUsage{
		Model:             model,
		InputTokens:       clampTokens(completion.Usage.PromptTokens),
		CachedInputTokens: clampTokens(completion.Usage.PromptTokensDetails.CachedTokens),
		OutputTokens:      clampTokens(completion.Usage.CompletionTokens),
	}
}
