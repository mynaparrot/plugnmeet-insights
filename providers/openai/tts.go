package openai

import (
	"context"
	"fmt"
	"io"
	"strings"

	sdk "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/realtime"

	"github.com/mynaparrot/plugnmeet-insights"
)

const (
	// DefaultSynthesisModel is the speech-synthesis model used when none is configured.
	DefaultSynthesisModel = string(realtime.RealtimeSessionCreateRequestModelGPTRealtime2_1Mini)
	// defaultSynthesisVoice is supported by both the Speech and the Realtime API.
	defaultSynthesisVoice = "alloy"
)

// IsRealtimeSynthesisModel reports whether the model synthesizes over the Realtime
// API, which streams PCM and bills per token.
func IsRealtimeSynthesisModel(model string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(model)), "gpt-realtime")
}

// ResolveSynthesisModel resolves the configured speech-synthesis model, which is
// also the model its Realtime token usage is priced with.
func ResolveSynthesisModel(service *insights.ServiceConfig) string {
	if service == nil {
		return DefaultSynthesisModel
	}
	return insights.ResolveOptionDefault(service.GetOptionsString("model", DefaultSynthesisModel), DefaultSynthesisModel)
}

// synthesizeText performs the synthesis over the legacy Speech endpoint and
// returns a streaming reader for 24kHz PCM audio.
func synthesizeText(ctx context.Context, client sdk.Client, service *insights.ServiceConfig, model, text, language, voice string) (io.ReadCloser, error) {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil, fmt.Errorf("text is required")
	}

	if voice == "" {
		voice = service.GetOptionsString("default_voice", defaultSynthesisVoice)
	}

	params := sdk.AudioSpeechNewParams{
		Model:          model,
		Input:          text,
		ResponseFormat: sdk.AudioSpeechNewParamsResponseFormatPCM,
		Voice: sdk.AudioSpeechNewParamsVoiceUnion{
			OfString: sdk.String(voice),
		},
	}

	if language != "" && strings.HasPrefix(model, "gpt-4o") {
		params.Instructions = sdk.String(fmt.Sprintf(
			"Speak naturally in %s with a normal conversational pace. Avoid long pauses.",
			language,
		))
	}

	res, err := client.Audio.Speech.New(ctx, params)
	if err != nil {
		return nil, fmt.Errorf("failed to execute tts request: %w", err)
	}

	return res.Body, nil
}
