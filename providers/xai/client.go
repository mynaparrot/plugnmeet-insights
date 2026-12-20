// Package xai serves the xAI provider of the AI agent: realtime speech to
// speech plus the summarization, speech evaluation and image transcription
// REST capabilities. Every other service stays on its configured provider.
package xai

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	sdk "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/sirupsen/logrus"
)

const (
	// DefaultRealtimeModel is the Grok Voice model of the realtime session when
	// none is configured.
	DefaultRealtimeModel = "grok-voice-3.0"
	// DefaultAuxModel is the text/audio model of summarization, speech
	// evaluation and image transcription when none is configured.
	DefaultAuxModel = "grok-4.7"
	// DefaultRealtimeVoice is the documented lowercase default voice.
	DefaultRealtimeVoice = "luna"

	// DefaultRealtimeEndpoint is the documented Speech to Speech endpoint; the
	// model travels in its query string.
	DefaultRealtimeEndpoint = "wss://api.grok.com/v1/realtime"
	// DefaultRESTBaseURL is the documented xAI REST API base URL.
	DefaultRESTBaseURL = "https://api.x.ai/v1"

	defaultBaseURL = DefaultRealtimeEndpoint
)

// ErrUnsupported reports a capability the xai provider does not serve.
var ErrUnsupported = errors.New("xai: this capability is not supported")

// ErrImageNotSupported reports that the session cannot see images, so the
// caller keeps its scene-text fallback.
var ErrImageNotSupported = errors.New("xai: realtime session does not support image input")

var _ insights.Provider = (*XAIProvider)(nil)

// XAIProvider implements the insights.Provider contract for xAI: realtime
// speech to speech plus summarization, speech evaluation and image transcription.
type XAIProvider struct {
	account    *insights.ProviderAccount
	service    *insights.ServiceConfig
	restClient sdk.Client
	logger     *logrus.Entry
}

// NewProvider creates the xAI provider from an account with an API key.
func NewProvider(providerAccount *insights.ProviderAccount, serviceConfig *insights.ServiceConfig, log *logrus.Entry) (insights.Provider, error) {
	if providerAccount == nil || strings.TrimSpace(providerAccount.Credentials.APIKey) == "" {
		return nil, fmt.Errorf("xai provider requires api_key")
	}

	apiKey := providerAccount.Credentials.APIKey
	clientOpts := []option.RequestOption{
		option.WithAPIKey(apiKey),
		option.WithBaseURL(strings.TrimSuffix(restBaseURL(providerAccount), "/")),
		option.WithMiddleware(normalizeRESTErrorResponse),
	}
	// A gateway may expect the key in a custom header instead of a bearer token;
	// apply it to REST calls as well as the realtime handshake.
	if authHeader := resolveAuthHeader(providerAccount, serviceConfig); !strings.EqualFold(authHeader, "Authorization") {
		clientOpts = append(clientOpts,
			option.WithHeaderDel("Authorization"),
			option.WithHeader(authHeader, apiKey),
		)
	}

	return &XAIProvider{
		account:    providerAccount,
		service:    serviceConfig,
		restClient: sdk.NewClient(clientOpts...),
		logger:     log,
	}, nil
}

// ResolveRealtimeModel resolves the realtime model of a service: the
// realtime_model option, then its generic model, else the default Grok Voice
// model.
func ResolveRealtimeModel(service *insights.ServiceConfig) string {
	if service == nil {
		return DefaultRealtimeModel
	}

	configured := service.GetOptionsString("realtime_model", service.GetOptionsString("model", ""))
	return insights.ResolveOptionDefault(configured, DefaultRealtimeModel)
}

// resolveAuthHeader resolves the auth header used by REST and realtime
// requests. The service-level realtime_auth_header wins over the account-level
// auth_header; both default to Authorization.
func resolveAuthHeader(account *insights.ProviderAccount, service *insights.ServiceConfig) string {
	if service != nil {
		if header := strings.TrimSpace(service.GetOptionsString("realtime_auth_header", "")); header != "" {
			return header
		}
	}
	if account != nil {
		if header := strings.TrimSpace(account.GetOptionsString("auth_header", "")); header != "" {
			return header
		}
	}

	return "Authorization"
}

// serviceOption reads an option without requiring a configured service block.
func (p *XAIProvider) serviceOption(key, defaultValue string) string {
	if p.service == nil {
		return defaultValue
	}
	return p.service.GetOptionsString(key, defaultValue)
}

func (p *XAIProvider) CreateTranscription(context.Context, string, string, []byte) (insights.TranscriptionStream, error) {
	return nil, ErrUnsupported
}

func (p *XAIProvider) TranslateText(context.Context, string, string, []string) (*plugnmeet.InsightsTextTranslationResult, error) {
	return nil, ErrUnsupported
}

func (p *XAIProvider) SynthesizeText(context.Context, []byte) (io.ReadCloser, error) {
	return nil, ErrUnsupported
}

func (p *XAIProvider) GetSupportedLanguages(insights.ServiceType) []*plugnmeet.InsightsSupportedLangInfo {
	return []*plugnmeet.InsightsSupportedLangInfo{}
}

func (p *XAIProvider) AITextChatStream(context.Context, string, []*plugnmeet.InsightsAITextChatContent) (<-chan *plugnmeet.InsightsAITextChatStreamResult, error) {
	return nil, ErrUnsupported
}

func (p *XAIProvider) StartBatchSummarizeAudioFile(context.Context, string, string, string) (string, string, error) {
	return "", "", ErrUnsupported
}

func (p *XAIProvider) CheckBatchJobStatus(context.Context, string) (*insights.BatchJobResponse, error) {
	return nil, ErrUnsupported
}

// DeleteUploadedFile is a no-op: the provider stores no files.
func (p *XAIProvider) DeleteUploadedFile(context.Context, string) error {
	return nil
}
