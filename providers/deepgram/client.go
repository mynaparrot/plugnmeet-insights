// Package deepgram implements the Deepgram Voice Agent as an insights provider.
// It only serves the realtime AI agent; every other insights service is refused.
package deepgram

import (
	"context"
	"fmt"
	"io"
	"strings"

	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
)

var _ insights.Provider = (*DeepgramProvider)(nil)

// DeepgramProvider implements the insights.Provider interface on the Deepgram
// Voice Agent API.
type DeepgramProvider struct {
	account *insights.ProviderAccount
	service *insights.ServiceConfig
	logger  *logrus.Entry
}

// NewProvider creates the Deepgram provider. The API key is the only credential:
// the voice agent runs on Deepgram-managed models and endpoints.
func NewProvider(providerAccount *insights.ProviderAccount, serviceConfig *insights.ServiceConfig, log *logrus.Entry) (insights.Provider, error) {
	if providerAccount == nil || strings.TrimSpace(providerAccount.Credentials.APIKey) == "" {
		return nil, fmt.Errorf("deepgram provider requires api_key")
	}

	return &DeepgramProvider{
		account: providerAccount,
		service: serviceConfig,
		logger:  log.WithField("service", "deepgram-voice-agent"),
	}, nil
}

// CreateTranscription is not supported by the Deepgram provider.
func (p *DeepgramProvider) CreateTranscription(ctx context.Context, roomId, userId string, options []byte) (insights.TranscriptionStream, error) {
	return nil, fmt.Errorf("CreateTranscription is not supported for the deepgram provider")
}

// TranslateText is not supported by the Deepgram provider.
func (p *DeepgramProvider) TranslateText(ctx context.Context, text, sourceLang string, targetLangs []string) (*plugnmeet.InsightsTextTranslationResult, error) {
	return nil, fmt.Errorf("TranslateText is not supported for the deepgram provider")
}

// SynthesizeText is not supported by the Deepgram provider.
func (p *DeepgramProvider) SynthesizeText(ctx context.Context, options []byte) (io.ReadCloser, error) {
	return nil, fmt.Errorf("SynthesizeText is not supported for the deepgram provider")
}

// GetSupportedLanguages returns an empty list: no language-selectable service
// runs on this provider.
func (p *DeepgramProvider) GetSupportedLanguages(serviceType insights.ServiceType) []*plugnmeet.InsightsSupportedLangInfo {
	return make([]*plugnmeet.InsightsSupportedLangInfo, 0)
}

// AITextChatStream is not supported by the Deepgram provider.
func (p *DeepgramProvider) AITextChatStream(ctx context.Context, chatModel string, history []*plugnmeet.InsightsAITextChatContent) (<-chan *plugnmeet.InsightsAITextChatStreamResult, error) {
	return nil, fmt.Errorf("AITextChatStream is not supported for the deepgram provider")
}

// AIChatTextSummarize is not supported by the Deepgram provider.
func (p *DeepgramProvider) AIChatTextSummarize(ctx context.Context, summarizeModel string, history []*plugnmeet.InsightsAITextChatContent) (summaryText string, promptTokens uint32, completionTokens uint32, err error) {
	return "", 0, 0, fmt.Errorf("AIChatTextSummarize is not supported for the deepgram provider")
}

// StartBatchSummarizeAudioFile is not supported by the Deepgram provider.
func (p *DeepgramProvider) StartBatchSummarizeAudioFile(ctx context.Context, filePath, summarizeModel, userPrompt string) (jobId string, fileName string, err error) {
	return "", "", fmt.Errorf("StartBatchSummarizeAudioFile is not supported for the deepgram provider")
}

// CheckBatchJobStatus is not supported by the Deepgram provider.
func (p *DeepgramProvider) CheckBatchJobStatus(ctx context.Context, jobId string) (*insights.BatchJobResponse, error) {
	return nil, fmt.Errorf("CheckBatchJobStatus is not supported for the deepgram provider")
}

// DeleteUploadedFile is not supported by the Deepgram provider.
func (p *DeepgramProvider) DeleteUploadedFile(ctx context.Context, fileName string) error {
	return fmt.Errorf("DeleteUploadedFile is not supported for the deepgram provider")
}

// CreateRealtimeSession opens a Deepgram Voice Agent session. The model argument
// is the Deepgram-managed LLM model when the caller already resolved it.
func (p *DeepgramProvider) CreateRealtimeSession(ctx context.Context, model string, opts *insights.RealtimeSessionOptions) (insights.RealtimeSession, error) {
	if opts == nil {
		opts = &insights.RealtimeSessionOptions{}
	}

	selection := resolveAgentSelection(p.service, model)
	return p.openVoiceAgent(ctx, selection, opts)
}
