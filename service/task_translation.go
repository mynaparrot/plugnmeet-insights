package insightsservice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/livekit/media-sdk"
	"github.com/mynaparrot/plugnmeet-insights"
	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/sirupsen/logrus"
)

// TranslationTask implements the insights.Task interface for stateless text translation.
type TranslationTask struct {
	service *insights.ServiceConfig
	account *insights.ProviderAccount
	store   *insightsstore.Store
	logger  *logrus.Entry
}

var _ insights.Task = (*TranslationTask)(nil)

func NewTranslationTask(serviceConfig *insights.ServiceConfig, providerAccount *insights.ProviderAccount, store *insightsstore.Store, logger *logrus.Entry) (insights.Task, error) {
	return &TranslationTask{
		service: serviceConfig,
		account: providerAccount,
		store:   store,
		logger:  logger,
	}, nil
}

// RunStateless implements the insights.Task interface for stateless execution.
func (t *TranslationTask) RunStateless(ctx context.Context, options []byte) (interface{}, error) {
	var opts insights.TranslationTaskOptions
	if err := json.Unmarshal(options, &opts); err != nil {
		return nil, fmt.Errorf("failed to unmarshal translation options: %w", err)
	}

	if opts.Text == "" || len(opts.TargetLangs) == 0 {
		return nil, errors.New("text and at least one target_lang are required for translation")
	}

	// Use the factory to create a provider instance.
	args := &ProviderArgs{
		Ctx:             ctx,
		ProviderType:    t.service.Provider,
		ProviderAccount: t.account,
		ServiceConfig:   t.service,
		RDS:             t.store.GetRedisClient(),
		Logger:          t.logger,
	}
	provider, err := NewProvider(args)
	if err != nil {
		return nil, err
	}

	opCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()

	return translateTextTaskResult(opCtx, provider, opts)
}

// translateTextTaskResult translates one text and returns the wrapper the caller
// unwraps: the proto result plus the usage the provider reported, nil for a
// provider that reports none.
func translateTextTaskResult(ctx context.Context, provider insights.Provider, opts insights.TranslationTaskOptions) (*insights.TextTranslationResult, error) {
	if reporter, ok := provider.(insights.TranslationUsageReporter); ok {
		result, usage, err := reporter.TranslateTextWithUsage(ctx, opts.Text, opts.SourceLang, opts.TargetLangs)
		if err != nil {
			return nil, err
		}
		return &insights.TextTranslationResult{Result: result, Usage: usage}, nil
	}

	result, err := provider.TranslateText(ctx, opts.Text, opts.SourceLang, opts.TargetLangs)
	if err != nil {
		return nil, err
	}

	return &insights.TextTranslationResult{Result: result}, nil
}

// ChatTranslationTaskResult unwraps the result of a translation task: the proto
// result to answer the client with, plus the usage its provider reported, nil
// when it reported none or the task carries no wrapper.
func ChatTranslationTaskResult(result interface{}) (*plugnmeet.InsightsTextTranslationResult, *insights.TextTranslationUsage) {
	switch value := result.(type) {
	case *insights.TextTranslationResult:
		if value == nil {
			return nil, nil
		}
		return value.Result, value.Usage
	case *plugnmeet.InsightsTextTranslationResult:
		return value, nil
	}

	return nil, nil
}

// RunAudioStream is not implemented for TranslationTask as it's a stateless service.
func (t *TranslationTask) RunAudioStream(ctx context.Context, audioStream <-chan media.PCM16Sample, _ <-chan bool, roomTableId uint64, roomName, identity string, options []byte) error {
	return errors.New("RunAudioStream is not supported for a translation task")
}
