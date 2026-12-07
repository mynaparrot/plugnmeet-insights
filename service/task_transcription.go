package insightsservice

import (
	"context"
	"errors"
	"fmt"

	insightsstore "github.com/mynaparrot/plugnmeet-insights/store"

	"github.com/livekit/media-sdk"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/mynaparrot/plugnmeet-protocol/plugnmeet"
	"github.com/nats-io/nats.go"
	"github.com/sirupsen/logrus"
	"google.golang.org/protobuf/encoding/protojson"
)

type TranscriptionTask struct {
	appConf     *AppConfig
	natsConn    *nats.Conn
	service     *insights.ServiceConfig
	account     *insights.ProviderAccount
	broadcaster RoomBroadcaster
	store       *insightsstore.Store
	logger      *logrus.Entry
}

var _ insights.Task = (*TranscriptionTask)(nil)

func NewTranscriptionTask(appConf *AppConfig, natsConn *nats.Conn, serviceConfig *insights.ServiceConfig, providerAccount *insights.ProviderAccount, broadcaster RoomBroadcaster, store *insightsstore.Store, logger *logrus.Entry) (insights.Task, error) {
	return &TranscriptionTask{
		appConf:     appConf,
		natsConn:    natsConn,
		service:     serviceConfig,
		account:     providerAccount,
		broadcaster: broadcaster,
		store:       store,
		logger:      logger.WithField("service-task", "transcription"),
	}, nil
}

// RunAudioStream implements the insights.Task interface; muted may be nil.
func (t *TranscriptionTask) RunAudioStream(ctx context.Context, audioStream <-chan media.PCM16Sample, muted <-chan bool, roomTableId uint64, roomId, userId string, options []byte) error {
	log := t.logger.WithFields(logrus.Fields{
		"method":      "RunAudioStream",
		"roomId":      roomId,
		"roomTableId": roomTableId,
		"userId":      userId,
	})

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
		// Bad credentials/config cannot be retried; report it as terminal.
		t.notifyRoom(roomId, userId, "speech-services.service-stopped", plugnmeet.NatsSystemNotificationTypes_NATS_SYSTEM_NOTIFICATION_ERROR, log)
		return fmt.Errorf("%w: could not create provider: %w", insights.ErrTranscriptionUnrecoverable, err)
	}

	synthesisChannel := fmt.Sprintf(insights.SynthesisNatsChannel, roomId)

	run := newTranscriptionRun(log, audioStream, muted, func(ctx context.Context) (insights.TranscriptionStream, error) {
		return provider.CreateTranscription(ctx, roomId, userId, options)
	})
	run.handleEvent = func(event *insights.TranscriptionEvent) {
		t.handleTranscriptionEvent(event, roomId, userId, synthesisChannel, log)
	}
	run.setUsage = func(active bool) {
		dur, err := t.store.HandleTranscriptionUsage(roomId, userId, active)
		if err != nil {
			log.WithError(err).Errorln("update user usage failed")
		}
		if !active && dur > 0 {
			t.addLiveTranscriptionCost(roomId, dur, log)
		}
	}
	run.flushUsage = func() {
		dur, err := t.store.FlushTranscriptionUsage(roomId, userId)
		if err != nil {
			log.WithError(err).Errorln("flush user usage failed")
		}
		if dur > 0 {
			t.addLiveTranscriptionCost(roomId, dur, log)
		}
	}
	run.notifyReady = func() {
		t.notifyRoom(roomId, userId, "speech-services.speech-to-text-ready", plugnmeet.NatsSystemNotificationTypes_NATS_SYSTEM_NOTIFICATION_INFO, log)
	}
	run.notifyStopped = func(failed bool) {
		level := plugnmeet.NatsSystemNotificationTypes_NATS_SYSTEM_NOTIFICATION_INFO
		if failed {
			level = plugnmeet.NatsSystemNotificationTypes_NATS_SYSTEM_NOTIFICATION_ERROR
		}
		t.notifyRoom(roomId, userId, "speech-services.service-stopped", level, log)
	}

	return run.run(ctx)
}

func (t *TranscriptionTask) handleTranscriptionEvent(event *insights.TranscriptionEvent, roomId, userId, synthesisChannel string, log *logrus.Entry) {
	switch event.Type {
	case insights.EventTypePartialResult, insights.EventTypeFinalResult:
		marshal, err := protojson.Marshal(event.Result)
		if err != nil {
			log.WithError(err).Error("failed to marshal transcription result")
			return
		}
		// Use the real-time pub/sub publisher for high-performance, loss-tolerant events.
		if err = t.broadcaster.BroadcastSystemPubSubEventToRoom(plugnmeet.NatsMsgServerToClientEvents_TRANSCRIPTION_OUTPUT_TEXT, roomId, marshal); err != nil {
			log.WithError(err).Errorln("error publishing real-time transcription result")
		}

		// If we have a final result, publish it to the dedicated synthesis SynthesisNatsChannel.
		if event.Type == insights.EventTypeFinalResult {
			if err = t.natsConn.Publish(synthesisChannel, marshal); err != nil {
				log.WithError(err).Errorln("error publishing to synthesis SynthesisNatsChannel")
			}
			if event.Result.AllowedTranscriptionStorage {
				if err = t.store.AddTranscriptionToHistory(roomId, userId, event.Result.FromUserName, event.Result.Lang, event.Result.Text); err != nil {
					log.WithError(err).Errorln("error adding transcription chunk")
				}
			}
			// The usage belongs to the event, so it is booked once, here.
			if event.Usage != nil {
				t.bookInlineTranslationUsage(roomId, event.Usage, log)
			}
		}
	}
}

// bookInlineTranslationUsage books the token usage of the inline translation of one final transcript:
// its usage record and its live cost, next to the seconds the transcription booked.
// A token-billed translation is never charged per character, so no character cost is added.
func (t *TranscriptionTask) bookInlineTranslationUsage(roomId string, usage *insights.TextTranslationUsage, log *logrus.Entry) {
	promptCost, completionCost := textTranslationCost(t.appConf.Insights, insights.ServiceTypeTranscription, usage, log)
	promptCost, completionCost = roundCost(promptCost), roundCost(completionCost)

	if err := t.store.AddTranscriptionTranslationTokenUsage(context.Background(), roomId, insightsstore.TranscriptionTranslationTokenUsage{
		InputTokens:       int64(usage.InputTokens),
		CachedInputTokens: int64(usage.CachedInputTokens),
		OutputTokens:      int64(usage.OutputTokens),
		PromptCost:        promptCost,
		CompletionCost:    completionCost,
	}); err != nil {
		log.WithError(err).Errorln("failed to update the transcription translation token usage")
	}

	if total := promptCost + completionCost; total > 0 {
		if err := t.store.IncrInsightsLiveCost(context.Background(), roomId, insightsstore.LiveCostFieldTranscription, total); err != nil {
			log.WithError(err).Errorln("failed to update live transcription cost")
		}
	}
}

// addLiveTranscriptionCost adds the price of the accrued seconds to the room's
// live cost. A service without a pricing block simply books nothing.
func (t *TranscriptionTask) addLiveTranscriptionCost(roomId string, seconds int64, log *logrus.Entry) {
	if seconds <= 0 {
		return
	}
	modelName := EffectiveModel(t.appConf.Insights, insights.ServiceTypeTranscription, transcriptionModelKey)
	pricing, err := t.appConf.Insights.GetServiceModelPricing(insights.ServiceTypeTranscription, transcriptionModelKey, modelName)
	if err != nil || pricing.PricePerHour <= 0 {
		return
	}

	delta := float64(seconds) * (pricing.PricePerHour / 3600.0)
	if err := t.store.IncrInsightsLiveCost(context.Background(), roomId, insightsstore.LiveCostFieldTranscription, delta); err != nil {
		log.WithError(err).Errorln("failed to update live transcription cost")
	}
}

func (t *TranscriptionTask) notifyRoom(roomId, userId, message string, level plugnmeet.NatsSystemNotificationTypes, log *logrus.Entry) {
	if err := t.broadcaster.BroadcastSystemNotificationToRoom(roomId, message, level, false, &userId); err != nil {
		log.WithError(err).Errorln("error broadcasting system notification")
	}
}

// RunStateless is not implemented for TranslationTask as it's a stateless service.
func (t *TranscriptionTask) RunStateless(ctx context.Context, options []byte) (interface{}, error) {
	return nil, errors.New("run is not supported for a stateless transcription task")
}
