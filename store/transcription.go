package store

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/redis/go-redis/v9"
)

const (
	TranscriptionSessionsKey = Prefix + "insights:transcription_sessions:%s"
	TranscriptionUsageKey    = Prefix + "insights:transcription_usage:%s"

	// Token-usage fields of the transcription hash: the inline translation of the
	// final results. A room that translates no transcript carries none, so the
	// duration records of an old room stay valid.

	TranscriptionUsageTranslationRequests             = "translation:requests"
	TranscriptionUsageTranslationInputTokens          = "translation:input_tokens"
	TranscriptionUsageTranslationCachedInputTokens    = "translation:cached_input_tokens"
	TranscriptionUsageTranslationOutputTokens         = "translation:output_tokens"
	TranscriptionUsageTranslationPromptCostMicros     = "translation:prompt_cost_micros"
	TranscriptionUsageTranslationCompletionCostMicros = "translation:completion_cost_micros"
	// TranscriptionUsageTranslationTokenPriced marks a room whose inline
	// translation bills per token instead of per character.
	TranscriptionUsageTranslationTokenPriced = "translation:token_priced"
)

// TranscriptionTranslationTokenUsage is the usage and the booked price of one
// token-billed inline translation of a final transcript.
type TranscriptionTranslationTokenUsage struct {
	InputTokens       int64
	CachedInputTokens int64
	OutputTokens      int64
	PromptCost        float64
	CompletionCost    float64
}

// AddTranscriptionTranslationTokenUsage books the token usage of one inline
// translation next to the transcribed seconds of the room.
func (s *Store) AddTranscriptionTranslationTokenUsage(ctx context.Context, roomId string, usage TranscriptionTranslationTokenUsage) error {
	key := fmt.Sprintf(TranscriptionUsageKey, roomId)
	pipe := s.rc.TxPipeline()
	pipe.HIncrBy(ctx, key, TranscriptionUsageTranslationRequests, 1)
	for _, field := range []struct {
		key   string
		value int64
	}{
		{TranscriptionUsageTranslationInputTokens, usage.InputTokens},
		{TranscriptionUsageTranslationCachedInputTokens, usage.CachedInputTokens},
		{TranscriptionUsageTranslationOutputTokens, usage.OutputTokens},
		{TranscriptionUsageTranslationPromptCostMicros, costMicros(usage.PromptCost)},
		{TranscriptionUsageTranslationCompletionCostMicros, costMicros(usage.CompletionCost)},
	} {
		if field.value != 0 {
			pipe.HIncrBy(ctx, key, field.key, field.value)
		}
	}
	pipe.HSet(ctx, key, TranscriptionUsageTranslationTokenPriced, 1)
	pipe.Expire(ctx, key, s.defaultTTL)
	_, err := pipe.Exec(ctx)
	return err
}

// HandleTranscriptionUsage manages the lifecycle of a user's transcription session.
func (s *Store) HandleTranscriptionUsage(roomId, userId string, isStarted bool) (int64, error) {
	sessionsKey := fmt.Sprintf(TranscriptionSessionsKey, roomId)
	usageKey := fmt.Sprintf(TranscriptionUsageKey, roomId)

	if isStarted {
		pipe := s.rc.TxPipeline()
		pipe.HSet(s.ctx, sessionsKey, userId, time.Now().Unix())
		pipe.Expire(s.ctx, sessionsKey, s.defaultTTL)
		_, err := pipe.Exec(s.ctx)
		if err != nil {
			return 0, err
		}
		return 0, nil
	}

	startTimeStr, err := s.rc.HGet(s.ctx, sessionsKey, userId).Result()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return 0, nil
		}
		return 0, err
	}

	if err := s.rc.HDel(s.ctx, sessionsKey, userId).Err(); err != nil {
		s.logger.WithError(err).Error("failed to delete active transcription session")
	}

	startTime, err := strconv.ParseInt(startTimeStr, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("could not parse start time '%s': %w", startTimeStr, err)
	}

	duration := time.Now().Unix() - startTime
	if duration < 0 {
		duration = 0
	}

	pipe := s.rc.TxPipeline()
	pipe.HIncrBy(s.ctx, usageKey, userId, duration)
	pipe.HIncrBy(s.ctx, usageKey, TotalUsageField, duration)
	pipe.Expire(s.ctx, usageKey, s.defaultTTL)
	_, err = pipe.Exec(s.ctx)

	if err != nil {
		return 0, err
	}

	return duration, nil
}

// FlushTranscriptionUsage accrues the seconds of a running session and moves its
// start time forward, so a periodic checkpoint never loses or double counts time.
func (s *Store) FlushTranscriptionUsage(roomId, userId string) (int64, error) {
	sessionsKey := fmt.Sprintf(TranscriptionSessionsKey, roomId)
	usageKey := fmt.Sprintf(TranscriptionUsageKey, roomId)

	startTimeStr, err := s.rc.HGet(s.ctx, sessionsKey, userId).Result()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return 0, nil
		}
		return 0, err
	}

	startTime, err := strconv.ParseInt(startTimeStr, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("could not parse start time '%s': %w", startTimeStr, err)
	}

	now := time.Now().Unix()
	duration := now - startTime
	if duration <= 0 {
		return 0, nil
	}

	pipe := s.rc.TxPipeline()
	pipe.HSet(s.ctx, sessionsKey, userId, now)
	pipe.Expire(s.ctx, sessionsKey, s.defaultTTL)
	pipe.HIncrBy(s.ctx, usageKey, userId, duration)
	pipe.HIncrBy(s.ctx, usageKey, TotalUsageField, duration)
	pipe.Expire(s.ctx, usageKey, s.defaultTTL)
	if _, err := pipe.Exec(s.ctx); err != nil {
		return 0, err
	}

	return duration, nil
}

// GetTranscriptionUserUsage retrieves the transcription usage for a single user.
func (s *Store) GetTranscriptionUserUsage(ctx context.Context, roomId, userId string) (int64, error) {
	key := fmt.Sprintf(TranscriptionUsageKey, roomId)
	res, err := s.rc.HGet(ctx, key, userId).Result()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return 0, nil
		}
		return 0, err
	}
	return strconv.ParseInt(res, 10, 64)
}

// GetTranscriptionRoomUsage retrieves all transcription usage data for a room.
// If cleanup is true, it deletes the key after retrieval.
func (s *Store) GetTranscriptionRoomUsage(ctx context.Context, roomId string, cleanup bool) (map[string]int64, error) {
	key := fmt.Sprintf(TranscriptionUsageKey, roomId)
	var res *redis.MapStringStringCmd

	if cleanup {
		if err := s.foldOpenTranscriptionSessions(ctx, roomId, key); err != nil {
			return nil, err
		}
	}

	_, err := s.rc.TxPipelined(ctx, func(pipe redis.Pipeliner) error {
		res = pipe.HGetAll(ctx, key)
		if cleanup {
			pipe.Del(ctx, key)
		}
		return nil
	})

	if err != nil && !errors.Is(err, redis.Nil) {
		return nil, err
	}

	rawMap, err := res.Result()
	if err != nil {
		return nil, err
	}

	usageMap := make(map[string]int64, len(rawMap))
	for k, v := range rawMap {
		val, err := strconv.ParseInt(v, 10, 64)
		if err != nil {
			s.logger.WithError(err).Warnf("could not parse transcription usage value '%s' for key '%s'", v, k)
			continue
		}
		usageMap[k] = val
	}

	return usageMap, nil
}

// foldOpenTranscriptionSessions accrues the seconds of every session that never
// got a stop event, so a room ending abruptly still bills the running time.
func (s *Store) foldOpenTranscriptionSessions(ctx context.Context, roomId, usageKey string) error {
	sessionsKey := fmt.Sprintf(TranscriptionSessionsKey, roomId)
	sessions, err := s.rc.HGetAll(ctx, sessionsKey).Result()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return nil
		}
		return err
	}
	if len(sessions) == 0 {
		return nil
	}

	now := time.Now().Unix()
	pipe := s.rc.TxPipeline()
	for userId, startTimeStr := range sessions {
		startTime, err := strconv.ParseInt(startTimeStr, 10, 64)
		if err != nil {
			s.logger.WithError(err).Warnf("could not parse transcription start time '%s' for user '%s'", startTimeStr, userId)
			continue
		}
		duration := now - startTime
		if duration <= 0 {
			continue
		}
		pipe.HIncrBy(ctx, usageKey, userId, duration)
		pipe.HIncrBy(ctx, usageKey, TotalUsageField, duration)
	}
	pipe.Del(ctx, sessionsKey)

	_, err = pipe.Exec(ctx)
	return err
}
