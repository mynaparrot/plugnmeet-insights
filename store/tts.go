package store

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"

	"github.com/redis/go-redis/v9"
)

const (
	TTSServiceRedisKey = Prefix + "insights:ttsService"

	// Realtime token-usage fields of the TTS usage hash. A room whose synthesis bills per character never carries them,
	// so existing records stay valid.

	TTSUsageRealtimeRequests             = "realtime:requests"
	TTSUsageRealtimeInputTokens          = "realtime:input_tokens"
	TTSUsageRealtimeCachedInputTokens    = "realtime:cached_input_tokens"
	TTSUsageRealtimeTextOutputTokens     = "realtime:text_output_tokens"
	TTSUsageRealtimeAudioOutputTokens    = "realtime:audio_output_tokens"
	TTSUsageRealtimePromptCostMicros     = "realtime:prompt_cost_micros"
	TTSUsageRealtimeCompletionCostMicros = "realtime:completion_cost_micros"
	// TTSUsageRealtimeTokenPriced marks a room whose synthesis bills per token,
	// so its usage stays token priced even when no request reported any.
	TTSUsageRealtimeTokenPriced = "realtime:token_priced"
)

func (s *Store) UpdateTTSServiceUsage(ctx context.Context, roomId, userId, language string, incBy int) error {
	key := fmt.Sprintf("%s:%s:usage", TTSServiceRedisKey, roomId)
	pipe := s.rc.TxPipeline()
	pipe.HIncrBy(ctx, key, userId, int64(incBy))
	pipe.HIncrBy(ctx, key, fmt.Sprintf("lang:%s", language), int64(incBy))
	pipe.HIncrBy(ctx, key, TotalUsageField, int64(incBy))
	pipe.Expire(ctx, key, s.defaultTTL)
	_, err := pipe.Exec(ctx)
	return err
}

// TTSServiceTokenUsage is the usage and the booked price of one completed
// Realtime synthesis request.
type TTSServiceTokenUsage struct {
	InputTokens       int64
	CachedInputTokens int64
	TextOutputTokens  int64
	AudioOutputTokens int64
	PromptCost        float64
	CompletionCost    float64
}

// AddTTSServiceTokenUsage books the token usage of one completed Realtime
// synthesis request next to the character counts of the room.
func (s *Store) AddTTSServiceTokenUsage(ctx context.Context, roomId string, usage TTSServiceTokenUsage) error {
	key := fmt.Sprintf("%s:%s:usage", TTSServiceRedisKey, roomId)
	pipe := s.rc.TxPipeline()
	pipe.HIncrBy(ctx, key, TTSUsageRealtimeRequests, 1)
	for _, field := range []struct {
		key   string
		value int64
	}{
		{TTSUsageRealtimeInputTokens, usage.InputTokens},
		{TTSUsageRealtimeCachedInputTokens, usage.CachedInputTokens},
		{TTSUsageRealtimeTextOutputTokens, usage.TextOutputTokens},
		{TTSUsageRealtimeAudioOutputTokens, usage.AudioOutputTokens},
		{TTSUsageRealtimePromptCostMicros, costMicros(usage.PromptCost)},
		{TTSUsageRealtimeCompletionCostMicros, costMicros(usage.CompletionCost)},
	} {
		if field.value != 0 {
			pipe.HIncrBy(ctx, key, field.key, field.value)
		}
	}
	pipe.Expire(ctx, key, s.defaultTTL)
	_, err := pipe.Exec(ctx)
	return err
}

// MarkTTSServiceTokenPriced records that the synthesis of a room bills per
// token, so its usage is never priced per character even when no request
// reported a usage. Marking is idempotent.
func (s *Store) MarkTTSServiceTokenPriced(ctx context.Context, roomId string) error {
	key := fmt.Sprintf("%s:%s:usage", TTSServiceRedisKey, roomId)
	pipe := s.rc.TxPipeline()
	pipe.HSet(ctx, key, TTSUsageRealtimeTokenPriced, 1)
	pipe.Expire(ctx, key, s.defaultTTL)
	_, err := pipe.Exec(ctx)
	return err
}

// costMicros rounds a price to the millionth of a unit, the precision the
// artifacts report.
func costMicros(cost float64) int64 {
	if cost <= 0 {
		return 0
	}
	return int64(math.Round(cost * 1000000))
}

// GetTTSServiceUserUsage retrieves the TTS usage for a single user.
func (s *Store) GetTTSServiceUserUsage(ctx context.Context, roomId, userId string) (int64, error) {
	key := fmt.Sprintf("%s:%s:usage", TTSServiceRedisKey, roomId)
	res, err := s.rc.HGet(ctx, key, userId).Result()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return 0, nil
		}
		return 0, err
	}
	return strconv.ParseInt(res, 10, 64)
}

// GetTTSServiceRoomUsage retrieves all TTS usage data for a room.
// If cleanup is true, it deletes the key after retrieval.
func (s *Store) GetTTSServiceRoomUsage(ctx context.Context, roomId string, cleanup bool) (map[string]int64, error) {
	key := fmt.Sprintf("%s:%s:usage", TTSServiceRedisKey, roomId)
	var res *redis.MapStringStringCmd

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
			s.logger.WithError(err).Warnf("could not parse TTS usage value '%s' for key '%s'", v, k)
			continue
		}
		usageMap[k] = val
	}

	return usageMap, nil
}
