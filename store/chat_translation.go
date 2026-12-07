package store

import (
	"context"
	"errors"
	"fmt"
	"strconv"

	"github.com/redis/go-redis/v9"
)

const (
	ChatTranslationRedisKey = Prefix + "insights:chatTranslationService"

	// Token-usage fields of the chat translation hash. Only a request of a
	// token-priced provider carries them, so the character records of a legacy
	// room stay valid.

	ChatTranslationUsageRequests             = "translation:requests"
	ChatTranslationUsageInputTokens          = "translation:input_tokens"
	ChatTranslationUsageCachedInputTokens    = "translation:cached_input_tokens"
	ChatTranslationUsageOutputTokens         = "translation:output_tokens"
	ChatTranslationUsagePromptCostMicros     = "translation:prompt_cost_micros"
	ChatTranslationUsageCompletionCostMicros = "translation:completion_cost_micros"
	// ChatTranslationUsageTokenPriced marks a room whose translation bills per
	// token: a token-billed request is never also charged per character, while
	// mixed character costs are tracked separately.
	ChatTranslationUsageTokenPriced = "translation:token_priced"
	// ChatTranslationUsageCharacterCostMicros is the price the character-billed
	// requests of a room booked, so the artifact of a mixed room adds them to the
	// token costs without pricing its characters again.
	ChatTranslationUsageCharacterCostMicros = "translation:character_cost_micros"
)

// ChatTranslationTokenUsage is the usage and the booked price of one token-billed
// translation request.
type ChatTranslationTokenUsage struct {
	InputTokens       int64
	CachedInputTokens int64
	OutputTokens      int64
	PromptCost        float64
	CompletionCost    float64
}

// AddChatTranslationTokenUsage books the token usage of one translation request
// next to the character counts of the room, and marks the room token priced.
func (s *Store) AddChatTranslationTokenUsage(ctx context.Context, roomId string, usage ChatTranslationTokenUsage) error {
	key := fmt.Sprintf("%s:%s:usage", ChatTranslationRedisKey, roomId)
	pipe := s.rc.TxPipeline()
	pipe.HIncrBy(ctx, key, ChatTranslationUsageRequests, 1)
	for _, field := range []struct {
		key   string
		value int64
	}{
		{ChatTranslationUsageInputTokens, usage.InputTokens},
		{ChatTranslationUsageCachedInputTokens, usage.CachedInputTokens},
		{ChatTranslationUsageOutputTokens, usage.OutputTokens},
		{ChatTranslationUsagePromptCostMicros, costMicros(usage.PromptCost)},
		{ChatTranslationUsageCompletionCostMicros, costMicros(usage.CompletionCost)},
	} {
		if field.value != 0 {
			pipe.HIncrBy(ctx, key, field.key, field.value)
		}
	}
	pipe.HSet(ctx, key, ChatTranslationUsageTokenPriced, 1)
	pipe.Expire(ctx, key, s.defaultTTL)
	_, err := pipe.Exec(ctx)
	return err
}

// UpdateChatTranslationUsage books the translated characters of one request
// without charging them.
func (s *Store) UpdateChatTranslationUsage(ctx context.Context, roomId, userId string, incBy int) error {
	return s.UpdateChatTranslationUsageAndCost(ctx, roomId, userId, incBy, 0)
}

// UpdateChatTranslationUsageAndCost books the translated characters of one
// request and, when nonzero, the price it was charged per character, in one
// transaction, so the artifact of a room mixing both billing modes reports what
// the live cost booked.
func (s *Store) UpdateChatTranslationUsageAndCost(ctx context.Context, roomId, userId string, incBy int, characterCost float64) error {
	key := fmt.Sprintf("%s:%s:usage", ChatTranslationRedisKey, roomId)
	pipe := s.rc.TxPipeline()
	pipe.HIncrBy(ctx, key, userId, int64(incBy))
	pipe.HIncrBy(ctx, key, TotalUsageField, int64(incBy))
	if micros := costMicros(characterCost); micros != 0 {
		pipe.HIncrBy(ctx, key, ChatTranslationUsageCharacterCostMicros, micros)
	}
	pipe.Expire(ctx, key, s.defaultTTL)
	_, err := pipe.Exec(ctx)
	return err
}

// GetChatTranslationUserUsage retrieves the chat translation usage for a single user.
func (s *Store) GetChatTranslationUserUsage(ctx context.Context, roomId, userId string) (int64, error) {
	key := fmt.Sprintf("%s:%s:usage", ChatTranslationRedisKey, roomId)
	res, err := s.rc.HGet(ctx, key, userId).Result()
	if err != nil {
		if errors.Is(err, redis.Nil) {
			return 0, nil
		}
		return 0, err
	}
	return strconv.ParseInt(res, 10, 64)
}

// GetChatTranslationRoomUsage retrieves all chat translation usage data for a room.
// If cleanup is true, it deletes the key after retrieval.
func (s *Store) GetChatTranslationRoomUsage(ctx context.Context, roomId string, cleanup bool) (map[string]int64, error) {
	key := fmt.Sprintf("%s:%s:usage", ChatTranslationRedisKey, roomId)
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
			s.logger.WithError(err).Warnf("could not parse chat translation usage value '%s' for key '%s'", v, k)
			continue
		}
		usageMap[k] = val
	}

	return usageMap, nil
}
