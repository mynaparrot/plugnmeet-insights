# Agent guidance

`insights` is the AI engine behind plugnmeet: live transcription, translation,
speech synthesis, meeting summarization, AI chat, and the in-room AI agent.

## Layout

- `insights.go`, `realtime.go`, `config.go` — root `insights` package: contracts
  (`Provider`, `Task`, `TranscriptionStream`, `RealtimeSession`), `ServiceType`,
  `ProviderType`, and config types. Provider-intrinsic configuration validation
  belongs in `(*InsightsConfig).Validate` in `config.go`.
- `service/` (`package insightsservice`) — construction and selection:
  `NewProvider`, `NewTask`, `NewAIAgent`, plus pricing/usage mapping.
- `providers/` — one package per provider (`azure`, `google`, `openai`, `avatar`);
  `providers/fake` is the shared test double.
- `media/` — audio transcoding, writing, publishing.
- `mcp/`, `store/` — AI agent tooling and persistence.

This module must not import `github.com/mynaparrot/plugnmeet-server`.

## Adding a provider

1. Read the relevant contract in `insights.go`/`realtime.go`, the closest existing
   provider, and its tests first.
2. Add the `ProviderType` constant in `config.go`.
3. Implement `insights.Provider` plus any capability interfaces you need.
4. Implement `TranscriptionStream` and/or `RealtimeSession` where applicable;
   unsupported realtime returns `insights.ErrRealtimeNotSupported`.
5. Register it in `service.NewProvider`.
6. Update `service/ai_agent_pricing.go` when pricing/usage mapping requires it.
7. Preserve context cancellation, event/result stream closure, and cleanup
   semantics.

Avatar services are the exception: they start via `providers/avatar.StartSession`
and are gated by the AI-agent allow-list in `service/ai_agent_provider.go` rather
than `insights.Provider`/`service.NewProvider`. Internal agent connections use
`LivekitConfig.Host`; URLs handed to external avatar services use
`GetClientHost()`.

Adding a new service type is protocol-first, so the shared contract changes first.
An ordinary provider normally needs no protocol or shared-contract change.

## plugnmeet-server follow-up

Only when the host must consume a new capability: update its dependency to a
published `insights` version (never a local `replace`), then adjust that
repository's `config_sample.yaml` and relevant provider-selection wiring. Its
`pkg/config/validation.go` handles host-specific validation and delegates
provider-intrinsic checks to `(*InsightsConfig).Validate`.

## Tests

Standard library `testing` with the existing `providers/fake` and `httptest`
patterns; unit tests need no network access or credentials. Prefer extending the
relevant existing test file. Cover registration/validation where applicable,
normal behavior, upstream errors, cancellation/closure/cleanup, and partial/final
streaming behavior where applicable.

## Rules

- Preserve YAML keys, provider/service strings, public contracts, and
  backward-compatible behavior; prefer additive changes.
- No credentials, unrelated refactoring, or unnecessary dependencies.

## Validation

From the repository root:

    go build ./... && go vet ./... && go test ./...

The Azure provider binds the Microsoft Cognitive Services Speech SDK through CGO;
see `README.md` for the required Speech SDK environment before building or testing.
