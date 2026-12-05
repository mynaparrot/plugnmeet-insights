# plugnmeet-insights

Insights AI engine for [plugNmeet](https://github.com/mynaparrot/plugnmeet-server): live transcription, translation, speech synthesis, meeting summarization, AI text chat, and the in-room AI agent that listens, speaks, and runs room tools.

## Build and test

```sh
go build ./... && go vet ./... && go test ./...
```

The Azure provider binds the Microsoft Cognitive Services Speech SDK through CGO, so builds and tests need that SDK installed (in plugnmeet-server CI it lives at `SPEECHSDK_ROOT=/opt/speechsdk`):

```sh
export CGO_ENABLED=1
export CGO_CFLAGS="-I/opt/speechsdk/include/c_api"
export CGO_LDFLAGS="-L/opt/speechsdk/lib/x64 -lMicrosoft.CognitiveServices.Speech.core"
export LD_LIBRARY_PATH="/opt/speechsdk/lib/x64:${LD_LIBRARY_PATH:-}"
```
