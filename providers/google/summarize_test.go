package google

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/google/uuid"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/redis/go-redis/v9"
	"github.com/sirupsen/logrus"
)

// summarizeStub fakes the upload, batch and generate endpoints of the Gemini API.
type summarizeStub struct {
	t      *testing.T
	server *httptest.Server

	answer        string
	generateDelay time.Duration
	failGenerate  bool

	mu           sync.Mutex
	uploads      int
	batchCreates int
	generates    int
	deletedFiles []string
	models       []string
}

func newSummarizeStub(t *testing.T) *summarizeStub {
	t.Helper()

	stub := &summarizeStub{
		t:      t,
		answer: `{"summary":"<h3>Decisions</h3>"}`,
	}
	stub.server = httptest.NewServer(http.HandlerFunc(stub.handle))
	t.Cleanup(stub.server.Close)

	return stub
}

func (s *summarizeStub) handle(w http.ResponseWriter, r *http.Request) {
	switch {
	case r.URL.Path == "/upload/final":
		w.Header().Set("X-Goog-Upload-Status", "final")
		writeJSON(w, `{"file":{"name":"files/uploaded","uri":"https://example.test/files/uploaded","mimeType":"audio/wav"}}`)
	case strings.Contains(r.URL.Path, "/upload/") && strings.HasSuffix(r.URL.Path, "/files"):
		s.count(&s.uploads)
		w.Header().Set("X-Goog-Upload-Url", s.server.URL+"/upload/final")
		writeJSON(w, `{"name":"files/created"}`)
	case strings.HasSuffix(r.URL.Path, ":batchGenerateContent"):
		s.count(&s.batchCreates)
		s.recordModel(r.URL.Path)
		writeJSON(w, `{"name":"batches/1","metadata":{"state":"JOB_STATE_PENDING"}}`)
	case r.Method == http.MethodGet && strings.Contains(r.URL.Path, "/batches/"):
		writeJSON(w, `{"name":"batches/1","metadata":{"state":"JOB_STATE_PENDING"}}`)
	case strings.HasSuffix(r.URL.Path, ":generateContent"):
		s.count(&s.generates)
		s.recordModel(r.URL.Path)
		if s.generateDelay > 0 {
			time.Sleep(s.generateDelay)
		}
		if s.failGenerate {
			w.WriteHeader(http.StatusBadRequest)
			writeJSON(w, `{"error":{"code":400,"message":"model rejected the request","status":"INVALID_ARGUMENT"}}`)
			return
		}
		answer, _ := json.Marshal(s.answer)
		writeJSON(w, `{"candidates":[{"content":{"role":"model","parts":[{"text":`+string(answer)+
			`}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":30,"thoughtsTokenCount":10,"totalTokenCount":160}}`)
	case r.Method == http.MethodDelete:
		s.mu.Lock()
		s.deletedFiles = append(s.deletedFiles, r.URL.Path)
		s.mu.Unlock()
		writeJSON(w, `{}`)
	default:
		s.t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
		w.WriteHeader(http.StatusNotFound)
	}
}

func (s *summarizeStub) count(field *int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	*field++
}

// counts reads the request counters the background job also writes.
func (s *summarizeStub) counts() (uploads, batchCreates, generates int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.uploads, s.batchCreates, s.generates
}

// recordModel keeps the model the request path names.
func (s *summarizeStub) recordModel(path string) {
	model := ""
	if i := strings.LastIndex(path, "models/"); i >= 0 {
		model = path[i+len("models/"):]
	}
	if i := strings.Index(model, ":"); i >= 0 {
		model = model[:i]
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.models = append(s.models, model)
}

func (s *summarizeStub) calledModels() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.models...)
}

func (s *summarizeStub) deleted() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.deletedFiles...)
}

func writeJSON(w http.ResponseWriter, body string) {
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write([]byte(body))
}

// newSummarizeTestProvider points a provider at the stub; a nil redis client
// keeps the batch mode working on its own.
func newSummarizeTestProvider(t *testing.T, stub *summarizeStub, serviceOptions map[string]interface{}, rds redis.UniversalClient) *GoogleProvider {
	t.Helper()

	logger := logrus.New()
	logger.SetLevel(logrus.PanicLevel)

	provider, err := NewProvider(context.Background(),
		&insights.ProviderAccount{
			Credentials: insights.CredentialsConfig{APIKey: "test-key"},
			Options:     map[string]interface{}{"endpoint": stub.server.URL},
		},
		&insights.ServiceConfig{Options: serviceOptions},
		logger.WithField("test", "google-summarize"),
		rds,
	)
	if err != nil {
		t.Fatalf("NewProvider() error = %v", err)
	}

	return provider.(*GoogleProvider)
}

// writeTestMeetingAudio creates the file to upload; its bytes never reach a model.
func writeTestMeetingAudio(t *testing.T) string {
	t.Helper()

	path := filepath.Join(t.TempDir(), "meeting.wav")
	if err := os.WriteFile(path, []byte("RIFF....WAVEfmt "), 0o600); err != nil {
		t.Fatalf("write test file: %v", err)
	}

	return path
}

func waitForJobStatus(t *testing.T, provider *GoogleProvider, jobId string, want insights.BatchJobStatus) *insights.BatchJobResponse {
	t.Helper()

	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		res, err := provider.CheckBatchJobStatus(context.Background(), jobId)
		if err != nil {
			t.Fatalf("CheckBatchJobStatus() error = %v", err)
		}
		if res.Status == want {
			return res
		}
		time.Sleep(10 * time.Millisecond)
	}

	t.Fatalf("job %s did not reach the %q status", jobId, want)
	return nil
}

func TestStartBatchSummarizeSelectsTheMode(t *testing.T) {
	tests := []struct {
		name           string
		serviceOptions map[string]interface{}
		wantBatch      bool
	}{
		{"defaults to the batch api", nil, true},
		{"keeps the batch mode", map[string]interface{}{"summarize_mode": " Batch "}, true},
		{"uses the standard mode", map[string]interface{}{"summarize_mode": "standard"}, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stub := newSummarizeStub(t)
			rds := redis.NewClient(&redis.Options{Addr: miniredis.RunT(t).Addr()})
			t.Cleanup(func() { _ = rds.Close() })
			provider := newSummarizeTestProvider(t, stub, tt.serviceOptions, rds)

			jobId, fileName, err := provider.StartBatchSummarizeAudioFile(context.Background(), writeTestMeetingAudio(t), "gemini-test", "")
			if err != nil {
				t.Fatalf("StartBatchSummarizeAudioFile() error = %v", err)
			}
			if fileName != "files/uploaded" {
				t.Errorf("fileName = %q, want the uploaded file", fileName)
			}

			if tt.wantBatch {
				uploads, batchCreates, generates := stub.counts()
				if jobId != "batches/1" {
					t.Errorf("jobId = %q, want the batch job name", jobId)
				}
				if uploads != 1 || batchCreates != 1 || generates != 0 {
					t.Errorf("uploads = %d, batchCreates = %d, generates = %d, want 1, 1 and 0", uploads, batchCreates, generates)
				}
				return
			}

			// the standard job generates in the background
			waitForJobStatus(t, provider, jobId, insights.BatchJobStatusCompleted)

			uploads, batchCreates, generates := stub.counts()
			if jobId == "batches/1" || len(jobId) != 36 {
				t.Errorf("jobId = %q, want a generated uuid", jobId)
			}
			if uploads != 1 || batchCreates != 0 || generates != 1 {
				t.Errorf("uploads = %d, batchCreates = %d, generates = %d, want 1, 0 and 1", uploads, batchCreates, generates)
			}
		})
	}
}

// TestStartBatchSummarizeResolvesTheModel checks both modes, which upload the
// model name the caller passed.
func TestStartBatchSummarizeResolvesTheModel(t *testing.T) {
	tests := []struct {
		name      string
		mode      string
		model     string
		wantModel string
	}{
		{name: "batch falls back on a blank model", mode: "batch", model: "", wantModel: DefaultChatModel},
		{name: "batch falls back on the default keyword", mode: "batch", model: "default", wantModel: DefaultChatModel},
		{name: "standard falls back on a mixed case default keyword", mode: "standard", model: " DeFaUlT ", wantModel: DefaultChatModel},
		{name: "batch keeps an explicit model and trims it", mode: "batch", model: " gemini-custom-summary ", wantModel: "gemini-custom-summary"},
		{name: "standard keeps an explicit model and trims it", mode: "standard", model: " gemini-custom-summary ", wantModel: "gemini-custom-summary"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			stub := newSummarizeStub(t)
			rds := redis.NewClient(&redis.Options{Addr: miniredis.RunT(t).Addr()})
			t.Cleanup(func() { _ = rds.Close() })
			provider := newSummarizeTestProvider(t, stub, map[string]interface{}{"summarize_mode": tt.mode}, rds)

			jobId, _, err := provider.StartBatchSummarizeAudioFile(context.Background(), writeTestMeetingAudio(t), tt.model, "")
			if err != nil {
				t.Fatalf("StartBatchSummarizeAudioFile() error = %v", err)
			}
			if tt.mode == "standard" {
				waitForJobStatus(t, provider, jobId, insights.BatchJobStatusCompleted)
			}

			models := stub.calledModels()
			if len(models) == 0 {
				t.Fatal("no summarize request was sent")
			}
			for _, got := range models {
				if got != tt.wantModel {
					t.Errorf("request model = %q, want %q", got, tt.wantModel)
				}
			}
		})
	}
}

func TestStandardSummarizeJobLifecycle(t *testing.T) {
	stub := newSummarizeStub(t)
	stub.answer = "```json\n{\"summary\":\"<h3>Decisions</h3>\"}\n```"
	stub.generateDelay = 100 * time.Millisecond

	mr := miniredis.RunT(t)
	rds := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rds.Close() })

	provider := newSummarizeTestProvider(t, stub, map[string]interface{}{"summarize_mode": "standard"}, rds)
	jobId, _, err := provider.StartBatchSummarizeAudioFile(context.Background(), writeTestMeetingAudio(t), "gemini-test", "keep it short")
	if err != nil {
		t.Fatalf("StartBatchSummarizeAudioFile() error = %v", err)
	}

	res, err := provider.CheckBatchJobStatus(context.Background(), jobId)
	if err != nil {
		t.Fatalf("CheckBatchJobStatus() error = %v", err)
	}
	if res.Status != insights.BatchJobStatusRunning {
		t.Errorf("initial status = %q, want %q", res.Status, insights.BatchJobStatusRunning)
	}

	done := waitForJobStatus(t, provider, jobId, insights.BatchJobStatusCompleted)
	if done.Summary != "<h3>Decisions</h3>" {
		t.Errorf("summary = %q, want the parsed summary", done.Summary)
	}
	// The thinking tokens are billed as output, so they join the completion while
	// the reported total stays untouched.
	if done.PromptTokens != 120 || done.CompletionTokens != 40 || done.TotalTokens != 160 {
		t.Errorf("tokens = %d/%d/%d, want 120/40/160", done.PromptTokens, done.CompletionTokens, done.TotalTokens)
	}

	// the state has to outlive the janitor polling interval
	if ttl := mr.TTL(standardSummarizeJobKeyPrefix + jobId); ttl <= 0 || ttl > standardSummarizeJobExpiry {
		t.Errorf("job ttl = %s, want up to %s", ttl, standardSummarizeJobExpiry)
	}
}

func TestStandardSummarizeJobStoresTheUpstreamFailure(t *testing.T) {
	stub := newSummarizeStub(t)
	stub.failGenerate = true

	rds := redis.NewClient(&redis.Options{Addr: miniredis.RunT(t).Addr()})
	t.Cleanup(func() { _ = rds.Close() })

	provider := newSummarizeTestProvider(t, stub, map[string]interface{}{"summarize_mode": "standard"}, rds)
	jobId, _, err := provider.StartBatchSummarizeAudioFile(context.Background(), writeTestMeetingAudio(t), "gemini-test", "")
	if err != nil {
		t.Fatalf("StartBatchSummarizeAudioFile() error = %v", err)
	}

	failed := waitForJobStatus(t, provider, jobId, insights.BatchJobStatusFailed)
	if !strings.Contains(failed.Error, "model rejected the request") {
		t.Errorf("error = %q, want the upstream error", failed.Error)
	}
	if failed.Summary != "" {
		t.Errorf("summary = %q, want none", failed.Summary)
	}
}

func TestStandardSummarizeRequiresRedis(t *testing.T) {
	stub := newSummarizeStub(t)
	provider := newSummarizeTestProvider(t, stub, map[string]interface{}{"summarize_mode": "standard"}, nil)

	_, _, err := provider.StartBatchSummarizeAudioFile(context.Background(), writeTestMeetingAudio(t), "gemini-test", "")
	if err == nil || !strings.Contains(err.Error(), "redis") {
		t.Fatalf("StartBatchSummarizeAudioFile() error = %v, want a redis error", err)
	}
	if uploads, _, generates := stub.counts(); uploads != 0 || generates != 0 {
		t.Errorf("uploads = %d, generates = %d, want no work before the redis check", uploads, generates)
	}
}

func TestStandardSummarizeDeletesTheFileWhenTheJobStateFails(t *testing.T) {
	stub := newSummarizeStub(t)

	mr := miniredis.RunT(t)
	rds := redis.NewClient(&redis.Options{Addr: mr.Addr(), MaxRetries: -1})
	t.Cleanup(func() { _ = rds.Close() })
	mr.Close()

	provider := newSummarizeTestProvider(t, stub, map[string]interface{}{"summarize_mode": "standard"}, rds)
	_, _, err := provider.StartBatchSummarizeAudioFile(context.Background(), writeTestMeetingAudio(t), "gemini-test", "")
	if err == nil {
		t.Fatal("expected an error when the job state cannot be stored")
	}
	if deleted := stub.deleted(); len(deleted) != 1 || !strings.Contains(deleted[0], "uploaded") {
		t.Fatalf("deleted files = %v, want the uploaded file", deleted)
	}
	if _, _, generates := stub.counts(); generates != 0 {
		t.Errorf("generates = %d, want no generate call", generates)
	}
}

func TestCheckBatchJobStatusDoesNotNeedRedis(t *testing.T) {
	stub := newSummarizeStub(t)

	mr := miniredis.RunT(t)
	rds := redis.NewClient(&redis.Options{Addr: mr.Addr(), MaxRetries: -1})
	t.Cleanup(func() { _ = rds.Close() })
	mr.Close()

	provider := newSummarizeTestProvider(t, stub, nil, rds)
	res, err := provider.CheckBatchJobStatus(context.Background(), "batches/1")
	if err != nil {
		t.Fatalf("CheckBatchJobStatus() error = %v", err)
	}
	if res.Status != insights.BatchJobStatusRunning {
		t.Errorf("status = %q, want %q", res.Status, insights.BatchJobStatusRunning)
	}

	// a standard uuid job still has to report the redis failure
	_, err = provider.CheckBatchJobStatus(context.Background(), uuid.NewString())
	if err == nil || !strings.Contains(err.Error(), "summarize job") {
		t.Fatalf("CheckBatchJobStatus() error = %v, want the redis error", err)
	}
}

func TestCheckBatchJobStatusFallsBackToTheProviderAPI(t *testing.T) {
	stub := newSummarizeStub(t)

	rds := redis.NewClient(&redis.Options{Addr: miniredis.RunT(t).Addr()})
	t.Cleanup(func() { _ = rds.Close() })

	provider := newSummarizeTestProvider(t, stub, nil, rds)
	res, err := provider.CheckBatchJobStatus(context.Background(), "batches/1")
	if err != nil {
		t.Fatalf("CheckBatchJobStatus() error = %v", err)
	}
	if res.Status != insights.BatchJobStatusRunning {
		t.Errorf("status = %q, want %q", res.Status, insights.BatchJobStatusRunning)
	}
}
