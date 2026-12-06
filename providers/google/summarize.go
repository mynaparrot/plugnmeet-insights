package google

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/mynaparrot/plugnmeet-insights"
	"github.com/redis/go-redis/v9"
	"github.com/sirupsen/logrus"
	"google.golang.org/genai"
)

const (
	defaultSummarizePrompt = "Summarize this meeting conversation. Identify all key decisions and create a list of action items."

	// These follow the OpenAI batch jobs; the janitor polls until a job ends, so the state outlives a night.
	standardSummarizeJobKeyPrefix = "pnm:insights:google_summarize:"
	standardSummarizeJobExpiry    = time.Hour * 24
)

// StartBatchSummarizeAudioFile implements the provider interface, serving both the batch API and the standard mode.
func (p *GoogleProvider) StartBatchSummarizeAudioFile(ctx context.Context, filePath, summarizeModel, userPrompt string) (string, string, error) {
	summarizeModel = insights.ResolveOptionDefault(summarizeModel, defaultChatModel)

	if insights.SummarizeMode(p.service) == insights.SummarizeModeStandard {
		return p.startStandardSummarize(ctx, filePath, summarizeModel, userPrompt)
	}

	log := p.logger.WithFields(logrus.Fields{
		"filePath": filePath,
		"model":    summarizeModel,
	})
	log.Infof("using summarizationPrompt: '%s'", userPrompt)

	// 1. Upload the file to Google Cloud Storage.
	f, err := p.uploadSummarizeFile(ctx, filePath, log)
	if err != nil {
		return "", "", err
	}

	// Construct the inlined request for the batch job.
	contents, config := summarizeContents(f.URI, f.MIMEType, summarizePrompt(userPrompt))
	inlineRequests := []*genai.InlinedRequest{
		{
			Contents: contents,
			Config:   config,
		},
	}

	// Create the batch job using the correct client.Batches.Create method.
	batchJob, err := p.client.Batches.Create(
		ctx,
		summarizeModel,
		&genai.BatchJobSource{
			InlinedRequests: inlineRequests,
		},
		nil,
	)
	if err != nil {
		// The janitor never learns about this file, so drop it here.
		p.deleteUploadedFile(ctx, f.Name, log)
		return "", "", fmt.Errorf("failed to create batch job: %w", err)
	}
	log.WithField("job-id", batchJob.Name).Infoln("successfully created batch job")

	return batchJob.Name, f.Name, nil
}

// CheckBatchJobStatus implements the provider interface.
func (p *GoogleProvider) CheckBatchJobStatus(ctx context.Context, jobId string) (*insights.BatchJobResponse, error) {
	res, ok, err := p.loadStandardSummarizeJob(ctx, jobId)
	if err != nil {
		return nil, err
	}
	if ok {
		return res, nil
	}

	job, err := p.client.Batches.Get(ctx, jobId, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to get batch job status: %w", err)
	}

	res = &insights.BatchJobResponse{
		Status: insights.BatchJobStatusRunning,
	}

	if job.State == genai.JobStateSucceeded {
		inlinedResponses := job.Dest.InlinedResponses
		// from the batch API, we'll always get the result in the first response
		if len(inlinedResponses) > 0 {
			inlinedRes := inlinedResponses[0]
			if inlinedRes.Error != nil {
				res.Error = fmt.Sprintf("%v: %s", inlinedRes.Error.Code, inlinedRes.Error.Message)
				res.Status = insights.BatchJobStatusFailed
				return res, nil
			}

			p.applySummaryResponse(res, inlinedRes.Response)
		}
	} else if job.State == genai.JobStateFailed {
		res.Status = insights.BatchJobStatusFailed
		if job.Error != nil {
			res.Error = job.Error.Message
		} else {
			res.Error = "job failed with an unknown error"
		}
	}

	return res, nil
}

// DeleteUploadedFile implements the provider interface.
func (p *GoogleProvider) DeleteUploadedFile(ctx context.Context, fileName string) error {
	_, err := p.client.Files.Delete(ctx, fileName, nil)
	if err != nil {
		return err
	}
	return nil
}

// startStandardSummarize runs one background GenerateContent call and keeps the job state in Redis.
func (p *GoogleProvider) startStandardSummarize(ctx context.Context, filePath, summarizeModel, userPrompt string) (string, string, error) {
	if p.redis == nil {
		return "", "", fmt.Errorf("redis is required for the %q summarize mode", insights.SummarizeModeStandard)
	}

	jobId := uuid.NewString()
	log := p.logger.WithFields(logrus.Fields{
		"jobId":    jobId,
		"filePath": filePath,
		"model":    summarizeModel,
	})

	f, err := p.uploadSummarizeFile(ctx, filePath, log)
	if err != nil {
		return "", "", err
	}

	// The initial state makes the job visible before the generate call finishes.
	if err := p.saveSummarizeJob(ctx, jobId, &insights.BatchJobResponse{Status: insights.BatchJobStatusRunning}); err != nil {
		p.deleteUploadedFile(ctx, f.Name, log)
		return "", "", err
	}

	go p.runStandardSummarize(jobId, f.URI, f.MIMEType, summarizeModel, summarizePrompt(userPrompt), log)

	return jobId, f.Name, nil
}

// runStandardSummarize runs and stores the result of one standard job.
func (p *GoogleProvider) runStandardSummarize(jobId, fileURI, mimeType, summarizeModel, prompt string, log *logrus.Entry) {
	contents, config := summarizeContents(fileURI, mimeType, prompt)

	res := &insights.BatchJobResponse{Status: insights.BatchJobStatusFailed}
	resp, err := p.client.Models.GenerateContent(context.Background(), summarizeModel, contents, config)
	if err != nil {
		res.Error = err.Error()
		log.WithError(err).Error("failed to summarize the uploaded file")
	} else if !p.applySummaryResponse(res, resp) {
		res.Error = "the summarization response has no summary content"
		log.Error(res.Error)
	}

	if err := p.saveSummarizeJob(context.Background(), jobId, res); err != nil {
		log.WithError(err).Error("failed to store the summarize job result")
	}
	log.WithField("status", res.Status).Infoln("standard summarize job finished")
}

// summarizePrompt wraps the user instruction in the JSON contract the summary parsers rely on.
func summarizePrompt(userPrompt string) string {
	if userPrompt == "" {
		userPrompt = defaultSummarizePrompt
	}
	return fmt.Sprintf("You are a professional meeting summarization assistant. Your response must be a single, valid JSON object with one key: 'summary'. The value of the 'summary' key should be a clean, well-formatted HTML string using basic tags like <h3> for section headings, <ul>, <li>, <p>, and <strong>. The user's instruction for the summary is: \n\n---\n\n%s", userPrompt)
}

// summarizeContents asks for the summary of an uploaded file.
func summarizeContents(fileURI, mimeType, prompt string) ([]*genai.Content, *genai.GenerateContentConfig) {
	contents := []*genai.Content{
		genai.NewContentFromParts([]*genai.Part{
			genai.NewPartFromURI(fileURI, mimeType),
		}, genai.RoleUser),
	}
	config := &genai.GenerateContentConfig{
		SystemInstruction: &genai.Content{
			Parts: []*genai.Part{
				genai.NewPartFromText(prompt),
			},
		},
	}
	return contents, config
}

// applySummaryResponse copies the summary and token usage, reporting whether one was present.
func (p *GoogleProvider) applySummaryResponse(res *insights.BatchJobResponse, resp *genai.GenerateContentResponse) bool {
	if resp == nil {
		return false
	}
	if resp.UsageMetadata != nil {
		res.PromptTokens = uint32(resp.UsageMetadata.PromptTokenCount)
		res.CompletionTokens = uint32(resp.UsageMetadata.CandidatesTokenCount)
		res.TotalTokens = uint32(resp.UsageMetadata.TotalTokenCount)
	}
	if len(resp.Candidates) == 0 {
		return false
	}
	candidate := resp.Candidates[0]
	if candidate.Content == nil || len(candidate.Content.Parts) == 0 {
		return false
	}

	res.Summary = p.parseSummaryText(candidate.Content.Parts[0].Text)
	res.Status = insights.BatchJobStatusCompleted
	return true
}

// parseSummaryText reads the JSON summary and falls back to the raw text when it is not valid JSON.
func (p *GoogleProvider) parseSummaryText(raw string) string {
	jsonString := strings.TrimSpace(raw)
	jsonString = strings.TrimPrefix(jsonString, "```json")
	jsonString = strings.TrimSuffix(jsonString, "```")

	var summaryData struct {
		Summary string `json:"summary"`
	}

	if err := json.Unmarshal([]byte(jsonString), &summaryData); err != nil {
		p.logger.WithError(err).Warn("failed to unmarshal summary JSON, using raw text as fallback")
		return raw
	}
	return summaryData.Summary
}

// uploadSummarizeFile uploads the meeting audio and logs where it landed.
func (p *GoogleProvider) uploadSummarizeFile(ctx context.Context, filePath string, log *logrus.Entry) (*genai.File, error) {
	f, err := p.client.Files.UploadFromPath(ctx, filePath, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to upload file to google: %w", err)
	}
	log.WithFields(logrus.Fields{
		"url":            f.URI,
		"mime-type":      f.MIMEType,
		"expirationTime": f.ExpirationTime.Format(time.RFC3339),
	}).Infoln("successfully uploaded file")

	return f, nil
}

// deleteUploadedFile drops a file whose job never started so it is not left on the provider storage.
func (p *GoogleProvider) deleteUploadedFile(ctx context.Context, fileName string, log *logrus.Entry) {
	if fileName == "" {
		return
	}
	if err := p.DeleteUploadedFile(ctx, fileName); err != nil {
		log.WithError(err).Warn("failed to delete the uploaded file")
	}
}

// saveSummarizeJob stores the state of a standard job for the pollers.
func (p *GoogleProvider) saveSummarizeJob(ctx context.Context, jobId string, res *insights.BatchJobResponse) error {
	data, err := json.Marshal(res)
	if err != nil {
		return fmt.Errorf("failed to marshal the summarize job: %w", err)
	}
	if err := p.redis.Set(ctx, standardSummarizeJobKeyPrefix+jobId, data, standardSummarizeJobExpiry).Err(); err != nil {
		return fmt.Errorf("failed to store the summarize job: %w", err)
	}
	return nil
}

// loadStandardSummarizeJob returns the stored state of a standard job; a batch job has none.
func (p *GoogleProvider) loadStandardSummarizeJob(ctx context.Context, jobId string) (*insights.BatchJobResponse, bool, error) {
	if p.redis == nil {
		return nil, false, nil
	}
	// Only standard jobs are stored, so a batch name like "batches/1" skips Redis entirely.
	if _, err := uuid.Parse(jobId); err != nil {
		return nil, false, nil
	}

	data, err := p.redis.Get(ctx, standardSummarizeJobKeyPrefix+jobId).Result()
	if errors.Is(err, redis.Nil) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, fmt.Errorf("failed to read the summarize job: %w", err)
	}

	var res insights.BatchJobResponse
	if err := json.Unmarshal([]byte(data), &res); err != nil {
		return nil, false, fmt.Errorf("failed to unmarshal the summarize job: %w", err)
	}
	return &res, true, nil
}
