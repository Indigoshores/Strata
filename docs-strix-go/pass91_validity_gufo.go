package main

// Gufo/Strycast backend for the validity suite. It drives the same prompts, categories and validity gates as the
// Strata backend, but reads speed and speculation counters from the response's usage block (non streaming), which is
// what the earlier Strycast rounds used. Select it with SuiteConfig.Backend == "gufo".

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type gufoUsage struct {
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	CompletionTPS    float64 `json:"completion_tokens_per_second"`
	PromptTPS        float64 `json:"prompt_tokens_per_second"`
	DraftTokens      int     `json:"draft_tokens"`
	DraftAccepted    int     `json:"draft_tokens_accepted"`
	Details          struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	Gufo struct {
		DecodeMs  float64 `json:"decode_ms"`
		PrefillMs float64 `json:"prefill_ms"`
		TTFTMs    float64 `json:"ttft_ms"`
	} `json:"gufo"`
}

type gufoResponse struct {
	Choices []struct {
		Message struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"message"`
	} `json:"choices"`
	Usage gufoUsage `json:"usage"`
}

// runGufoRequest sends one non streaming request to a Gufo server and maps usage counters onto a SuiteRow.
func runGufoRequest(ctx context.Context, cfg SuiteConfig, prompt string, temp float64) (SuiteRow, error) {
	var row SuiteRow
	body := map[string]any{
		"model":                "gufo",
		"messages":             []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens":           cfg.MaxGen,
		"temperature":          temp,
		"top_p":                0.95,
		"seed":                 42,
		"stream":               false,
		"cache_prompt":         false,
		"reasoning_effort":     cfg.Reasoning,
		"presence_penalty":     0,
		"repeat_penalty":       1,
		"chat_template_kwargs": map[string]any{"enable_thinking": true},
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return row, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(cfg.ServerURL, "/")+"/v1/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return row, err
	}
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return row, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return row, err
	}
	if resp.StatusCode != http.StatusOK {
		return row, fmt.Errorf("HTTP %d: %s", resp.StatusCode, truncateRunes(string(raw), 300))
	}
	wallMs := float64(time.Since(start).Microseconds()) / 1000.0
	var gr gufoResponse
	if err := json.Unmarshal(raw, &gr); err != nil {
		return row, fmt.Errorf("decode response: %w", err)
	}
	text := ""
	if len(gr.Choices) > 0 {
		text = gr.Choices[0].Message.ReasoningContent + gr.Choices[0].Message.Content
	}
	u := gr.Usage
	row.PromptTokens = u.PromptTokens
	row.ReusedTokens = u.Details.CachedTokens
	row.GenTokens = u.CompletionTokens
	row.EnginePrefill = round2(u.PromptTPS)
	row.EngineDecode = round2(u.CompletionTPS)
	row.DraftsAccepted = u.DraftAccepted
	row.DraftsTotal = u.DraftTokens
	if u.DraftTokens > 0 {
		row.AcceptancePct = round2(float64(u.DraftAccepted) / float64(u.DraftTokens) * 100)
	}
	if rest := wallMs - u.Gufo.TTFTMs; rest > 0 && u.CompletionTokens > 1 {
		row.ClientDecode = round2(float64(u.CompletionTokens-1) / (rest / 1000.0))
	}
	row.Overlap6Gram = round2(WordNGramOverlap(prompt, text, 6) * 100)
	row.OutputHead = strings.ReplaceAll(truncateRunes(text, 120), "\n", " ")
	row.CorpusWrapped = CorpusWrapped(prompt)
	return row, nil
}

// ---- fast calibration (no prefill cost) ----

var cptCachePath = `C:\Users\Butch\Documents\02_Apps\Strata\docs-strix-go\suite_cpt_cache.json`

// chatTemplateOverheadTokens approximates the tokens the chat template adds around the user message.
const chatTemplateOverheadTokens = 12

func loadCPTCache() map[string]float64 {
	m := map[string]float64{}
	if raw, err := os.ReadFile(cptCachePath); err == nil {
		_ = json.Unmarshal(raw, &m)
	}
	return m
}

func saveCPTCache(m map[string]float64) {
	if raw, err := json.MarshalIndent(m, "", "  "); err == nil {
		_ = os.WriteFile(cptCachePath, raw, 0644)
	}
}

// gufoTokenCount tokenizes text with the server's own tokenizer (milliseconds, no model run).
func gufoTokenCount(ctx context.Context, base, text string) (int, error) {
	payload, _ := json.Marshal(map[string]any{"content": text, "add_special": true})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(base, "/")+"/tokenize", bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("tokenize HTTP %d", resp.StatusCode)
	}
	var out struct {
		Tokens []int `json:"tokens"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return 0, err
	}
	return len(out.Tokens), nil
}

// calibrateCharsPerToken returns the chars-per-token that lands a category's prompt on the tier.
// Order: cached value (shared by both engines, same tokenizer) -> Gufo /tokenize (free) -> 1-token requests.
func calibrateCharsPerToken(ctx context.Context, cfg SuiteConfig, cat string, tier int, corpus SuiteCorpus) float64 {
	key := fmt.Sprintf("%s|%d", cat, tier)
	cache := loadCPTCache()
	if v, ok := cache[key]; ok && v > 0 {
		return v
	}
	if cfg.Backend == "gufo" {
		cpt := 3.2
		ok := true
		for i := 0; i < 4; i++ {
			n, err := gufoTokenCount(ctx, cfg.ServerURL, BuildSuitePrompt(cat, tier, fmt.Sprintf("cal%d", i), corpus, cpt))
			if err != nil || n <= 0 {
				ok = false
				break
			}
			cpt = cpt * float64(tier-chatTemplateOverheadTokens) / float64(n)
		}
		if ok {
			cache[key] = cpt
			saveCPTCache(cache)
			return cpt
		}
	}
	cpt := calibrateByRequests(ctx, cfg, cat, tier, corpus)
	cache[key] = cpt
	saveCPTCache(cache)
	return cpt
}
