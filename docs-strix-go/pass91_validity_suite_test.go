package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func suiteCorpusForTests() SuiteCorpus { return DefaultSuiteCorpus() }

// Offline gates: these prove the new prompts are not the repeated-template prompt and that the validity checks fire.

func TestPatternCopyControlIsHighlySelfRepetitive(t *testing.T) {
	p := BuildZeroReusePrompt(2048, "N1")
	if n := strings.Count(p, "func DispatchLayer"); n < 20 {
		t.Fatalf("expected the original Pass 9.1 prompt to repeat its template many times, got %d", n)
	}
}

func TestSuiteNovelPromptsAreNotTemplateRepeats(t *testing.T) {
	c := suiteCorpusForTests()
	if len(c.Code) == 0 || len(c.Prose) == 0 {
		t.Skip("corpus files not present on this machine")
	}
	for _, cat := range []string{CatNovelCode, CatProse, CatReasoning} {
		p := BuildSuitePrompt(cat, 4096, "NONCE", c, 3.2)
		if strings.Contains(p, "func DispatchLayer") {
			t.Fatalf("%s must not contain the repeated DispatchLayer template", cat)
		}
		if !strings.HasPrefix(p, "// REQUEST_NONCE=NONCE\n") {
			t.Fatalf("%s must start with the per-request nonce so the prefix cache cannot be reused", cat)
		}
	}
}

func TestSuiteNoncesDifferAtTokenZero(t *testing.T) {
	c := suiteCorpusForTests()
	a := BuildSuitePrompt(CatProse, 512, "AAAA", c, 3.2)
	b := BuildSuitePrompt(CatProse, 512, "BBBB", c, 3.2)
	if a[:30] == b[:30] {
		t.Fatalf("nonce must change the first tokens: %q vs %q", a[:30], b[:30])
	}
}

func TestWordNGramOverlap(t *testing.T) {
	prompt := "alpha beta gamma delta epsilon zeta eta theta"
	if got := WordNGramOverlap(prompt, "alpha beta gamma delta epsilon zeta", 6); got != 1 {
		t.Fatalf("verbatim copy must score 1, got %v", got)
	}
	if got := WordNGramOverlap(prompt, "one two three four five six seven", 6); got != 0 {
		t.Fatalf("disjoint output must score 0, got %v", got)
	}
}

func TestValidateRowGates(t *testing.T) {
	good := SuiteRow{PromptTokens: 2000, GenTokens: 300, DraftsTotal: 100}
	ValidateRow(&good, 2048)
	if !good.Valid {
		t.Fatalf("good row rejected: %s", good.Invalid)
	}
	for name, r := range map[string]SuiteRow{
		"reuse":    {PromptTokens: 2000, GenTokens: 300, DraftsTotal: 100, ReusedTokens: 512},
		"nodrafts": {PromptTokens: 2000, GenTokens: 300, DraftsTotal: 0},
		"short":    {PromptTokens: 2000, GenTokens: 10, DraftsTotal: 5},
		"tier":     {PromptTokens: 900, GenTokens: 300, DraftsTotal: 100},
		"wrapped":  {PromptTokens: 2000, GenTokens: 300, DraftsTotal: 100, CorpusWrapped: true},
	} {
		r := r
		ValidateRow(&r, 2048)
		if r.Valid {
			t.Fatalf("%s row must be invalid", name)
		}
	}
}

// TestPass91ValiditySuiteLive runs the matrix against a running Strata server.
// Enable with STRATA_PASS91_VALIDITY=1. Optional: STRATA_PASS91_TIERS=512,2048  STRATA_PASS91_REPS=3
// STRATA_PASS91_CATS=pattern_copy,novel_code  STRATA_PASS91_OUT=<json path>
func TestPass91ValiditySuiteLive(t *testing.T) {
	if os.Getenv("STRATA_PASS91_VALIDITY") != "1" {
		t.Skip("set STRATA_PASS91_VALIDITY=1 with a running Strata server to run the live suite")
	}
	cfg := SuiteConfig{
		ServerURL: DefaultServerURL, EngineLog: DefaultEngineLogPath,
		Tiers: StandardTiers(), Temps: []float64{0.2}, Reps: 2, MaxGen: 128, Reasoning: "medium",
		Categories: []string{CatNovelCode, CatReasoning, CatProse}, // quick profile; add pattern_copy via STRATA_PASS91_CATS
	}
	if os.Getenv("STRATA_PASS91_BACKEND") == "gufo" {
		cfg.Backend = "gufo"
		cfg.EngineLog = ""
		cfg.ServerURL = "http://127.0.0.1:8082"
	}
	if v := os.Getenv("STRATA_PASS91_URL"); v != "" {
		cfg.ServerURL = v
	}
	if v := os.Getenv("STRATA_PASS91_TIERS"); v != "" {
		cfg.Tiers = nil
		for _, s := range strings.Split(v, ",") {
			if n, err := strconv.Atoi(strings.TrimSpace(s)); err == nil && n > 0 {
				cfg.Tiers = append(cfg.Tiers, n)
			}
		}
	}
	if v := os.Getenv("STRATA_PASS91_REPS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			cfg.Reps = n
		}
	}
	if v := os.Getenv("STRATA_PASS91_CATS"); v != "" {
		cfg.Categories = strings.Split(v, ",")
	}
	if v := os.Getenv("STRATA_PASS91_TEMPS"); v != "" {
		cfg.Temps = nil
		for _, s := range strings.Split(v, ",") {
			if f, err := strconv.ParseFloat(strings.TrimSpace(s), 64); err == nil {
				cfg.Temps = append(cfg.Temps, f)
			}
		}
	}
	corpus := suiteCorpusForTests()
	if len(corpus.Code) == 0 || len(corpus.Prose) == 0 {
		t.Fatalf("corpus missing: code=%d prose=%d", len(corpus.Code), len(corpus.Prose))
	}

	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Minute)
	defer cancel()
	suiteStart := time.Now()
	rows, err := RunSuite(ctx, cfg, corpus, func(s string) { t.Log(s) })
	out := os.Getenv("STRATA_PASS91_OUT")
	if out == "" {
		name := "pass91_validity_results_"
		if cfg.Backend == "gufo" {
			name = "gufo_validity_results_"
		}
		out = filepath.Join(`C:\Users\Butch\Documents\02_Apps\Strata\docs-strix-go`, name+time.Now().Format("20060102_150405")+".json")
	}
	payload := struct {
		Config  SuiteConfig    `json:"config"`
		Rows    []SuiteRow     `json:"rows"`
		Summary []SuiteSummary `json:"summary"`
	}{cfg, rows, SummarizeSuite(rows)}
	raw, _ := json.MarshalIndent(payload, "", "  ")
	if werr := os.WriteFile(out, raw, 0644); werr != nil {
		t.Errorf("write results: %v", werr)
	}
	t.Logf("results written to %s", out)
	for _, s := range payload.Summary {
		t.Log(fmt.Sprintf("%-12s tier=%5d temp=%.1f valid=%d/%d prefill=%7.1f decode=%5.1f acc=%5.1f%% ovl6=%5.1f%%",
			s.Category, s.Tier, s.Temp, s.ValidRows, s.TotalRows, s.PrefillTps, s.DecodeTps, s.AcceptancePct, s.Overlap6Gram))
	}
	t.Logf("suite elapsed: %.1f s", time.Since(suiteStart).Seconds())
	for _, tp := range cfg.Temps {
		t.Log(SuiteTableMarkdown(payload.Summary, tp))
	}
	if err != nil {
		t.Fatalf("suite aborted: %v", err)
	}
}

// Evidence tying: the baseline table may only contain numbers that the recorded live run actually produced.
func TestMeasuredBaselinesMatchRecordedResults(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(`C:\Users\Butch\Documents\02_Apps\Strata\docs-strix-go`, "pass91_validity_results_20261101_091008.json"))
	if err != nil {
		t.Skipf("recorded results not present: %v", err)
	}
	var rec struct {
		Summary []SuiteSummary `json:"summary"`
	}
	if err := json.Unmarshal(raw, &rec); err != nil {
		t.Fatal(err)
	}
	byTier := map[int]SuiteSummary{}
	for _, s := range rec.Summary {
		if s.Category == CatNovelCode && s.Temp == 0.2 {
			byTier[s.Tier] = s
		}
	}
	near := func(a, b float64) bool { d := a - b; return d < 0.051 && d > -0.051 }
	for _, b := range MeasuredBaselines() {
		s, ok := byTier[b.ContextTier]
		if !ok {
			t.Fatalf("tier %d has a baseline but no recorded measurement", b.ContextTier)
		}
		if !near(b.PrefillTps, s.PrefillTps) || !near(b.NovelCodeDecodeTps, s.DecodeTps) || !near(b.NovelCodeAcceptancePct, s.AcceptancePct) {
			t.Fatalf("tier %d baseline %+v does not match recorded %+v", b.ContextTier, b, s)
		}
		if s.ValidRows != s.TotalRows {
			t.Fatalf("tier %d baseline built from invalid rows (%d/%d)", b.ContextTier, s.ValidRows, s.TotalRows)
		}
	}
}

// The live ladder must send a real-source prompt, never the repeated template.
func TestLiveBenchmarkDoesNotUseRepeatedTemplate(t *testing.T) {
	if len(DefaultSuiteCorpus().Code) == 0 {
		t.Skip("corpus files not present on this machine")
	}
	var captured chatCompletionRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &captured)
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
		fmt.Fprintf(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if _, err := RunLiveBenchmark(ctx, srv.URL, "", []int{512}, 16, 0.2, "medium"); err != nil {
		t.Fatalf("RunLiveBenchmark: %v", err)
	}
	if len(captured.Messages) != 1 {
		t.Fatalf("expected exactly one message (prompt sent once), got %d", len(captured.Messages))
	}
	p := captured.Messages[0].Content
	if strings.Contains(p, "func DispatchLayer") {
		t.Fatal("live ladder must not use the repeated DispatchLayer template prompt")
	}
	if !strings.HasPrefix(p, "// REQUEST_NONCE=") {
		t.Fatal("live ladder prompt must start with a per-request nonce")
	}
}

// Retracted figures must not reappear in the baseline table.
func TestBaselinesDoNotContainRetractedClaims(t *testing.T) {
	for _, b := range MeasuredBaselines() {
		for _, retracted := range []float64{82.1, 83.6, 79.6, 86.2, 87.5, 89.8, 74.2, 73.6, 73.9, 75.2, 84.3, 85.7} {
			if b.NovelCodeDecodeTps == retracted || b.NovelCodeAcceptancePct == retracted {
				t.Fatalf("tier %d contains retracted figure %.1f", b.ContextTier, retracted)
			}
		}
	}
}

// The Gufo backend must map usage counters onto the same row fields the Strata backend fills.
func TestGufoBackendMapsUsageCounters(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"choices":[{"message":{"content":"answer","reasoning_content":"think "}}],`+
			`"usage":{"prompt_tokens":2048,"completion_tokens":256,"completion_tokens_per_second":42.6,`+
			`"prompt_tokens_per_second":1219.36,"draft_tokens":209,"draft_tokens_accepted":151,`+
			`"prompt_tokens_details":{"cached_tokens":0},"gufo":{"decode_ms":6008.7,"prefill_ms":1679.6,"ttft_ms":1691.7}}}`)
	}))
	defer srv.Close()
	cfg := SuiteConfig{ServerURL: srv.URL, Backend: "gufo", MaxGen: 256, Reasoning: "medium"}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	row, err := cfg.request(ctx, "// REQUEST_NONCE=x\nprompt", 0.2, 256)
	if err != nil {
		t.Fatal(err)
	}
	if row.PromptTokens != 2048 || row.GenTokens != 256 || row.ReusedTokens != 0 || row.DraftsTotal != 209 || row.DraftsAccepted != 151 {
		t.Fatalf("bad mapping: %+v", row)
	}
	if row.EngineDecode != 42.6 || row.EnginePrefill != 1219.36 || row.AcceptancePct != 72.25 {
		t.Fatalf("bad rates: %+v", row)
	}
}

// Standing instruction: every benchmark covers 512, 1025, 4096, 8k and 16k tokens.
func TestStandardTiersAreTheRequiredLadder(t *testing.T) {
	want := []int{512, 1025, 4096, 8192, 16384}
	got := StandardTiers()
	if len(got) != len(want) {
		t.Fatalf("tiers %v != %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("tiers %v != %v", got, want)
		}
	}
}

// The quick profile must stay small: one warm-up request per tier plus tiers x categories x reps measured requests,
// and calibration must cost no model runs when /tokenize exists. This keeps a full ladder near 5 minutes per engine.
func TestQuickProfileRequestBudget(t *testing.T) {
	if len(DefaultSuiteCorpus().Code) == 0 {
		t.Skip("corpus files not present on this machine")
	}
	old := cptCachePath
	cptCachePath = filepath.Join(t.TempDir(), "cpt.json")
	defer func() { cptCachePath = old }()

	chat, tok := 0, 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/tokenize") {
			tok++
			var req struct {
				Content string `json:"content"`
			}
			_ = json.Unmarshal(raw, &req)
			fmt.Fprintf(w, `{"tokens":[%s]}`, strings.TrimSuffix(strings.Repeat("1,", len(req.Content)/3), ","))
			return
		}
		chat++
		fmt.Fprint(w, `{"choices":[{"message":{"content":"x"}}],"usage":{"prompt_tokens":1000,"completion_tokens":192,`+
			`"completion_tokens_per_second":50,"prompt_tokens_per_second":1000,"draft_tokens":100,"draft_tokens_accepted":80,`+
			`"prompt_tokens_details":{"cached_tokens":0},"gufo":{"ttft_ms":100}}}`)
	}))
	defer srv.Close()

	cfg := SuiteConfig{ServerURL: srv.URL, Backend: "gufo", Tiers: StandardTiers(), Temps: []float64{0.2}, Reps: 2, MaxGen: 192,
		Reasoning: "medium", Categories: []string{CatNovelCode, CatReasoning, CatProse}}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if _, err := RunSuite(ctx, cfg, DefaultSuiteCorpus(), nil); err != nil {
		t.Fatal(err)
	}
	want := len(cfg.Tiers) + len(cfg.Tiers)*len(cfg.Categories)*cfg.Reps // warm-ups + measured
	if chat != want {
		t.Fatalf("chat requests = %d, want %d (calibration must not run the model)", chat, want)
	}
	if tok == 0 {
		t.Fatal("calibration should use /tokenize")
	}
}

// A cold first repetition must not drag the reported prefill down.
func TestSummaryPrefillIgnoresColdFirstRepetition(t *testing.T) {
	rows := []SuiteRow{
		{Category: CatReasoning, Tier: 512, Temp: 0.2, Rep: 0, Valid: true, EnginePrefill: 472.4, EngineDecode: 63.1},
		{Category: CatReasoning, Tier: 512, Temp: 0.2, Rep: 1, Valid: true, EnginePrefill: 832.5, EngineDecode: 63.5},
	}
	s := SummarizeSuite(rows)
	if len(s) != 1 || s[0].PrefillTps != 832.5 {
		t.Fatalf("prefill should use the warm repetition only, got %+v", s)
	}
	if s[0].DecodeTps != 63.3 {
		t.Fatalf("decode should use all repetitions, got %v", s[0].DecodeTps)
	}
}
