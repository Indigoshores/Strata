package main

// Pass 9.1 validity suite.
//
// Why this exists: the original Pass 9.1 ladder (RunLiveBenchmark + BuildZeroReusePrompt) sends a prompt that is
// hundreds of copies of one 3-line Go template (only an index changes) and then asks the model to "follow the exact
// pattern above". The expected output is a near-verbatim continuation of text already in the prompt, which is the
// best possible case for the suffix-tree prompt-lookup drafter (--lookup-chain 3) and for MTP. The reported
// acceptance (74% at 512 rising to 86% at 16K, i.e. rising with more repeated copies) and decode (82 to 90 tok/s)
// are therefore an upper bound, not a representative figure. See BuildZeroReusePrompt's own comment, which states the
// prompt was designed to avoid "artificially breaking" MTP and lookup drafting.
//
// This suite keeps that prompt as an explicit "pattern_copy" control and adds categories whose output is NOT a copy
// of the prompt. Every request carries a per-request nonce, enforces ReusedTokens == 0, and records an
// output-from-prompt overlap score so contamination is visible in the data instead of assumed away.

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// Suite categories.
const (
	CatPatternCopy = "pattern_copy" // original Pass 9.1 prompt: best case for lookup/MTP (control, not a headline number)
	CatNovelCode   = "novel_code"   // diverse real source as context, task needs new code
	CatProse       = "prose"        // diverse real prose as context, task needs a rewrite in own words
	CatReasoning   = "reasoning"    // nonce-seeded arithmetic word problem; filler context is irrelevant
)

// SuiteCategories lists categories in report order.
func SuiteCategories() []string {
	return []string{CatPatternCopy, CatNovelCode, CatProse, CatReasoning}
}

// SuiteCorpus holds the real documents used as non-repetitive context.
type SuiteCorpus struct {
	Code  []string
	Prose []string
}

// LoadSuiteCorpus reads the given files, skipping missing ones. Order is preserved so prompts are deterministic.
func LoadSuiteCorpus(codePaths, prosePaths []string) SuiteCorpus {
	read := func(paths []string) []string {
		var out []string
		for _, p := range paths {
			b, err := os.ReadFile(p)
			if err != nil || len(b) == 0 {
				continue
			}
			name := p
			if i := strings.LastIndexAny(p, `\/`); i >= 0 {
				name = p[i+1:]
			}
			out = append(out, fmt.Sprintf("// ===== FILE: %s =====\n%s\n", name, strings.ReplaceAll(string(b), "\r\n", "\n")))
		}
		return out
	}
	return SuiteCorpus{Code: read(codePaths), Prose: read(prosePaths)}
}

// fillTo concatenates documents (cycling only if the corpus is too small) up to approximately targetChars.
func fillTo(docs []string, targetChars int) string {
	if len(docs) == 0 || targetChars <= 0 {
		return ""
	}
	var sb strings.Builder
	for i := 0; sb.Len() < targetChars; i++ {
		d := docs[i%len(docs)]
		if i >= len(docs) {
			// Corpus exhausted: this would introduce repetition, so mark it so the data can be excluded.
			d = "// (corpus wrap)\n" + d
		}
		remaining := targetChars - sb.Len()
		if len(d) > remaining {
			d = d[:remaining]
		}
		sb.WriteString(d)
	}
	return sb.String()
}

// CorpusWrapped reports whether a prompt required reusing corpus documents (which adds artificial repetition).
func CorpusWrapped(prompt string) bool { return strings.Contains(prompt, "// (corpus wrap)") }

// BuildSuitePrompt returns the prompt for one category, tier and nonce. charsPerToken is the calibrated
// density (about 3.2 for natural code and prose on the Qwen 3.8 tokenizer).
func BuildSuitePrompt(cat string, tier int, nonce string, c SuiteCorpus, charsPerToken float64) string {
	if tier < 64 {
		tier = 64
	}
	if charsPerToken <= 0 {
		charsPerToken = 3.2
	}
	header := fmt.Sprintf("// REQUEST_NONCE=%s\n", nonce)
	budget := int(float64(tier-120)*charsPerToken) - len(header)
	if budget < 0 {
		budget = 0
	}
	switch cat {
	case CatPatternCopy:
		return BuildZeroReusePrompt(int(float64(tier)*charsPerToken/3.2), nonce)
	case CatNovelCode:
		task := "\n\n// TASK: Using only the context above for reference, write a NEW Go function " +
			"`ParseTierList(s string) ([]int, error)` that parses a comma separated list of positive integers, " +
			"trims spaces, rejects empty items and duplicates, and returns them sorted. Then write a table driven " +
			"test for it. Do not copy any existing function from the context.\n"
		return header + fillTo(c.Code, budget-len(task)) + task
	case CatProse:
		task := "\n\n---\nTASK: In your own words, write a three paragraph executive summary of the material above for " +
			"a non-technical manager. Explain what was tried, what the results mean, and what should happen next. " +
			"Do not quote sentences from the material.\n"
		return header + "Reference material:\n" + fillTo(c.Prose, budget-len(task)) + task
	case CatReasoning:
		a, b, d := 137+len(nonce)%97, 29+len(nonce)%13, 11+len(nonce)%7
		task := fmt.Sprintf("\n\n---\nTASK (ignore the reference material unless it helps): A warehouse receives %d pallets each "+
			"day for %d days. Each pallet holds %d crates and each crate weighs 7.5 kg. On day 5 a shipment of %d "+
			"crates is removed. Find the total remaining weight in kg and show every step.\n", a, b, d, a*d/2)
		return header + "Reference material:\n" + fillTo(c.Prose, budget-len(task)) + task
	}
	return header
}

// WordNGramOverlap returns the fraction of the output's word n-grams that also appear in the prompt.
// A high value means the output is largely copied from the prompt, which inflates lookup/MTP acceptance.
func WordNGramOverlap(prompt, output string, n int) float64 {
	pw := strings.Fields(strings.ToLower(prompt))
	ow := strings.Fields(strings.ToLower(output))
	if n < 1 || len(ow) < n {
		return 0
	}
	seen := make(map[string]struct{}, len(pw))
	for i := 0; i+n <= len(pw); i++ {
		seen[strings.Join(pw[i:i+n], " ")] = struct{}{}
	}
	hit, total := 0, 0
	for i := 0; i+n <= len(ow); i++ {
		total++
		if _, ok := seen[strings.Join(ow[i:i+n], " ")]; ok {
			hit++
		}
	}
	if total == 0 {
		return 0
	}
	return float64(hit) / float64(total)
}

// SuiteRow is one measured request.
type SuiteRow struct {
	Category       string  `json:"category"`
	Tier           int     `json:"tier"`
	Temp           float64 `json:"temp"`
	Rep            int     `json:"rep"`
	PromptTokens   int     `json:"prompt_tokens"`
	ReusedTokens   int     `json:"reused_tokens"`
	GenTokens      int     `json:"gen_tokens"`
	EnginePrefill  float64 `json:"engine_prefill_tps"`
	EngineDecode   float64 `json:"engine_decode_tps"`
	ClientDecode   float64 `json:"client_decode_tps"`
	DraftsAccepted int     `json:"drafts_accepted"`
	DraftsTotal    int     `json:"drafts_total"`
	AcceptancePct  float64 `json:"acceptance_pct"`
	Overlap6Gram   float64 `json:"output_prompt_6gram_overlap"`
	CorpusWrapped  bool    `json:"corpus_wrapped"`
	Valid          bool    `json:"valid"`
	Invalid        string  `json:"invalid_reason,omitempty"`
	OutputHead     string  `json:"output_head"`
}

// SuiteConfig controls a suite run.
type SuiteConfig struct {
	ServerURL  string
	EngineLog  string
	Tiers      []int
	Temps      []float64
	Reps       int
	MaxGen     int
	Reasoning  string
	Categories []string
	Backend    string // "strata" (default) or "gufo"
}

// request sends one request through the configured backend.
func (cfg SuiteConfig) request(ctx context.Context, prompt string, temp float64, maxGen int) (SuiteRow, error) {
	c := cfg
	c.MaxGen = maxGen
	if cfg.Backend == "gufo" {
		return runGufoRequest(ctx, c, prompt, temp)
	}
	return runSuiteRequest(ctx, c, prompt, temp)
}

// calibrateByRequests measures the real token density of a category at a tier with two 1-token requests and
// returns the chars-per-token that lands the prompt on the tier. It is the slow fallback; see calibrateCharsPerToken.
func calibrateByRequests(ctx context.Context, cfg SuiteConfig, cat string, tier int, corpus SuiteCorpus) float64 {
	cpt := 3.2
	for i := 0; i < 2; i++ {
		nonce := fmt.Sprintf("cal%d_%d_%d", i, tier, time.Now().UnixNano()%10000000)
		row, err := cfg.request(ctx, BuildSuitePrompt(cat, tier, nonce, corpus, cpt), 0.0, 1)
		if err != nil || row.PromptTokens <= 0 {
			break
		}
		cpt = cpt * float64(tier) / float64(row.PromptTokens)
	}
	return cpt
}

// ValidateRow applies the validity gates. A row that fails is reported, never silently dropped.
func ValidateRow(r *SuiteRow, tier int) {
	r.Valid = true
	fail := func(why string) {
		if r.Valid {
			r.Valid = false
			r.Invalid = why
		}
	}
	if r.ReusedTokens != 0 {
		fail(fmt.Sprintf("prefix cache reuse %d tokens (zero-reuse violated)", r.ReusedTokens))
	}
	if r.CorpusWrapped {
		fail("corpus wrapped (artificial repetition in context)")
	}
	if r.DraftsTotal == 0 {
		fail("no engine drafts metric captured (log correlation failed or MTP inactive)")
	}
	if r.GenTokens < 64 {
		fail(fmt.Sprintf("only %d generated tokens, decode rate not meaningful", r.GenTokens))
	}
	if tier > 0 {
		lo, hi := int(float64(tier)*0.75), int(float64(tier)*1.25)
		if r.PromptTokens < lo || r.PromptTokens > hi {
			fail(fmt.Sprintf("prompt %d tokens outside +/-25%% of tier %d", r.PromptTokens, tier))
		}
	}
}

// runSuiteRequest sends one streaming request, keeps the generated text, and correlates the engine log line.
func runSuiteRequest(ctx context.Context, cfg SuiteConfig, prompt string, temp float64) (SuiteRow, error) {
	var row SuiteRow
	var logStart int64 = -1
	if cfg.EngineLog != "" {
		if st, err := os.Stat(cfg.EngineLog); err == nil {
			logStart = st.Size()
		}
	}
	body := chatCompletionRequest{
		Model:            "qwen3.8-flash-next-177b",
		Messages:         []chatMessage{{Role: "user", Content: prompt}},
		MaxTokens:        cfg.MaxGen,
		Temperature:      temp,
		Seed:             42,
		Stream:           true,
		ReasoningEffort:  cfg.Reasoning,
		StreamOptions:    map[string]interface{}{"include_usage": true},
		StrataCheckpoint: boolPtr(false),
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
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return row, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(b))
	}
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 256*1024), 2*1024*1024)
	var out strings.Builder
	var first time.Time
	chunks, usageGen, usagePrompt := 0, 0, 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		d := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if d == "" || d == "[DONE]" {
			continue
		}
		var ch sseChunk
		if json.Unmarshal([]byte(d), &ch) != nil {
			continue
		}
		if ch.Usage != nil {
			if ch.Usage.PromptTokens > 0 {
				usagePrompt = ch.Usage.PromptTokens
			}
			if ch.Usage.CompletionTokens > 0 {
				usageGen = ch.Usage.CompletionTokens
			}
		}
		for _, c := range ch.Choices {
			t := c.Delta.ReasoningContent + c.Delta.Content
			if t != "" {
				if first.IsZero() {
					first = time.Now()
				}
				chunks++
				out.WriteString(t)
			}
		}
	}
	if err := sc.Err(); err != nil {
		return row, err
	}
	end := time.Now()
	if first.IsZero() {
		first = end
	}
	gen := chunks
	if usageGen > 0 {
		gen = usageGen
	}
	row.GenTokens = gen
	row.PromptTokens = usagePrompt
	if w := end.Sub(first).Seconds(); w > 0 && gen > 1 {
		row.ClientDecode = round2(float64(gen-1) / w)
	}
	_ = start
	text := out.String()
	row.Overlap6Gram = round2(WordNGramOverlap(prompt, text, 6) * 100)
	row.OutputHead = strings.ReplaceAll(truncateRunes(text, 120), "\n", " ")
	row.CorpusWrapped = CorpusWrapped(prompt)

	// The engine log line is written after the response completes; retry briefly.
	if logStart >= 0 {
		for i := 0; i < 8; i++ {
			if m, ok := readLatestEngineMetricAfterOffset(cfg.EngineLog, logStart); ok {
				row.PromptTokens = m.PromptTokens
				row.ReusedTokens = m.ReusedTokens
				row.EnginePrefill = round2(m.PrefillTokPerS)
				row.EngineDecode = round2(m.DecodeTokPerS)
				row.DraftsAccepted = m.DraftsAccepted
				row.DraftsTotal = m.DraftsTotal
				row.AcceptancePct = round2(m.AcceptancePct)
				break
			}
			time.Sleep(750 * time.Millisecond)
		}
	}
	return row, nil
}

func truncateRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n])
}

// RunSuite executes the matrix tier-major: one 1-token request per tier warms that prompt shape (removes the cold
// first-request prefill penalty), then every category is measured at that tier. This keeps a full 5-tier ladder
// to about 5 minutes per engine with the quick profile (2 reps, 192 tokens, 3 categories).
func RunSuite(ctx context.Context, cfg SuiteConfig, corpus SuiteCorpus, progress func(string)) ([]SuiteRow, error) {
	var rows []SuiteRow
	for _, tier := range cfg.Tiers {
		warmed := false
		for _, cat := range cfg.Categories {
			cpt := calibrateCharsPerToken(ctx, cfg, cat, tier, corpus)
			if !warmed {
				_, _ = cfg.request(ctx, BuildSuitePrompt(cat, tier, fmt.Sprintf("warm_%d", time.Now().UnixNano()%10000000), corpus, cpt), 0.0, 1)
				warmed = true
			}
			for _, temp := range cfg.Temps {
				for rep := 0; rep < cfg.Reps; rep++ {
					nonce := fmt.Sprintf("%s_%d_%d", cat[:2], tier, time.Now().UnixNano()%10000000)
					prompt := BuildSuitePrompt(cat, tier, nonce, corpus, cpt)
					row, err := cfg.request(ctx, prompt, temp, cfg.MaxGen)
					if err != nil {
						return rows, fmt.Errorf("%s tier=%d temp=%.2f rep=%d: %w", cat, tier, temp, rep, err)
					}
					row.Category, row.Tier, row.Temp, row.Rep = cat, tier, temp, rep
					ValidateRow(&row, tier)
					rows = append(rows, row)
					if progress != nil {
						progress(fmt.Sprintf("%-12s tier=%5d temp=%.1f rep=%d prompt=%5d reused=%d gen=%3d prefill=%7.1f decode=%5.1f acc=%5.1f%% ovl6=%5.1f%% valid=%v %s",
							cat, tier, temp, rep, row.PromptTokens, row.ReusedTokens, row.GenTokens, row.EnginePrefill, row.EngineDecode, row.AcceptancePct, row.Overlap6Gram, row.Valid, row.Invalid))
					}
				}
			}
		}
	}
	return rows, nil
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

// SuiteSummary is a per (category,tier,temp) median over valid rows only.
type SuiteSummary struct {
	Category      string  `json:"category"`
	Tier          int     `json:"tier"`
	Temp          float64 `json:"temp"`
	ValidRows     int     `json:"valid_rows"`
	TotalRows     int     `json:"total_rows"`
	PrefillTps    float64 `json:"median_engine_prefill_tps"`
	DecodeTps     float64 `json:"median_engine_decode_tps"`
	AcceptancePct float64 `json:"median_acceptance_pct"`
	Overlap6Gram  float64 `json:"median_6gram_overlap_pct"`
}

// SummarizeSuite groups rows and computes medians over valid rows.
func SummarizeSuite(rows []SuiteRow) []SuiteSummary {
	type key struct {
		c string
		t int
		p float64
	}
	groups := map[key][]SuiteRow{}
	var order []key
	for _, r := range rows {
		k := key{r.Category, r.Tier, r.Temp}
		if _, ok := groups[k]; !ok {
			order = append(order, k)
		}
		groups[k] = append(groups[k], r)
	}
	var out []SuiteSummary
	for _, k := range order {
		var pf, dc, ac, ov []float64
		valid := 0
		// The first repetition of a new prompt shape can pay a one-off cold prefill penalty (seen on Strata when the
		// token count differs from the warm-up request). Prefill is therefore the median of the warm repetitions only
		// whenever more than one repetition exists; decode and acceptance use all repetitions.
		maxRep := 0
		for _, r := range groups[k] {
			if r.Valid && r.Rep > maxRep {
				maxRep = r.Rep
			}
		}
		for _, r := range groups[k] {
			if !r.Valid {
				continue
			}
			valid++
			if maxRep == 0 || r.Rep > 0 {
				pf = append(pf, r.EnginePrefill)
			}
			dc = append(dc, r.EngineDecode)
			ac = append(ac, r.AcceptancePct)
			ov = append(ov, r.Overlap6Gram)
		}
		out = append(out, SuiteSummary{Category: k.c, Tier: k.t, Temp: k.p, ValidRows: valid, TotalRows: len(groups[k]),
			PrefillTps: round2(median(pf)), DecodeTps: round2(median(dc)), AcceptancePct: round2(median(ac)), Overlap6Gram: round2(median(ov))})
	}
	return out
}

// DefaultSuiteCorpus returns the real source and prose files used as non-repetitive context (missing files are skipped).
func DefaultSuiteCorpus() SuiteCorpus {
	root := `C:\Users\Butch\Documents\02_Apps`
	docs := filepath.Join(root, `strycast-qwen38-turbo`, `docs`, `models`, `qwen3.8-flash-next`)
	code := []string{
		filepath.Join(root, `Strata`, `docs-strix-go`, `validator.go`),
		filepath.Join(root, `antigravity-add-model`, `cmd`, `patcher`, `main.go`),
		filepath.Join(root, `Strata`, `docs-strix-go`, `thinking_verify.go`),
		filepath.Join(root, `antigravity-add-model`, `src`, `proxy.ts`),
		filepath.Join(root, `antigravity-add-model`, `src`, `ipcHandlers.ts`),
		filepath.Join(root, `antigravity-add-model`, `src`, `preload.ts`),
		filepath.Join(root, `Strata`, `docs-strix-go`, `memory_monitor.go`),
	}
	var prose []string
	for _, n := range []string{
		`WINDOWS_IQ4_XS_INCREMENTAL_DECODE_ROUND_2026-10-30.md`,
		`WINDOWS_IQ4_XS_MTP_DECODE_ANALYSIS_2026-10-30.md`,
		`WINDOWS_IQ4_XS_PERFORMANCE_INVESTIGATION_2026-10-30.md`,
		`WINDOWS_IQ4_XS_MTP_AUDIT_FIX_CHECKPOINT_2026-10-30.md`,
		`WINDOWS_IQ4_XS_MTP_FFN_AND_CATCHUP_FIX_2026-10-30.md`,
		`WINDOWS_IQ4_XS_FINAL_TEST_REPORT_2026-10-30.md`,
		`WINDOWS_IQ4_XS_POST_RESTART_TESTS_2026-10-30.md`,
		`WINDOWS_IQ4_XS_GITHUB_FIXES_2026-10-30.md`,
		`WINDOWS_IQ4_XS_IMPLEMENTATION_2026-10-29.md`,
		`WINDOWS_IQ4_XS_PORT.md`,
	} {
		prose = append(prose, filepath.Join(docs, n))
	}
	return LoadSuiteCorpus(code, prose)
}

// StandardTiers are the context tiers every benchmark must cover (standing instruction): 512, 1025, 4096, 8k, 16k.
func StandardTiers() []int { return []int{512, 1025, 4096, 8192, 16384} }

// SuiteTableMarkdown renders a prefill/decode table per category for one temperature, using medians over valid rows.
func SuiteTableMarkdown(sum []SuiteSummary, temp float64) string {
	var sb strings.Builder
	for _, cat := range SuiteCategories() {
		first := true
		for _, s := range sum {
			if s.Category != cat || s.Temp != temp {
				continue
			}
			if first {
				fmt.Fprintf(&sb, "\n%s (temp %.1f)\n| Tier | Prefill tok/s | Decode tok/s | Acceptance | Valid |\n|:---|:---|:---|:---|:---|\n", cat, temp)
				first = false
			}
			fmt.Fprintf(&sb, "| %d | %.1f | %.1f | %.1f%% | %d/%d |\n", s.Tier, s.PrefillTps, s.DecodeTps, s.AcceptancePct, s.ValidRows, s.TotalRows)
		}
	}
	return sb.String()
}
