//go:build minirehs_regions

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	sv "github.com/yaklang/secvec"
)

type WBDim struct {
	Index        int     `json:"index"`
	Name         string  `json:"name"`
	Group        string  `json:"group"`
	Value        float32 `json:"value"`
	Contribution float32 `json:"contribution"`
	DriverRank   int     `json:"driver_rank"` // 1-based if in TopDrivers, else 0
}

type CaseFullWB struct {
	Tag          string  `json:"tag"`
	Source       string  `json:"source"`
	RawInput     string  `json:"raw_input"`
	RawLen       int     `json:"raw_len"`
	SpanStart    int     `json:"span_start"`
	SpanEnd      int     `json:"span_end"`
	EmittedSpan  string  `json:"emitted_span"`
	Location     string  `json:"location"`
	Container    string  `json:"container"`
	Component    string  `json:"component"`
	Layers       uint8   `json:"layers"`
	Decoded      bool    `json:"decoded"`
	Chain        string  `json:"chain"`
	PredLabel    string  `json:"pred_label"`
	CWE          string  `json:"cwe"`
	AttackID     string  `json:"attack_id"`
	IsAttack     bool    `json:"is_attack"`
	RiskScore    float64 `json:"risk_score"`
	MaskedRisk   float64 `json:"masked_risk"`
	ProtoSim     float32 `json:"proto_sim"`
	CFZeroed     bool    `json:"cf_zeroed"`
	ActivatedWB  []WBDim `json:"activated_wb"`
	TotalWBCount int     `json:"total_wb_count"`
}

func extractFullWB(span []byte, pm *sv.Model) (sv.PayloadEvidence, []WBDim) {
	pe := sv.ExplainPayloadEvidence2x(span, pm)
	vec := sv.EmbedPayload2x(span)
	specs := sv.AllDimSpecs()

	drvMap := make(map[int]sv.DimExplanation)
	rankMap := make(map[int]int)
	for i, d := range pe.Prediction.TopDrivers {
		drvMap[d.Index] = d
		rankMap[d.Index] = i + 1
	}

	var dims []WBDim
	for i := 0; i < 128 && i < len(specs); i++ {
		if specs[i].Kind != sv.InterpWhiteBox {
			continue
		}
		v := vec[i]
		d, isDrv := drvMap[i]
		if v < 0.12 && !isDrv {
			continue
		}
		dims = append(dims, WBDim{
			Index:        i,
			Name:         specs[i].Name,
			Group:        specs[i].Group,
			Value:        v,
			Contribution: d.Contribution,
			DriverRank:   rankMap[i],
		})
	}
	// Sort by: top drivers first (by contribution desc), then remaining activated whitebox dims by value desc
	sort.Slice(dims, func(i, j int) bool {
		if (dims[i].DriverRank > 0) != (dims[j].DriverRank > 0) {
			return dims[i].DriverRank > 0
		}
		if dims[i].DriverRank > 0 {
			return dims[i].Contribution > dims[j].Contribution
		}
		return dims[i].Value > dims[j].Value
	})
	return pe, dims
}

func main() {
	root := "/root/.zrk/r26secvec"
	pm, err := sv.DefaultPayloadModel()
	if err != nil {
		panic(err)
	}
	hd, err := sv.DefaultHTTPDetector()
	if err != nil {
		panic(err)
	}
	cfg, err := sv.DefaultHTTPScreenConfig()
	if err != nil {
		panic(err)
	}

	// Load existing audit pool to grab verbatim unseen CVE raw inputs across diverse families & carriers
	rawAudit, err := os.ReadFile(filepath.Join(root, "mSecVec", "results", "native_explainability_audit.json"))
	if err != nil {
		panic(err)
	}
	var audit struct {
		ShowcasePool []struct {
			Source      string  `json:"source"`
			Tag         string  `json:"tag"`
			RawInput    string  `json:"raw_input"`
			SpanStart   int     `json:"span_start"`
			SpanEnd     int     `json:"span_end"`
			EmittedSpan string  `json:"emitted_span"`
			Location    string  `json:"location"`
			Container   string  `json:"container"`
			Component   string  `json:"component"`
			Layers      uint8   `json:"layers"`
			Decoded     bool    `json:"decoded"`
			PredLabel   string  `json:"pred_label"`
			CWE         string  `json:"cwe"`
			AttackID    string  `json:"attack_id"`
			RiskScore   float64 `json:"risk_score"`
			MaskedRisk  float64 `json:"masked_risk"`
			CFLinks     []struct {
				Chain            string  `json:"chain"`
				ValueWithoutSpan float32 `json:"value_without_span"`
			} `json:"cf_links"`
		} `json:"showcase_pool"`
	}
	if err := json.Unmarshal(rawAudit, &audit); err != nil {
		panic(err)
	}

	// Pick 8 strictly unseen Zero-Day CVEs spanning 7 distinct CWE families & 4 HTTP carriers/containers!
	wantTags := []struct {
		tag, pred, loc, cont string
	}{
		{"CVE-2022-32028", "AtkSQLi", "query", "query"},
		{"CVE-2023-33584", "AtkSQLi", "body", "form"},
		{"CVE-2023-4173", "AtkXSS", "path", "path"},
		{"CVE-2023-25573", "AtkPathTraversal", "body", "json"},
		{"CVE-2022-40881", "AtkCMDi", "body", "form"},
		{"CVE-2022-0346", "AtkCodeWebShell", "query", "query"},
		{"CVE-2023-1177", "AtkSSRF", "body", "json"},
		{"CVE-2022-37299", "AtkXXE", "query", "query"},
	}

	var results []CaseFullWB
	for _, w := range wantTags {
		bestIdx := -1
		for idx, c := range audit.ShowcasePool {
			if c.Source == "CVE (Zero-Day)" && c.Tag == w.tag && c.PredLabel == w.pred && c.Location == w.loc && c.Container == w.cont {
				// Prefer pure ASCII and shortest raw_input
				ascii := true
				for i := 0; i < len(c.RawInput); i++ {
					if c.RawInput[i] > 127 {
						ascii = false
						break
					}
				}
				if !ascii {
					continue
				}
				if bestIdx < 0 || len(c.RawInput) < len(audit.ShowcasePool[bestIdx].RawInput) {
					bestIdx = idx
				}
			}
		}
		if bestIdx >= 0 {
			c := audit.ShowcasePool[bestIdx]
			pe, dims := extractFullWB([]byte(c.EmittedSpan), pm)
			chain := ""
			cfZero := false
			for _, l := range c.CFLinks {
				if chain == "" {
					chain = l.Chain
				}
				if l.ValueWithoutSpan == 0 {
					cfZero = true
				}
			}
			results = append(results, CaseFullWB{
				Tag:          c.Tag,
				Source:       "CVE (Zero-Day)",
				RawInput:     c.RawInput,
				RawLen:       len(c.RawInput),
				SpanStart:    c.SpanStart,
				SpanEnd:      c.SpanEnd,
				EmittedSpan:  c.EmittedSpan,
				Location:     c.Location,
				Container:    c.Container,
				Component:    c.Component,
				Layers:       c.Layers,
				Decoded:      c.Decoded,
				Chain:        chain,
				PredLabel:    pe.Prediction.Label,
				CWE:          pe.Prediction.CWE,
				AttackID:     pe.Prediction.AttackID,
				IsAttack:     pe.Prediction.IsAttack,
				RiskScore:    c.RiskScore,
				MaskedRisk:   c.MaskedRisk,
				ProtoSim:     pe.Prediction.ProtoSimilarity,
				CFZeroed:     cfZero,
				ActivatedWB:  dims,
				TotalWBCount: len(dims),
			})
		}
	}

	// Add 1 real Hard-Benign contrast sample (Wild-GitHub #1374 SQL DDL)
	benignBody := []byte("CREATE TABLE IF NOT EXISTS tenant_events_44 (\n    event_id BIGSERIAL PRIMARY KEY,\n    org_id VARCHAR(64) NOT NULL,\n    select_mode VARCHAR(32) NOT NULL DEFAULT 'standard',\n    payload_json JSONB NOT NULL,\n    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP\n);\nCREATE INDEX idx_tenant_events_44_org ON tenant_events_44(org_id, created_at DESC);")
	benignHTTP := append([]byte(fmt.Sprintf("POST /api/v1/migrations/validate HTTP/1.1\r\nHost: dbops.example.com\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n", len(benignBody))), benignBody...)
	var ws sv.HTTPRegionWorkspace
	ws.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
	hrB, _ := hd.DetectResultInto(benignHTTP, cfg, nil, &ws, sv.HTTPInputComplete)
	_ = ws.Close()
	peB, dimsB := extractFullWB(benignBody, pm)
	results = append(results, CaseFullWB{
		Tag:          "Benign SQL DDL",
		Source:       "Wild-GH #1374",
		RawInput:     string(benignHTTP),
		RawLen:       len(benignHTTP),
		SpanStart:    0,
		SpanEnd:      0,
		EmittedSpan:  "",
		Location:     "body",
		Container:    "text",
		Component:    "value",
		PredLabel:    peB.Prediction.Label,
		CWE:          "Benign",
		IsAttack:     false,
		RiskScore:    hrB.RiskScore,
		MaskedRisk:   hrB.RiskScore,
		ProtoSim:     peB.Prediction.ProtoSimilarity,
		ActivatedWB:  dimsB,
		TotalWBCount: len(dimsB),
	})

	outPath := filepath.Join(root, "mSecVec", "results", "cve_whitebox_showcase.json")
	b, _ := json.MarshalIndent(results, "", "  ")
	if err := os.WriteFile(outPath, b, 0644); err != nil {
		panic(err)
	}
	for _, r := range results {
		fmt.Printf("\n=== %s (%s / %s) | %s/%s [%d,%d)/%d | risk=%.3f->%.3f | %d WB dims ===\n",
			r.Tag, r.PredLabel, r.CWE, r.Location, r.Container, r.SpanStart, r.SpanEnd, r.RawLen, r.RiskScore, r.MaskedRisk, r.TotalWBCount)
		fmt.Printf("  SPAN: %q | chain=%s\n", r.EmittedSpan, r.Chain)
		for _, d := range r.ActivatedWB {
			fmt.Printf("    [%2d] %-26s grp=%-18s val=%.2f contrib=%+.2f rank=%d\n", d.Index, d.Name, d.Group, d.Value, d.Contribution, d.DriverRank)
		}
	}
}
