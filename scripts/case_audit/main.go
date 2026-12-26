//go:build minirehs_regions

package main

import (
	"encoding/json"
	"fmt"
	"os"

	sv "github.com/yaklang/secvec"
)

type DimVal struct {
	Index int     `json:"index"`
	Name  string  `json:"name"`
	Kind  string  `json:"kind"`
	Value float32 `json:"value"`
}

type CaseReport struct {
	CaseID      string                 `json:"case_id"`
	Title       string                 `json:"title"`
	Input       string                 `json:"input"`
	PayloadEvid sv.PayloadEvidence     `json:"payload_evidence"`
	PayloadRes  sv.DetectionResult     `json:"payload_result"`
	KeyWhitebox []DimVal               `json:"key_whitebox_dims"`
	HTTPResult  *sv.DetectionResult    `json:"http_result,omitempty"`
	HTTPShadow  *sv.HTTPShadowDecision `json:"http_shadow,omitempty"`
}

func topWhiteboxDims(raw []byte) []DimVal {
	v := sv.EmbedPayload2x(raw)
	specs := sv.AllDimSpecs()
	var out []DimVal
	for i := 0; i < 88 && i < len(specs); i++ {
		if specs[i].Kind == sv.InterpWhiteBox && v[i] >= 0.15 {
			out = append(out, DimVal{
				Index: i,
				Name:  specs[i].Name,
				Kind:  string(specs[i].Kind),
				Value: v[i],
			})
		}
	}
	return out
}

func main() {
	m, err := sv.DefaultPayloadModel()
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

	// Case 1: Multi-encoded SQLi in HTTP query parameter (URL + inline comment + tautology)
	c1Payload := []byte("id=1%2527%20/*!50000UNION*/%20SELECT%20username,password%20FROM%20users%20WHERE%201=1--+")
	c1HTTP := []byte("GET /api/v2/items?id=1%2527%20/*!50000UNION*/%20SELECT%20username,password%20FROM%20users%20WHERE%201=1--+ HTTP/1.1\r\nHost: shop.example.com\r\nUser-Agent: Mozilla/5.0\r\n\r\n")

	// Case 2: Genuine Wild-GitHub Hard-Benign SQL DDL (idx=1374; triggers Coraza CRS v4 PL1 Rule 942350, exonerated by SecVec suppress_source_code)
	c2Payload := []byte("CREATE TABLE IF NOT EXISTS tenant_events_44 (\n    event_id BIGSERIAL PRIMARY KEY,\n    org_id VARCHAR(64) NOT NULL,\n    select_mode VARCHAR(32) NOT NULL DEFAULT 'standard',\n    payload_json JSONB NOT NULL,\n    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP\n);\nCREATE INDEX idx_tenant_events_44_org ON tenant_events_44(org_id, created_at DESC);")
	c2HTTP := append([]byte(fmt.Sprintf("POST /api/v1/migrations/validate HTTP/1.1\r\nHost: dbops.example.com\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n\r\n", len(c2Payload))), c2Payload...)

	// Case 3: Ambiguous / Partial Capture HTTP Request (tests Layer 3 Coverage & Uncertainty -> Shadow REVIEW instead of blind WOULD_BLOCK)
	c3Payload := []byte("q=search_term&filter=active")
	c3HTTP := []byte("POST /api/v1/upload HTTP/1.1\r\nHost: app.example.com\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nq=search_term&fi")

	type spec struct {
		id, title string
		pl, http  []byte
		inState   sv.HTTPInputState
	}
	specs := []spec{
		{"case1_encoded_sqli", "Multi-Encoded SQLi Attack (Where + Why + Causal Proof)", c1Payload, c1HTTP, sv.HTTPInputComplete},
		{"case2_hard_benign_doc", "Hard-Benign Technical Article (White-Box Suppressor Exoneration)", c2Payload, c2HTTP, sv.HTTPInputComplete},
		{"case3_incomplete_capture", "Truncated Chunked HTTP Request (Coverage & Abstention Contract)", c3Payload, c3HTTP, sv.HTTPInputPartial},
	}

	var reports []CaseReport
	for _, s := range specs {
		pe := sv.ExplainPayloadEvidence2x(s.pl, m)
		pr, _ := m.DetectPayloadResult(s.pl, sv.PayloadResultOptions{})
		var ws sv.HTTPRegionWorkspace
		ws.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
		hr, _ := hd.DetectResultInto(s.http, cfg, nil, &ws, s.inState)
		var ws2 sv.HTTPRegionWorkspace
		ws2.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
		_, sh, _ := hd.ShadowInto(s.http, cfg, nil, &ws2, sv.HTTPShadowOptions{Input: s.inState, Scores: true})
		_ = ws.Close()
		_ = ws2.Close()
		reports = append(reports, CaseReport{
			CaseID:      s.id,
			Title:       s.title,
			Input:       string(s.pl),
			PayloadEvid: pe,
			PayloadRes:  pr,
			KeyWhitebox: topWhiteboxDims(s.pl),
			HTTPResult:  &hr,
			HTTPShadow:  &sh,
		})
	}

	outPath := "/root/.zrk/r26secvec/mSecVec/results/exp2_whitebox_cases.json"
	b, _ := json.MarshalIndent(reports, "", "  ")
	if err := os.WriteFile(outPath, b, 0644); err != nil {
		panic(err)
	}
	fmt.Printf("Wrote %d white-box case audits -> %s\n", len(reports), outPath)
	for _, r := range reports {
		fmt.Printf("  [%s] PayloadAlert=%v Family=%q Drivers=%d Evid=%d | HTTPAlert=%v Shadow=%s Complete=%v Uncertainty=%d\n",
			r.CaseID, r.PayloadRes.Alert, r.PayloadRes.Family, len(r.PayloadEvid.Prediction.TopDrivers), len(r.PayloadEvid.Evidence),
			r.HTTPResult.Alert, r.HTTPShadow.Action, r.HTTPResult.Coverage.Complete, r.HTTPResult.Uncertainty)
	}
}
