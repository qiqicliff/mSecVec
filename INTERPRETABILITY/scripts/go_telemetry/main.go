//go:build minirehs_regions

package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"

	sv "github.com/yaklang/secvec"
)

type FramedRec struct {
	ID   uint32
	Y    uint8
	Data []byte
}

func readFramed(path string, limit int) ([]FramedRec, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []FramedRec
	var hdr [9]byte
	for {
		if limit > 0 && len(out) >= limit {
			break
		}
		_, err := io.ReadFull(f, hdr[:])
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		rid := binary.BigEndian.Uint32(hdr[0:4])
		y := hdr[4]
		n := binary.BigEndian.Uint32(hdr[5:9])
		buf := make([]byte, n)
		if _, err := io.ReadFull(f, buf); err != nil {
			return nil, err
		}
		out = append(out, FramedRec{ID: rid, Y: y, Data: buf})
	}
	return out, nil
}

func writeFloat32File(path string, data []float32) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	buf := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	_, err = f.Write(buf)
	return err
}

func readFloat32Matrix(path string, cols int) ([]float32, int, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out, n / cols, nil
}

type EvasionRow struct {
	ID          uint32  `json:"id"`
	Alert       bool    `json:"alert"`
	Review      bool    `json:"review"`
	Risk        float64 `json:"risk"`
	Family      string  `json:"family"`
	Layers      uint8   `json:"layers"`
	AttrLoc     string  `json:"attr_loc"`
	FieldCount  int     `json:"field_count"`
	Uncertainty uint16  `json:"uncertainty"`
	Complete    bool    `json:"complete"`
}

type TwinRow struct {
	ID         uint32              `json:"id"`
	Y          uint8               `json:"y"`
	Alert      bool                `json:"alert"`
	Review     bool                `json:"review"`
	Risk       float64             `json:"risk"`
	Family     string              `json:"family"`
	AttrLoc    string              `json:"attr_loc"`
	TopDrivers []sv.DimExplanation `json:"top_drivers,omitempty"`
}

type ProtoRow struct {
	ID         int     `json:"id"`
	Y          int     `json:"y"`
	ProtoSim   float32 `json:"proto_sim"`
	Confidence float32 `json:"confidence"`
	AttackProb float32 `json:"attack_prob"`
	IsAttack   bool    `json:"is_attack"`
	IsOOD      bool    `json:"is_ood"`
	Tier       string  `json:"tier"`
	Label      string  `json:"label"`
}

type TruncationAudit struct {
	TotalComplete    int            `json:"total_complete"`
	CompleteActions  map[string]int `json:"complete_actions"`
	CompleteUncert   map[string]int `json:"complete_uncertainty_flags"`
	TotalTruncated   int            `json:"total_truncated"`
	TruncatedActions map[string]int `json:"truncated_actions"`
	TruncatedUncert  map[string]int `json:"truncated_uncertainty_flags"`
	TruncatedCompleteFalse int      `json:"truncated_complete_false"`
}

func countUncertFlags(u sv.DetectionUncertainty, m map[string]int) {
	if u == 0 {
		m["None"]++
		return
	}
	flags := []struct {
		bit  sv.DetectionUncertainty
		name string
	}{
		{sv.UnverifiedCapture, "UnverifiedCapture"},
		{sv.IncompleteDetection, "IncompleteDetection"},
		{sv.PendingReview, "PendingReview"},
		{sv.UnknownFamily, "UnknownFamily"},
		{sv.AmbiguousContext, "AmbiguousContext"},
		{sv.LimitedSyntax, "LimitedSyntax"},
		{sv.MissingScore, "MissingScore"},
	}
	for _, fl := range flags {
		if u&fl.bit != 0 {
			m[fl.name]++
		}
	}
}

func selectWinningFieldVec(r sv.HTTPDetection, raw []byte) ([128]float32, uint8) {
	var best [128]float32
	var layers uint8
	if len(r.Regions.Fields) > 0 {
		chosen := 0
		foundAttr := false
		if r.Attribution.Location != "" {
			for i := range r.Regions.Fields {
				if r.Regions.Fields[i].Index == r.Attribution.Index && r.Regions.Fields[i].Location == r.Attribution.Location {
					chosen = i
					foundAttr = true
					break
				}
			}
		}
		if !foundAttr {
			bestRisk := float32(-1.0)
			for i := range r.Regions.Fields {
				// Pick field with highest attack primitive energy or HTTPParam risk
				v := r.Regions.Fields[i].Vector
				score := v[sv.Dim2xMultiPrimConfirm]*2.0 + v[sv.DimHTTPParamRisk]
				for d := sv.DimPrimSQLDML; d <= sv.DimPrimPromptInj; d++ {
					if v[d] > score {
						score = v[d]
					}
				}
				if score > bestRisk {
					bestRisk = score
					chosen = i
				}
			}
		}
		copy(best[:], r.Regions.Fields[chosen].Vector[:])
	} else {
		p := sv.EmbedPayload2x(raw)
		copy(best[:], p[:])
	}
	return best, layers
}

func main() {
	root := "/root/.zrk/r26secvec"
	framedDir := filepath.Join(root, "secvec_eval", "datasets", "framed")
	featDir := filepath.Join(root, "secvec_eval", "results", "features")
	outDir := filepath.Join(root, "mSecVec", "INTERPRETABILITY", "results")
	if err := os.MkdirAll(outDir, 0755); err != nil {
		panic(err)
	}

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

	// =========================================================================
	// 1. Evasion Suite (4,000 HTTP requests = 500 base attacks x 8 variants)
	// =========================================================================
	fmt.Println("[1/4] Extracting SecVec white-box field vectors on Evasion Suite (4,000 requests)...")
	evRecs, err := readFramed(filepath.Join(framedDir, "wcp_evasion_suite.bin"), 0)
	if err != nil {
		panic(err)
	}
	evRows := make([]EvasionRow, len(evRecs))
	evFieldMat := make([]float32, len(evRecs)*128)
	evFlowMat := make([]float32, len(evRecs)*128)
	var ws sv.HTTPRegionWorkspace
	ws.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
	defer ws.Close()

	for i, rec := range evRecs {
		det, _ := hd.DetectInto(rec.Data, cfg, nil, &ws)
		fv, _ := selectWinningFieldVec(det, rec.Data)
		copy(evFieldMat[i*128:(i+1)*128], fv[:])

		fl := sv.EmbedHTTP2x(rec.Data, nil, sv.FlowMeta{})
		copy(evFlowMat[i*128:(i+1)*128], fl[:])

		res, _ := hd.DetectResultInto(rec.Data, cfg, nil, &ws, sv.HTTPInputComplete)
		var lyr uint8
		var loc string
		if res.Evidence.Field != nil {
			lyr = res.Evidence.Field.Layers
			loc = string(res.Evidence.Field.Location)
		}
		evRows[i] = EvasionRow{
			ID:          rec.ID,
			Alert:       res.Alert,
			Review:      res.Review,
			Risk:        res.RiskScore,
			Family:      res.Family,
			Layers:      lyr,
			AttrLoc:     loc,
			FieldCount:  len(det.Regions.Fields),
			Uncertainty: uint16(res.Uncertainty),
			Complete:    res.Coverage.Complete,
		}
	}
	if err := writeFloat32File(filepath.Join(outDir, "evasion_4000_field128.f32"), evFieldMat); err != nil {
		panic(err)
	}
	if err := writeFloat32File(filepath.Join(outDir, "evasion_4000_flow128.f32"), evFlowMat); err != nil {
		panic(err)
	}
	fmt.Printf("  Done Evasion Suite: %d records\n", len(evRows))

	// =========================================================================
	// 2. Protocol/Syntax Twins (40 HTTP requests: 18 benign twins + 22 attacks)
	// =========================================================================
	fmt.Println("[2/4] Extracting SecVec white-box vectors on 40 Protocol/Syntax Twins...")
	twRecs, err := readFramed(filepath.Join(framedDir, "protocol_twins.bin"), 0)
	if err != nil {
		panic(err)
	}
	twRows := make([]TwinRow, len(twRecs))
	twMat := make([]float32, len(twRecs)*128)
	for i, rec := range twRecs {
		det, _ := hd.DetectInto(rec.Data, cfg, nil, &ws)
		fv, _ := selectWinningFieldVec(det, rec.Data)
		copy(twMat[i*128:(i+1)*128], fv[:])
		var pvec sv.PVec2x
		copy(pvec[:88], fv[:88])
		pred := m.Predict2x(pvec)
		res, _ := hd.DetectResultInto(rec.Data, cfg, nil, &ws, sv.HTTPInputComplete)
		loc := ""
		if res.Evidence.Field != nil {
			loc = string(res.Evidence.Field.Location)
		}
		twRows[i] = TwinRow{
			ID:         rec.ID,
			Y:          rec.Y,
			Alert:      res.Alert,
			Review:     res.Review,
			Risk:       res.RiskScore,
			Family:     res.Family,
			AttrLoc:    loc,
			TopDrivers: pred.TopDrivers,
		}
	}
	if err := writeFloat32File(filepath.Join(outDir, "twins_40_field128.f32"), twMat); err != nil {
		panic(err)
	}
	fmt.Printf("  Done Twins: %d records\n", len(twRows))

	// =========================================================================
	// 3. Prototype Similarity & Epistemic OOD Telemetry (Wild-Holdout + External-OOD)
	// =========================================================================
	fmt.Println("[3/4] Computing ProtoSimilarity & OOD telemetry on Wild-Holdout (3,554) & External-OOD (19,964)...")
	extractProto := func(f32Path, metaPath string) []ProtoRow {
		mat, nRows, err := readFloat32Matrix(f32Path, 256)
		if err != nil {
			panic(err)
		}
		mb, err := os.ReadFile(metaPath)
		if err != nil {
			panic(err)
		}
		var meta struct {
			Records []struct {
				Y int `json:"y"`
			} `json:"records"`
		}
		if err := json.Unmarshal(mb, &meta); err != nil {
			panic(err)
		}
		rows := make([]ProtoRow, nRows)
		var v sv.PVec2x
		for i := 0; i < nRows; i++ {
			copy(v[:], mat[i*256:i*256+128])
			p := m.PredictFast2x(v)
			y := 0
			if i < len(meta.Records) {
				y = meta.Records[i].Y
			}
			rows[i] = ProtoRow{
				ID:         i,
				Y:          y,
				ProtoSim:   p.ProtoSimilarity,
				Confidence: p.Confidence,
				AttackProb: p.AttackProb,
				IsAttack:   p.IsAttack,
				IsOOD:      p.IsOOD,
				Tier:       string(p.Tier),
				Label:      p.Label,
			}
		}
		return rows
	}
	wildProto := extractProto(
		filepath.Join(featDir, "wild_holdout_pvec4x.f32"),
		filepath.Join(framedDir, "wild_holdout_meta.json"),
	)
	extProto := extractProto(
		filepath.Join(featDir, "external_ood_pvec4x.f32"),
		filepath.Join(framedDir, "external_ood_meta.json"),
	)
	fmt.Printf("  Done Proto telemetry: wild=%d, ext_ood=%d\n", len(wildProto), len(extProto))

	// =========================================================================
	// 4. Layer 3 Coverage & Truncated-Capture Abstention Audit (1,000 WCP requests)
	// =========================================================================
	fmt.Println("[4/4] Running Layer 3 Coverage & Truncated-Capture Abstention Audit (1,000 WCP requests)...")
	wcpRecs, err := readFramed(filepath.Join(framedDir, "wcp_bench_20k.bin"), 1000)
	if err != nil {
		panic(err)
	}
	truncAudit := TruncationAudit{
		CompleteActions:  map[string]int{},
		CompleteUncert:   map[string]int{},
		TruncatedActions: map[string]int{},
		TruncatedUncert:  map[string]int{},
	}
	for _, rec := range wcpRecs {
		// Complete capture
		resC, _ := hd.DetectResultInto(rec.Data, cfg, nil, &ws, sv.HTTPInputComplete)
		_, shC, _ := hd.ShadowInto(rec.Data, cfg, nil, &ws, sv.HTTPShadowOptions{Input: sv.HTTPInputComplete, Scores: true})
		truncAudit.TotalComplete++
		truncAudit.CompleteActions[string(shC.Action)]++
		countUncertFlags(resC.Uncertainty, truncAudit.CompleteUncert)

		// Truncated/Partial capture: cut off tail 35% of bytes & mark partial capture
		cut := len(rec.Data) * 65 / 100
		if cut < 12 && len(rec.Data) > 12 {
			cut = 12
		}
		part := rec.Data[:cut]
		resT, _ := hd.DetectResultInto(part, cfg, nil, &ws, sv.HTTPInputPartial)
		_, shT, _ := hd.ShadowInto(part, cfg, nil, &ws, sv.HTTPShadowOptions{Input: sv.HTTPInputPartial, Scores: true})
		truncAudit.TotalTruncated++
		truncAudit.TruncatedActions[string(shT.Action)]++
		if !resT.Coverage.Complete {
			truncAudit.TruncatedCompleteFalse++
		}
		countUncertFlags(resT.Uncertainty, truncAudit.TruncatedUncert)
	}
	fmt.Printf("  Complete actions:  %v\n", truncAudit.CompleteActions)
	fmt.Printf("  Truncated actions: %v (complete=false: %d/%d)\n", truncAudit.TruncatedActions, truncAudit.TruncatedCompleteFalse, truncAudit.TotalTruncated)

	// Export dimension specs [0..127] as JSON for exact naming in Python scripts
	allSpecs := sv.AllDimSpecs()
	type SpecOut struct {
		Index int    `json:"index"`
		Name  string `json:"name"`
		Group string `json:"group"`
		Kind  string `json:"kind"`
	}
	specs := make([]SpecOut, 128)
	for i := 0; i < 128; i++ {
		specs[i] = SpecOut{
			Index: allSpecs[i].Index,
			Name:  allSpecs[i].Name,
			Group: allSpecs[i].Group,
			Kind:  string(allSpecs[i].Kind),
		}
	}

	payload := map[string]any{
		"dim_specs_128":    specs,
		"evasion_rows":     evRows,
		"twin_rows":        twRows,
		"wild_proto":       wildProto,
		"ext_ood_proto":    extProto,
		"truncation_audit": truncAudit,
	}
	outPath := filepath.Join(outDir, "go_interp_telemetry.json")
	b, err := json.Marshal(payload)
	if err != nil {
		panic(err)
	}
	if err := os.WriteFile(outPath, b, 0644); err != nil {
		panic(err)
	}
	fmt.Printf("Saved %s (%.2f MB)\n", outPath, float64(len(b))/1e6)
}
