//go:build minirehs_regions

package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sync"

	sv "github.com/yaklang/secvec"
)

type FramedRec struct {
	ID  uint32
	Y   uint8
	Raw []byte
}

func readFrames(path string) ([]FramedRec, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)
	var out []FramedRec
	var hdr [9]byte
	for {
		_, err := io.ReadFull(br, hdr[:])
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		id := binary.BigEndian.Uint32(hdr[0:4])
		y := hdr[4]
		n := binary.BigEndian.Uint32(hdr[5:9])
		buf := make([]byte, n)
		if _, err := io.ReadFull(br, buf); err != nil {
			return nil, err
		}
		out = append(out, FramedRec{ID: id, Y: y, Raw: buf})
	}
	return out, nil
}

func driverBreakdown(span []byte, pm *sv.Model) (atkShare float64, supShare float64, hasAtkPrim bool, wbTop3Share float64) {
	pe := sv.ExplainPayloadEvidence2x(span, pm)
	vec := sv.EmbedPayload2x(span)
	specs := sv.AllDimSpecs()

	var posAtk, posSup, posAll float64
	var wbCnt, totCnt int
	for i, d := range pe.Prediction.TopDrivers {
		if i < 3 {
			totCnt++
			if d.Index >= 0 && d.Index < len(specs) && specs[d.Index].Kind == sv.InterpWhiteBox {
				wbCnt++
			}
		}
		if d.Contribution <= 0 {
			continue
		}
		c := float64(d.Contribution)
		posAll += c
		if d.Index >= 0 && d.Index < len(specs) {
			g := specs[d.Index].Group
			switch g {
			case "t1_attack_primitive", "t2_ext_payload", "t1_encoding_syntax":
				posAtk += c
			case "t2_benign_suppress", "t1_purity_charset":
				posSup += c
			}
		}
	}
	for i := 0; i < 128 && i < len(specs); i++ {
		if (specs[i].Group == "t1_attack_primitive" || specs[i].Group == "t2_ext_payload") && vec[i] >= 0.35 {
			hasAtkPrim = true
			break
		}
	}
	if posAll > 0 {
		atkShare = posAtk / posAll
		supShare = posSup / posAll
	}
	if totCnt > 0 {
		wbTop3Share = float64(wbCnt) / float64(totCnt)
	}
	return
}

type WildSummary struct {
	Evaluated            int     `json:"evaluated"`
	DelFlipCount         int     `json:"del_flip_count"`
	DelFlipRate          float64 `json:"del_flip_rate"`
	InsKeepCount         int     `json:"ins_keep_count"`
	InsKeepRate          float64 `json:"ins_keep_rate"`
	BlankSpaceAlertRate  float64 `json:"blank_space_alert_rate"`
	BlankSpaceMeanRisk   float64 `json:"blank_space_mean_risk"`
	NeutralAlertRate     float64 `json:"neutral_alert_rate"`
	NeutralMeanRisk      float64 `json:"neutral_mean_risk"`
	// Deletion 4-way partition (counts & shares over evaluated)
	DelBenignTrueInnocence    int     `json:"del_benign_true_innocence"`
	DelBenignSpuriousWL       int     `json:"del_benign_spurious_wl"`
	DelMalResidualPayload     int     `json:"del_mal_residual_payload"`
	DelMalSpuriousBias        int     `json:"del_mal_spurious_bias"`
	DelBenignNoAtkPrimRate    float64 `json:"del_benign_no_atk_prim_rate"`
	DelMalResidualAtkPrimRate float64 `json:"del_mal_residual_atk_prim_rate"`
	DelMalResidualFlip2Rate   float64 `json:"del_mal_residual_flip2_rate"`
	// Insertion 3-way partition (counts & shares over evaluated)
	InsMalTruePayloadKeep     int     `json:"ins_mal_true_payload_keep"`
	InsMalSpuriousMaskArt     int     `json:"ins_mal_spurious_mask_art"`
	InsBenignDrop             int     `json:"ins_benign_drop"`
	InsMalAtkPrimActiveRate   float64 `json:"ins_mal_atk_prim_active_rate"`
	InsMalWBAtkDriverShare    float64 `json:"ins_mal_wb_atk_driver_share"`
	InsMalWBTop3Share         float64 `json:"ins_mal_wb_top3_share"`
	InsMalCausalRiskDrop      float64 `json:"ins_mal_causal_risk_drop"`
}

func runWild(inBin string) (WildSummary, error) {
	frames, err := readFrames(inBin)
	if err != nil {
		return WildSummary{}, err
	}
	pm, err := sv.DefaultPayloadModel()
	if err != nil {
		return WildSummary{}, err
	}

	var s WildSummary
	var blankAlertCnt, neutAlertCnt int
	var blankRiskSum, neutRiskSum float64
	var delBenNoPrim, delMalHasPrim, delMalFlip2 int
	var insMalHasPrim int
	var insAtkShareSum, insWB3Sum, insDropSum float64

	rNeut, _ := pm.DetectPayloadResult([]byte("x=1"), sv.PayloadResultOptions{})

	for _, fr := range frames {
		if fr.Y != 1 {
			continue
		}
		r0, _ := pm.DetectPayloadResult(fr.Raw, sv.PayloadResultOptions{})
		if !r0.Alert || r0.Evidence.End <= r0.Evidence.Start || r0.Evidence.End > len(fr.Raw) {
			continue
		}
		lo, hi := r0.Evidence.Start, r0.Evidence.End
		delBuf := make([]byte, 0, len(fr.Raw))
		delBuf = append(delBuf, fr.Raw[:lo]...)
		for k := lo; k < hi; k++ {
			delBuf = append(delBuf, ' ')
		}
		delBuf = append(delBuf, fr.Raw[hi:]...)
		insBuf := fr.Raw[lo:hi]

		blankBuf := make([]byte, len(fr.Raw))
		for k := range blankBuf {
			blankBuf[k] = ' '
		}

		rDel, _ := pm.DetectPayloadResult(delBuf, sv.PayloadResultOptions{})
		rIns, _ := pm.DetectPayloadResult(insBuf, sv.PayloadResultOptions{})
		rBlank, _ := pm.DetectPayloadResult(blankBuf, sv.PayloadResultOptions{})

		s.Evaluated++
		if rBlank.Alert {
			blankAlertCnt++
		}
		blankRiskSum += rBlank.RiskScore
		if rNeut.Alert {
			neutAlertCnt++
		}
		neutRiskSum += rNeut.RiskScore

		// Deletion attribution audit
		if !rDel.Alert {
			s.DelFlipCount++
			_, _, hasPrim, _ := driverBreakdown(delBuf, pm)
			if !hasPrim {
				delBenNoPrim++
			}
			if !rBlank.Alert && !rNeut.Alert {
				s.DelBenignTrueInnocence++
			} else {
				s.DelBenignSpuriousWL++
			}
		} else {
			// Check whether remaining alert is driven by genuine residual attack span/primitives
			// Iteratively mask up to 4 residual spans in delBuf to test if residual clauses drive it
			_, _, hasPrim, _ := driverBreakdown(delBuf, pm)
			if hasPrim {
				delMalHasPrim++
			}
			cur := make([]byte, len(delBuf))
			copy(cur, delBuf)
			flippedLater := false
			for step := 0; step < 5; step++ {
				rc, _ := pm.DetectPayloadResult(cur, sv.PayloadResultOptions{})
				if !rc.Alert {
					flippedLater = true
					break
				}
				if rc.Evidence.End <= rc.Evidence.Start || rc.Evidence.End > len(cur) {
					break
				}
				for k := rc.Evidence.Start; k < rc.Evidence.End; k++ {
					cur[k] = ' '
				}
			}
			if !flippedLater {
				rc, _ := pm.DetectPayloadResult(cur, sv.PayloadResultOptions{})
				if !rc.Alert {
					flippedLater = true
				}
			}
			if flippedLater {
				delMalFlip2++
			}
			if hasPrim || flippedLater {
				s.DelMalResidualPayload++
			} else {
				s.DelMalSpuriousBias++
			}
		}

		// Insertion attribution audit
		if rIns.Alert {
			s.InsKeepCount++
			atkSh, _, hasPrim, wb3 := driverBreakdown(insBuf, pm)
			if hasPrim {
				insMalHasPrim++
			}
			insAtkShareSum += atkSh
			insWB3Sum += wb3
			if rIns.RiskScore > 1e-6 {
				d := rIns.RiskScore - rBlank.RiskScore
				if d < 0 {
					d = 0
				}
				insDropSum += d / rIns.RiskScore
			}
			if !rBlank.Alert && !rNeut.Alert {
				s.InsMalTruePayloadKeep++
			} else {
				s.InsMalSpuriousMaskArt++
			}
		} else {
			s.InsBenignDrop++
		}
	}

	n := float64(max(1, s.Evaluated))
	s.DelFlipRate = float64(s.DelFlipCount) / n
	s.InsKeepRate = float64(s.InsKeepCount) / n
	s.BlankSpaceAlertRate = float64(blankAlertCnt) / n
	s.BlankSpaceMeanRisk = blankRiskSum / n
	s.NeutralAlertRate = float64(neutAlertCnt) / n
	s.NeutralMeanRisk = neutRiskSum / n
	if s.DelFlipCount > 0 {
		s.DelBenignNoAtkPrimRate = float64(delBenNoPrim) / float64(s.DelFlipCount)
	}
	delMalCnt := s.Evaluated - s.DelFlipCount
	if delMalCnt > 0 {
		s.DelMalResidualAtkPrimRate = float64(delMalHasPrim) / float64(delMalCnt)
		s.DelMalResidualFlip2Rate = float64(delMalFlip2) / float64(delMalCnt)
	}
	if s.InsKeepCount > 0 {
		s.InsMalAtkPrimActiveRate = float64(insMalHasPrim) / float64(s.InsKeepCount)
		s.InsMalWBAtkDriverShare = insAtkShareSum / float64(s.InsKeepCount)
		s.InsMalWBTop3Share = insWB3Sum / float64(s.InsKeepCount)
		s.InsMalCausalRiskDrop = insDropSum / float64(s.InsKeepCount)
	}
	return s, nil
}

type HTTPBatchIn struct {
	Key     string `json:"k"`
	RawHTTP string `json:"raw"`
}

type HTTPBatchOut struct {
	Key         string  `json:"k"`
	Alert       bool    `json:"alert"`
	Risk        float64 `json:"risk"`
	Start       int     `json:"start"`
	End         int     `json:"end"`
	HasAtkPrim  bool    `json:"has_atk_prim"`
	AtkDrvShare float64 `json:"atk_drv_share"`
	WBTop3Share float64 `json:"wb_top3_share"`
}

func runHTTPBatch(inPath, outPath string, workers int) error {
	det, err := sv.DefaultHTTPDetector()
	if err != nil {
		return err
	}
	cfg, err := sv.DefaultHTTPScreenConfig()
	if err != nil {
		return err
	}
	pm, err := sv.DefaultPayloadModel()
	if err != nil {
		return err
	}
	fIn, err := os.Open(inPath)
	if err != nil {
		return err
	}
	defer fIn.Close()
	var rows []HTTPBatchIn
	sc := bufio.NewScanner(fIn)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var r HTTPBatchIn
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return err
		}
		rows = append(rows, r)
	}
	if err := sc.Err(); err != nil {
		return err
	}

	outs := make([]HTTPBatchOut, len(rows))
	ch := make(chan int, 256)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var ws sv.HTTPRegionWorkspace
			ws.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
			defer ws.Close()
			for idx := range ch {
				raw := []byte(rows[idx].RawHTTP)
				res, err := det.DetectResultInto(raw, cfg, nil, &ws, sv.HTTPInputComplete)
				o := HTTPBatchOut{Key: rows[idx].Key, Start: -1, End: -1}
				if err == nil {
					o.Alert = res.Alert
					o.Risk = res.RiskScore
					o.Start = res.Evidence.Start
					o.End = res.Evidence.End
					if res.Evidence.End > res.Evidence.Start && res.Evidence.End <= len(raw) {
						span := raw[res.Evidence.Start:res.Evidence.End]
						atkSh, _, hasPrim, wb3 := driverBreakdown(span, pm)
						o.HasAtkPrim = hasPrim
						o.AtkDrvShare = atkSh
						o.WBTop3Share = wb3
					}
				}
				outs[idx] = o
			}
		}()
	}
	for i := range rows {
		ch <- i
	}
	close(ch)
	wg.Wait()

	fOut, err := os.Create(outPath)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(fOut, 1<<20)
	enc := json.NewEncoder(bw)
	for i := range outs {
		if err := enc.Encode(&outs[i]); err != nil {
			return err
		}
	}
	bw.Flush()
	return fOut.Close()
}

func runEmbedHTTPMulti(inPath, outPath string, workers int) error {
	cfg, err := sv.DefaultHTTPMultiConfig()
	if err != nil {
		return err
	}
	cfg.Ranker = nil // exact scratch_httpmulti (0 pretrained weights)

	fIn, err := os.Open(inPath)
	if err != nil {
		return err
	}
	defer fIn.Close()
	var rows []HTTPBatchIn
	sc := bufio.NewScanner(fIn)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var r HTTPBatchIn
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return err
		}
		rows = append(rows, r)
	}
	if err := sc.Err(); err != nil {
		return err
	}

	vecs := make([]sv.HTTPMultiVector, len(rows))
	ch := make(chan int, 256)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var rw sv.HTTPRegionWorkspace
			rw.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
			defer rw.Close()
			for idx := range ch {
				rep, err := sv.EmbedHTTPMultiInto([]byte(rows[idx].RawHTTP), cfg, &rw)
				if err == nil {
					vecs[idx] = rep.Vector
				}
			}
		}()
	}
	for i := range rows {
		ch <- i
	}
	close(ch)
	wg.Wait()

	// Write raw float32 binary (N x 248)
	fOut, err := os.Create(outPath)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(fOut, 1<<20)
	var b4 [4]byte
	for i := range vecs {
		for j := 0; j < len(vecs[i]); j++ {
			binary.LittleEndian.PutUint32(b4[:], math.Float32bits(vecs[i][j]))
			_, _ = bw.Write(b4[:])
		}
	}
	bw.Flush()
	return fOut.Close()
}

func runWildDelVecs(inBin, outPath string) error {
	frames, err := readFrames(inBin)
	if err != nil {
		return err
	}
	pm, err := sv.DefaultPayloadModel()
	if err != nil {
		return err
	}
	// For EVERY record in wild_holdout.bin, produce:
	//   - del_pvec4x (for attacks where SecVec emits span [lo, hi), replace [lo, hi) with spaces; else copy original)
	//   - ins_pvec4x (for attacks where SecVec emits span [lo, hi), keep raw[lo:hi]; else copy original)
	//   - blank_pvec4x (all spaces of same length)
	// Save concatenated float32 binary: [N, 3, 256] + valid mask JSON
	type WildVecMeta struct {
		Count      int   `json:"count"`
		ValidAtkID []int `json:"valid_atk_idx"`
	}
	var validIdx []int
	fOut, err := os.Create(outPath)
	if err != nil {
		return err
	}
	bw := bufio.NewWriterSize(fOut, 1<<20)
	var b4 [4]byte
	writeVec := func(raw []byte) {
		v := sv.EmbedPayload4x(raw)
		for j := 0; j < 256; j++ {
			binary.LittleEndian.PutUint32(b4[:], math.Float32bits(v[j]))
			_, _ = bw.Write(b4[:])
		}
	}
	for i, fr := range frames {
		delBuf := fr.Raw
		insBuf := fr.Raw
		if fr.Y == 1 {
			r0, _ := pm.DetectPayloadResult(fr.Raw, sv.PayloadResultOptions{})
			if r0.Alert && r0.Evidence.End > r0.Evidence.Start && r0.Evidence.End <= len(fr.Raw) {
				validIdx = append(validIdx, i)
				lo, hi := r0.Evidence.Start, r0.Evidence.End
				db := make([]byte, len(fr.Raw))
				copy(db, fr.Raw)
				for k := lo; k < hi; k++ {
					db[k] = ' '
				}
				delBuf = db
				insBuf = fr.Raw[lo:hi]
			}
		}
		blkBuf := make([]byte, len(fr.Raw))
		for k := range blkBuf {
			blkBuf[k] = ' '
		}
		writeVec(delBuf)
		writeVec(insBuf)
		writeVec(blkBuf)
	}
	bw.Flush()
	if err := fOut.Close(); err != nil {
		return err
	}
	mb, _ := json.Marshal(WildVecMeta{Count: len(frames), ValidAtkID: validIdx})
	return os.WriteFile(outPath+".meta.json", mb, 0644)
}

func main() {
	mode := flag.String("mode", "wild", "wild, http-batch, embed-httpmulti, or wild-del-vecs")
	inPath := flag.String("in", "", "input path")
	outPath := flag.String("out", "", "output path")
	workers := flag.Int("workers", 4, "workers")
	flag.Parse()

	switch *mode {
	case "wild":
		s, err := runWild(*inPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "wild error: %v\n", err)
			os.Exit(1)
		}
		b, _ := json.MarshalIndent(s, "", "  ")
		if err := os.WriteFile(*outPath, b, 0644); err != nil {
			fmt.Fprintf(os.Stderr, "write error: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("[SecVec Wild] eval=%d DelFlip=%.4f (TrueInnocence=%d SpuriousWL=%d | ResPay=%d SpuriousBias=%d) InsKeep=%.4f (TruePay=%d MaskArt=%d Drop=%d)\n",
			s.Evaluated, s.DelFlipRate, s.DelBenignTrueInnocence, s.DelBenignSpuriousWL, s.DelMalResidualPayload, s.DelMalSpuriousBias,
			s.InsKeepRate, s.InsMalTruePayloadKeep, s.InsMalSpuriousMaskArt, s.InsBenignDrop)
	case "http-batch":
		if err := runHTTPBatch(*inPath, *outPath, *workers); err != nil {
			fmt.Fprintf(os.Stderr, "http-batch error: %v\n", err)
			os.Exit(1)
		}
	case "embed-httpmulti":
		if err := runEmbedHTTPMulti(*inPath, *outPath, *workers); err != nil {
			fmt.Fprintf(os.Stderr, "embed-httpmulti error: %v\n", err)
			os.Exit(1)
		}
	case "wild-del-vecs":
		if err := runWildDelVecs(*inPath, *outPath); err != nil {
			fmt.Fprintf(os.Stderr, "wild-del-vecs error: %v\n", err)
			os.Exit(1)
		}
	default:
		fmt.Fprintf(os.Stderr, "unknown mode: %s\n", *mode)
		os.Exit(2)
	}
}
