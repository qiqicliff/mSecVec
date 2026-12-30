//go:build minirehs_regions

package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	sv "github.com/yaklang/secvec"
)

type JSONLRec struct {
	Method  string `json:"method"`
	URL     string `json:"url"`
	Body    string `json:"body"`
	Headers string `json:"headers"`
	Label   int    `json:"label"`
	CVE     string `json:"CVE"`
}

type FramedRec struct {
	ID   uint32
	Y    uint8
	Data []byte
}

type CorpusStats struct {
	Name                   string         `json:"name"`
	Kind                   string         `json:"kind"` // "http" or "payload"
	TotalAttacks           int            `json:"total_attacks"`
	NativeAlerts           int            `json:"native_alerts"`
	SpanEmitted            int            `json:"span_emitted"`
	CarrierEmitted         int            `json:"carrier_emitted"`
	CarrierCounts          map[string]int `json:"carrier_counts"`
	DecodedAlerts          int            `json:"decoded_alerts"`
	WBTop1Count            int            `json:"wb_top1_count"`
	WBAnyCount             int            `json:"wb_any_count"`
	WBTop3ShareMean        float64        `json:"wb_top3_share_mean"`
	CWEMappedCount         int            `json:"cwe_mapped_count"`
	CFDriverVerifiedCount  int            `json:"cf_driver_verified_count"`
	CFDriverZeroedCount    int            `json:"cf_driver_zeroed_count"`
	CFVerdictFlipCount     int            `json:"cf_verdict_flip_count"`
	SpanRatioP25           float64        `json:"span_ratio_p25"`
	SpanRatioP50           float64        `json:"span_ratio_p50"`
	SpanRatioP75           float64        `json:"span_ratio_p75"`
	SpanLenP50             int            `json:"span_len_p50"`
	RawLenP50              int            `json:"raw_len_p50"`
	SpanEmittedRate        float64        `json:"span_emitted_rate"`
	CarrierEmittedRate     float64        `json:"carrier_emitted_rate"`
	WBTop1Rate             float64        `json:"wb_top1_rate"`
	WBAnyRate              float64        `json:"wb_any_rate"`
	CWEMappedRate          float64        `json:"cwe_mapped_rate"`
	CFDriverVerifiedRate   float64        `json:"cf_driver_verified_rate"`
	CFDriverZeroedRate     float64        `json:"cf_driver_zeroed_rate"`
	CFVerdictFlipRate      float64        `json:"cf_verdict_flip_rate"`
	WallSec                float64        `json:"wall_sec"`
}

type DriverBrief struct {
	Index        int     `json:"index"`
	Name         string  `json:"name"`
	Kind         string  `json:"kind"`
	Value        float32 `json:"value"`
	Contribution float32 `json:"contribution"`
}

type CFLinkBrief struct {
	DriverName       string  `json:"driver_name"`
	DriverVal        float32 `json:"driver_val"`
	ValueWithoutSpan float32 `json:"value_without_span"`
	ByteStart        int     `json:"byte_start"`
	ByteEnd          int     `json:"byte_end"`
	Chain            string  `json:"chain"`
	Track            string  `json:"track"`
}

type ShowcaseCandidate struct {
	Source         string        `json:"source"`
	Tag            string        `json:"tag"`
	RawInput       string        `json:"raw_input"`
	RawLen         int           `json:"raw_len"`
	RiskScore      float64       `json:"risk_score"`
	HTTPFamily     string        `json:"http_family"`
	Attribution    string        `json:"attribution"`
	SpanStart      int           `json:"span_start"`
	SpanEnd        int           `json:"span_end"`
	EmittedSpan    string        `json:"emitted_span"`
	Location       string        `json:"location"`
	Container      string        `json:"container"`
	Component      string        `json:"component"`
	Layers         uint8         `json:"layers"`
	Decoded        bool          `json:"decoded"`
	HTTPChain      string        `json:"http_chain"`
	PredLabel      string        `json:"pred_label"`
	CWE            string        `json:"cwe"`
	AttackID       string        `json:"attack_id"`
	Tier           string        `json:"tier"`
	Confidence     float32       `json:"confidence"`
	ProtoSim       float32       `json:"proto_sim"`
	TopDrivers     []DriverBrief `json:"top_drivers"`
	CFLinks        []CFLinkBrief `json:"cf_links"`
	MaskedFlipped  bool          `json:"masked_flipped"`
	MaskedRisk     float64       `json:"masked_risk"`
}

type AuditOutput struct {
	Corpora          []CorpusStats       `json:"corpora"`
	AggregateAll     CorpusStats         `json:"aggregate_all"`
	AggregateHTTP    CorpusStats         `json:"aggregate_http"`
	ShowcasePool     []ShowcaseCandidate `json:"showcase_pool"`
}

func buildRawHTTP(rec JSONLRec) []byte {
	url := rec.URL
	if !strings.HasPrefix(url, "/") {
		url = "/" + url
	}
	var sb strings.Builder
	sb.WriteString(rec.Method)
	sb.WriteByte(' ')
	sb.WriteString(url)
	sb.WriteString(" HTTP/1.1\r\nHost: target.local\r\n")
	if strings.TrimSpace(rec.Headers) != "" {
		for _, ln := range strings.Split(rec.Headers, "\n") {
			ln = strings.TrimSpace(ln)
			if ln == "" {
				continue
			}
			low := strings.ToLower(ln)
			if strings.HasPrefix(low, "host:") || strings.HasPrefix(low, "content-length:") {
				continue
			}
			sb.WriteString(ln)
			sb.WriteString("\r\n")
		}
	}
	if rec.Body != "" {
		trim := strings.TrimSpace(rec.Body)
		if strings.HasPrefix(trim, "{") || strings.HasPrefix(trim, "[") {
			sb.WriteString("Content-Type: application/json\r\n")
		} else if strings.HasPrefix(trim, "<") {
			sb.WriteString("Content-Type: application/xml\r\n")
		} else {
			sb.WriteString("Content-Type: application/x-www-form-urlencoded\r\n")
		}
		sb.WriteString(fmt.Sprintf("Content-Length: %d\r\n", len(rec.Body)))
	}
	sb.WriteString("\r\n")
	sb.WriteString(rec.Body)
	return []byte(sb.String())
}

func readFramedAttacks(path string) ([]FramedRec, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []FramedRec
	var hdr [9]byte
	for {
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
		if y == 1 {
			out = append(out, FramedRec{ID: rid, Y: y, Data: buf})
		}
	}
	return out, nil
}

func readJSONLAttacks(path string) ([]JSONLRec, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []JSONLRec
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 16*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var r JSONLRec
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			continue
		}
		if r.Label != 0 {
			out = append(out, r)
		}
	}
	return out, sc.Err()
}

func maskWireSpanHTTP(raw []byte, start, end int, loc string) []byte {
	if start < 0 || end <= start || end > len(raw) {
		return raw
	}
	repl := []byte("x")
	switch loc {
	case "path":
		if raw[start] == '/' {
			repl = []byte("/x")
		} else {
			repl = []byte("x")
		}
	case "query", "body":
		seg := raw[start:end]
		if bytes.Contains(seg, []byte("=")) {
			repl = []byte("k=1")
		} else {
			repl = []byte("1")
		}
	case "header":
		repl = []byte("1")
	}
	out := make([]byte, 0, len(raw)-(end-start)+len(repl))
	out = append(out, raw[:start]...)
	out = append(out, repl...)
	out = append(out, raw[end:]...)
	// Update Content-Length if body size changed
	if idx := bytes.Index(out, []byte("\r\n\r\n")); idx >= 0 {
		hdr := string(out[:idx])
		body := out[idx+4:]
		if strings.Contains(strings.ToLower(hdr), "content-length:") {
			lines := strings.Split(hdr, "\r\n")
			for i, l := range lines {
				if strings.HasPrefix(strings.ToLower(l), "content-length:") {
					lines[i] = fmt.Sprintf("Content-Length: %d", len(body))
				}
			}
			var buf bytes.Buffer
			buf.WriteString(strings.Join(lines, "\r\n"))
			buf.WriteString("\r\n\r\n")
			buf.Write(body)
			return buf.Bytes()
		}
	}
	return out
}

func maskPayloadSpan(raw []byte, start, end int) []byte {
	if start < 0 || end <= start || end > len(raw) {
		return raw
	}
	out := make([]byte, len(raw))
	copy(out, raw)
	for i := start; i < end; i++ {
		out[i] = ' '
	}
	return out
}

func pctFloat(vals []float64, p float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	idx := int(float64(len(vals)-1) * p)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(vals) {
		idx = len(vals) - 1
	}
	return vals[idx]
}

func pctInt(vals []int, p float64) int {
	if len(vals) == 0 {
		return 0
	}
	idx := int(float64(len(vals)-1) * p)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(vals) {
		idx = len(vals) - 1
	}
	return vals[idx]
}

type itemTask struct {
	raw []byte
	tag string
}

type workerAgg struct {
	alerts        int
	spanEmitted   int
	carrierEmit   int
	carriers      map[string]int
	decoded       int
	wbTop1        int
	wbAny         int
	wbTop3Sum     float64
	cweMapped     int
	cfVerified    int
	cfZeroed      int
	cfVerdictFlip int
	spanRatios    []float64
	spanLens      []int
	rawLens       []int
	candidates    []ShowcaseCandidate
}

func auditHTTPCorpus(name string, items []itemTask, hd *sv.HTTPDetector, cfg sv.HTTPMultiConfig, pm *sv.Model, collectShowcase bool) (CorpusStats, []ShowcaseCandidate) {
	t0 := time.Now()
	nw := runtime.NumCPU()
	if nw > 6 {
		nw = 6
	}
	ch := make(chan int, 256)
	aggs := make([]workerAgg, nw)
	var wg sync.WaitGroup

	for w := 0; w < nw; w++ {
		aggs[w].carriers = make(map[string]int)
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			a := &aggs[wid]
			var ws sv.HTTPRegionWorkspace
			ws.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
			defer ws.Close()
			seenBuckets := make(map[string]int)

			for idx := range ch {
				it := items[idx]
				raw := it.raw
				hr, err := hd.DetectResultInto(raw, cfg, nil, &ws, sv.HTTPInputComplete)
				if err != nil || !hr.Alert {
					continue
				}
				a.alerts++
				loc := ""
				container := ""
				comp := ""
				var layers uint8
				if hr.Evidence.Field != nil {
					loc = string(hr.Evidence.Field.Location)
					container = hr.Evidence.Field.Container
					comp = hr.Evidence.Field.Component
					layers = hr.Evidence.Field.Layers
				}
				if loc != "" {
					a.carrierEmit++
					a.carriers[loc]++
				} else {
					a.carriers["other"]++
				}
				if hr.Evidence.Decoded || layers > 0 {
					a.decoded++
				}

				hasSpan := hr.Evidence.End > hr.Evidence.Start && hr.Evidence.Start >= 0 && hr.Evidence.End <= len(raw)
				spanBytes := raw
				if hasSpan {
					a.spanEmitted++
					spanBytes = raw[hr.Evidence.Start:hr.Evidence.End]
					sl := hr.Evidence.End - hr.Evidence.Start
					a.spanLens = append(a.spanLens, sl)
					a.rawLens = append(a.rawLens, len(raw))
					if len(raw) > 0 {
						a.spanRatios = append(a.spanRatios, float64(sl)/float64(len(raw)))
					}
				}

				// Run native white-box payload explanation on SecVec's own emitted wire span
				pe := sv.ExplainPayloadEvidence2x(spanBytes, pm)
				// Also fall back to full request payload bytes only if span produced no attack prediction?
				// NO! Stay strictly faithful to SecVec's own emitted span!
				tds := pe.Prediction.TopDrivers
				if len(tds) > 0 {
					if tds[0].Kind == sv.InterpWhiteBox {
						a.wbTop1++
					}
					anyWB := false
					top3N := len(tds)
					if top3N > 3 {
						top3N = 3
					}
					wb3 := 0
					for j, d := range tds {
						if d.Kind == sv.InterpWhiteBox {
							anyWB = true
							if j < top3N {
								wb3++
							}
						}
					}
					if anyWB {
						a.wbAny++
					}
					if top3N > 0 {
						a.wbTop3Sum += float64(wb3) / float64(top3N)
					}
				}
				if pe.Prediction.CWE != "" || (hr.Family != "" && strings.HasPrefix(hr.Family, "Atk")) {
					a.cweMapped++
				}

				// Built-in counterfactual driver verification (DriverEvidence)
				hasCF := false
				hasZero := false
				for _, ev := range pe.Evidence {
					if ev.ValueWithoutSpan < ev.Driver.Value {
						hasCF = true
						if ev.ValueWithoutSpan == 0 {
							hasZero = true
						}
					}
				}
				if hasCF {
					a.cfVerified++
				}
				if hasZero {
					a.cfZeroed++
				}

				// End-to-end wire span masking verdict flip check
				flipped := false
				maskedRisk := hr.RiskScore
				if hasSpan {
					masked := maskWireSpanHTTP(raw, hr.Evidence.Start, hr.Evidence.End, loc)
					hr2, err2 := hd.DetectResultInto(masked, cfg, nil, &ws, sv.HTTPInputComplete)
					if err2 == nil {
						maskedRisk = hr2.RiskScore
						if !hr2.Alert {
							flipped = true
							a.cfVerdictFlip++
						}
					}
				}

				// Collect clean, diverse, readable showcase candidates
				if collectShowcase && hasSpan && hasCF && flipped && pe.Prediction.IsAttack && pe.Prediction.CWE != "" && len(raw) <= 520 && (hr.Evidence.End-hr.Evidence.Start) <= 130 {
					bucket := pe.Prediction.Label + "|" + loc + "|" + container
					if seenBuckets[bucket] < 3 {
						seenBuckets[bucket]++
						cand := ShowcaseCandidate{
							Source:        name,
							Tag:           it.tag,
							RawInput:      string(raw),
							RawLen:        len(raw),
							RiskScore:     hr.RiskScore,
							HTTPFamily:    hr.Family,
							Attribution:   hr.Attribution,
							SpanStart:     hr.Evidence.Start,
							SpanEnd:       hr.Evidence.End,
							EmittedSpan:   string(spanBytes),
							Location:      loc,
							Container:     container,
							Component:     comp,
							Layers:        layers,
							Decoded:       hr.Evidence.Decoded,
							HTTPChain:     hr.Evidence.Chain,
							PredLabel:     pe.Prediction.Label,
							CWE:           pe.Prediction.CWE,
							AttackID:      pe.Prediction.AttackID,
							Tier:          pe.Prediction.Tier,
							Confidence:    pe.Prediction.Confidence,
							ProtoSim:      pe.Prediction.ProtoSimilarity,
							MaskedFlipped: flipped,
							MaskedRisk:    maskedRisk,
						}
						for j, d := range tds {
							if j >= 4 {
								break
							}
							cand.TopDrivers = append(cand.TopDrivers, DriverBrief{
								Index:        d.Index,
								Name:         d.Name,
								Kind:         string(d.Kind),
								Value:        d.Value,
								Contribution: d.Contribution,
							})
						}
						for j, ev := range pe.Evidence {
							if j >= 3 {
								break
							}
							cand.CFLinks = append(cand.CFLinks, CFLinkBrief{
								DriverName:       ev.Driver.Name,
								DriverVal:        ev.Driver.Value,
								ValueWithoutSpan: ev.ValueWithoutSpan,
								ByteStart:        ev.ByteStart,
								ByteEnd:          ev.ByteEnd,
								Chain:            ev.Chain,
								Track:            ev.Track,
							})
						}
						a.candidates = append(a.candidates, cand)
					}
				}
			}
		}(w)
	}

	for i := range items {
		ch <- i
	}
	close(ch)
	wg.Wait()

	st := CorpusStats{
		Name:          name,
		Kind:          "http",
		TotalAttacks:  len(items),
		CarrierCounts: make(map[string]int),
	}
	var allRatios []float64
	var allSL, allRL []int
	var cands []ShowcaseCandidate
	wb3Sum := 0.0
	for _, a := range aggs {
		st.NativeAlerts += a.alerts
		st.SpanEmitted += a.spanEmitted
		st.CarrierEmitted += a.carrierEmit
		for k, v := range a.carriers {
			st.CarrierCounts[k] += v
		}
		st.DecodedAlerts += a.decoded
		st.WBTop1Count += a.wbTop1
		st.WBAnyCount += a.wbAny
		wb3Sum += a.wbTop3Sum
		st.CWEMappedCount += a.cweMapped
		st.CFDriverVerifiedCount += a.cfVerified
		st.CFDriverZeroedCount += a.cfZeroed
		st.CFVerdictFlipCount += a.cfVerdictFlip
		allRatios = append(allRatios, a.spanRatios...)
		allSL = append(allSL, a.spanLens...)
		allRL = append(allRL, a.rawLens...)
		cands = append(cands, a.candidates...)
	}
	sort.Float64s(allRatios)
	sort.Ints(allSL)
	sort.Ints(allRL)
	denom := float64(st.NativeAlerts)
	if denom == 0 {
		denom = 1
	}
	st.WBTop3ShareMean = wb3Sum / denom
	st.SpanEmittedRate = float64(st.SpanEmitted) / denom
	st.CarrierEmittedRate = float64(st.CarrierEmitted) / denom
	st.WBTop1Rate = float64(st.WBTop1Count) / denom
	st.WBAnyRate = float64(st.WBAnyCount) / denom
	st.CWEMappedRate = float64(st.CWEMappedCount) / denom
	st.CFDriverVerifiedRate = float64(st.CFDriverVerifiedCount) / denom
	st.CFDriverZeroedRate = float64(st.CFDriverZeroedCount) / denom
	st.CFVerdictFlipRate = float64(st.CFVerdictFlipCount) / denom
	st.SpanRatioP25 = pctFloat(allRatios, 0.25)
	st.SpanRatioP50 = pctFloat(allRatios, 0.50)
	st.SpanRatioP75 = pctFloat(allRatios, 0.75)
	st.SpanLenP50 = pctInt(allSL, 0.50)
	st.RawLenP50 = pctInt(allRL, 0.50)
	st.WallSec = time.Since(t0).Seconds()
	return st, cands
}

func auditPayloadCorpus(name string, recs []FramedRec, pm *sv.Model) CorpusStats {
	t0 := time.Now()
	st := CorpusStats{
		Name:          name,
		Kind:          "payload",
		TotalAttacks:  len(recs),
		CarrierCounts: map[string]int{"payload": 0},
	}
	var ratios []float64
	var sls, rls []int
	wb3Sum := 0.0
	for _, r := range recs {
		pr, err := pm.DetectPayloadResult(r.Data, sv.PayloadResultOptions{})
		if err != nil || !pr.Alert {
			continue
		}
		st.NativeAlerts++
		st.CarrierCounts["payload"]++
		if pr.Evidence.Decoded {
			st.DecodedAlerts++
		}
		hasSpan := pr.Evidence.End > pr.Evidence.Start && pr.Evidence.Start >= 0 && pr.Evidence.End <= len(r.Data)
		if hasSpan {
			st.SpanEmitted++
			sl := pr.Evidence.End - pr.Evidence.Start
			sls = append(sls, sl)
			rls = append(rls, len(r.Data))
			if len(r.Data) > 0 {
				ratios = append(ratios, float64(sl)/float64(len(r.Data)))
			}
		}
		pe := sv.ExplainPayloadEvidence2x(r.Data, pm)
		tds := pe.Prediction.TopDrivers
		if len(tds) > 0 {
			if tds[0].Kind == sv.InterpWhiteBox {
				st.WBTop1Count++
			}
			anyWB := false
			top3N := len(tds)
			if top3N > 3 {
				top3N = 3
			}
			wb3 := 0
			for j, d := range tds {
				if d.Kind == sv.InterpWhiteBox {
					anyWB = true
					if j < top3N {
						wb3++
					}
				}
			}
			if anyWB {
				st.WBAnyCount++
			}
			wb3Sum += float64(wb3) / float64(top3N)
		}
		if pe.Prediction.CWE != "" {
			st.CWEMappedCount++
		}
		hasCF, hasZero := false, false
		for _, ev := range pe.Evidence {
			if ev.ValueWithoutSpan < ev.Driver.Value {
				hasCF = true
				if ev.ValueWithoutSpan == 0 {
					hasZero = true
				}
			}
		}
		if hasCF {
			st.CFDriverVerifiedCount++
		}
		if hasZero {
			st.CFDriverZeroedCount++
		}
		if hasSpan {
			masked := maskPayloadSpan(r.Data, pr.Evidence.Start, pr.Evidence.End)
			pr2, err2 := pm.DetectPayloadResult(masked, sv.PayloadResultOptions{})
			if err2 == nil && !pr2.Alert {
				st.CFVerdictFlipCount++
			}
		}
	}
	sort.Float64s(ratios)
	sort.Ints(sls)
	sort.Ints(rls)
	denom := float64(st.NativeAlerts)
	if denom == 0 {
		denom = 1
	}
	st.WBTop3ShareMean = wb3Sum / denom
	st.SpanEmittedRate = float64(st.SpanEmitted) / denom
	st.CarrierEmittedRate = 1.0
	st.WBTop1Rate = float64(st.WBTop1Count) / denom
	st.WBAnyRate = float64(st.WBAnyCount) / denom
	st.CWEMappedRate = float64(st.CWEMappedCount) / denom
	st.CFDriverVerifiedRate = float64(st.CFDriverVerifiedCount) / denom
	st.CFDriverZeroedRate = float64(st.CFDriverZeroedCount) / denom
	st.CFVerdictFlipRate = float64(st.CFVerdictFlipCount) / denom
	st.SpanRatioP25 = pctFloat(ratios, 0.25)
	st.SpanRatioP50 = pctFloat(ratios, 0.50)
	st.SpanRatioP75 = pctFloat(ratios, 0.75)
	st.SpanLenP50 = pctInt(sls, 0.50)
	st.RawLenP50 = pctInt(rls, 0.50)
	st.WallSec = time.Since(t0).Seconds()
	return st
}

func aggregateStats(name, kind string, list []CorpusStats) CorpusStats {
	agg := CorpusStats{
		Name:          name,
		Kind:          kind,
		CarrierCounts: make(map[string]int),
	}
	wb3Weighted := 0.0
	for _, s := range list {
		agg.TotalAttacks += s.TotalAttacks
		agg.NativeAlerts += s.NativeAlerts
		agg.SpanEmitted += s.SpanEmitted
		agg.CarrierEmitted += s.CarrierEmitted
		for k, v := range s.CarrierCounts {
			agg.CarrierCounts[k] += v
		}
		agg.DecodedAlerts += s.DecodedAlerts
		agg.WBTop1Count += s.WBTop1Count
		agg.WBAnyCount += s.WBAnyCount
		wb3Weighted += s.WBTop3ShareMean * float64(s.NativeAlerts)
		agg.CWEMappedCount += s.CWEMappedCount
		agg.CFDriverVerifiedCount += s.CFDriverVerifiedCount
		agg.CFDriverZeroedCount += s.CFDriverZeroedCount
		agg.CFVerdictFlipCount += s.CFVerdictFlipCount
	}
	d := float64(agg.NativeAlerts)
	if d == 0 {
		d = 1
	}
	agg.WBTop3ShareMean = wb3Weighted / d
	agg.SpanEmittedRate = float64(agg.SpanEmitted) / d
	agg.CarrierEmittedRate = float64(agg.CarrierEmitted) / d
	agg.WBTop1Rate = float64(agg.WBTop1Count) / d
	agg.WBAnyRate = float64(agg.WBAnyCount) / d
	agg.CWEMappedRate = float64(agg.CWEMappedCount) / d
	agg.CFDriverVerifiedRate = float64(agg.CFDriverVerifiedCount) / d
	agg.CFDriverZeroedRate = float64(agg.CFDriverZeroedCount) / d
	agg.CFVerdictFlipRate = float64(agg.CFVerdictFlipCount) / d
	return agg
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

	var corpora []CorpusStats
	var httpCorpora []CorpusStats
	var pool []ShowcaseCandidate

	// 1. Wild-GitHub Holdout Attacks (payload corpus)
	fmt.Println("[1/5] Auditing Wild-GitHub Holdout attacks (payload)...")
	wildRecs, err := readFramedAttacks(filepath.Join(root, "secvec_eval", "datasets", "framed", "wild_holdout.bin"))
	if err != nil {
		panic(err)
	}
	stWild := auditPayloadCorpus("Wild-GitHub", wildRecs, pm)
	corpora = append(corpora, stWild)
	fmt.Printf("  Wild-GitHub: alerts=%d/%d span=%.2f%% wbTop1=%.2f%% wbAny=%.2f%% wb3=%.2f%% cwe=%.2f%% cfDrv=%.2f%% cfFlip=%.2f%% (%.1fs)\n",
		stWild.NativeAlerts, stWild.TotalAttacks, stWild.SpanEmittedRate*100, stWild.WBTop1Rate*100, stWild.WBAnyRate*100, stWild.WBTop3ShareMean*100, stWild.CWEMappedRate*100, stWild.CFDriverVerifiedRate*100, stWild.CFVerdictFlipRate*100, stWild.WallSec)

	// 2. CVE Zero-Day Test
	fmt.Println("[2/5] Auditing CVE Zero-Day test attacks (HTTP)...")
	cveRecs, err := readJSONLAttacks(filepath.Join(root, "WebSpotter", "datasets", "CVE", "test.jsonl"))
	if err != nil {
		panic(err)
	}
	cveItems := make([]itemTask, len(cveRecs))
	for i, r := range cveRecs {
		cveItems[i] = itemTask{raw: buildRawHTTP(r), tag: strings.TrimSuffix(r.CVE, ".yaml")}
	}
	stCVE, cCVE := auditHTTPCorpus("CVE (Zero-Day)", cveItems, hd, cfg, pm, true)
	corpora = append(corpora, stCVE)
	httpCorpora = append(httpCorpora, stCVE)
	pool = append(pool, cCVE...)
	fmt.Printf("  CVE: alerts=%d/%d span=%.2f%% carrier=%.2f%% wbTop1=%.2f%% wbAny=%.2f%% wb3=%.2f%% cwe=%.2f%% cfDrv=%.2f%% cfFlip=%.2f%% spanP50=%dB/%dB (%.1f%%) (%.1fs)\n",
		stCVE.NativeAlerts, stCVE.TotalAttacks, stCVE.SpanEmittedRate*100, stCVE.CarrierEmittedRate*100, stCVE.WBTop1Rate*100, stCVE.WBAnyRate*100, stCVE.WBTop3ShareMean*100, stCVE.CWEMappedRate*100, stCVE.CFDriverVerifiedRate*100, stCVE.CFVerdictFlipRate*100, stCVE.SpanLenP50, stCVE.RawLenP50, stCVE.SpanRatioP50*100, stCVE.WallSec)

	// 3. FPAD Test Attacks
	fmt.Println("[3/5] Auditing FPAD test attacks (HTTP)...")
	fpadRecs, err := readJSONLAttacks(filepath.Join(root, "WebSpotter", "datasets", "FPAD", "test.jsonl"))
	if err != nil {
		panic(err)
	}
	fpadItems := make([]itemTask, len(fpadRecs))
	for i, r := range fpadRecs {
		fpadItems[i] = itemTask{raw: buildRawHTTP(r), tag: fmt.Sprintf("FPAD#%d", i)}
	}
	stFPAD, _ := auditHTTPCorpus("FPAD", fpadItems, hd, cfg, pm, false)
	corpora = append(corpora, stFPAD)
	httpCorpora = append(httpCorpora, stFPAD)
	fmt.Printf("  FPAD: alerts=%d/%d span=%.2f%% carrier=%.2f%% wbTop1=%.2f%% wbAny=%.2f%% wb3=%.2f%% cwe=%.2f%% cfDrv=%.2f%% cfFlip=%.2f%% spanP50=%dB/%dB (%.1f%%) (%.1fs)\n",
		stFPAD.NativeAlerts, stFPAD.TotalAttacks, stFPAD.SpanEmittedRate*100, stFPAD.CarrierEmittedRate*100, stFPAD.WBTop1Rate*100, stFPAD.WBAnyRate*100, stFPAD.WBTop3ShareMean*100, stFPAD.CWEMappedRate*100, stFPAD.CFDriverVerifiedRate*100, stFPAD.CFVerdictFlipRate*100, stFPAD.SpanLenP50, stFPAD.RawLenP50, stFPAD.SpanRatioP50*100, stFPAD.WallSec)

	// 4. FPAD-OOD Attacks
	fmt.Println("[4/5] Auditing FPAD-OOD attacks (HTTP)...")
	oodRecs, err := readJSONLAttacks(filepath.Join(root, "WebSpotter", "datasets", "FPAD-OOD", "test.jsonl"))
	if err != nil {
		panic(err)
	}
	oodItems := make([]itemTask, len(oodRecs))
	for i, r := range oodRecs {
		oodItems[i] = itemTask{raw: buildRawHTTP(r), tag: fmt.Sprintf("FPAD-OOD#%d", i)}
	}
	stOOD, _ := auditHTTPCorpus("FPAD-OOD", oodItems, hd, cfg, pm, false)
	corpora = append(corpora, stOOD)
	httpCorpora = append(httpCorpora, stOOD)
	fmt.Printf("  FPAD-OOD: alerts=%d/%d span=%.2f%% carrier=%.2f%% wbTop1=%.2f%% wbAny=%.2f%% wb3=%.2f%% cwe=%.2f%% cfDrv=%.2f%% cfFlip=%.2f%% spanP50=%dB/%dB (%.1f%%) (%.1fs)\n",
		stOOD.NativeAlerts, stOOD.TotalAttacks, stOOD.SpanEmittedRate*100, stOOD.CarrierEmittedRate*100, stOOD.WBTop1Rate*100, stOOD.WBAnyRate*100, stOOD.WBTop3ShareMean*100, stOOD.CWEMappedRate*100, stOOD.CFDriverVerifiedRate*100, stOOD.CFVerdictFlipRate*100, stOOD.SpanLenP50, stOOD.RawLenP50, stOOD.SpanRatioP50*100, stOOD.WallSec)

	// 5. WCP 20k Attacks (Production multi-family HTTP)
	fmt.Println("[5/5] Auditing WCP 20k attacks (HTTP)...")
	wcpRecs, err := readFramedAttacks(filepath.Join(root, "secvec_eval", "datasets", "framed", "wcp_bench_20k.bin"))
	if err != nil {
		panic(err)
	}
	type wcpMetaFile struct {
		Records []struct {
			ID     uint32 `json:"id"`
			Family string `json:"family"`
		} `json:"records"`
	}
	var wm wcpMetaFile
	if b, err := os.ReadFile(filepath.Join(root, "secvec_eval", "datasets", "framed", "wcp_bench_20k_meta.json")); err == nil {
		_ = json.Unmarshal(b, &wm)
	}
	famByID := make(map[uint32]string, len(wm.Records))
	for _, mr := range wm.Records {
		famByID[mr.ID] = mr.Family
	}
	wcpItems := make([]itemTask, len(wcpRecs))
	for i, r := range wcpRecs {
		wcpItems[i] = itemTask{raw: r.Data, tag: fmt.Sprintf("WCP:%s#%d", famByID[r.ID], r.ID)}
	}
	stWCP, cWCP := auditHTTPCorpus("WCP 20k", wcpItems, hd, cfg, pm, true)
	corpora = append(corpora, stWCP)
	httpCorpora = append(httpCorpora, stWCP)
	pool = append(pool, cWCP...)
	fmt.Printf("  WCP 20k: alerts=%d/%d span=%.2f%% carrier=%.2f%% wbTop1=%.2f%% wbAny=%.2f%% wb3=%.2f%% cwe=%.2f%% cfDrv=%.2f%% cfFlip=%.2f%% spanP50=%dB/%dB (%.1f%%) (%.1fs)\n",
		stWCP.NativeAlerts, stWCP.TotalAttacks, stWCP.SpanEmittedRate*100, stWCP.CarrierEmittedRate*100, stWCP.WBTop1Rate*100, stWCP.WBAnyRate*100, stWCP.WBTop3ShareMean*100, stWCP.CWEMappedRate*100, stWCP.CFDriverVerifiedRate*100, stWCP.CFVerdictFlipRate*100, stWCP.SpanLenP50, stWCP.RawLenP50, stWCP.SpanRatioP50*100, stWCP.WallSec)

	out := AuditOutput{
		Corpora:       corpora,
		AggregateAll:  aggregateStats("All 5 Corpora", "mixed", corpora),
		AggregateHTTP: aggregateStats("All HTTP Corpora", "http", httpCorpora),
		ShowcasePool:  pool,
	}
	outPath := filepath.Join(root, "mSecVec", "results", "native_explainability_audit.json")
	b, _ := json.MarshalIndent(out, "", "  ")
	if err := os.WriteFile(outPath, b, 0644); err != nil {
		panic(err)
	}
	fmt.Printf("\n[DONE] Aggregate ALL: alerts=%d/%d | Span=%.2f%% | WB-Top1=%.2f%% | WB-Any=%.2f%% | WB-Top3=%.2f%% | CWE=%.2f%% | CF-Drv=%.2f%% | CF-Flip=%.2f%% | pool=%d -> %s\n",
		out.AggregateAll.NativeAlerts, out.AggregateAll.TotalAttacks,
		out.AggregateAll.SpanEmittedRate*100, out.AggregateAll.WBTop1Rate*100, out.AggregateAll.WBAnyRate*100,
		out.AggregateAll.WBTop3ShareMean*100, out.AggregateAll.CWEMappedRate*100,
		out.AggregateAll.CFDriverVerifiedRate*100, out.AggregateAll.CFVerdictFlipRate*100,
		len(pool), outPath)
}
