//go:build minirehs_regions

package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sync"

	sv "github.com/yaklang/secvec"
)

type InputRec struct {
	Y   int    `json:"y"`
	Raw string `json:"raw"`
}

type MetricOut struct {
	TP  int     `json:"tp"`
	FP  int     `json:"fp"`
	FN  int     `json:"fn"`
	TN  int     `json:"tn"`
	Rec float64 `json:"recall"`
	FPR float64 `json:"fpr"`
	F1  float64 `json:"f1"`
}

func computeMetrics(ys, preds []int) MetricOut {
	var m MetricOut
	for i := range ys {
		if ys[i] == 1 {
			if preds[i] == 1 {
				m.TP++
			} else {
				m.FN++
			}
		} else {
			if preds[i] == 1 {
				m.FP++
			} else {
				m.TN++
			}
		}
	}
	if m.TP+m.FN > 0 {
		m.Rec = float64(m.TP) / float64(m.TP+m.FN)
	}
	if m.FP+m.TN > 0 {
		m.FPR = float64(m.FP) / float64(m.FP+m.TN)
	}
	if 2*m.TP+m.FP+m.FN > 0 {
		m.F1 = float64(2*m.TP) / float64(2*m.TP+m.FP+m.FN)
	}
	return m
}

func runParallel(n, workers int, fn func(i int)) {
	var wg sync.WaitGroup
	ch := make(chan int, 256)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range ch {
				fn(idx)
			}
		}()
	}
	for i := 0; i < n; i++ {
		ch <- i
	}
	close(ch)
	wg.Wait()
}

func main() {
	inPath := flag.String("in", "", "input jsonl {y, raw}")
	outPath := flag.String("out", "", "output json")
	kind := flag.String("kind", "http", "payload or http")
	workers := flag.Int("workers", 4, "worker count")
	flag.Parse()

	f, err := os.Open(*inPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	var recs []InputRec
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 4<<20), 16<<20)
	for sc.Scan() {
		var r InputRec
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			panic(err)
		}
		recs = append(recs, r)
	}
	n := len(recs)
	ys := make([]int, n)
	for i := range recs {
		ys[i] = recs[i].Y
	}

	pm, err := sv.DefaultPayloadModel()
	if err != nil {
		panic(err)
	}

	res := make(map[string]MetricOut)

	if *kind == "payload" {
		pFull := make([]int, n)
		pTrunc700 := make([]int, n)
		pNoCtx := make([]int, n)

		runParallel(n, *workers, func(i int) {
			raw := []byte(recs[i].Raw)
			if d, err := pm.DetectPayload(raw); err == nil && d.Alert {
				pFull[i] = 1
			}
			t700 := raw
			if len(t700) > 700 {
				t700 = t700[:700]
			}
			if d, err := pm.DetectPayload(t700); err == nil && d.Alert {
				pTrunc700[i] = 1
			}
			// Bare single-pass vector classifier without document segmentation & contextual benign exoneration
			v := sv.EmbedPayload2x(raw)
			if pm.Predict2x(v).IsAttack {
				pNoCtx[i] = 1
			}
		})

		res["full_native"] = computeMetrics(ys, pFull)
		res["wo_zero_truncation"] = computeMetrics(ys, pTrunc700)
		res["wo_screening_context"] = computeMetrics(ys, pNoCtx)
	} else {
		hd, err := sv.DefaultHTTPDetector()
		if err != nil {
			panic(err)
		}
		hmModel, err := sv.DefaultHTTPMultiModel()
		if err != nil {
			panic(err)
		}
		cfgScreen, err := sv.DefaultHTTPScreenConfig()
		if err != nil {
			panic(err)
		}
		cfgBase, err := sv.DefaultHTTPMultiConfig()
		if err != nil {
			panic(err)
		}

		pFull := make([]int, n)
		pTrunc700 := make([]int, n)
		pFlat := make([]int, n)
		pNoScreenCtx := make([]int, n)
		pNoDecode := make([]int, n)

		var wg sync.WaitGroup
		ch := make(chan int, 256)
		for wIdx := 0; wIdx < *workers; wIdx++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var ws sv.HTTPRegionWorkspace
				ws.SetFramingOptions(sv.HTTPFramingOptions{WireMessage: true})
				defer ws.Close()

				cfgNoDec := cfgScreen
				cfgNoDec.MaxDecodeBytes = 1

				for i := range ch {
					raw := []byte(recs[i].Raw)
					// 1. Full Native HTTPDetector (multi-field parsing + recursive decoding + per-field screening/context)
					if d, err := hd.DetectInto(raw, cfgScreen, nil, &ws); err == nil && d.Alert {
						pFull[i] = 1
					}
					// 2. w/o Zero-Truncation Segmentation (700B prefix cap)
					t700 := raw
					if len(t700) > 700 {
						t700 = t700[:700]
					}
					if d, err := hd.DetectInto(t700, cfgScreen, nil, &ws); err == nil && d.Alert {
						pTrunc700[i] = 1
					}
					// 3. w/o Multi-Field HTTP Parsing (flat single-stream payload scan)
					if d, err := pm.DetectPayload(raw); err == nil && d.Alert {
						pFlat[i] = 1
					}
					// 4. w/o Per-Field Screening & Contextual Exoneration (request-level HTTPMultiModel only)
					if rep, err := sv.EmbedHTTPMultiInto(raw, cfgBase, &ws); err == nil {
						if hmModel.Predict(&rep.Vector).IsAttack {
							pNoScreenCtx[i] = 1
						}
					}
					// 5. w/o Bounded Recursive Decoding (MaxDecodeBytes = 1; raw-byte Ragel scan remains active)
					if d, err := hd.DetectInto(raw, cfgNoDec, nil, &ws); err == nil && d.Alert {
						pNoDecode[i] = 1
					}
				}
			}()
		}
		for i := 0; i < n; i++ {
			ch <- i
		}
		close(ch)
		wg.Wait()

		res["full_native"] = computeMetrics(ys, pFull)
		res["wo_zero_truncation"] = computeMetrics(ys, pTrunc700)
		res["wo_multifield_http"] = computeMetrics(ys, pFlat)
		res["wo_screening_context"] = computeMetrics(ys, pNoScreenCtx)
		res["wo_recursive_decoding"] = computeMetrics(ys, pNoDecode)
	}

	b, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		panic(err)
	}
	if err := os.WriteFile(*outPath, b, 0644); err != nil {
		panic(err)
	}
	fmt.Printf("Wrote strict ablation metrics (%s, n=%d) -> %s\n", *kind, n, *outPath)
}
