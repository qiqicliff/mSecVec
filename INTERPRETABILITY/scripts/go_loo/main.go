//go:build minirehs_regions

package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"runtime"
	"sync"

	sv "github.com/yaklang/secvec"
)

type InRow struct {
	Key     string `json:"k"`
	RawHTTP string `json:"raw"`
}

type OutRow struct {
	Key   string  `json:"k"`
	Alert bool    `json:"alert"`
	Risk  float64 `json:"risk"`
	Start int     `json:"start"`
	End   int     `json:"end"`
	Loc   string  `json:"loc"`
}

func main() {
	inPath := flag.String("in", "", "input JSONL path")
	outPath := flag.String("out", "", "output JSONL path")
	workers := flag.Int("workers", 4, "worker goroutines")
	flag.Parse()

	if *inPath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: go_loo -in <in.jsonl> -out <out.jsonl> [-workers 4]")
		os.Exit(2)
	}
	if *workers < 1 {
		*workers = runtime.NumCPU()
	}

	det, err := sv.DefaultHTTPDetector()
	if err != nil {
		fmt.Fprintf(os.Stderr, "init detector: %v\n", err)
		os.Exit(1)
	}

	fIn, err := os.Open(*inPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open input: %v\n", err)
		os.Exit(1)
	}
	defer fIn.Close()

	var rows []InRow
	sc := bufio.NewScanner(fIn)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var r InRow
		if err := json.Unmarshal(line, &r); err != nil {
			fmt.Fprintf(os.Stderr, "unmarshal: %v\n", err)
			os.Exit(1)
		}
		rows = append(rows, r)
	}
	if err := sc.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "scan: %v\n", err)
		os.Exit(1)
	}

	results := make([]OutRow, len(rows))
	ch := make(chan int, 256)
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var ws sv.HTTPRegionWorkspace
			var cfg sv.HTTPMultiConfig
			for idx := range ch {
				raw := []byte(rows[idx].RawHTTP)
				res, err := det.DetectResultInto(raw, cfg, nil, &ws, sv.HTTPInputComplete)
				out := OutRow{Key: rows[idx].Key, Start: -1, End: -1}
				if err == nil {
					out.Alert = res.Alert
					out.Risk = res.RiskScore
					out.Start = res.Evidence.Start
					out.End = res.Evidence.End
					if res.Evidence.Field != nil {
						out.Loc = string(res.Evidence.Field.Location)
					}
				}
				results[idx] = out
			}
		}()
	}
	for i := range rows {
		ch <- i
	}
	close(ch)
	wg.Wait()

	fOut, err := os.Create(*outPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "create output: %v\n", err)
		os.Exit(1)
	}
	bw := bufio.NewWriterSize(fOut, 1<<20)
	enc := json.NewEncoder(bw)
	for i := range results {
		if err := enc.Encode(&results[i]); err != nil {
			fmt.Fprintf(os.Stderr, "encode: %v\n", err)
			os.Exit(1)
		}
	}
	bw.Flush()
	fOut.Close()
}
