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

type InRow struct {
	K   string `json:"k"`
	Raw string `json:"raw"`
}

type OutRow struct {
	K     string  `json:"k"`
	Alert bool    `json:"alert"`
	Risk  float64 `json:"risk"`
	Start int     `json:"start"`
	End   int     `json:"end"`
}

func main() {
	inPath := flag.String("in", "", "input jsonl")
	outPath := flag.String("out", "", "output jsonl")
	workers := flag.Int("workers", 4, "workers")
	flag.Parse()

	model, err := sv.DefaultPayloadModel()
	if err != nil {
		panic(err)
	}
	fIn, err := os.Open(*inPath)
	if err != nil {
		panic(err)
	}
	var rows []InRow
	sc := bufio.NewScanner(fIn)
	sc.Buffer(make([]byte, 1<<20), 16<<20)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var r InRow
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			panic(err)
		}
		rows = append(rows, r)
	}
	fIn.Close()

	outs := make([]OutRow, len(rows))
	ch := make(chan int, 256)
	var wg sync.WaitGroup
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for idx := range ch {
				res, err := model.DetectPayload([]byte(rows[idx].Raw))
				if err != nil {
					outs[idx] = OutRow{K: rows[idx].K}
					continue
				}
				outs[idx] = OutRow{
					K:     rows[idx].K,
					Alert: res.Alert,
					
					Start: res.Evidence.ByteStart,
					End:   res.Evidence.ByteEnd,
				}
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
		panic(err)
	}
	bw := bufio.NewWriterSize(fOut, 1<<20)
	enc := json.NewEncoder(bw)
	for _, o := range outs {
		_ = enc.Encode(o)
	}
	bw.Flush()
	fOut.Close()
	fmt.Printf("[secvec_payload_batch] processed %d records -> %s\n", len(rows), *outPath)
}
