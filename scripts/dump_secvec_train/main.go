package main

import (
	"encoding/json"
	"fmt"
	"os"

	sv "github.com/yaklang/secvec"
)

type Row struct {
	Source  string `json:"source"`
	Label   string `json:"label"`
	Y       int    `json:"y"`
	Payload string `json:"payload"`
}

func main() {
	outPath := "/root/.zrk/r26secvec/mSecVec/results/secvec_builtin_train.jsonl"
	if len(os.Args) > 1 {
		outPath = os.Args[1]
	}
	trainSet, holdSet := sv.BuildPayloadBenchmarkDataset()
	f, err := os.Create(outPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	seen := make(map[string]bool)
	atk, ben, empty := 0, 0, 0
	for _, s := range trainSet {
		raw := string(s.RawPayload)
		if raw == "" {
			empty++
			continue
		}
		meta := sv.LookupClassMeta(s.Label)
		y := 0
		if meta.IsAttack {
			y = 1
		}
		key := fmt.Sprintf("%d\x00%s", y, raw)
		if seen[key] {
			continue
		}
		seen[key] = true
		if y == 1 {
			atk++
		} else {
			ben++
		}
		_ = enc.Encode(Row{Source: "secvec_builtin", Label: s.Label, Y: y, Payload: raw})
	}
	fmt.Printf("Built-in trainSet=%d (holdSet=%d) -> deduped unique=%d (atk=%d, ben=%d, empty=%d) -> %s\n",
		len(trainSet), len(holdSet), atk+ben, atk, ben, empty, outPath)
}
