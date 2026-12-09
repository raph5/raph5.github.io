package main

import (
	"embed"
	"flag"
	"io/fs"
	"log"
	"net/http"
)

// "all:" keeps files starting with "_" or "." (e.g. Astro's _astro/ folder).
//
//go:embed all:dist
var distFS embed.FS

func main() {
	addr := flag.String("addr", "127.0.0.1:8080", "listen address")
	flag.Parse()

	site, err := fs.Sub(distFS, "dist")
	if err != nil {
		log.Fatal(err)
	}

	log.Printf("listening on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, http.FileServerFS(site)))
}
