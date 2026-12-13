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
	addr := flag.String("addr", "127.0.0.1:3000", "listen address")
	flag.Parse()

	site, err := fs.Sub(distFS, "dist")
	if err != nil {
		log.Fatal(err)
	}

	log.Printf("listening on %s", *addr)
	log.Fatal(http.ListenAndServe(*addr, crossOriginIsolated(http.FileServerFS(site))))
}

// crossOriginIsolated sets the COOP/COEP headers needed for
// SharedArrayBuffer (e.g. multithreaded WASM).
func crossOriginIsolated(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cross-Origin-Opener-Policy", "same-origin")
		w.Header().Set("Cross-Origin-Embedder-Policy", "require-corp")
		next.ServeHTTP(w, r)
	})
}
